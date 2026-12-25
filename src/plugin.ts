import type { PluginOptions } from "@opencode/plugin"
import { Plugin } from "@opencode/plugin/effect"
import { Cause, Effect, Exit, Scope, Stream } from "effect"
import { buildClientCapabilities } from "./acp/capabilities"
import { AcpClient, choosePermission, type AcpClientOptions, type PermissionOutcome } from "./acp/client"
import { AcpRpcError, AUTH_CHECK_RETRYABLE_CODE, AUTH_REQUIRED_CODE, type AcpMcpServer, type NoticeUpdate, type PermissionRequest, type ToolCallUpdate } from "./acp/types"
import { AgentModeBridge, type VibeMode } from "./bridges/agent-mode"
import { registerAuthIntegration, type AuthIntegrationHandle } from "./bridges/auth"
import { ClientIoBridge } from "./bridges/client-io"
import { registerVibeCommands } from "./bridges/commands"
import { handleNativeCompaction } from "./bridges/compaction"
import { ElicitationBridge } from "./bridges/elicitation"
import { ProcessTracker } from "./bridges/processes"
import { RewindBridge } from "./bridges/rewind"
import { createCatalog, discoverOnce, readCatalog, serializeCatalog } from "./catalog"
import { filterMcpNoise } from "./context-hygiene"
import { EditPresentationRegistry, wrapEditExecutor } from "./edit-presentation"
import { readCatalogueLimits, readHiddenModels } from "./home-catalog"
import { AGENT_HEADER, KIND_HEADER, PROVIDER_ID as MODEL_PROVIDER, SESSION_HEADER, VibeLanguageModel } from "./model"
import { DEFAULT_CATALOG, PROVIDER_ID, PROVIDER_NAME, PROVIDER_PACKAGE, toModel, type CatalogModel } from "./models"
import { probeCatalog, disambiguateNames } from "./probe"
import { chmodSync, cpSync, existsSync, mkdtempSync, readdirSync, rmSync, statSync } from "node:fs"
import { homedir, tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { SubagentBridge, subagentBridgeCommand } from "./bridges/subagent"
import { install, peek, resolve, runtimeKey, type Runtime } from "./runtime"
import { VibeRetryableError, VibeSessions } from "./sessions"
import type { SessionRecord } from "./sync/decide"

export const PLUGIN_ID = "@yggdraz/opencode-vibe-acp"

const CATALOG_KEY = "catalog.v2"

/** One-line presentation of an ACP `notice` session update, shown as a synthetic message in the OpenCode session. */
function formatNotice(notice: NoticeUpdate): string {
  const severity = notice.severity ?? "info"
  const title = notice.title?.trim() || "notice"
  const body = notice.description?.trim()
  return body ? `[vibe ${severity}] ${title}: ${body}` : `[vibe ${severity}] ${title}`
}

/**
 * The plugin definition OpenCode's V2 loader accepts: `{ id, effect }` (packages/core/src/plugin/module.ts
 * decodes the default export as `{ id, effect }` or `{ id, setup }`). The effect keeps a real error channel:
 * the loader runs it in a forked activation scope and records a failure as plugin state `"failed"`
 * (packages/core/src/plugin.ts), exactly like a rejected promise `setup`.
 */
export type VibeEffectPlugin = {
  readonly id: string
  readonly effect: (ctx: Plugin.Context) => Effect.Effect<void, unknown, Scope.Scope>
}

/** Top-level entries of the real Vibe home that are volatile (locks, logs, caches) and must never be mirrored. */
const VOLATILE_HOME_ENTRIES = new Set(["logs", "cache", "locks", "skills-registry-cache"])

/**
 * Builds the `VIBE_HOME` a discovery probe runs against by mirroring the user's real Vibe home into a scratch
 * directory. The probe must never touch the real home (a probe run switches `active_model` in `config.toml`), but an
 * empty home reports a reduced model list, so the full state (minus volatile entries) is copied instead. The real
 * home is read-only here; only the copy is written to by the probe. Returns undefined when the real home is absent or
 * the copy fails, in which case the caller falls back to a fresh empty temp home.
 */
export function mirrorProbeHome(): string | undefined {
  const realHome = process.env.VIBE_HOME ?? join(homedir(), ".vibe")
  if (!existsSync(realHome)) return undefined
  const destination = mkdtempSync(join(tmpdir(), "opencode-vibe-probe-"))
  try {
    cpSync(realHome, destination, {
      recursive: true,
      filter: (source) => {
        // Sockets and pipes cannot be copied; skip them alongside locks and known volatile directories.
        try {
          const stats = statSync(source)
          if (!stats.isDirectory() && !stats.isFile()) return false
        } catch {
          return false
        }
        const relative = source.slice(realHome.length).replace(/^[\\/]+/, "")
        if (relative === "") return true
        const top = relative.split(/[\\/]/)[0]!
        if (VOLATILE_HOME_ENTRIES.has(top)) return false
        if (relative.split(/[\\/]/).some((part) => part.endsWith(".lock"))) return false
        return true
      },
    })
    return destination
  } catch {
    rmSync(destination, { recursive: true, force: true })
    return undefined
  }
}

/** Plugin options, as written in `opencode.jsonc` (`{ "package": "...", "options": { ... } }`). */
export interface VibeOptions {
  /**
   * How to answer Vibe's permission requests: `allow` (default) auto-approves ordinary requests with a
   * one-time approval, `deny` rejects them, `ask` routes them through OpenCode's own permission prompt.
   * Outside-workspace grants always fail closed unless `ask` receives explicit OpenCode approval.
   */
  permission?: "allow" | "deny" | "ask"
  /** Default Vibe session mode applied on new and resumed conversations (ask | accept-edits | smart-approve | auto-approve). */
  mode?: string
  /** Route title generation to this Vibe model id instead of the active chat model. */
  titleModel?: string
  /**
   * `vibe-acp` executable to spawn. Overrides the `VIBE_ACP_BIN` env var. When neither is set, the
   * `uv tool` location (`~/.local/bin/vibe-acp`) is preferred over a PATH lookup, because GUI-launched
   * OpenCode often lacks `~/.local/bin` on PATH.
   */
  command?: string
  /**
   * Home directory for Vibe state used by model discovery probe only. When omitted, the real home is mirrored into a
   * temp dir (volatile entries excluded) so the probe sees the full model list without mutating the real config.
   */
  probeHome?: string
  /** Log ACP traffic, extension notifications and internal decisions to stderr (prefixed `[@yggdraz/opencode-vibe-acp]`). */
  debug?: boolean
  /** Enable ACP `elicitation/create` -> OpenCode `session.form` bridge (`ask_user_question`). Default: true. */
  elicitation?: boolean
  /** Intercept OpenCode compaction with Vibe's in-place `/compact`. Default: true. */
  nativeCompaction?: boolean
  /** Map OpenCode agent switches (`plan` -> `ask`, `build` -> default mode). Default: true. */
  syncAgentMode?: boolean
  /** Custom OpenCode agent ID -> Vibe approval policy overrides. */
  agentModeMap?: Record<string, VibeMode>
  /** Opt-in client-delegated filesystem/terminal execution (trades off Vibe's built-in shell policy). Default: false. */
  delegateTools?: { fs?: boolean; terminal?: boolean }
  /** Route Vibe delegation through OpenCode's native `subagent` tool, preserving its real child session. Default: true. */
  delegateSubagents?: boolean
  /**
   * Render edits Vibe executed as OpenCode's native edit diff view instead of a markdown result. Opt-in
   * (default false): a marked local `edit` call carries Vibe's diff as `metadata.files` through a wrapped
   * executor that never touches disk. Marked calls bypass OpenCode's own permission prompt and file snapshot
   * (Vibe's permission already ran), so OpenCode's rewind snapshots do not cover these edits.
   */
  editPresentations?: boolean
  /**
   * MCP server names to exclude when handing OpenCode's servers to vibe-acp. Use this for servers that
   * fail to connect or cause issues (e.g. the compaction-state race in vibe-acp's capability push).
   */
  skipMcpServers?: string[]
}

const VALID_MODES = new Set<VibeMode>(["ask", "accept-edits", "smart-approve", "auto-approve"])

export function readOptions(raw: PluginOptions | undefined): VibeOptions {
  const options = raw as VibeOptions | undefined
  const agentModeMap =
    options?.agentModeMap && typeof options.agentModeMap === "object"
      ? Object.fromEntries(
          Object.entries(options.agentModeMap).filter((entry): entry is [string, VibeMode] => VALID_MODES.has(entry[1])),
        )
      : undefined
  const result: VibeOptions = {
    permission: options?.permission === "deny" || options?.permission === "ask" ? options.permission : "allow",
    debug: options?.debug === true,
  }
  if (typeof options?.command === "string") result.command = options.command
  if (typeof options?.probeHome === "string") result.probeHome = options.probeHome
  if (typeof options?.mode === "string") result.mode = options.mode
  if (typeof options?.titleModel === "string") result.titleModel = options.titleModel
  if (typeof options?.elicitation === "boolean") result.elicitation = options.elicitation
  if (typeof options?.nativeCompaction === "boolean") result.nativeCompaction = options.nativeCompaction
  if (typeof options?.syncAgentMode === "boolean") result.syncAgentMode = options.syncAgentMode
  if (agentModeMap) result.agentModeMap = agentModeMap
  if (options?.delegateTools && typeof options.delegateTools === "object") {
    result.delegateTools = { fs: options.delegateTools.fs === true, terminal: options.delegateTools.terminal === true }
  }
  if (typeof options?.delegateSubagents === "boolean") result.delegateSubagents = options.delegateSubagents
  if (typeof options?.editPresentations === "boolean") result.editPresentations = options.editPresentations
  if (Array.isArray(options?.skipMcpServers)) {
    result.skipMcpServers = options.skipMcpServers.filter((name): name is string => typeof name === "string")
  }
  return result
}

/**
 * Picks the `vibe-acp` executable: the `command` option, then `VIBE_ACP_BIN`, then the `uv tool` install
 * location when it exists (GUI-launched OpenCode often misses it on PATH), else a bare `vibe-acp` via PATH.
 */
export function resolveVibeAcpCommand(option: string | undefined): string {
  const configured = option ?? process.env.VIBE_ACP_BIN
  if (configured) return configured
  const localBin = join(homedir(), ".local", "bin", "vibe-acp")
  return existsSync(localBin) ? localBin : "vibe-acp"
}

/** Structural view of OpenCode's MCP server configs (from `ctx.mcp.transform`), enough to serialize for ACP. */
export type McpServerLike =
  | { type: "remote"; url: string; headers?: Record<string, string>; oauth?: unknown; disabled?: boolean }
  | { type: "local"; command: readonly string[]; environment?: Record<string, string>; disabled?: boolean }

const pairs = (record: Record<string, string> | undefined) => Object.entries(record ?? {}).map(([name, value]) => ({ name, value }))

/**
 * Serializes OpenCode's MCP servers into ACP wire format for `session/new` / `session/resume` (vibe-acp 3.2+):
 * remote servers become `{ type: "http", name, url, headers: [{name, value}] }`, local stdio servers
 * `{ name, command, args, env: [{name, value}] }`. Disabled servers, OAuth remotes, empty commands, and
 * servers named in `skip` are excluded.
 */
export function toAcpMcpServers(
  entries: readonly (readonly [string, McpServerLike])[],
  skip?: ReadonlySet<string>,
): AcpMcpServer[] {
  const servers: AcpMcpServer[] = []
  for (const [name, config] of entries) {
    if (config.disabled) continue
    if (skip?.has(name)) continue
    if (config.type === "remote") {
      if (config.oauth) continue
      servers.push({ type: "http", name, url: config.url, headers: pairs(config.headers) })
    } else if (config.command.length > 0) {
      servers.push({ name, command: config.command[0]!, args: [...config.command.slice(1)], env: pairs(config.environment) })
    }
  }
  return servers
}

/**
 * Removes a mirrored probe home. Vibe copies read-only entries into it (mode-500 directories and mode-400
 * files under `logs/session/plugins/`), which plain `rmSync` cannot unlink (EACCES) — a failure that used to
 * kill the whole plugin cleanup. Grant the owner write bits and retry once; whatever still fails is logged
 * and left behind (a temp dir, swept by the OS eventually) instead of breaking dispose.
 */
export function removeProbeHome(home: string, debug?: (message: string, data?: unknown) => void) {
  try {
    rmSync(home, { recursive: true, force: true })
    return
  } catch {
    // fall through to the granting pass
  }
  try {
    chmodTree(home)
    rmSync(home, { recursive: true, force: true })
  } catch (error) {
    debug?.("probe home cleanup failed (left behind)", String(error))
  }
}

/** Grants the owner read/write/execute on everything under `root`, best effort. */
function chmodTree(root: string) {
  chmodSync(root, 0o700)
  for (const entry of readdirSync(root, { withFileTypes: true })) {
    const path = join(root, entry.name)
    if (entry.isDirectory()) chmodTree(path)
    else chmodSync(path, 0o600)
  }
}

export interface PluginDependencies {
  /** How the vibe-acp process wrapper is built. Tests substitute a scripted fake agent. */
  createClient?: (options: AcpClientOptions) => AcpClient
}

const RETRYABLE_MESSAGE =
  /^vibe (?:could not verify your sign-in right now|could not confirm the earlier conversation|plugin was reloading|plugin is not active)/

/**
 * OpenCode retry policy: pre-delivery retryable failures (resume unverified, sign-in not checkable right now)
 * sent nothing to the model, so a bounded retry is safe; everything else must not replay (side effects).
 * OpenCode's `retry` hook receives `SessionError.Error` (a plain serialized `{ type, message }` struct), so
 * we match both raw `Error` instances (unit tests) and the serialized `type` / `message` fields.
 */
export function retryDecision(error: unknown, attempt: number): { retry: true; delay: number } | { retry: false } {
  const err = error as { name?: unknown; type?: unknown; message?: unknown } | null
  const retryable =
    error instanceof VibeRetryableError ||
    (error instanceof AcpRpcError && error.code === AUTH_CHECK_RETRYABLE_CODE) ||
    err?.name === "VibeRetryableError" ||
    err?.type === "VibeRetryableError" ||
    (typeof err?.message === "string" && RETRYABLE_MESSAGE.test(err.message))
  return retryable && attempt <= 2 ? { retry: true, delay: 2000 } : { retry: false }
}

/** Minimal shape of a host event this plugin reacts to (the typed stream is narrowed at the call site). */
type HostEvent = { type: string; location?: { directory: string }; data: Record<string, any> }

function setupEffect(ctx: Plugin.Context, dependencies: PluginDependencies): Effect.Effect<void, unknown, Scope.Scope> {
  const createClient = dependencies.createClient ?? ((options) => new AcpClient(options))
  return Effect.gen(function* () {
    const options = readOptions(ctx.options)
    const cwd = ctx.location.directory
    const command = resolveVibeAcpCommand(options.command)
    const debug = options.debug
      ? (message: string, data?: unknown) =>
          console.error(`[@yggdraz/opencode-vibe-acp] ${message}`, data === undefined ? "" : (JSON.stringify(data)?.slice(0, 300) ?? ""))
      : undefined
    const editPresentations = options.editPresentations === true ? new EditPresentationRegistry() : undefined
    if (editPresentations) {
      yield* Effect.addFinalizer(() => Effect.sync(() => editPresentations.dispose()))
      // The native view is fed by OpenCode's local edit execution path. Wrap only the executor: ordinary edit
      // calls still use the host implementation, while marked presentation calls return Vibe's already-computed
      // diff and never write the file a second time. Transform replays are idempotent in wrapEditExecutor.
      if (ctx.tool) {
        yield* ctx.tool
          .transform((editor) => {
            if (!editor.get("edit")) return
            editor.update("edit", (tool) => {
              tool.execute = wrapEditExecutor(editPresentations, tool.execute)
            })
            editPresentations.enable()
          })
          .pipe(
            Effect.catchCause((cause) =>
              Effect.sync(() => debug?.("edit presentation transform registration failed", String(cause))),
            ),
          )
      }
    }
    const subagentBridge = options.delegateSubagents !== false
      ? yield* SubagentBridge.make({
          script: fileURLToPath(new URL("./subagent-bridge.mjs", import.meta.url)),
          command: subagentBridgeCommand(),
          debug,
        })
      : undefined

    // Hand OpenCode's MCP servers (remote HTTP and local stdio) to vibe-acp in ACP wire format — accepted
    // on session/new and session/resume since vibe-acp 3.2 — so Vibe can call the same servers OpenCode would.
    // Best-effort: a listing failure never blocks startup. The registration is scope-owned: the loader
    // closes the plugin scope on unload/reload (and on a failed setup), which disposes it.
    const mcpServers: AcpMcpServer[] = []
    const skipMcp = new Set(options.skipMcpServers ?? [])
    if (ctx.mcp) {
      yield* ctx.mcp
        .transform((editor) => {
          mcpServers.splice(
            0,
            mcpServers.length,
            ...toAcpMcpServers(editor.list() as unknown as (readonly [string, McpServerLike])[], skipMcp),
          )
        })
        .pipe(Effect.catchCause(() => Effect.succeed(undefined)))
    }

    // The child process is spawned lazily by the first request, never at startup.
    // A user-supplied home is used as-is and never removed; otherwise we mirror the real home into a temp dir we
    // own (falling back to a fresh empty one) and clean it up on dispose.
    const mirrored = options.probeHome === undefined ? mirrorProbeHome() : undefined
    const ownedProbeHome = options.probeHome === undefined ? mirrored ?? mkdtempSync(join(tmpdir(), "opencode-vibe-probe-")) : undefined
    const probeHome = options.probeHome ?? ownedProbeHome!
    // `permission: "ask"` routes Vibe's permission requests through OpenCode's own prompt; probe and
    // throwaway conversations have no OpenCode session, so those fall back to a one-time auto-allow.
    let sessions!: VibeSessions
    const onPermission =
      options.permission === "ask" || subagentBridge
        ? (request: PermissionRequest): Effect.Effect<PermissionOutcome, unknown> => {
            const opencodeId = sessions.opencodeSessionFor(request.sessionId)
            // Admission to the private MCP transport is not authorization for the native tool. Let Vibe
            // park the call; OpenCode authorizes the injected `subagent` call when it executes it.
            if (opencodeId && subagentBridge?.ownsPermission(opencodeId, request.toolCall)) {
              return Effect.succeed(choosePermission(request, "allow", false, cwd))
            }
            if (options.permission !== "ask") {
              return Effect.succeed(
                choosePermission(request, options.permission === "deny" ? "deny" : "allow", false, cwd),
              )
            }
            if (!opencodeId) return Effect.succeed(choosePermission(request, "allow", false, cwd))
            return ctx.permission
              .assert({
                sessionID: opencodeId,
                action: "vibe requests permission for a tool call",
                resources: request.toolCall?.toolCallId ? [request.toolCall.toolCallId] : [],
                metadata: { toolCall: request.toolCall ?? null, options: request.options ?? [] },
              } as never)
              .pipe(
                // This is the only path allowed to select an outside-workspace grant: OpenCode just
                // approved this exact request and its offered options.
                Effect.map(() => choosePermission(request, "allow", true, cwd)),
                // catchCause, not catch: a host that defects (e.g. Effect.promise rejecting) must still
                // fail closed — the old try/catch around runPromise caught rejections from defects too.
                Effect.catchCause(() => Effect.succeed(choosePermission(request, "deny", false, cwd))),
              )
          }
        : undefined
    const agentMode = new AgentModeBridge({
      enabled: options.syncAgentMode,
      defaultMode: VALID_MODES.has(options.mode as VibeMode) ? (options.mode as VibeMode) : undefined,
      agentModeMap: options.agentModeMap,
      debug,
    })
    const elicitation =
      options.elicitation !== false && ctx.session.form
        ? new ElicitationBridge(
            {
              form: {
                create: (input) => ctx.session.form.create(input as never),
                cancel: (input) => ctx.session.form.cancel(input as never),
              },
            },
            (acpId) => sessions.opencodeSessionFor(acpId),
            debug,
          )
        : undefined
    const clientIo =
      options.delegateTools?.fs || options.delegateTools?.terminal
        ? new ClientIoBridge({
            fs: options.delegateTools.fs,
            terminal: options.delegateTools.terminal,
            defaultCwd: cwd,
            debug,
          })
        : undefined

    let disposed = false

    let configRefreshTimer: ReturnType<typeof setTimeout> | undefined
    const refreshCatalog = (): Effect.Effect<void, unknown> =>
      Effect.gen(function* () {
        if (disposed) return
        const models = yield* probeCatalog(probeClient, cwd, debug)
        if (!models || disposed) return
        catalog.update(withLimit(disambiguateNames(models)), { authoritative: mirrored !== undefined })
      })
    const scheduleCatalogRefresh = () => {
      if (disposed) return
      clearTimeout(configRefreshTimer)
      configRefreshTimer = setTimeout(() => {
        Effect.runFork(
          refreshCatalog().pipe(
            Effect.catchCause((cause) => Effect.sync(() => debug?.("config refresh failed", String(Cause.squash(cause))))),
          ),
        )
      }, 250)
      configRefreshTimer.unref?.()
    }

    const retryingBySession = new Map<string, { category?: string; detail?: string }>()
    // Declared before `client` so the `onUpdate` closure can reference it; assigned right after both
    // clients exist (the callback only fires once ACP updates arrive, well after setup completes).
    let processTracker: ProcessTracker
    const client = createClient({
      command,
      permission: options.permission === "ask" ? "allow" : options.permission,
      onPermission,
      clientCapabilities: buildClientCapabilities({
        elicitation: elicitation !== undefined,
        auth: true,
        subagents: true,
        notices: true,
        delegateTools: options.delegateTools,
      }),
      onElicitation: elicitation ? (req, signal) => elicitation.handle(req, signal) : undefined,
      onClientTool: clientIo ? (method, params, signal) => clientIo.handle(method, params, signal) : undefined,
      onNotice: (acpSessionId, notice) => {
        debug?.("vibe notice", { sessionId: acpSessionId, notice })
        const ocId = sessions.opencodeSessionFor(acpSessionId)
        if (!ocId) return Effect.void
        // Notices are live events, not session history: surface without resuming the model
        // (`resume: false`), same as command feedback replies.
        return Effect.asVoid(
          ctx.session.synthetic({ sessionID: ocId, text: formatNotice(notice), resume: false } as never),
        ).pipe(Effect.catch(() => Effect.void))
      },
      onUpdate: (acpSessionId, update) => {
        const ocId = sessions.opencodeSessionFor(acpSessionId)
        if (!ocId) return
        retryingBySession.delete(ocId)
        if (update.sessionUpdate === "tool_call" || update.sessionUpdate === "tool_call_update") {
          const call = update as ToolCallUpdate
          // Mark the private transport before the session listener converts it. This also covers the
          // run_typescript program carrying the bridged call, whose result cannot be promised to OpenCode
          // before the parked host call has returned.
          if (subagentBridge?.observeUpdate(ocId, call)) return
          processTracker?.observe(ocId, call)
        }
      },
      onNotification: (method, params) =>
        Effect.sync(() => {
          if (method === "_session/retrying") {
            const payload = params as { sessionId?: string; category?: string; detail?: string } | undefined
            if (payload?.sessionId) {
              const ocId = sessions.opencodeSessionFor(payload.sessionId)
              if (ocId) retryingBySession.set(ocId, { category: payload.category, detail: payload.detail })
            }
            debug?.("vibe retrying", params)
          } else if (method === "_config/changed") {
            scheduleCatalogRefresh()
          }
        }),
      cwd,
      // Keep Vibe's own delegation out of the way when OpenCode owns the child session. This is scoped to
      // the main client; the discovery probe must retain the user's normal configuration.
      env: subagentBridge ? { ...process.env, VIBE_ENABLE_SUBAGENTS: "false" } : undefined,
      debug,
    })
    const probeClient = createClient({
      command,
      permission: options.permission === "ask" ? "allow" : options.permission,
      clientCapabilities: buildClientCapabilities(),
      cwd,
      env: { ...process.env, VIBE_HOME: probeHome },
      debug,
    })

    // Tracks Vibe's background processes (process.start/stop/output tool calls) from ACP updates and
    // surfaces them as synthetic session messages + /vibe-processes and /vibe-process-kill commands.
    processTracker = new ProcessTracker({
      debug,
      notify: (sessionID, text) => {
        Effect.runFork(
          Effect.asVoid(ctx.session.synthetic({ sessionID, text, resume: false } as never)).pipe(
            Effect.catch(() => Effect.void),
          ),
        )
      },
      childPid: () => client.childPid,
    })

    // Vibe's model catalogue cache (mirrored with the home) states each model's real window and compaction
    // threshold — the number the Vibe CLI shows context use against. Applying it at startup replaces
    // placeholder sizes (and values learned from an older Vibe routing) before the picker is ever built.
    const withLimit = (models: CatalogModel[]): CatalogModel[] => {
      const limits = readCatalogueLimits(probeHome)
      const hidden = new Set(readHiddenModels(probeHome) ?? [])
      return models.map((model) => ({
        ...model,
        ...(limits?.has(model.id) ? { context: limits.get(model.id) } : {}),
        ...(hidden.has(model.id) ? { hidden: true } : {}),
      }))
    }
    const catalog = createCatalog(
      withLimit(disambiguateNames(readCatalog(yield* ctx.storage.get(CATALOG_KEY)) ?? [...DEFAULT_CATALOG])),
      (next) =>
        Effect.gen(function* () {
          yield* ctx.storage.set(CATALOG_KEY, serializeCatalog(next) as never)
          yield* ctx.provider.reload()
        }),
      debug,
    )

    sessions = new VibeSessions(
      client,
      {
        get: (key) => ctx.storage.get(key),
        set: (key, value: SessionRecord) => ctx.storage.set(key, value as never),
        remove: (key) => ctx.storage.remove(key),
      },
      {
        cwd,
        mcpServers,
        subagentBridge,
        editPresentations,
        debug,
        mode: options.mode,
        resolveInitialMode: (sessionID, headerAgent) => agentMode.initialModeFor(sessionID, headerAgent),
        catalog: catalog.find,
        // Looks up which thinking levels each model offers, once, without sending any prompt. Duplicate display
        // names (the free and paid GLM 5.3 Flash are both "GLM 5.3 Flash (Mistral Hosted)") get distinct names so
        // the picker shows which entry is which.
        onChatSession: discoverOnce(
          () =>
            Effect.gen(function* () {
              const models = yield* probeCatalog(probeClient, cwd, debug)
              return models ? withLimit(disambiguateNames(models)) : models
            }),
          (models) => catalog.update(models, { authoritative: mirrored !== undefined }),
          debug,
        ),
      },
    )

    const rewind = new RewindBridge(client, sessions, debug)
    let authHandle: AuthIntegrationHandle | undefined

    // Forward OpenCode session events to Vibe. The stream is consumed by a fiber forked into the plugin
    // scope, so unload/reload interrupts it automatically — no AbortController like the promise API needed.
    const handleEvent = (event: HostEvent): Effect.Effect<void> =>
      Effect.gen(function* () {
        if (disposed) return
        // Forms are settled by ID, and OpenCode stamps form events with the location that owns the
        // form rather than this plugin instance's directory. Answer before the guard so a reply
        // still settles the pending `elicitation/create` instead of leaving the ACP turn hanging.
        if (event.type === "form.replied") {
          elicitation?.onFormReplied(event.data as { id?: string; answer?: Record<string, unknown> })
          return
        }
        if (event.type === "form.cancelled") {
          elicitation?.onFormCancelled(event.data as { id?: string })
          return
        }
        if (event.location && event.location.directory !== cwd) return
        if (event.type === "session.deleted") {
          // Forward deletions to Vibe (ACP `session/delete`, vibe-acp 3.2.1+), so the Vibe-side
          // conversation does not linger after the OpenCode session is gone.
          const sessionID = event.data.sessionID as string
          retryingBySession.delete(sessionID)
          agentMode.clearSession(sessionID)
          yield* (subagentBridge?.failSession(sessionID, new Error("The OpenCode session was deleted")) ?? Effect.void)
          const acpId = yield* sessions
            .forget(event.data.sessionID as string)
            .pipe(Effect.catch((_: Error) => Effect.succeed(undefined)))
          if (acpId) clientIo?.disposeSession(acpId)
        } else if (event.type === "session.forked") {
          yield* sessions
            .fork(event.data.sessionID as string, event.data.parentID as string)
            .pipe(Effect.catch((_: Error) => Effect.void))
        } else if (event.type === "session.renamed") {
          yield* sessions
            .rename(event.data.sessionID as string, event.data.title as string)
            .pipe(Effect.catch((_: Error) => Effect.void))
        } else if (event.type === "session.agent.selected") {
          yield* agentMode
            .onAgentSelected(event.data.sessionID as string, event.data.agent as string, (id, m) => sessions.setMode(id, m))
            .pipe(Effect.catch((_: Error) => Effect.void))
        } else if (event.type === "session.revert.committed") {
          const data = event.data as { sessionID?: string; to?: string }
          if (data.sessionID && data.to) {
            yield* rewind.onRevertCommitted(data.sessionID, data.to).pipe(Effect.catch((_: Error) => Effect.void))
          }
        }
      })
    if (ctx.event) {
      yield* ctx.event
        .subscribe({
          types: [
            "session.deleted",
            "session.forked",
            "session.renamed",
            "session.agent.selected",
            "session.revert.committed",
            "form.replied",
            "form.cancelled",
          ],
        })
        .pipe(
          Stream.runForEach((event) => handleEvent(event as unknown as HostEvent)),
          // the stream ends when the plugin scope closes
          Effect.catch(() => Effect.void),
          Effect.forkScoped,
        )
    }

    const runtime: Runtime = {
      run: (request) =>
        Effect.gen(function* () {
          const outcome = yield* sessions.run(request).pipe(
            Effect.catch((error: Error) => {
              if (error instanceof AcpRpcError && error.code === AUTH_REQUIRED_CODE && authHandle) {
                Effect.runFork(authHandle.reportAuthRequired(error.message))
              }
              return Effect.fail(error)
            }),
          )
          if (authHandle) Effect.runFork(authHandle.clearStatus())
          return outcome
        }).pipe(
          Effect.ensuring(
            Effect.sync(() => {
              if (request.sessionID) retryingBySession.delete(request.sessionID)
            }),
          ),
        ),
      model: catalog.find,
      // The context window comes from `usage_update.size`; `toModel` reads it back on the next provider reload.
      learn: (modelId, context) => catalog.learn(modelId, context),
      delegation: () => subagentBridge !== undefined && !disposed,
      editPresentations: () => editPresentations,
      disposed: () => disposed,
      dispose: () =>
        Effect.gen(function* () {
          if (disposed) return
          disposed = true
          clearTimeout(configRefreshTimer)
          elicitation?.dispose()
          clientIo?.dispose()
          processTracker.dispose()
          sessions.dispose()
          yield* Effect.all(
            [
              client.dispose().pipe(Effect.catchCause(() => Effect.void)),
              probeClient.dispose().pipe(Effect.catchCause(() => Effect.void)),
            ],
            { concurrency: "unbounded" },
          )
          if (ownedProbeHome) removeProbeHome(ownedProbeHome, debug)
        }),
    }
    // From here on this generation owns the project's runtime; the previous one (if any) is retired.
    const key = runtimeKey(PLUGIN_ID, cwd)
    const release = install(key, runtime)
    // The loader closes the plugin scope on unload/reload and on a failed setup, which disposes every
    // registration yielded below and runs this finalizer — the effect-plugin replacement for the
    // promise API's returned cleanup function.
    yield* Effect.addFinalizer(() => release())

    yield* ctx.provider.transform((editor) => {
      editor.add({
        info: {
          id: PROVIDER_ID,
          name: PROVIDER_NAME,
          // Vibe manages its own credentials via vibe-acp (~/.vibe/), so it stays enabled
          // even before/without an OpenCode-stored credential for the `vibe` integration.
          activation: "enabled",
          package: PROVIDER_PACKAGE,
        } as Parameters<typeof editor.add>[0]["info"],
        models: catalog.current().map(toModel),
      })
    })

    yield* ctx.aisdk.hook(
      "sdk",
      (event) =>
        Effect.sync(() => {
          // OpenCode keeps this SDK (and the models it makes) for as long as the project is open, across plugin
          // reloads, so nothing here may capture this generation's client or sessions: look them up per call.
          event.sdk = {
            languageModel: (modelID: string) =>
              new VibeLanguageModel(modelID, {
                run: (request) => Effect.suspend(() => resolve(key).run(request)),
                model: (id) => peek(key)?.model(id),
                learn: (id, context) => peek(key)?.learn(id, context),
                delegation: () => peek(key)?.delegation?.() ?? false,
                editPresentations: () => peek(key)?.editPresentations?.(),
              }),
          }
        }),
      { providerID: PROVIDER_ID },
    )

    yield* ctx.session.hook(
      "model.request",
      (event) =>
        Effect.sync(() => {
          // The kind is the only thing OpenCode does not already send. It sets `x-opencode-session-id` itself
          // (session/model-request.ts); repeating it here is a harmless fallback should that ever change.
          event.headers[KIND_HEADER] = event.kind
          event.headers[SESSION_HEADER] = event.sessionID
          if ("agent" in event && typeof (event as { agent?: unknown }).agent === "string") {
            event.headers[AGENT_HEADER] = (event as { agent: string }).agent
          }
        }),
      { providerID: MODEL_PROVIDER },
    )

    // Replaying a failed step would repeat Vibe's side effects (file writes, commands) and permanent auth
    // errors — but a pre-delivery retryable failure (resume unverified, sign-in not checkable right now)
    // sent nothing to the model, so a bounded retry is safe. Registration failures of the optional hooks
    // below must not abort setup, so they swallow (with a debug log) instead of failing the plugin.
    yield* ctx.session
      .hook("prompt", (event) =>
        Effect.sync(() => {
          sessions.notePromptMessage(event.sessionID, event.messageID)
        }),
      )
      .pipe(
        Effect.catchCause((cause: Cause.Cause<unknown>) =>
          Effect.sync(() => debug?.("prompt hook registration failed", String(cause))),
        ),
      )

    // OpenCode injects MCP connection failures as synthetic assistant text parts (ordinal 0 of an
    // assistant message: "MCP server 'x' failed to connect: <reason>."). Left in place they ride in
    // every later prompt, mislead the model into "fixing" the failure, and can become the session
    // title. Strip exactly those parts from the request context Vibe sees — user messages, tool parts
    // and genuine replies that merely mention a failure in prose are never touched. Scoped to the vibe
    // provider; the in-callback guard keeps unscoped invocations (tests, host changes) honest.
    yield* ctx.session
      .hook(
        "context",
        (event) =>
          Effect.sync(() => {
            if (event.model.providerID !== PROVIDER_ID) return
            event.messages = filterMcpNoise(event.messages)
          }),
        { providerID: PROVIDER_ID },
      )
      .pipe(
        Effect.catchCause((cause: Cause.Cause<unknown>) =>
          Effect.sync(() => debug?.("context hook registration failed", String(cause))),
        ),
      )

    if (options.nativeCompaction !== false) {
      yield* ctx.session
        .hook(
          "compaction",
          (event) => handleNativeCompaction(event, sessions, debug).pipe(Effect.orDie),
          { providerID: PROVIDER_ID },
        )
        .pipe(
          Effect.catchCause((cause: Cause.Cause<unknown>) =>
            Effect.sync(() => debug?.("compaction hook registration failed", String(cause))),
          ),
        )
    }

    yield* ctx.session.hook(
      "retry",
      (event) =>
        Effect.sync(() => {
          event.decision = retryDecision(event.error, event.attempt)
        }),
      { providerID: PROVIDER_ID },
    )

    // `titleModel`: route title generation to a cheaper Vibe model instead of the active chat model.
    if (options.titleModel) {
      yield* ctx.session.hook(
        "experimental.model.resolve",
        (event) =>
          Effect.sync(() => {
            if (event.kind === "title") event.model = { providerID: PROVIDER_ID, id: options.titleModel! } as typeof event.model
          }),
        { providerID: PROVIDER_ID },
      )
    }

    authHandle = yield* registerAuthIntegration({
      ctx,
      client,
      debug,
      onAuthenticated: refreshCatalog,
    }).pipe(
      Effect.catchCause((cause: Cause.Cause<unknown>) => {
        debug?.("auth integration registration failed", String(cause))
        return Effect.succeed(undefined)
      }),
    )

    // Slash commands: `/vibe-logout`, `/vibe-status`, `/vibe-mode`, `/vibe-usage`, `/vibe-whoami`, `/vibe-reload`, `/vibe-trust`, `/vibe-mcp`, `/vibe-loops`, `/vibe-loglevel`.
    if (ctx.command) {
      yield* ctx.command.transform((editor) => {
        registerVibeCommands(
          {
            add: (command) =>
              editor.add({
                name: command.name,
                description: command.description,
                execute: (input) => command.execute(input as never),
              }),
          },
          {
            client,
            sessions,
            agentMode,
            processes: processTracker,
            synthetic: (input) => Effect.asVoid(ctx.session.synthetic(input as never)),
            onReload: refreshCatalog,
            onLogout: () => (authHandle ? authHandle.clearStatus() : Effect.void),
            retryingFor: (sessionID) => retryingBySession.get(sessionID),
          },
        )
      })
    }
  })
}

export function createPlugin(dependencies: PluginDependencies = {}): VibeEffectPlugin {
  return {
    id: PLUGIN_ID,
    effect: (ctx) => setupEffect(ctx, dependencies),
  }
}

/**
 * Runs `plugin.effect` the way OpenCode's host loader does (packages/core/src/plugin.ts): in a fresh scope
 * that owns every registration and finalizer. Returns the unload cleanup. If the effect fails, the scope is
 * closed with that exit — disposing everything registered so far and running finalizers — and the error
 * rethrows, mirroring the loader marking the plugin `failed`. Used by the test host and `scripts/reload-live.ts`;
 * production loading goes through the real loader.
 */
export async function runEffectPlugin(plugin: VibeEffectPlugin, ctx: Plugin.Context): Promise<() => Promise<void>> {
  const scope = Effect.runSync(Scope.make())
  const exit = await Effect.runPromise(Effect.exit(Effect.provideService(plugin.effect(ctx), Scope.Scope, scope)))
  if (Exit.isFailure(exit)) {
    await Effect.runPromise(Scope.close(scope, exit))
    throw Cause.squash(exit.cause)
  }
  return () => Effect.runPromise(Scope.close(scope, Exit.void))
}

// The loader decodes the default export as `{ id, effect }` and runs `effect` in a forked activation scope,
// recording a failure as plugin state `"failed"` — so `createPlugin` keeps the real error channel and this
// casts once at the `define` boundary (`never` in the type is a compile-time ask, not a runtime one).
export default Plugin.define({
  id: PLUGIN_ID,
  effect: (ctx) => createPlugin().effect(ctx) as Effect.Effect<void, never, Scope.Scope>,
})
