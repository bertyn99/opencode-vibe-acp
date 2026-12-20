import { spawn, type ChildProcess } from "node:child_process"
import {
  AcpRpcError,
  PLUGIN_VERSION,
  type AgentCapabilities,
  type ClientCapabilities,
  type ConfigOptionUpdate,
  type ContentBlock,
  type ElicitationCreateRequest,
  type ElicitationResponse,
  type InitializeResponse,
  type JsonObject,
  type NoticeUpdate,
  type PermissionOption,
  type PermissionRequest,
  type PromptResult,
  type SessionInfoUpdate,
  type SessionListResult,
  type SessionOptionsResult,
  type SessionSetup,
  type SessionUpdate,
  type SubagentUpdate,
} from "./types"

export interface AcpClientOptions {
  /** Executable to run. Default: `vibe-acp`. */
  command?: string
  /** How to answer `session/request_permission`. Default: allow. */
  permission?: "allow" | "deny"
  /**
   * Async permission handler (used for `permission: "ask"`). When set, it decides each
   * `session/request_permission`; the fallback mode applies if it rejects. Invoked without blocking
   * stdout parsing, so it may take as long as the user needs.
   */
  onPermission?: (request: PermissionRequest) => Promise<PermissionOutcome>
  /** Capabilities advertised in `initialize`. Defaults to `{}` (no callbacks). */
  clientCapabilities?: ClientCapabilities
  /**
   * Async elicitation handler (`elicitation/create`) used when `clientCapabilities.elicitation.form` is advertised.
   */
  onElicitation?: (request: ElicitationCreateRequest, signal: AbortSignal) => Promise<ElicitationResponse>
  /**
   * Async handler for client-delegated tools (`fs/*` and `terminal/*`) when advertised in `clientCapabilities`.
   */
  onClientTool?: (method: string, params: unknown, signal: AbortSignal) => Promise<unknown>
  /** Receives non-`session/update` notifications from the agent (e.g. `_session/retrying`, `_config/changed`). */
  onNotification?: (method: string, params: unknown) => void
  /** Receives live `notice` session updates (only sent when `clientCapabilities.session.notices` is advertised). */
  onNotice?: (sessionId: string, notice: NoticeUpdate) => void
  cwd?: string
  /** Replaces the whole argument list (tests run a fake agent through this). */
  argv?: readonly string[]
  env?: NodeJS.ProcessEnv
  /** Debug sink; only called when the plugin's `debug` option is on. */
  debug?: (message: string, data?: unknown) => void
  /** Sees every routed `session/update`, including updates for sessions no prompt is listening to. */
  onUpdate?: UpdateTap
  /** Smallest wait before respawning after a crash. */
  backoffMs?: number
  /** How long spawn + `initialize` may take before the child is killed. Default 60000. */
  startTimeoutMs?: number
}

type Pending = { resolve: (value: unknown) => void; reject: (error: Error) => void; method: string }
type UpdateListener = (update: SessionUpdate) => void
/** Sees every routed `session/update`, including ones for sessions nobody listens to (e.g. right after `session/new`). */
export type UpdateTap = (sessionId: string, update: SessionUpdate) => void
export type PermissionOutcome = { outcome: "selected"; optionId: string } | { outcome: "cancelled" }

const MAX_BACKOFF_MS = 10_000
const STABLE_RUN_MS = 30_000

/**
 * Maps a spawn failure to an actionable message. Node can report a missing executable two ways:
 * an async `error` event (ENOENT), or a synchronous throw from `spawn()` itself — e.g. ENOTDIR when
 * a PATH entry is a file rather than a directory (WSL interop paths do this).
 */
function startError(command: string, error: NodeJS.ErrnoException): Error {
  return new Error(
    error.code === "ENOENT" || error.code === "ENOTDIR"
      ? `vibe executable not found (${command}). Install Mistral Vibe (\`uv tool install mistral-vibe\`) and make sure \`vibe-acp\` is on PATH.`
      : `failed to start ${command}: ${error.message}`,
  )
}

/**
 * One long-lived `vibe-acp` child process speaking newline-delimited JSON-RPC 2.0 on stdio.
 * It starts lazily, answers the agent's own requests (permissions) and routes `session/update`
 * notifications to the listener registered for the session.
 */
export class AcpClient {
  /** Bumped on every spawn. Sessions created on an earlier generation no longer exist in the current process. */
  generation = 0
  /** Server capabilities & metadata returned by the latest `initialize` response. */
  serverInfo: InitializeResponse | undefined
  /** Agent titles reported via `session_info_update` (child sessions included), keyed by ACP session id. */
  readonly sessionTitles = new Map<string, string | null>()
  /** Child sessions reported via `subagent_update`, keyed by the child's ACP session id. */
  readonly subagents = new Map<string, { title?: string | null; description?: string | null }>()

  /** The `agentCapabilities` from the latest `initialize` response — gate optional methods on this. */
  get agentCapabilities(): AgentCapabilities | undefined {
    return this.serverInfo?.agentCapabilities
  }

  private child: ChildProcess | undefined
  private starting: Promise<void> | undefined
  private nextId = 1
  private pending = new Map<number, Pending>()
  private listeners = new Map<string, Set<UpdateListener>>()
  private inboundControllers = new Map<string, Set<AbortController>>()
  private disposed = false
  private failures = 0
  private lastExit = 0
  private startedAt = 0
  private stderrTail = ""
  private closed = true
  /** `modes`/`configOptions` each session started with, to answer agent `session/options` requests. */
  private optionsBySession = new Map<string, { modes?: SessionSetup["modes"]; configOptions: SessionSetup["configOptions"] | null }>()

  constructor(private readonly options: AcpClientOptions = {}) {}

  get running() {
    return this.child !== undefined && !this.closed
  }

  /** OS pid of the current vibe-acp child, when running (used for best-effort process tree inspection). */
  get childPid(): number | undefined {
    return this.child?.pid
  }

  /** Spawns and initializes the agent if it is not running. Safe to call concurrently. */
  start(): Promise<void> {
    if (this.disposed) return Promise.reject(new Error("vibe ACP client is disposed"))
    if (this.running && !this.starting) return Promise.resolve()
    this.starting ??= this.spawnAndInitialize().finally(() => {
      this.starting = undefined
    })
    return this.starting
  }

  async request<T = unknown>(method: string, params: JsonObject, signal?: AbortSignal): Promise<T> {
    await this.start()
    return this.send<T>(method, params, signal)
  }

  /**
   * `session/cancel` is a notification in the Vibe dialect: as a request the agent answers `-32601`.
   * `notify` already writes without an id, so `prompt` can use it while every other call stays a request.
   */
  notify(method: string, params: JsonObject) {
    this.write({ jsonrpc: "2.0", method, params })
  }

  /**
   * Sends `session/prompt` and streams the session's updates to `onUpdate` until the result arrives.
   * Aborting the signal sends `session/cancel` and still resolves with the agent's `cancelled` result.
   * `onSent` runs once the request has been written to vibe, so callers can tell "never sent" from "sent, then failed".
   */
  async prompt(
    sessionId: string,
    prompt: readonly ContentBlock[],
    onUpdate: UpdateListener,
    signal?: AbortSignal,
    onSent?: () => void,
  ): Promise<PromptResult> {
    await this.start()
    // A cancel sent before the prompt would outrun the prompt itself and the prompt would run in full.
    if (signal?.aborted) throw abortError()
    const release = this.listen(sessionId, onUpdate)
    const requestId = this.nextId++
    const cancel = () => {
      this.abortInbound(sessionId)
      this.notify("session/cancel", { sessionId })
      // Standard ACP cancel, honored since vibe-acp 3.2.1; the notification above covers older builds.
      if (this.running) this.notify("$/cancel_request", { requestId })
    }
    signal?.addEventListener("abort", cancel, { once: true })
    try {
      return await this.send<PromptResult>("session/prompt", { sessionId, prompt }, undefined, onSent, requestId)
    } finally {
      signal?.removeEventListener("abort", cancel)
      release()
    }
  }

  /** Standard ACP `session/delete` (vibe-acp 3.2.1+): deletes the Vibe-side conversation. */
  async deleteSession(sessionId: string): Promise<void> {
    this.abortInbound(sessionId)
    await this.request("session/delete", { sessionId })
  }

  /** Standard ACP `logout` (vibe-acp 3.2.1+): signs Vibe out and clears its stored credentials. */
  async logout(): Promise<void> {
    await this.request("logout", {})
  }

  /**
   * Standard ACP `session/set_title` (vibe-acp 3.2.1+). Older builds only know the vibe extension
   * `_session/set_title`, so a `-32601` falls back to it.
   */
  async setTitle(sessionId: string, title: string): Promise<void> {
    try {
      await this.request("session/set_title", { sessionId, title })
    } catch (error) {
      if (error instanceof AcpRpcError && error.code === -32601) {
        await this.request("_session/set_title", { sessionId, title })
        return
      }
      throw error
    }
  }

  /**
   * Standard ACP `session/set_mode` (vibe-acp 3.2.1+): switches the session's approval mode.
   * Older builds answer `-32601`; callers fall back to `session/set_config_option` with the `mode` id.
   */
  async setSessionMode(sessionId: string, modeId: string): Promise<void> {
    await this.request("session/set_mode", { sessionId, modeId })
  }

  /**
   * Standard ACP `session/list`. Returns undefined without sending anything when the agent did not
   * advertise `sessionCapabilities.list` in `initialize`.
   */
  async listSessions(cursor?: string): Promise<SessionListResult | undefined> {
    if (!this.agentCapabilities?.sessionCapabilities?.list) return undefined
    return this.request<SessionListResult>("session/list", cursor ? { cursor } : {})
  }

  /** Records the `modes`/`configOptions` a session started with, to answer agent `session/options` requests. */
  noteSessionSetup(sessionId: string, setup: Pick<SessionSetup, "modes" | "configOptions">) {
    this.optionsBySession.set(sessionId, { modes: setup.modes, configOptions: setup.configOptions ?? null })
  }

  /** Last known `modes`/`configOptions` for a session (from `session/new`/`resume` and `config_option_update`). */
  sessionOptions(sessionId: string): SessionOptionsResult | undefined {
    return this.optionsBySession.get(sessionId)
  }

  listen(sessionId: string, listener: UpdateListener) {
    const set = this.listeners.get(sessionId) ?? new Set()
    set.add(listener)
    this.listeners.set(sessionId, set)
    return () => {
      set.delete(listener)
      if (set.size === 0 && this.listeners.get(sessionId) === set) this.listeners.delete(sessionId)
    }
  }

  /** Closes stdin so vibe-acp exits cleanly, then kills it if it lingers. */
  async dispose() {
    this.disposed = true
    const child = this.child
    this.rejectAll(new Error("vibe ACP client disposed"))
    if (!child || this.closed) return
    const exited = new Promise<void>((resolve) => child.once("exit", () => resolve()))
    child.stdin?.end()
    const timer = setTimeout(() => this.killProcessTree(child), 3000)
    timer.unref?.()
    await exited
    clearTimeout(timer)
  }

  private async spawnAndInitialize() {
    // Back off after repeated crashes so a broken install does not spin.
    if (this.failures > 0) {
      const delay = Math.min((this.options.backoffMs ?? 500) * 2 ** (this.failures - 1), MAX_BACKOFF_MS)
      const wait = this.lastExit + delay - Date.now()
      if (wait > 0) await new Promise((resolve) => setTimeout(resolve, wait))
      // dispose() may have run while we slept; spawning now would orphan a vibe-acp process nobody will stop.
      if (this.disposed) throw new Error("vibe ACP client is disposed")
    }
    const command = this.options.command ?? "vibe-acp"
    // `vibe-acp` takes no arguments: it is the ACP entry point itself and reads its settings from the cwd.
    const argv = this.options.argv ?? []
    this.options.debug?.("spawn", { command, argv })
    this.stderrTail = ""
    // Node can also throw synchronously from spawn() itself (e.g. ENOTDIR when a PATH entry is a
    // file rather than a directory); bun reports the same failure as an async error event instead.
    let child: ChildProcess
    try {
      child = spawn(command, argv, {
        cwd: this.options.cwd,
        env: { ...process.env, PYTHONUTF8: "1", PYTHONIOENCODING: "utf-8", ...(this.options.env ?? {}) },
        stdio: ["pipe", "pipe", "pipe"],
        windowsHide: true,
      })
    } catch (error) {
      throw startError(command, error as NodeJS.ErrnoException)
    }
    this.closed = false
    this.child = child
    this.generation++
    this.startedAt = Date.now()

    const failed = new Promise<never>((_, reject) => {
      child.once("error", (error: NodeJS.ErrnoException) => {
        reject(
          new Error(
            error.code === "ENOENT" || error.code === "ENOTDIR"
              ? `vibe executable not found (${command}). Install Mistral Vibe (\`uv tool install mistral-vibe\`) and make sure \`vibe-acp\` is on PATH.`
              : `failed to start ${command}: ${error.message}`,
          ),
        )
      })
    })
    failed.catch(() => {})

    let buffer = ""
    child.stdout?.setEncoding("utf8")
    child.stdout?.on("data", (chunk: string) => {
      buffer += chunk
      for (let i = buffer.indexOf("\n"); i >= 0; i = buffer.indexOf("\n")) {
        const line = buffer.slice(0, i).trim()
        buffer = buffer.slice(i + 1)
        if (line) this.handleLine(line)
      }
    })
    child.stderr?.setEncoding("utf8")
    child.stderr?.on("data", (chunk: string) => {
      this.stderrTail = (this.stderrTail + chunk).slice(-2000)
    })
    child.stdin?.on("error", () => {})
    child.once("exit", (code, signal) => {
      this.options.debug?.("exit", { code, signal })
      if (this.child !== child) return
      this.closed = true
      this.child = undefined
      this.lastExit = Date.now()
      // A run that stayed up long enough is healthy: the next start gets the base delay instead of a doubled one.
      this.failures = Date.now() - this.startedAt > STABLE_RUN_MS ? 1 : this.failures + 1
      // Only the first line, clamped: this text reaches the user's screen.
      const detail = (this.stderrTail.trim().split(/\r?\n/)[0] ?? "").slice(0, 300)
      this.rejectAll(new Error(`vibe exited unexpectedly (code ${code ?? signal})${detail ? `: ${detail}` : ""}`))
    })

    const timeoutMs = this.options.startTimeoutMs ?? 60_000
    let timer: ReturnType<typeof setTimeout> | undefined
    const timeout = new Promise<never>((_, reject) => {
      timer = setTimeout(() => reject(new Error(`vibe did not finish initializing within ${timeoutMs / 1000}s`)), timeoutMs)
    })
    timeout.catch(() => {})

    try {
      // Writing before the OS confirmed the spawn would mask "executable not found" as "not running".
      await Promise.race([new Promise<void>((resolve) => child.once("spawn", () => resolve())), failed, timeout])
      if (this.disposed) throw new Error("vibe ACP client is disposed")
      const init = await Promise.race([
        this.send<InitializeResponse>("initialize", {
          protocolVersion: 1,
          clientCapabilities: (this.options.clientCapabilities ?? {}) as JsonObject,
          clientInfo: { name: "@yggdraz/opencode-vibe-acp", version: PLUGIN_VERSION },
        }),
        failed,
        timeout,
      ])
      this.serverInfo = init
    } catch (error) {
      // Detach first so the exit handler does not count this failure twice.
      if (this.child === child) this.child = undefined
      this.failures++
      this.lastExit = Date.now()
      this.rejectAll(error instanceof Error ? error : new Error(String(error)))
      this.killProcessTree(child)
      throw error
    } finally {
      clearTimeout(timer)
    }
    this.failures = 0
  }

  private send<T>(method: string, params: JsonObject, signal?: AbortSignal, onSent?: () => void, id = this.nextId++): Promise<T> {
    return new Promise<T>((resolve, reject) => {
      if (signal?.aborted) return reject(abortError())
      const onAbort = () => {
        this.pending.delete(id)
        reject(abortError())
      }
      signal?.addEventListener("abort", onAbort, { once: true })
      this.pending.set(id, {
        method,
        resolve: (value) => {
          signal?.removeEventListener("abort", onAbort)
          resolve(value as T)
        },
        reject: (error) => {
          signal?.removeEventListener("abort", onAbort)
          reject(error)
        },
      })
      if (!this.write({ jsonrpc: "2.0", id, method, params })) {
        this.pending.delete(id)
        signal?.removeEventListener("abort", onAbort)
        reject(new Error(`vibe is not running (${method})`))
        return
      }
      onSent?.()
    })
  }

  private write(message: JsonObject) {
    const stdin = this.child?.stdin
    if (!stdin || stdin.destroyed || !stdin.writable) return false
    this.options.debug?.("out", message)
    stdin.write(JSON.stringify(message) + "\n")
    return true
  }

  private handleLine(line: string) {
    let message: JsonObject
    try {
      message = JSON.parse(line) as JsonObject
    } catch {
      this.options.debug?.("stdout-nonjson", line.slice(0, 200))
      return
    }
    this.options.debug?.("in", message)
    const { id, method } = message as { id?: number | string; method?: string }
    if (method !== undefined && id !== undefined) return this.handleRequest(id, method, message.params)
    if (method !== undefined) {
      if (method === "session/update") {
        this.route(message.params as { sessionId?: string; update?: SessionUpdate })
      } else {
        this.options.debug?.("notify", { method, params: message.params })
        try {
          this.options.onNotification?.(method, message.params)
        } catch (error) {
          this.options.debug?.("notification-error", String(error))
        }
      }
      return
    }
    if (typeof id !== "number") return
    const pending = this.pending.get(id)
    if (!pending) return
    this.pending.delete(id)
    const error = message.error as { code?: number; message?: string; data?: unknown } | undefined
    if (error) pending.reject(new AcpRpcError(error.code ?? -32000, error.message ?? "unknown error", error.data))
    else pending.resolve(message.result)
  }

  private route(params: { sessionId?: string; update?: SessionUpdate } | undefined) {
    if (!params?.sessionId || !params.update) return
    const update = params.update
    const type = update.sessionUpdate
    // Agent-reported metadata and live notices are tracked centrally, so they are recorded even when
    // no prompt listener is attached to the session (e.g. right after session/new).
    switch (type) {
      case "session_info_update": {
        const info = update as SessionInfoUpdate
        this.sessionTitles.set(params.sessionId, info.title ?? null)
        break
      }
      case "subagent_update": {
        const sub = update as SubagentUpdate
        if (sub.sessionId) this.subagents.set(sub.sessionId, { title: sub.title, description: sub.description })
        break
      }
      case "config_option_update": {
        const current = this.optionsBySession.get(params.sessionId)
        if (current) current.configOptions = (update as ConfigOptionUpdate).configOptions ?? null
        break
      }
    }
    if (type === "notice") this.options.onNotice?.(params.sessionId, update as NoticeUpdate)
    try {
      this.options.onUpdate?.(params.sessionId, update)
    } catch (error) {
      this.options.debug?.("listener-error", String(error))
    }
    for (const listener of this.listeners.get(params.sessionId) ?? []) {
      try {
        listener(update)
      } catch (error) {
        this.options.debug?.("listener-error", String(error))
      }
    }
  }

  private handleRequest(id: number | string, method: string, params: unknown) {
    if (method === "session/request_permission") {
      const request = params as PermissionRequest
      const fallback = this.options.permission === "deny" ? "deny" : "allow"
      // Vibe reads a nested `outcome` object; a flat `{outcome, optionId}` is ignored and the call hangs.
      const answer = (outcome: PermissionOutcome) => this.write({ jsonrpc: "2.0", id, result: { outcome } })
      if (this.options.onPermission) {
        void this.options.onPermission(request).then(answer, () => answer(choosePermission(request, fallback)))
      } else {
        answer(choosePermission(request, fallback))
      }
      return
    }
    if (method === "elicitation/create" && this.options.onElicitation) {
      const request = params as ElicitationCreateRequest
      void this.runInbound(request.sessionId, (signal) => this.options.onElicitation!(request, signal)).then(
        (result) => this.write({ jsonrpc: "2.0", id, result: result as unknown as JsonObject }),
        (error) => {
          const code = error instanceof AcpRpcError ? error.code : -32603
          const msg = error instanceof Error ? error.message : String(error)
          this.write({ jsonrpc: "2.0", id, error: { code, message: msg } })
        },
      )
      return
    }
    if (
      (method === "fs/read_text_file" ||
        method === "fs/write_text_file" ||
        method === "terminal/create" ||
        method === "terminal/output" ||
        method === "terminal/wait_for_exit" ||
        method === "terminal/kill" ||
        method === "terminal/release") &&
      this.options.onClientTool
    ) {
      const sessionId = (params as { sessionId?: string } | undefined)?.sessionId
      void this.runInbound(sessionId, (signal) => this.options.onClientTool!(method, params, signal)).then(
        (result) => this.write({ jsonrpc: "2.0", id, result: (result ?? {}) as JsonObject }),
        (error) => {
          const code = error instanceof AcpRpcError ? error.code : -32603
          const msg = error instanceof Error ? error.message : String(error)
          this.write({ jsonrpc: "2.0", id, error: { code, message: msg } })
        },
      )
      return
    }
    // The agent may ask for the config options a session runs with; answer from the recorded setup.
    if (method === "session/options") {
      const sessionId = (params as { sessionId?: string } | undefined)?.sessionId
      const recorded = sessionId ? this.sessionOptions(sessionId) : undefined
      this.write({ jsonrpc: "2.0", id, result: (recorded ?? {}) as JsonObject })
      return
    }
    // vibe-acp never needs client-side fs/terminal when those capabilities are not advertised.
    this.write({ jsonrpc: "2.0", id, error: { code: -32601, message: `Method not found: ${method}` } })
  }

  private async runInbound<T>(sessionId: string | undefined, fn: (signal: AbortSignal) => Promise<T>): Promise<T> {
    const key = sessionId ?? "__global__"
    const controller = new AbortController()
    let set = this.inboundControllers.get(key)
    if (!set) {
      set = new Set()
      this.inboundControllers.set(key, set)
    }
    set.add(controller)
    try {
      return await fn(controller.signal)
    } finally {
      set.delete(controller)
      if (set.size === 0 && this.inboundControllers.get(key) === set) {
        this.inboundControllers.delete(key)
      }
    }
  }

  private abortInbound(sessionId?: string) {
    if (sessionId !== undefined) {
      const set = this.inboundControllers.get(sessionId)
      if (!set) return
      for (const controller of [...set]) controller.abort()
      return
    }
    for (const set of this.inboundControllers.values()) {
      for (const controller of [...set]) controller.abort()
    }
  }

  private rejectAll(error: Error) {
    this.serverInfo = undefined
    this.abortInbound()
    const pending = [...this.pending.values()]
    this.pending.clear()
    for (const item of pending) item.reject(error)
  }

  private killProcessTree(child: ChildProcess) {
    if (this.closed) return
    child.kill()
    if (process.platform === "win32" && child.pid) {
      spawn("taskkill", ["/PID", String(child.pid), "/T", "/F"], { stdio: "ignore", windowsHide: true })
    }
  }
}

/**
 * Picks the permission outcome. Exported for tests.
 * Vibe offers `allow_once`, `allow_always` (twice: session and permanent) and `reject_once` — no `reject_always`,
 * so a denial falls back to `cancelled` only when the agent offers no reject option at all.
 *
 * Approval is deliberately one-time: permanent grants (`allow_always_permanent` and 3.2.2's path-scoped
 * `allow_permanent_exact` / `allow_permanent_directory_recursive`) write standing approval into the user's Vibe
 * config, which a plugin that auto-answers every request must never select. So `allow_once` wins over any
 * `allow_always`, and any option whose id contains "permanent" is never picked at all.
 */
export function choosePermission(request: PermissionRequest, mode: "allow" | "deny"): PermissionOutcome {
  const options = request.options ?? []
  const find = (...kinds: string[]): PermissionOption | undefined => {
    for (const kind of kinds) {
      const match = options.find((option) => option.kind === kind)
      if (match) return match
    }
    return undefined
  }
  const findAllow = () =>
    // An exact `allow_once` id first; anything reject-related with that id is not reachable here.
    options.find((option) => option.optionId === "allow_once") ??
    find("allow_once") ??
    // Last resort: any allow option, but never one that persists approval in the user's config.
    options.find((option) => option.kind === "allow_always" && !option.optionId.includes("permanent"))
  const choice = mode === "allow" ? findAllow() : find("reject_once")
  if (!choice) return { outcome: "cancelled" }
  return { outcome: "selected", optionId: choice.optionId }
}

function abortError() {
  const error = new Error("The operation was aborted")
  error.name = "AbortError"
  return error
}
