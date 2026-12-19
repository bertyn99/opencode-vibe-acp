import type { LanguageModelV3Prompt } from "@ai-sdk/provider"
import type { AcpClient } from "./acp/client"
import { contentText } from "./acp/content"
import {
  AcpRpcError,
  SESSION_ENDED_CODE,
  SESSION_OPEN_ELSEWHERE_CODE,
  type AcpMcpServer,
  type ConfigOption,
  type ConfigOptionUpdate,
  type ContentBlock,
  type InitialSessionConfigOption,
  type PromptResult,
  type SessionSetup,
  type SessionUpdate,
  type ToolCallUpdate,
} from "./acp/types"
import { toolIdentity } from "./convert"
import { MODE_CONFIG_ID, MODEL_CONFIG_ID, THINKING_CONFIG_ID, type CatalogModel } from "./models"
import { modeOf, thinkingOf } from "./probe"
import { decide, type Decision, type SessionRecord } from "./sync/decide"
import { ANY_REPLY, assistantHash, groups as fingerprint, type Group, type ToolIdentity } from "./sync/fingerprint"
import { catchUpContent, flattenContent, userContent, type Rendered } from "./sync/render"

export interface SessionStore {
  get(key: string): Promise<unknown>
  set(key: string, value: SessionRecord): Promise<void>
  remove(key: string): Promise<void>
}

export interface RunRequest {
  /** OpenCode session id. Without one (or when `primary` is false) a throwaway Vibe session is used. */
  sessionID?: string
  /** True for the main chat loop; titles, compaction and other helper requests are not primary. */
  primary: boolean
  /** Base Vibe model id, e.g. `mistral-large-4-0`. */
  modelId: string
  /** Thinking level from the selected variant, already checked against the catalog. Unset: the model's default. */
  thoughtLevel?: string
  /** OpenCode agent active for this request (used to initialize Vibe approval policy on first turn). */
  headerAgent?: string
  prompt: LanguageModelV3Prompt
  signal: AbortSignal
  onUpdate: (update: SessionUpdate) => void
}

export type RunMode = "continue" | "reattached" | "fresh" | "throwaway"

export interface RunOutcome {
  result: PromptResult
  mode: RunMode
  /** Why a new Vibe conversation was needed, when one was. */
  reason?: string
  acpSessionId: string
  /** What was sent to Vibe (useful for tests and debugging). */
  sent: ContentBlock[]
  warnings: string[]
}

export interface SessionsOptions {
  cwd: string
  /** MCP servers (HTTP and stdio) passed to vibe-acp on `session/new` and `session/resume` (vibe-acp 3.2+ accepts them). */
  mcpServers?: AcpMcpServer[]
  /** Default Vibe session mode applied on new and resumed conversations (ask | accept-edits | smart-approve | auto-approve). */
  mode?: string
  /** Optional resolver for initial session mode (e.g. from AgentModeBridge). */
  resolveInitialMode?: (sessionID: string | undefined, headerAgent?: string) => string | undefined
  /** Close a Vibe conversation after this long without use. It is resumed from disk on demand. 0 disables. */
  idleMs?: number
  debug?: (message: string, data?: unknown) => void
  /** Called whenever a conversation is created for a chat session (not for helper requests). */
  onChatSession?: () => void
  /** Observes every tool call update of a primary turn (e.g. background process tracking). */
  onToolCall?: (sessionID: string, update: ToolCallUpdate) => void
  /** Catalog entry of a base model; supplies the default thinking level to apply when none is selected. */
  catalog?: (modelId: string) => CatalogModel | undefined
}

/**
 * The earlier Vibe conversation could not be checked (resume failed for a reason other than "not found").
 * Nothing was changed, so the same request can simply be sent again.
 */
export class VibeRetryableError extends Error {
  override name = "VibeRetryableError"
}

interface Live {
  acpSessionId: string
  generation: number
  /** Model last applied on this ACP session, or undefined when unknown (after resume). */
  model?: string
  /** Thinking level last applied (or known to be current), or undefined when unknown. */
  level?: string
  /** Session mode last known to be active; used to repair it after a model switch resets it. */
  mode?: string
  /** Tool calls already finished in this conversation, so a replayed transcript is not emitted twice. */
  done?: Set<string>
  timer?: ReturnType<typeof setTimeout>
}

const STORAGE_PREFIX = "session:"

export class VibeSessions {
  private live = new Map<string, Live>()
  private locks = new Map<string, Promise<unknown>>()
  private lastPromptMessage = new Map<string, string>()

  constructor(
    private readonly client: AcpClient,
    private readonly store: SessionStore,
    private readonly options: SessionsOptions,
  ) {}

  run(request: RunRequest): Promise<RunOutcome> {
    if (!request.primary || !request.sessionID) return this.throwaway(request)
    return this.serialized(request.sessionID, () => this.primary(request.sessionID!, request))
  }

  /** Records the latest OpenCode user message ID for `sessionID` (from `session.hook("prompt")`). */
  notePromptMessage(sessionID: string, messageID: string) {
    this.lastPromptMessage.set(sessionID, messageID)
  }

  /** Cancels the idle timers. The child process itself is owned by the client. */
  dispose() {
    for (const live of this.live.values()) clearTimeout(live.timer)
    this.live.clear()
    this.lastPromptMessage.clear()
  }

  /**
   * Forgets a deleted chat session: drops the stored mapping and deletes the Vibe-side conversation via
   * ACP `session/delete` (vibe-acp 3.2.1+). Best-effort — a dead vibe process must not break the delete.
   */
  async forget(sessionID: string): Promise<string | undefined> {
    const record = await this.load(sessionID)
    this.stopIdle(sessionID)
    this.live.delete(sessionID)
    this.lastPromptMessage.delete(sessionID)
    await this.store.remove(STORAGE_PREFIX + sessionID)
    if (record) await this.client.deleteSession(record.acpSessionId).catch(() => {})
    return record?.acpSessionId
  }

  /** The OpenCode session a live Vibe conversation belongs to (for interactive permission prompts). */
  opencodeSessionFor(acpSessionId: string): string | undefined {
    for (const [id, live] of this.live) if (live.acpSessionId === acpSessionId) return id
    return undefined
  }

  /** The stored record of an OpenCode session, if any. */
  async recordOf(sessionID: string): Promise<SessionRecord | undefined> {
    return this.load(sessionID)
  }

  /**
   * Native fork: ACP `session/fork` of the parent's conversation, with a new record for the child copying the
   * parent's history (best-effort — when it fails or the history later diverges, `decide()` replays fresh).
   */
  async fork(childID: string, parentID: string): Promise<void> {
    const parent = await this.load(parentID)
    if (!parent) return
    const result = await this.client
      .request<{ sessionId?: string }>("session/fork", {
        sessionId: parent.acpSessionId,
        cwd: this.options.cwd,
        mcpServers: this.options.mcpServers ?? [],
      })
      .catch(() => undefined)
    if (!result?.sessionId) return
    await this.save(childID, {
      v: 1,
      acpSessionId: result.sessionId,
      model: parent.model,
      cwd: this.options.cwd,
      history: [...parent.history],
    })
    this.live.set(childID, { acpSessionId: result.sessionId, generation: this.client.generation, model: parent.model })
  }

  /** Pushes an OpenCode session title to Vibe's session list (best-effort; standard `session/set_title` first). */
  async rename(sessionID: string, title: string): Promise<void> {
    const record = await this.load(sessionID)
    if (!record) return
    const clean = sanitizeTitle(title)
    if (!clean) return
    await this.client.setTitle(record.acpSessionId, clean).catch(() => {})
  }

  /** Sets the Vibe session mode of an OpenCode session; returns the applied mode, or undefined when it has no conversation. */
  async setMode(sessionID: string, mode: string): Promise<string | undefined> {
    return this.serialized(sessionID, async () => {
      const live = await this.ensureLive(sessionID)
      if (!live) return undefined
      this.stopIdle(sessionID)
      try {
        await this.applyMode(live, mode)
        return live.mode
      } finally {
        this.schedule(sessionID)
      }
    })
  }

  /** Returns the currently tracked Vibe mode for a live OpenCode session, if known. */
  modeOfSession(sessionID: string): string | undefined {
    return this.live.get(sessionID)?.mode
  }

  /**
   * Runs `fn` with an active `acpSessionId` for `sessionID`, reusing a live/reattached conversation when
   * available or opening a short-lived scratch session and closing it in `finally`.
   */
  async withSessionId<T>(sessionID: string | undefined, fn: (acpSessionId: string) => Promise<T>): Promise<T> {
    if (sessionID) {
      const existing = await this.resolveLive(sessionID)
      if (existing) return fn(existing)
    }
    const scratch = await this.create(false)
    try {
      return await fn(scratch.acpSessionId)
    } finally {
      await this.close(scratch.acpSessionId)
    }
  }

  /** Resolves a live `acpSessionId` for `sessionID`, reattaching from disk if needed. Returns undefined if none/missing. */
  async resolveLive(sessionID: string): Promise<string | undefined> {
    return this.serialized(sessionID, async () => {
      const live = await this.ensureLive(sessionID)
      if (!live) return undefined
      this.schedule(sessionID)
      return live.acpSessionId
    })
  }

  /**
   * Sends a slash command prompt (e.g. `/compact`, `/reload`, `/mcp`) on an existing live/reattached session.
   * Returns undefined if `sessionID` has no Vibe conversation yet.
   */
  async promptOnSession(
    sessionID: string,
    text: string,
    signal?: AbortSignal,
  ): Promise<{ text: string; updates: SessionUpdate[]; result: PromptResult } | undefined> {
    return this.serialized(sessionID, async () => {
      const live = await this.ensureLive(sessionID)
      if (!live) return undefined
      this.stopIdle(sessionID)
      try {
        const updates: SessionUpdate[] = []
        let replyText = ""
        const result = await this.client.prompt(
          live.acpSessionId,
          [{ type: "text", text }],
          (update) => {
            updates.push(update)
            if (update.sessionUpdate === "config_option_update") this.syncLive(live, (update as ConfigOptionUpdate).configOptions)
            if (update.sessionUpdate === "agent_message_chunk" && "content" in update) {
              replyText += contentText(update.content)
            }
          },
          signal,
        )
        return { text: replyText, updates, result }
      } finally {
        this.schedule(sessionID)
      }
    })
  }

  private async ensureLive(sessionID: string): Promise<Live | undefined> {
    const live = this.live.get(sessionID)
    if (live && live.generation === this.client.generation && this.client.running) return live
    const record = await this.load(sessionID)
    if (!record) return undefined
    const status = await this.reattach(sessionID, record)
    if (status !== "ok") return undefined
    return this.live.get(sessionID)
  }

  /**
   * Replays `session/load` on an existing conversation to collect user `messageId`s in order.
   * Used as a fallback by `RewindBridge` when `user_message_chunk` omitted `messageId` during `session/prompt`.
   */
  async loadEntryIds(sessionID: string): Promise<string[]> {
    return this.serialized(sessionID, async () => {
      const live = await this.ensureLive(sessionID)
      if (!live) return []
      this.stopIdle(sessionID)
      const ids: string[] = []
      let lastId: string | undefined
      const release = this.client.listen(live.acpSessionId, (update) => {
        if (update.sessionUpdate !== "user_message_chunk") return
        const msgId = (update as { messageId?: unknown }).messageId
        if (typeof msgId === "string" && msgId && msgId !== lastId) {
          lastId = msgId
          ids.push(msgId)
        }
      })
      try {
        await this.client.request("session/load", {
          sessionId: live.acpSessionId,
          cwd: this.options.cwd,
          mcpServers: this.options.mcpServers ?? [],
        })
        return ids
      } catch (error) {
        this.options.debug?.("session/load for entry ids failed", String(error))
        return []
      } finally {
        release()
        this.schedule(sessionID)
      }
    })
  }

  /** Updates the persisted SessionRecord for `sessionID` if one exists. */
  async updateRecord(sessionID: string, updater: (record: SessionRecord) => SessionRecord): Promise<void> {
    await this.serialized(sessionID, async () => {
      const record = await this.load(sessionID)
      if (!record) return
      await this.save(sessionID, updater(record))
    })
  }

  private async primary(sessionID: string, request: RunRequest): Promise<RunOutcome> {
    const groups = fingerprint(request.prompt)
    const record = await this.load(sessionID)
    const compactedMatched = Boolean(
      record?.compactedSummary &&
        groups.length >= 2 &&
        compactedPrefixMatches(request.prompt, groups, record.compactedSummary),
    )
    let decision = decide(groups, record, compactedMatched)
    // The recorded conversation, when verified not to exist in Vibe any more (nothing to retire then).
    let recordGone = false
    let reattached = false
    this.stopIdle(sessionID)
    try {

    if (decision.kind === "continue" && record) {
      const live = this.live.get(sessionID)
      // After a crash the generation only changes on the next spawn, so a dead process must not look usable.
      const usable =
        this.client.running && live?.acpSessionId === record.acpSessionId && live.generation === this.client.generation
      if (!usable) {
        // The old conversation keeps working in its own directory, so a changed cwd just starts a new one.
        if (record.cwd !== this.options.cwd) {
          decision = { kind: "fresh", reason: "diverged" }
          recordGone = true
        } else {
          const status = await this.reattach(sessionID, record)
          if (status === "ok") reattached = true
          else {
            // "busy": the conversation is leased by another OpenCode instance working on this session.
            // The turn still goes ahead on a fresh conversation replayed from OpenCode's own transcript,
            // and the other instance keeps its (still-live) conversation untouched.
            decision = { kind: "fresh", reason: status === "busy" ? "elsewhere" : "diverged" }
            recordGone = true
          }
        }
      }
    }

    const continuing = decision.kind === "continue"
    const rendered = decision.kind === "continue" ? continued(request.prompt, groups, decision) : replayed(request.prompt, groups)
    const previous = this.live.get(sessionID)
    const live = continuing ? previous! : await this.create(true, this.options.resolveInitialMode?.(sessionID, request.headerAgent), request)
    if (!continuing) this.live.set(sessionID, live)
    const mode: RunMode = continuing ? (reattached ? "reattached" : "continue") : "fresh"
    const reason = decision.kind === "fresh" ? describeReason(record ? decision.reason : "no-record") : undefined

    let text = ""
    let vibeEntryId: string | undefined
    let sent = false
    let engaged = false
    const tools = new Map<string, ToolIdentity>()
    const onUpdate = (update: SessionUpdate) => {
      engaged = true
      // vibe-acp 3.2.2 pushes config_option_update when org config or the catalog changes: keep the live
      // model/level/mode in sync so the next turn does not fight the update with stale set_config_option calls.
      if (update.sessionUpdate === "config_option_update") this.syncLive(live, (update as ConfigOptionUpdate).configOptions)
      if (update.sessionUpdate === "user_message_chunk") {
        const msgId = (update as { messageId?: unknown }).messageId
        if (typeof msgId === "string" && msgId) vibeEntryId = msgId
      }
      if (update.sessionUpdate === "agent_message_chunk") text += contentText((update as { content?: unknown }).content)
      if (update.sessionUpdate === "tool_call" || update.sessionUpdate === "tool_call_update") {
        const call = update as ToolCallUpdate
        if (call.toolCallId) {
          const done = (live.done ??= new Set())
          // Vibe replays the transcript on `session/load`; a call it already finished must not be streamed again.
          if (done.has(call.toolCallId)) return
          if (call.status === "completed" || call.status === "failed") done.add(call.toolCallId)
          if (!tools.has(call.toolCallId)) tools.set(call.toolCallId, toolIdentity(call))
        }
        this.options.onToolCall?.(sessionID, call)
      }
      request.onUpdate(update)
    }

    // A new conversation replaces the recorded one only once the turn reached Vibe; until then the old one stays.
    const abandon = async () => {
      if (!continuing) {
        if (previous) this.live.set(sessionID, previous)
        else this.live.delete(sessionID)
        await this.close(live.acpSessionId)
      }
      this.schedule(sessionID)
    }
    const opencodeMessageId = this.lastPromptMessage.get(sessionID)
    const commit = async (reply: string) => {
      const priorTurns = continuing ? (record?.turns ?? []).filter((t) => t.groupIndex < groups.length - 1) : []
      const lastUserGroupIndex = groups.length - 1
      const turns =
        opencodeMessageId && lastUserGroupIndex >= 0
          ? [...priorTurns, { opencodeMessageId, ...(vibeEntryId ? { vibeEntryId } : {}), groupIndex: lastUserGroupIndex }]
          : priorTurns.length > 0
            ? priorTurns
            : undefined
      await this.save(sessionID, {
        v: 1,
        acpSessionId: live.acpSessionId,
        model: request.modelId,
        cwd: this.options.cwd,
        history: [...groups.map((group) => group.hash), reply],
        ...(turns ? { turns } : {}),
      })
      if (opencodeMessageId) this.lastPromptMessage.delete(sessionID)
      if (!continuing) {
        // Close what this turn replaced, but never the conversation that just answered.
        const retired = new Set([recordGone ? undefined : record?.acpSessionId, previous?.acpSessionId])
        retired.delete(live.acpSessionId)
        for (const id of retired) if (id) await this.close(id)
      }
      this.schedule(sessionID)
    }

    let result: PromptResult
    try {
      await this.applyConfig(live, request)
      result = await this.client.prompt(live.acpSessionId, rendered.blocks, onUpdate, request.signal, () => {
        sent = true
      })
    } catch (error) {
      // An RPC error before Vibe produced anything is a refusal: it did not take the message. Anything else after the
      // request was written (crash, exit, error mid-stream) may have, and replaying it would show Vibe the message twice.
      const delivered = sent && (engaged || !(error instanceof AcpRpcError))
      if (!delivered) {
        await abandon()
        throw error
      }
      await commit(ANY_REPLY)
      throw error
    }

    const finished = result.stopReason === "end_turn" && (text.trim() !== "" || tools.size > 0)
    await commit(finished ? assistantHash(text, [...tools.values()]) : ANY_REPLY)
    return { result, mode, reason, acpSessionId: live.acpSessionId, sent: rendered.blocks, warnings: rendered.warnings }
    } finally {
      this.schedule(sessionID)
    }
  }

  private async throwaway(request: RunRequest): Promise<RunOutcome> {
    const live = await this.create(false)
    const rendered = flattenContent(request.prompt)
    try {
      await this.applyConfig(live, request)
      const result = await this.client.prompt(live.acpSessionId, rendered.blocks, request.onUpdate, request.signal)
      return { result, mode: "throwaway", acpSessionId: live.acpSessionId, sent: rendered.blocks, warnings: rendered.warnings }
    } finally {
      await this.close(live.acpSessionId)
    }
  }

  private async create(primary: boolean, initialMode?: string, seed?: Pick<RunRequest, "modelId" | "thoughtLevel">): Promise<Live> {
    // ACP v1: when the agent advertises `sessionCapabilities.options`, the initial model/thinking/mode go in
    // the `session/new` payload itself instead of follow-up `session/set_config_option` calls.
    const configOptions = this.initialConfigOptions(primary, initialMode, seed)
    const setup = await this.client.request<SessionSetup>("session/new", { cwd: this.options.cwd, mcpServers: this.options.mcpServers ?? [], configOptions })
    this.client.noteSessionSetup(setup.sessionId, setup)
    // Never let catalog bookkeeping break a request, and skip helper sessions.
    if (primary) {
      try {
        this.options.onChatSession?.()
      } catch (error) {
        this.options.debug?.("onChatSession failed", String(error))
      }
    }
    const live: Live = {
      acpSessionId: setup.sessionId,
      generation: this.client.generation,
      // What a new conversation starts with, so an unchanged choice costs no round trip.
      model: setup.configOptions?.find((option) => option.id === MODEL_CONFIG_ID)?.currentValue,
      level: thinkingOf(setup.configOptions)?.default,
      mode: modeOf(setup.configOptions) ?? setup.modes?.currentModeId,
    }
    const targetMode = initialMode ?? this.options.mode
    if (primary && targetMode && live.mode !== targetMode) {
      try {
        await this.applyMode(live, targetMode)
      } catch (error) {
        this.options.debug?.("mode option not applied", String(error))
      }
    }
    return live
  }

  /**
   * Initial `configOptions` for a `session/new` payload (ACP `InitialSessionConfigOption`: a
   * `session/set_config_option` call without `sessionId`, applied by the agent in order). Only sent when the
   * agent advertises `sessionCapabilities.options`; `undefined` omits the field so the agent uses its defaults.
   */
  private initialConfigOptions(
    primary: boolean,
    initialMode: string | undefined,
    seed?: Pick<RunRequest, "modelId" | "thoughtLevel">,
  ): InitialSessionConfigOption[] | undefined {
    if (!this.client.agentCapabilities?.sessionCapabilities?.options) return undefined
    const initial: InitialSessionConfigOption[] = []
    if (seed) {
      initial.push({ configId: MODEL_CONFIG_ID, value: seed.modelId })
      const thinking = this.options.catalog?.(seed.modelId)?.thinking
      if (thinking) initial.push({ configId: THINKING_CONFIG_ID, value: seed.thoughtLevel ?? thinking.default })
    }
    const mode = primary ? (initialMode ?? this.options.mode) : undefined
    if (mode) initial.push({ configId: MODE_CONFIG_ID, value: mode })
    return initial
  }

  /**
   * Switches the approval mode with the standard `session/set_mode` (vibe-acp 3.2.1+). Older builds answer
   * `-32601`, and the mode falls back to a `session/set_config_option` on the `mode` id.
   */
  private async applyMode(live: Live, mode: string) {
    try {
      await this.client.setSessionMode(live.acpSessionId, mode)
      live.mode = mode
      return
    } catch (error) {
      if (!(error instanceof AcpRpcError) || error.code !== -32601) throw error
    }
    const configured = await this.setConfig(live, MODE_CONFIG_ID, mode)
    this.syncLive(live, configured)
    if (live.mode !== mode) live.mode = mode
  }

  /**
   * After a restart (or idle close) the conversation still lives on disk in Vibe; resume it.
   * Vibe answers `-32602 Session not found` (or `-31013` Session ended since 3.2.2) for an id it no longer has,
   * so no listing has to be searched; any other failure throws a retryable error and changes nothing.
   * `-31011` (the conversation's lease is held by another live process — a second OpenCode instance working on
   * the same session) is reported as `"busy"`: recoverable, but only by starting a fresh conversation.
   */
  private async reattach(sessionID: string, record: SessionRecord): Promise<"ok" | "missing" | "busy"> {
    let setup: Partial<SessionSetup> | undefined
    try {
      // vibe-acp 3.2.2 answers with the resumed modes/configOptions; older builds answer `{}`.
      setup = await this.client.request<Partial<SessionSetup>>("session/resume", {
        sessionId: record.acpSessionId,
        cwd: this.options.cwd,
        mcpServers: this.options.mcpServers ?? [],
      })
    } catch (error) {
      if (sessionNotFound(error) || sessionEnded(error)) return "missing"
      if (sessionOpenElsewhere(error)) return "busy"
      throw this.unverified("resume failed", error)
    }
    if (setup?.configOptions || setup?.modes) this.client.noteSessionSetup(record.acpSessionId, setup)
    const live: Live = {
      acpSessionId: record.acpSessionId,
      generation: this.client.generation,
      // 3.2.2 resume reports the live state, so no redundant set_config_option is needed; older builds return
      // nothing here and the next turn re-applies model, level and mode as before.
      model: setup?.configOptions?.find((option) => option.id === MODEL_CONFIG_ID)?.currentValue,
      level: thinkingOf(setup?.configOptions)?.default,
      mode: modeOf(setup?.configOptions) ?? setup?.modes?.currentModeId,
    }
    this.live.set(sessionID, live)
    const desiredMode = this.options.resolveInitialMode?.(sessionID) ?? this.options.mode
    if (desiredMode && live.mode !== desiredMode) {
      try {
        await this.applyMode(live, desiredMode)
      } catch (error) {
        this.options.debug?.("mode option not applied after resume", String(error))
      }
    }
    return "ok"
  }

  private unverified(what: string, cause: unknown) {
    this.options.debug?.("reattach unverified", { what, cause: cause === undefined ? undefined : String(cause) })
    const detail = cause instanceof Error ? `: ${cause.message.slice(0, 200)}` : ""
    return new VibeRetryableError(`vibe could not confirm the earlier conversation (${what}${detail}). Nothing was changed; try again.`)
  }

  /**
   * Vibe forgets the chosen model and thinking level after resume, so both are applied whenever they may
   * differ from what the live conversation has. With no level selected the model's own default is applied
   * explicitly: a conversation that ran on "low" must not stay on "low".
   */
  private async applyConfig(live: Live, request: Pick<RunRequest, "modelId" | "thoughtLevel">) {
    if (live.model !== request.modelId) {
      const configured = await this.setConfig(live, MODEL_CONFIG_ID, request.modelId)
      live.model = request.modelId
      // The new model brings its own level.
      live.level = undefined
      // Switching model can reset the session mode (`mistral-medium-latest` does), so repair it when it moved.
      const now = modeOf(configured)
      const previousMode = live.mode
      if (previousMode && now && now !== previousMode) await this.setConfig(live, MODE_CONFIG_ID, previousMode)
      else if (!previousMode && now) live.mode = now
    }
    const thinking = this.options.catalog?.(request.modelId)?.thinking
    if (!thinking) return
    const wanted = request.thoughtLevel ?? thinking.default
    if (live.level === wanted) return
    try {
      await this.setConfig(live, THINKING_CONFIG_ID, wanted)
      live.level = wanted
    } catch (error) {
      // Vibe refused this level (the catalog may be stale). The turn is still worth running on whatever level is active.
      if (!(error instanceof AcpRpcError)) throw error
      this.options.debug?.("thinking level rejected", { level: wanted, error: String(error) })
      live.level = undefined
    }
  }

  /** Applies a `config_option_update` to the live session state (3.2.2). */
  private syncLive(live: Live, options: ConfigOption[] | undefined) {
    if (!options) return
    const model = options.find((option) => option.id === MODEL_CONFIG_ID)?.currentValue
    if (model) live.model = model
    const thinking = thinkingOf(options)
    if (thinking) live.level = thinking.default
    const mode = modeOf(options)
    if (mode) live.mode = mode
  }

  /** `session/set_config_option` echoes the whole option list, which is where a mode change becomes visible. */
  private async setConfig(target: Pick<Live, "acpSessionId">, configId: string, value: string) {
    const configured = await this.client.request<{ configOptions?: ConfigOption[] }>("session/set_config_option", {
      sessionId: target.acpSessionId,
      configId,
      value,
    })
    return configured?.configOptions
  }

  private async close(acpSessionId: string) {
    try {
      if (this.client.running) await this.client.request("session/close", { sessionId: acpSessionId })
    } catch (error) {
      this.options.debug?.("close failed", String(error))
    }
  }

  private schedule(sessionID: string) {
    const idle = this.options.idleMs ?? 15 * 60_000
    const live = this.live.get(sessionID)
    if (!live || idle <= 0) return
    clearTimeout(live.timer)
    live.timer = setTimeout(() => {
      this.live.delete(sessionID)
      void this.serialized(sessionID, () => this.close(live.acpSessionId))
    }, idle)
    live.timer.unref?.()
  }

  private stopIdle(sessionID: string) {
    const live = this.live.get(sessionID)
    if (live) clearTimeout(live.timer)
  }

  private async load(sessionID: string): Promise<SessionRecord | undefined> {
    const value = await this.store.get(STORAGE_PREFIX + sessionID)
    return isRecord(value) ? value : undefined
  }

  private save(sessionID: string, record: SessionRecord) {
    return this.store.set(STORAGE_PREFIX + sessionID, record)
  }

  private serialized<T>(key: string, task: () => Promise<T>): Promise<T> {
    const previous = this.locks.get(key) ?? Promise.resolve()
    const next = previous.then(task, task)
    const tail = next.catch(() => {})
    this.locks.set(key, tail)
    void tail.then(() => {
      if (this.locks.get(key) === tail) this.locks.delete(key)
    })
    return next
  }
}

/**
 * A title OpenCode derives from the first reply can be a raw error string when title generation ran
 * through a failing bridge (e.g. `MCP server 'x' failed to connect: mcp_transport_failed...`).
 * Those must not become the Vibe conversation's name; a real title that merely mentions an error stays.
 */
const ERROR_TITLE = /mcp_transport_failed|failed to connect|(^|\s)error:/i

/** The title to store on the Vibe side, or undefined when the OpenCode title is an error string / empty. Exported for tests. */
export function sanitizeTitle(title: string): string | undefined {
  const trimmed = title.replace(/\s+/g, " ").trim()
  if (!trimmed || ERROR_TITLE.test(trimmed)) return undefined
  return trimmed.slice(0, 200)
}

/** `-32602 Session not found` is Vibe's way of saying the recorded conversation is gone. */
function sessionNotFound(error: unknown) {
  if (!(error instanceof AcpRpcError)) return false
  return error.code === -32602 && /session.*not found|not found.*session/i.test(error.message)
}

/** `-31013` (vibe-acp 3.2.2): the recorded conversation has ended; recoverable exactly like "not found". */
function sessionEnded(error: unknown) {
  return error instanceof AcpRpcError && error.code === SESSION_ENDED_CODE
}

/**
 * `-31011`: the conversation's lease is held by another live process — a second OpenCode instance
 * (second window, a terminal `opencode run -s`, a not-yet-exited predecessor) that still has this
 * session's conversation open. The plugin keeps conversations open for 15 minutes after their last
 * turn, so this is the normal state while two instances overlap on one session.
 */
function sessionOpenElsewhere(error: unknown) {
  return error instanceof AcpRpcError && error.code === SESSION_OPEN_ELSEWHERE_CODE
}

function continued(prompt: LanguageModelV3Prompt, groups: readonly Group[], decision: Extract<Decision, { kind: "continue" }>): Rendered {
  return userContent(prompt.slice(groups[decision.from]!.start))
}

/** Replay: everything before the trailing run of user messages becomes history. */
function replayed(prompt: LanguageModelV3Prompt, groups: readonly Group[]): Rendered {
  let latest = groups.length
  while (latest > 0 && groups[latest - 1]!.role === "user") latest--
  const start = latest === groups.length ? prompt.length : groups[latest]!.start
  return catchUpContent(prompt, start)
}

function describeReason(reason: string) {
  switch (reason) {
    case "no-record":
      return "no earlier Vibe conversation for this session"
    case "diverged":
      return "history changed (revert, edit, compaction or another model replied) or the earlier conversation is gone"
    case "elsewhere":
      return "the earlier conversation is open in another OpenCode instance, so a fresh Vibe conversation was started from this session's transcript"
    case "no-new-input":
      return "prompt has no new user input"
    default:
      return "unexpected message sequence"
  }
}

function compactedPrefixMatches(prompt: LanguageModelV3Prompt, groups: readonly Group[], summary: string): boolean {
  const end = groups[1]?.start ?? prompt.length
  const prefixText = flattenContent(prompt.slice(groups[0]!.start, end))
    .blocks.map((block) => ("text" in block ? block.text : ""))
    .join(" ")
    .replace(/\s+/g, " ")
    .trim()
  const needle = summary.replace(/\s+/g, " ").trim()
  return needle.length > 0 && prefixText.includes(needle)
}

function isRecord(value: unknown): value is SessionRecord {
  if (!value || typeof value !== "object") return false
  const record = value as Partial<SessionRecord>
  return (
    record.v === 1 &&
    typeof record.acpSessionId === "string" &&
    typeof record.cwd === "string" &&
    typeof record.model === "string" &&
    Array.isArray(record.history) &&
    record.history.every((hash) => typeof hash === "string")
  )
}
