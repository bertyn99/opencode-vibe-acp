import type { LanguageModelV3Prompt } from "@ai-sdk/provider"
import { Deferred, Effect, Exit } from "effect"
import type { AcpClient } from "./acp/client"
import { contentText } from "./acp/content"
import {
  AcpRpcError,
  SESSION_ENDED_CODE,
  abortError,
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
import { presentationIdentity, toolIdentity, type UpdateConverter } from "./convert"
import { editErrorOutcome, isEditPresentationId, type EditPresentationRegistry } from "./edit-presentation"
import type { SubagentBridge, SubagentContinuation, SubagentToolSpec, SubagentTurnHandle } from "./bridges/subagent"
import { isHostCallId, type HostCall } from "./host-calls"
import { MODE_CONFIG_ID, MODEL_CONFIG_ID, THINKING_CONFIG_ID, type CatalogModel } from "./models"
import { modeOf, thinkingOf } from "./probe"
import { decide, type Decision, type SessionRecord } from "./sync/decide"
import { ANY_REPLY, assistantHash, groups as fingerprint, type Group, type ToolIdentity } from "./sync/fingerprint"
import { catchUpContent, flattenContent, userContent, type Rendered } from "./sync/render"

export interface SessionStore {
  get(key: string): Effect.Effect<unknown, Error>
  set(key: string, value: SessionRecord): Effect.Effect<void, Error>
  remove(key: string): Effect.Effect<void, Error>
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
  /** Converter position to carry into a continuation stream, when this request hands off at a host call. */
  converter?: UpdateConverter
  /** Function-tool schemas offered by OpenCode; the bridge advertises only its supported native tool. */
  tools?: readonly SubagentToolSpec[]
  signal: AbortSignal
  onUpdate: (update: SessionUpdate) => void
  /** Emits a call OpenCode must execute itself and closes the current stream at `tool-calls`. */
  onHostCall?: (call: HostCall) => Effect.Effect<boolean, Error>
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
  /** Optional private bridge for OpenCode-native subagent calls. */
  subagentBridge?: SubagentBridge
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
  /** Opt-in native edit presentations: opened per primary turn and settled at turn end so executors never hang. */
  editPresentations?: EditPresentationRegistry
  /** Catalog entry of a base model; supplies the default thinking level to apply when none is selected. */
  catalog?: (modelId: string) => CatalogModel | undefined
}

/**
 * The earlier Vibe conversation could not be checked for a potentially transient reason.
 * Nothing was changed, so the same request can simply be sent again.
 */
export class VibeRetryableError extends Error {
  override name = "VibeRetryableError"
}

/** The recorded Vibe conversation belongs to another workspace; retrying cannot repair the mismatch. */
export class VibeSessionCwdError extends Error {
  override name = "VibeSessionCwdError"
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
  /** Whether the private bridge instruction was already sent on this live Vibe conversation. */
  instructionSent?: boolean
  /** The session opened before its host tool list was known; resume it once idle so MCP discovery sees that list. */
  refreshMcp?: boolean
  timer?: ReturnType<typeof setTimeout>
}

interface ReplySnapshot {
  readonly text: string
  readonly tools: Map<string, ToolIdentity>
  /** Index the completed reply occupies in a follow-up prompt's fingerprint groups. */
  readonly groupIndex: number
}

interface Handoff {
  readonly groupIndex: number
  readonly hash: string
  finalHash?: string
}

interface HandoffRebase {
  readonly groupIndex: number
  readonly handoffHash: string
  readonly finalHash: string
}

/** The one Vibe turn shared by an original request and its OpenCode continuations. */
interface ActiveTurn {
  request: RunRequest
  readonly deferred: Deferred.Deferred<RunOutcome, Error>
  readonly abort: AbortController
  readonly abortCleanups: Set<() => void>
  /** Native Vibe calls by ACP id; `true` means a terminal update arrived. */
  readonly nativeCalls: Map<string, boolean>
  /** Updates produced after the current model stream handed off at a host call. */
  readonly backlog: SessionUpdate[]
  /** The visible reply accumulated by the ACP callback, used only to rebase a queued follow-up. */
  snapshot?: () => ReplySnapshot
  /** Partial replies visible at each host handoff; a follow-up may have been queued at any of them. */
  readonly handoffs: Handoff[]
  detached: boolean
  finished: boolean
  handle?: SubagentTurnHandle
}

const STORAGE_PREFIX = "session:"

export class VibeSessions {
  private live = new Map<string, Live>()
  private active = new Map<string, ActiveTurn>()
  private locks = new Map<string, Promise<unknown>>()
  private lastPromptMessage = new Map<string, string>()

  constructor(
    private readonly client: AcpClient,
    private readonly store: SessionStore,
    private readonly options: SessionsOptions,
  ) {}

  run(request: RunRequest): Effect.Effect<RunOutcome, Error> {
    if (!request.primary || !request.sessionID) return this.throwaway(request)
    const sessionID = request.sessionID
    const bridge = this.options.subagentBridge
    if (!bridge) {
      // A marked edit is a UI-only local call. OpenCode must ask for another step to persist its result, but Vibe
      // already executed the edit and must not receive that transport round trip as a new prompt. A non-stop finish
      // also keeps an otherwise empty absorption from entering OpenCode's EmptyResponse retry loop.
      if (editPresentationResultIds(request.prompt).length > 0) return this.late(sessionID, request, "tool-calls")
      return this.serialized(sessionID, () => this.primary(sessionID, request))
    }
    return Effect.gen({ self: this }, function* () {
      // The host's tool list is session-scoped: a child can receive a narrower set than its parent.
      yield* bridge.setTools(sessionID, request.tools)
      const continuation = bridge.matchContinuation(sessionID, request.prompt)
      // Claim a real subagent continuation before absorbing UI-only edit results; a mixed prompt must not strand it.
      if (continuation) return yield* this.attach(sessionID, request, continuation)
      if (editPresentationResultIds(request.prompt).length > 0) return yield* this.late(sessionID, request, "tool-calls")
      // Only a request ending in a host result is a late continuation. A later user message is an ordinary
      // follow-up, even though the replayed history still contains the host round trip.
      if (hostResultIds(request.prompt).length > 0) return yield* this.late(sessionID, request)
      // An ordinary user message is a new turn, not another transport for the parked call. Let the shared
      // turn finish first; the continuation attaches without taking this lock, so this wait cannot deadlock it.
      // Its prompt may have been snapshotted before the continuation arrived, so rebase that snapshot below.
      const active = this.active.get(sessionID)
      if (active && !active.finished) yield* awaitTurn(active, request.signal)
      const rebase = handoffRebase(active, request)
      return yield* this.serialized(sessionID, () => this.primary(sessionID, request, rebase))
    })
  }

  /**
   * Attaches a continuation to the still-running Vibe turn. No second ACP prompt is sent: resolving the parked MCP
   * call lets the original prompt continue, and every attached request awaits the same Deferred outcome.
   */
  private attach(
    sessionID: string,
    request: RunRequest,
    continuation: SubagentContinuation,
  ): Effect.Effect<RunOutcome, Error> {
    const bridge = this.options.subagentBridge
    if (!bridge) return this.serialized(sessionID, () => this.primary(sessionID, request))
    return Effect.gen({ self: this }, function* () {
      const active = this.active.get(sessionID)
      if (!active || active.finished) {
        yield* bridge.failContinuation(continuation, new Error("The Vibe turn ended before the subagent result arrived"))
        return yield* this.late(sessionID, request)
      }
      if (active.abort.signal.aborted || request.signal.aborted) {
        yield* bridge.failContinuation(continuation, new Error("The Vibe turn was aborted before the subagent result arrived"))
        return yield* this.late(sessionID, request)
      }

      // Claim the park before changing stream ownership. A duplicate result then becomes a quiet late request; it
      // cannot rebind the active turn, strand its updates in the backlog, or resolve the park a second time.
      const resolved = yield* bridge.resolveContinuation(continuation)
      if (!resolved) {
        yield* bridge.failContinuation(continuation, new Error("The subagent result did not match an injected call"))
        return yield* this.late(sessionID, request)
      }

      // Carry converter position before the old stream's closure can emit anything else. The continuation gets a new
      // converter from VibeLanguageModel, so adopting cannot mutate the handed-off stream's state.
      if (request.converter && active.request.converter) request.converter.adopt(active.request.converter)
      active.request = request
      active.detached = false
      const cleanup = this.linkAbort(active, request.signal)
      return yield* Effect.gen({ self: this }, function* () {
        if (active.abort.signal.aborted) {
          active.detached = true
          return yield* this.late(sessionID, request)
        }
        // Replay updates produced while no host stream was open before releasing another waiting host call.
        for (const update of active.backlog.splice(0)) request.onUpdate(update)
        // A call that waited for earlier native tools can now use this request's stream.
        yield* bridge.releaseWaiting(sessionID)
        const outcome = yield* awaitTurn(active, request.signal)
        // A later continuation may have taken over after another host handoff. Only the current stream may deliver
        // a steer carried after its result; an earlier stream simply shares the turn's outcome.
        if (active.request === request && hasUserAfterLastToolMessage(request.prompt)) {
          const rebase = handoffRebase(active, request)
          return yield* this.serialized(sessionID, () => this.primary(sessionID, request, rebase))
        }
        return outcome
      }).pipe(Effect.ensuring(Effect.sync(cleanup)))
    })
  }

  /** A quiet outcome for a late host result; in particular, no fingerprint or prompt is created for it. */
  private late(
    sessionID: string,
    request?: RunRequest,
    stopReason: PromptResult["stopReason"] = "end_turn",
  ): Effect.Effect<RunOutcome, Error> {
    return Effect.gen({ self: this }, function* () {
      const active = this.active.get(sessionID)
      if (request && active && (active.detached || active.finished)) {
        if (request.converter && active.request.converter) request.converter.adopt(active.request.converter)
        for (const update of active.backlog.splice(0)) request.onUpdate(update)
      }
      const record = yield* this.load(sessionID)
      const live = this.live.get(sessionID)
      return {
        result: { stopReason },
        mode: live || record ? ("continue" as const) : ("fresh" as const),
        acpSessionId: live?.acpSessionId ?? record?.acpSessionId ?? "",
        sent: [],
        warnings: [],
      }
    })
  }

  /** Routes an ACP update to the stream that currently owns the shared turn. */
  private deliverUpdate(active: ActiveTurn, update: SessionUpdate): void {
    if (active.detached || active.finished) {
      active.backlog.push(update)
      return
    }
    active.request.onUpdate(update)
  }

  /** Links every request in a shared turn to one abort controller used by the original ACP prompt. */
  private linkAbort(active: ActiveTurn, signal: AbortSignal): () => void {
    const abort = () => active.abort.abort()
    if (signal.aborted) {
      abort()
      return () => {}
    }
    signal.addEventListener("abort", abort, { once: true })
    const cleanup = () => {
      signal.removeEventListener("abort", abort)
      active.abortCleanups.delete(cleanup)
    }
    active.abortCleanups.add(cleanup)
    return cleanup
  }

  /** Emits a host call only when the current stream is live and all earlier native calls have settled. */
  private emitHostCall(active: ActiveTurn, call: HostCall): Effect.Effect<boolean, Error> {
    return Effect.suspend(() => {
      if (active.finished || active.detached || this.openNative(active)) return Effect.succeed(false)
      const emit = active.request.onHostCall
      if (!emit) return Effect.fail(new Error("The active Vibe stream cannot carry an OpenCode host call"))
      const snapshot = active.snapshot?.()
      active.detached = true
      return emit(call).pipe(
        Effect.tap((injected) =>
          Effect.sync(() => {
            if (injected) {
              if (snapshot) {
                active.handoffs.push({
                  groupIndex: snapshot.groupIndex,
                  hash: assistantHash(snapshot.text, [...snapshot.tools.values()]),
                })
              }
            } else {
              active.detached = false
            }
          }),
        ),
      )
    })
  }

  private openNative(active: ActiveTurn): boolean {
    for (const settled of active.nativeCalls.values()) if (!settled) return true
    return false
  }

  /** Runs the bridge's waiting-call release at the ACP callback boundary, after the terminal result was emitted. */
  private releaseWaiting(sessionID: string): void {
    const bridge = this.options.subagentBridge
    if (!bridge) return
    Effect.runCallback(bridge.releaseWaiting(sessionID), {
      onExit: (exit) => {
        if (Exit.isFailure(exit)) this.options.debug?.("subagent waiting-call release failed", String(exit.cause))
      },
    })
  }

  /** Adds the private per-OpenCode-session MCP descriptor without mutating the configured server list. */
  private mcpServersFor(sessionID: string | undefined): AcpMcpServer[] {
    const servers = [...(this.options.mcpServers ?? [])]
    const descriptor = sessionID ? this.options.subagentBridge?.descriptor(sessionID) : undefined
    if (descriptor) servers.push(descriptor)
    return servers
  }

  private mcpListUnknown(sessionID: string | undefined): boolean {
    const bridge = this.options.subagentBridge
    return sessionID !== undefined && bridge !== undefined && !bridge.hasToolList(sessionID)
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
  forget(sessionID: string): Effect.Effect<string | undefined, Error> {
    return Effect.gen({ self: this }, function* () {
      const record = yield* this.load(sessionID)
      this.stopIdle(sessionID)
      this.live.delete(sessionID)
      this.lastPromptMessage.delete(sessionID)
      yield* this.store.remove(STORAGE_PREFIX + sessionID)
      if (record) {
        yield* this.client.deleteSession(record.acpSessionId).pipe(Effect.catch((_: Error) => Effect.void))
      }
      return record?.acpSessionId
    })
  }

  /** The OpenCode session a live Vibe conversation belongs to (for interactive permission prompts). */
  opencodeSessionFor(acpSessionId: string): string | undefined {
    for (const [id, live] of this.live) if (live.acpSessionId === acpSessionId) return id
    return undefined
  }

  /** The stored record of an OpenCode session, if any. */
  recordOf(sessionID: string): Effect.Effect<SessionRecord | undefined, Error> {
    return this.load(sessionID)
  }

  /**
   * Native fork: ACP `session/fork` of the parent's conversation, with a new record for the child copying the
   * parent's history (best-effort — when it fails or the history later diverges, `decide()` replays fresh).
   */
  fork(childID: string, parentID: string): Effect.Effect<void, Error> {
    return Effect.gen({ self: this }, function* () {
      const parent = yield* this.load(parentID)
      if (!parent) return yield* Effect.void
      const result = yield* this.client
        .request<{ sessionId?: string }>("session/fork", {
          sessionId: parent.acpSessionId,
          cwd: this.options.cwd,
          mcpServers: this.mcpServersFor(childID),
        })
        .pipe(Effect.catch((_: Error) => Effect.succeed(undefined)))
      if (!result?.sessionId) return yield* Effect.void
      yield* this.save(childID, {
        v: 1,
        acpSessionId: result.sessionId,
        model: parent.model,
        cwd: this.options.cwd,
        history: [...parent.history],
      })
      this.live.set(childID, {
        acpSessionId: result.sessionId,
        generation: this.client.generation,
        model: parent.model,
        refreshMcp: this.mcpListUnknown(childID),
      })
    })
  }

  /** Pushes an OpenCode session title to Vibe's session list (best-effort; standard `session/set_title` first). */
  rename(sessionID: string, title: string): Effect.Effect<void, Error> {
    return Effect.gen({ self: this }, function* () {
      const record = yield* this.load(sessionID)
      if (!record) return yield* Effect.void
      const clean = sanitizeTitle(title)
      if (!clean) return yield* Effect.void
      yield* this.client.setTitle(record.acpSessionId, clean).pipe(Effect.catch((_: Error) => Effect.void))
    })
  }

  /** Sets the Vibe session mode of an OpenCode session; returns the applied mode, or undefined when it has no conversation. */
  setMode(sessionID: string, mode: string): Effect.Effect<string | undefined, Error> {
    return this.serialized(sessionID, () =>
      Effect.gen({ self: this }, function* () {
        const live = yield* this.ensureLive(sessionID)
        if (!live) return undefined
        this.stopIdle(sessionID)
        return yield* this.applyMode(live, mode).pipe(
          Effect.map(() => live.mode),
          Effect.ensuring(Effect.sync(() => this.schedule(sessionID))),
        )
      }),
    )
  }

  /** Returns the currently tracked Vibe mode for a live OpenCode session, if known. */
  modeOfSession(sessionID: string): string | undefined {
    return this.live.get(sessionID)?.mode
  }

  /**
   * Runs `fn` with an active `acpSessionId` for `sessionID`, reusing a live/reattached conversation when
   * available or opening a short-lived scratch session and closing it in `finally`.
   */
  withSessionId<T>(
    sessionID: string | undefined,
    fn: (acpSessionId: string) => Effect.Effect<T, Error>,
  ): Effect.Effect<T, Error> {
    return Effect.gen({ self: this }, function* () {
      if (sessionID) {
        const existing = yield* this.resolveLive(sessionID)
        if (existing) return yield* fn(existing)
      }
      const scratch = yield* this.create(false)
      return yield* fn(scratch.acpSessionId).pipe(Effect.ensuring(this.close(scratch.acpSessionId)))
    })
  }

  /** Resolves a live `acpSessionId` for `sessionID`, reattaching from disk if needed. Returns undefined if none/missing. */
  resolveLive(sessionID: string): Effect.Effect<string | undefined, Error> {
    return this.serialized(sessionID, () =>
      Effect.gen({ self: this }, function* () {
        const live = yield* this.ensureLive(sessionID)
        if (!live) return undefined
        this.schedule(sessionID)
        return live.acpSessionId
      }),
    )
  }

  /**
   * Sends a slash command prompt (e.g. `/compact`, `/reload`, `/mcp`) on an existing live/reattached session.
   * Returns undefined if `sessionID` has no Vibe conversation yet.
   */
  promptOnSession(
    sessionID: string,
    text: string,
    signal?: AbortSignal,
  ): Effect.Effect<{ text: string; updates: SessionUpdate[]; result: PromptResult } | undefined, Error> {
    return this.serialized(sessionID, () =>
      Effect.gen({ self: this }, function* () {
        const live = yield* this.ensureLive(sessionID)
        if (!live) return undefined
        this.stopIdle(sessionID)
        const updates: SessionUpdate[] = []
        let replyText = ""
        return yield* this.client
          .prompt(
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
          .pipe(
            Effect.map((result) => ({ text: replyText, updates, result })),
            Effect.ensuring(Effect.sync(() => this.schedule(sessionID))),
          )
      }),
    )
  }

  private ensureLive(sessionID: string): Effect.Effect<Live | undefined, Error> {
    return Effect.gen({ self: this }, function* () {
      const live = this.live.get(sessionID)
      if (live && live.generation === this.client.generation && this.client.running) return live
      const record = yield* this.load(sessionID)
      if (!record) return undefined
      const status = yield* this.reattach(sessionID, record)
      if (status !== "ok") return undefined
      return this.live.get(sessionID)
    })
  }

  /**
   * Replays `session/load` on an existing conversation to collect user `messageId`s in order.
   * Used as a fallback by `RewindBridge` when `user_message_chunk` omitted `messageId` during `session/prompt`.
   */
  loadEntryIds(sessionID: string): Effect.Effect<string[], Error> {
    return this.serialized(sessionID, () =>
      Effect.gen({ self: this }, function* () {
        const live = yield* this.ensureLive(sessionID)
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
        return yield* this.client
          .request("session/load", {
            sessionId: live.acpSessionId,
            cwd: this.options.cwd,
            mcpServers: this.mcpServersFor(sessionID),
          })
          .pipe(
            Effect.map(() => ids),
            Effect.catch((error: Error) =>
              Effect.sync(() => {
                this.options.debug?.("session/load for entry ids failed", String(error))
                return []
              }),
            ),
            Effect.ensuring(
              Effect.sync(() => {
                release()
                this.schedule(sessionID)
              }),
            ),
          )
      }),
    )
  }

  /** Updates the persisted SessionRecord for `sessionID` if one exists. */
  updateRecord(sessionID: string, updater: (record: SessionRecord) => SessionRecord): Effect.Effect<void, Error> {
    return this.serialized(sessionID, () =>
      Effect.gen({ self: this }, function* () {
        const record = yield* this.load(sessionID)
        if (!record) return yield* Effect.void
        yield* this.save(sessionID, updater(record))
      }),
    )
  }

  private primary(sessionID: string, request: RunRequest, rebase?: HandoffRebase): Effect.Effect<RunOutcome, Error> {
    const bridge = this.options.subagentBridge
    const presentations = this.options.editPresentations
    presentations?.openSession(sessionID)
    const settle = Effect.sync(() =>
      presentations?.settleSession(sessionID, editErrorOutcome("The Vibe turn ended before the edit result arrived")),
    )
    if (!bridge) return this.primaryInner(sessionID, request, undefined, rebase).pipe(Effect.ensuring(settle))
    return Effect.gen({ self: this }, function* () {
      const active: ActiveTurn = {
        request,
        deferred: yield* Deferred.make<RunOutcome, Error>(),
        abort: new AbortController(),
        abortCleanups: new Set(),
        nativeCalls: new Map(),
        backlog: [],
        handoffs: [],
        detached: false,
        finished: false,
      }
      this.active.set(sessionID, active)
      this.linkAbort(active, request.signal)
      active.handle = yield* bridge.registerTurn(sessionID, {
        emit: (call) => this.emitHostCall(active, call),
      })
      return yield* this.primaryInner(sessionID, request, active, rebase).pipe(
        Effect.onExit((exit) =>
          Effect.gen({ self: this }, function* () {
            active.finished = true
            if (Exit.isFailure(exit)) {
              yield* bridge.failTurn(sessionID, new Error("The Vibe turn ended before OpenCode returned the subagent result"))
            }
            Deferred.doneUnsafe(
              active.deferred,
              Exit.isSuccess(exit) ? Effect.succeed(exit.value) : Effect.failCause(exit.cause),
            )
            if (this.active.get(sessionID) === active) this.active.delete(sessionID)
            for (const cleanup of [...active.abortCleanups]) cleanup()
            active.abortCleanups.clear()
            yield* (active.handle?.release ?? Effect.void)
          }),
        ),
        Effect.ensuring(settle),
      )
    })
  }

  private primaryInner(
    sessionID: string,
    request: RunRequest,
    active?: ActiveTurn,
    rebase?: HandoffRebase,
  ): Effect.Effect<RunOutcome, Error> {
    return Effect.gen({ self: this }, function* () {
      const bridge = this.options.subagentBridge
      const groups = rebaseGroups(fingerprint(request.prompt), rebase)
      const record = yield* this.load(sessionID)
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
      return yield* Effect.gen({ self: this }, function* () {
        if (decision.kind === "continue" && record) {
          let live = this.live.get(sessionID)
          // `session/load` and `session/resume` reuse an open session and ignore new MCP descriptors. A session opened
          // before its tool list was known therefore resumes once, while idle, so discovery sees the now-known list.
          if (live?.refreshMcp && bridge?.hasToolList(sessionID)) {
            yield* this.close(live.acpSessionId)
            if (this.live.get(sessionID) === live) this.live.delete(sessionID)
            live = undefined
          }
          // After a crash the generation only changes on the next spawn, so a dead process must not look usable.
          const usable =
            this.client.running && live?.acpSessionId === record.acpSessionId && live.generation === this.client.generation
          if (!usable) {
            // The old conversation keeps working in its own directory, so a changed cwd just starts a new one.
            if (record.cwd !== this.options.cwd) {
              decision = { kind: "fresh", reason: "diverged" }
              recordGone = true
            } else {
              const status = yield* this.reattach(sessionID, record)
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
        const rendered =
          decision.kind === "continue" ? continued(request.prompt, groups, decision) : replayed(request.prompt, groups)
        const previous = this.live.get(sessionID)
        const live = continuing
          ? previous!
          : (yield* this.create(true, this.options.resolveInitialMode?.(sessionID, request.headerAgent), request, sessionID))
        if (!continuing) this.live.set(sessionID, live)
        const mode: RunMode = continuing ? (reattached ? "reattached" : "continue") : "fresh"
        const reason = decision.kind === "fresh" ? describeReason(record ? decision.reason : "no-record") : undefined

        let text = ""
        let vibeEntryId: string | undefined
        let sent = false
        let engaged = false
        const tools = new Map<string, ToolIdentity>()
        if (active) {
          active.snapshot = () => ({ text, tools: new Map(tools), groupIndex: groups.length })
        }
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
          let release = false
          if (update.sessionUpdate === "tool_call" || update.sessionUpdate === "tool_call_update") {
            const call = update as ToolCallUpdate
            // The private MCP call is only transport for the host call injected below. Its ACP announcement and
            // result must not become a second OpenCode tool call or a Vibe history entry.
            if (bridge?.observeUpdate(sessionID, call)) return
            if (call.toolCallId) {
              const done = (live.done ??= new Set())
              // Vibe replays the transcript on `session/load`; a call it already finished must not be streamed again.
              if (done.has(call.toolCallId)) return
              const terminal = call.status === "completed" || call.status === "failed"
              const wasSettled = active?.nativeCalls.get(call.toolCallId) === true
              if (terminal) done.add(call.toolCallId)
              if (active) active.nativeCalls.set(call.toolCallId, wasSettled || terminal)
              if (!tools.has(call.toolCallId)) {
                tools.set(
                  call.toolCallId,
                  presentationIdentity(call, sessionID, this.options.editPresentations) ?? toolIdentity(call),
                )
              }
              release = terminal && !wasSettled
            }
            this.options.onToolCall?.(sessionID, call)
          }
          if (active) this.deliverUpdate(active, update)
          else request.onUpdate(update)
          // The native result is on the stream before a waiting host call can close it at `tool-calls`.
          if (release) this.releaseWaiting(sessionID)
        }

        // A new conversation replaces the recorded one only once the turn reached Vibe; until then the old one stays.
        const abandon = () =>
          Effect.gen({ self: this }, function* () {
            if (!continuing) {
              if (previous) this.live.set(sessionID, previous)
              else this.live.delete(sessionID)
              yield* this.close(live.acpSessionId)
            }
            this.schedule(sessionID)
          })
        const opencodeMessageId = this.lastPromptMessage.get(sessionID)
        const commit = (reply: string) =>
          Effect.gen({ self: this }, function* () {
            const priorTurns = continuing ? (record?.turns ?? []).filter((t) => t.groupIndex < groups.length - 1) : []
            const lastUserGroupIndex = groups.length - 1
            const turns =
              opencodeMessageId && lastUserGroupIndex >= 0
                ? [...priorTurns, { opencodeMessageId, ...(vibeEntryId ? { vibeEntryId } : {}), groupIndex: lastUserGroupIndex }]
                : priorTurns.length > 0
                  ? priorTurns
                  : undefined
            yield* this.save(sessionID, {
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
              for (const id of retired) if (id) yield* this.close(id)
            }
            this.schedule(sessionID)
          })

        const instruction = live.instructionSent ? undefined : bridge?.instruction(sessionID)
        const promptBlocks = instruction ? [{ type: "text" as const, text: instruction }, ...rendered.blocks] : rendered.blocks
        const turn = Effect.gen({ self: this }, function* () {
          yield* this.applyConfig(live, request)
          return yield* this.client.prompt(live.acpSessionId, promptBlocks, onUpdate, active?.abort.signal ?? request.signal, () => {
            sent = true
            if (instruction) live.instructionSent = true
          })
        })
        const result = yield* turn.pipe(
          Effect.catch((error: Error) =>
            Effect.gen({ self: this }, function* () {
              // An RPC error before Vibe produced anything is a refusal: it did not take the message. Anything else after the
              // request was written (crash, exit, error mid-stream) may have, and replaying it would show Vibe the message twice.
              const delivered = sent && (engaged || !(error instanceof AcpRpcError))
              if (!delivered) {
                yield* abandon()
              } else {
                yield* commit(ANY_REPLY)
              }
              return yield* Effect.fail(error)
            }),
          ),
        )

        const finished = result.stopReason === "end_turn" && (text.trim() !== "" || tools.size > 0)
        const reply = finished ? assistantHash(text, [...tools.values()]) : ANY_REPLY
        yield* commit(reply)
        if (active && finished) {
          for (const handoff of active.handoffs) handoff.finalHash = reply
        }
        return { result, mode, reason, acpSessionId: live.acpSessionId, sent: rendered.blocks, warnings: rendered.warnings }
      }).pipe(Effect.ensuring(Effect.sync(() => this.schedule(sessionID))))
    })
  }

  private throwaway(request: RunRequest): Effect.Effect<RunOutcome, Error> {
    return Effect.gen({ self: this }, function* () {
      const live = yield* this.create(false)
      const rendered = flattenContent(request.prompt)
      return yield* Effect.gen({ self: this }, function* () {
        yield* this.applyConfig(live, request)
        const result = yield* this.client.prompt(live.acpSessionId, rendered.blocks, request.onUpdate, request.signal)
        return { result, mode: "throwaway" as const, acpSessionId: live.acpSessionId, sent: rendered.blocks, warnings: rendered.warnings }
      }).pipe(Effect.ensuring(this.close(live.acpSessionId)))
    })
  }

  private create(
    primary: boolean,
    initialMode?: string,
    seed?: Pick<RunRequest, "modelId" | "thoughtLevel">,
    sessionID?: string,
  ): Effect.Effect<Live, Error> {
    return Effect.gen({ self: this }, function* () {
      // ACP v1: when the agent advertises `sessionCapabilities.options`, the initial model/thinking/mode go in
      // the `session/new` payload itself instead of follow-up `session/set_config_option` calls.
      const configOptions = this.initialConfigOptions(primary, initialMode, seed)
      const setup = yield* this.client.request<SessionSetup>("session/new", { cwd: this.options.cwd, mcpServers: this.mcpServersFor(sessionID), configOptions })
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
        refreshMcp: this.mcpListUnknown(sessionID),
      }
      const targetMode = initialMode ?? this.options.mode
      if (primary && targetMode && live.mode !== targetMode) {
        yield* this.applyMode(live, targetMode).pipe(
          Effect.catch((error: Error) =>
            Effect.sync(() => this.options.debug?.("mode option not applied", String(error))),
          ),
        )
      }
      return live
    })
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
  private applyMode(live: Live, mode: string): Effect.Effect<void, Error> {
    return Effect.gen({ self: this }, function* () {
      const standard = yield* this.client.setSessionMode(live.acpSessionId, mode).pipe(
        Effect.as(true),
        Effect.catch((error: Error) =>
          error instanceof AcpRpcError && error.code === -32601 ? Effect.succeed(false) : Effect.fail(error),
        ),
      )
      if (standard) {
        live.mode = mode
        return yield* Effect.void
      }
      const configured = yield* this.setConfig(live, MODE_CONFIG_ID, mode)
      this.syncLive(live, configured)
      if (live.mode !== mode) live.mode = mode
    })
  }

  /**
   * After a restart (or idle close) the conversation still lives on disk in Vibe; resume it.
   * Vibe answers `-32602 Session not found` (standard ACP `-32002` since 3.2.10), or `-31013` Session ended
   * since 3.2.2, for an id it no longer has, so no listing has to be searched. A cwd mismatch is permanent and
   * non-retryable; any other failure throws a retryable error and changes nothing.
   * `-31011` (the conversation's lease is held by another live process — a second OpenCode instance working on
   * the same session) is reported as `"busy"`: recoverable, but only by starting a fresh conversation.
   */
  private reattach(sessionID: string, record: SessionRecord): Effect.Effect<"ok" | "missing" | "busy", Error> {
    return Effect.gen({ self: this }, function* () {
      // vibe-acp 3.2.2 answers with the resumed modes/configOptions; older builds answer `{}`.
      const resumed = yield* this.client
        .request<Partial<SessionSetup>>("session/resume", {
          sessionId: record.acpSessionId,
          cwd: this.options.cwd,
          mcpServers: this.mcpServersFor(sessionID),
        })
        .pipe(
          Effect.map((setup) => ({ status: "ok" as const, setup })),
          Effect.catch((error: Error): Effect.Effect<{ status: "missing" } | { status: "busy" }, Error> => {
            if (sessionCwdMismatch(error)) return Effect.fail(this.cwdMismatch(error))
            if (sessionNotFound(error) || sessionEnded(error)) return Effect.succeed({ status: "missing" as const })
            if (sessionOpenElsewhere(error)) return Effect.succeed({ status: "busy" as const })
            return Effect.fail(this.unverified("resume failed", error))
          }),
        )
      if (resumed.status !== "ok") return resumed.status
      const setup = resumed.setup
      if (setup?.configOptions || setup?.modes) this.client.noteSessionSetup(record.acpSessionId, setup)
      const live: Live = {
        acpSessionId: record.acpSessionId,
        generation: this.client.generation,
        // 3.2.2 resume reports the live state, so no redundant set_config_option is needed; older builds return
        // nothing here and the next turn re-applies model, level and mode as before.
        model: setup?.configOptions?.find((option) => option.id === MODEL_CONFIG_ID)?.currentValue,
        level: thinkingOf(setup?.configOptions)?.default,
        mode: modeOf(setup?.configOptions) ?? setup?.modes?.currentModeId,
        refreshMcp: this.mcpListUnknown(sessionID),
      }
      this.live.set(sessionID, live)
      const desiredMode = this.options.resolveInitialMode?.(sessionID) ?? this.options.mode
      if (desiredMode && live.mode !== desiredMode) {
        yield* this.applyMode(live, desiredMode).pipe(
          Effect.catch((error: Error) =>
            Effect.sync(() => this.options.debug?.("mode option not applied after resume", String(error))),
          ),
        )
      }
      return "ok"
    })
  }

  private cwdMismatch(cause: AcpRpcError) {
    this.options.debug?.("reattach cwd mismatch", { cause: cause.message })
    const detail = cause.message.slice(0, 200)
    return new VibeSessionCwdError(
      `vibe could not resume the earlier conversation: ${detail}. Nothing was changed; retrying will not help. Return to the original workspace or start a new OpenCode session.`,
    )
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
  private applyConfig(live: Live, request: Pick<RunRequest, "modelId" | "thoughtLevel">): Effect.Effect<void, Error> {
    return Effect.gen({ self: this }, function* () {
      if (live.model !== request.modelId) {
        const configured = yield* this.setConfig(live, MODEL_CONFIG_ID, request.modelId)
        live.model = request.modelId
        // The new model brings its own level.
        live.level = undefined
        // Switching model can reset the session mode (`mistral-medium-latest` does), so repair it when it moved.
        const now = modeOf(configured)
        const previousMode = live.mode
        if (previousMode && now && now !== previousMode) {
          yield* this.setConfig(live, MODE_CONFIG_ID, previousMode)
        } else if (!previousMode && now) {
          live.mode = now
        }
      }
      const thinking = this.options.catalog?.(request.modelId)?.thinking
      if (!thinking) return yield* Effect.void
      const wanted = request.thoughtLevel ?? thinking.default
      if (live.level === wanted) return yield* Effect.void
      yield* this.setConfig(live, THINKING_CONFIG_ID, wanted).pipe(
        Effect.map(() => {
          live.level = wanted
        }),
        Effect.catch((error: Error) => {
          // Vibe refused this level (the catalog may be stale). The turn is still worth running on whatever level is active.
          if (!(error instanceof AcpRpcError)) return Effect.fail(error)
          return Effect.sync(() => {
            this.options.debug?.("thinking level rejected", { level: wanted, error: String(error) })
            live.level = undefined
          })
        }),
      )
    })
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
  private setConfig(
    target: Pick<Live, "acpSessionId">,
    configId: string,
    value: string,
  ): Effect.Effect<ConfigOption[] | undefined, Error> {
    return Effect.gen({ self: this }, function* () {
      const configured = yield* this.client.request<{ configOptions?: ConfigOption[] }>("session/set_config_option", {
        sessionId: target.acpSessionId,
        configId,
        value,
      })
      return configured?.configOptions
    })
  }

  private close(acpSessionId: string): Effect.Effect<void> {
    return Effect.gen({ self: this }, function* () {
      if (!this.client.running) return yield* Effect.void
      yield* this.client.request("session/close", { sessionId: acpSessionId }).pipe(
        Effect.catch((error: Error) =>
          Effect.sync(() => this.options.debug?.("close failed", String(error))),
        ),
      )
    })
  }

  private schedule(sessionID: string) {
    const idle = this.options.idleMs ?? 15 * 60_000
    const live = this.live.get(sessionID)
    if (!live || idle <= 0) return
    clearTimeout(live.timer)
    live.timer = setTimeout(() => {
      this.live.delete(sessionID)
      Effect.runFork(this.serialized(sessionID, () => this.close(live.acpSessionId)))
    }, idle)
    live.timer.unref?.()
  }

  private stopIdle(sessionID: string) {
    const live = this.live.get(sessionID)
    if (live) clearTimeout(live.timer)
  }

  private load(sessionID: string): Effect.Effect<SessionRecord | undefined, Error> {
    return Effect.gen({ self: this }, function* () {
      const value = yield* this.store.get(STORAGE_PREFIX + sessionID)
      return isRecord(value) ? value : undefined
    })
  }

  private save(sessionID: string, record: SessionRecord): Effect.Effect<void, Error> {
    return this.store.set(STORAGE_PREFIX + sessionID, record)
  }

  private serialized<T>(key: string, task: () => Effect.Effect<T, Error>): Effect.Effect<T, Error> {
    const previous = this.locks.get(key) ?? Promise.resolve()
    const next = previous.then(
      () => Effect.runPromise(task()),
      () => Effect.runPromise(task()),
    )
    const tail = next.catch(() => {})
    this.locks.set(key, tail)
    void tail.then(() => {
      if (this.locks.get(key) === tail) this.locks.delete(key)
    })
    return Effect.tryPromise({ try: () => next, catch: (error: unknown) => error as Error })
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

/** Vibe 3.2.10 rejects a resume whose requested cwd differs from the session's original workspace. */
function sessionCwdMismatch(error: unknown): error is AcpRpcError {
  if (!(error instanceof AcpRpcError) || error.code !== -32602) return false
  return /^Session \S+ belongs to .+, not .+$/i.test(error.message)
}

/** `-32602` (older Vibe) or `-32002` (3.2.10) with a session-not-found message means the conversation is gone. */
function sessionNotFound(error: unknown) {
  if (!(error instanceof AcpRpcError)) return false
  return (error.code === -32602 || error.code === -32002) && /session.*not found|not found.*session/i.test(error.message)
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

/** Waits for a shared turn without letting a cancelled waiter wedge behind a lost continuation. */
function awaitTurn(active: ActiveTurn, signal: AbortSignal): Effect.Effect<RunOutcome, Error> {
  if (signal.aborted) return Effect.fail(abortError())
  const aborted = Effect.callback<never, Error>((resume) => {
    const onAbort = () => {
      signal.removeEventListener("abort", onAbort)
      resume(Effect.fail(abortError()))
    }
    signal.addEventListener("abort", onAbort, { once: true })
    if (signal.aborted) onAbort()
    return Effect.sync(() => signal.removeEventListener("abort", onAbort))
  })
  return Effect.raceFirst(Deferred.await(active.deferred), aborted)
}

/** Rebase only the exact partial reply a queued follow-up captured at a host handoff. */
function handoffRebase(active: ActiveTurn | undefined, request: RunRequest): HandoffRebase | undefined {
  if (!active?.finished) return undefined
  const groups = fingerprint(request.prompt)
  for (const handoff of active.handoffs) {
    if (handoff.finalHash === undefined || handoff.finalHash === handoff.hash) continue
    const group = groups[handoff.groupIndex]
    if (group?.role === "assistant" && group.hash === handoff.hash) {
      return { groupIndex: handoff.groupIndex, handoffHash: handoff.hash, finalHash: handoff.finalHash }
    }
  }
  return undefined
}

/** Return a new group array, leaving the caller's fingerprint and all unrelated groups untouched. */
function rebaseGroups(groups: readonly Group[], rebase: HandoffRebase | undefined): Group[] {
  if (!rebase) return [...groups]
  const group = groups[rebase.groupIndex]
  if (!group || group.role !== "assistant" || group.hash !== rebase.handoffHash) return [...groups]
  return groups.map((candidate, index) =>
    index === rebase.groupIndex ? { ...candidate, hash: rebase.finalHash } : candidate,
  )
}

/** Whether a continuation also carries a user steer after the last tool-result message. */
function hasUserAfterLastToolMessage(prompt: LanguageModelV3Prompt): boolean {
  for (let index = prompt.length - 1; index >= 0; index--) {
    if (prompt[index]!.role !== "tool") continue
    return prompt.slice(index + 1).some((message) => message.role === "user")
  }
  return false
}

/** Marked edit results are absorbed without sending another prompt to Vibe. */
function editPresentationResultIds(prompt: LanguageModelV3Prompt): string[] {
  const last = prompt[prompt.length - 1]
  if (!last || last.role !== "tool") return []
  const ids: string[] = []
  for (const part of last.content) {
    if (part.type === "tool-result" && isEditPresentationId(part.toolCallId)) ids.push(part.toolCallId)
  }
  return ids
}

/** Host-call results are late only when the request's final message carries them. */
function hostResultIds(prompt: LanguageModelV3Prompt): string[] {
  const last = prompt[prompt.length - 1]
  if (!last || last.role !== "tool") return []
  const ids: string[] = []
  for (const part of last.content) {
    if (part.type === "tool-result" && isHostCallId(part.toolCallId)) ids.push(part.toolCallId)
  }
  return ids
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
