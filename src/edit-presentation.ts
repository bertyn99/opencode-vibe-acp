import { Deferred, Effect, Predicate } from "effect"
import { Error as ToolError, type Info as ToolInfo } from "@opencode/schema/tool"
import type { FilePatchDetails } from "./diff"
import { HOST_CALL_PREFIX } from "./host-calls"

/** A UI-only native call representing an edit Vibe already executed. It is also a host call for history filtering. */
export const EDIT_PRESENTATION_PREFIX = `${HOST_CALL_PREFIX}edit-`

export const isEditPresentationId = (value: unknown): value is string =>
  Predicate.isString(value) && value.startsWith(EDIT_PRESENTATION_PREFIX)

export const editPresentationId = (sessionID: string | undefined, toolCallId: string) =>
  `${EDIT_PRESENTATION_PREFIX}${sessionID ?? ""}:${toolCallId}`

export interface EditPresentationOutcome {
  readonly output: string
  readonly files: readonly FilePatchDetails[]
  readonly error?: string
}

/** An outcome that fails the presentation call with `message` as its error. */
export const editErrorOutcome = (message: string): EditPresentationOutcome => ({ output: message, files: [], error: message })

interface Entry {
  readonly deferred: Deferred.Deferred<EditPresentationOutcome>
  settled: boolean
}

/**
 * Pairs the converter's native edit call with the no-op executor OpenCode runs. Three orderings occur and all
 * settle correctly: the executor can start before Vibe's terminal update (it waits on the entry), the terminal
 * update can arrive before the call start was delivered (a handed-off stream backlogs it — the outcome is
 * remembered and `create` settles immediately), and the turn can end with the call still open (settleSession
 * fails it so a waiting executor cannot hang OpenCode's step).
 */
export class EditPresentationRegistry {
  private readonly pending = new Map<string, Entry>()
  /** Outcomes resolved before their call start was delivered. */
  private readonly early = new Map<string, EditPresentationOutcome>()
  /** Turn-end outcome per session, applied to calls delivered after their turn ended. */
  private readonly closed = new Map<string, EditPresentationOutcome>()
  private wrapped = false

  get enabled() {
    return this.wrapped
  }

  /** Called only after the host's real edit executor has been wrapped. */
  enable() {
    this.wrapped = true
  }

  /** A new primary turn starts for the session; its presentations settle normally again. */
  openSession(sessionID: string) {
    this.closed.delete(sessionID)
  }

  /** Marks a call as presented. Returns false when the executor is not wrapped, so the caller falls back. */
  create(id: string, sessionID: string | undefined): boolean {
    if (!this.wrapped) return false
    const previous = this.pending.get(id)
    if (previous && !previous.settled) {
      previous.settled = true
      Deferred.doneUnsafe(previous.deferred, Effect.succeed(editErrorOutcome("The edit presentation was superseded")))
    }
    const entry: Entry = { deferred: Deferred.makeUnsafe(), settled: false }
    this.pending.set(id, entry)
    const outcome = this.early.get(id) ?? (sessionID === undefined ? undefined : this.closed.get(sessionID))
    if (outcome !== undefined) {
      this.early.delete(id)
      entry.settled = true
      Deferred.doneUnsafe(entry.deferred, Effect.succeed(outcome))
    }
    return true
  }

  /**
   * Delivers the terminal outcome. With no entry yet (the call start is still backlogged) the outcome is
   * remembered for `create`; a second resolve for a settled entry is ignored.
   */
  resolve(id: string, outcome: EditPresentationOutcome) {
    const entry = this.pending.get(id)
    if (entry) {
      if (!entry.settled) {
        entry.settled = true
        Deferred.doneUnsafe(entry.deferred, Effect.succeed(outcome))
      }
      return
    }
    this.early.set(id, outcome)
  }

  get(id: string) {
    return this.pending.get(id)
  }

  remove(id: string) {
    this.pending.delete(id)
    this.early.delete(id)
  }

  /**
   * Turn end: fails everything still open for the session so a waiting executor settles instead of hanging
   * OpenCode's step, and remembers the outcome for call starts delivered late (backlog replay).
   */
  settleSession(sessionID: string, outcome: EditPresentationOutcome) {
    this.closed.set(sessionID, outcome)
    const prefix = `${EDIT_PRESENTATION_PREFIX}${sessionID}:`
    for (const [id, entry] of this.pending) {
      if (!id.startsWith(prefix) || entry.settled) continue
      entry.settled = true
      Deferred.doneUnsafe(entry.deferred, Effect.succeed(outcome))
    }
  }

  dispose() {
    this.wrapped = false
    for (const entry of this.pending.values()) {
      if (entry.settled) continue
      entry.settled = true
      Deferred.doneUnsafe(entry.deferred, Effect.succeed(editErrorOutcome("The Vibe plugin was unloaded before the edit finished")))
    }
    this.pending.clear()
    this.early.clear()
    this.closed.clear()
  }
}

/**
 * Wraps OpenCode's edit executor without changing ordinary calls. A marked presentation call never touches disk:
 * it waits for Vibe's terminal update and returns that diff as `metadata.files`, which is what the native edit
 * view renders. A marked call with no registry entry fails closed rather than falling through to the real editor
 * and applying the edit twice.
 */
const WRAPPER = Symbol.for("@yggdraz/opencode-vibe-acp.edit-presentation-executor")
type WrappedExecute = ToolInfo["execute"] & {
  readonly [WRAPPER]?: { readonly registry: EditPresentationRegistry; readonly fallback: ToolInfo["execute"] }
}

export function wrapEditExecutor(
  registry: EditPresentationRegistry,
  fallback: ToolInfo["execute"],
): ToolInfo["execute"] {
  // State transforms are replayed on every registry rebuild. Do not stack wrappers, and do not let a cached
  // wrapper from an older plugin generation retain that generation's disposed registry.
  const previous = (fallback as WrappedExecute)[WRAPPER]
  if (previous) return previous.registry === registry ? fallback : wrapEditExecutor(registry, previous.fallback)
  const wrapped: WrappedExecute = (input, context) => {
    if (!isEditPresentationId(context.id)) return fallback(input, context)
    const id = context.id
    const entry = registry.get(id)
    if (!entry) return presentationFailure("The Vibe edit result is unavailable; no file was changed")
    return Deferred.await(entry.deferred).pipe(
      Effect.flatMap((outcome) => {
        if (outcome.error !== undefined) return presentationFailure(outcome.error)
        return Effect.succeed({
          output: outcome.output,
          metadata: { files: outcome.files },
        })
      }),
      Effect.ensuring(Effect.sync(() => registry.remove(id))),
    )
  }
  Object.defineProperty(wrapped, WRAPPER, { value: { registry, fallback } })
  return wrapped
}

function presentationFailure(message: string): Effect.Effect<never, ToolError> {
  return Effect.fail(new ToolError({ message }))
}
