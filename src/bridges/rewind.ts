import { Cause, Effect } from "effect"
import type { AcpClient } from "../acp/client"
import type { VibeSessions } from "../sessions"

/**
 * Synchronizes OpenCode `session.revert.committed` events to Vibe's `_rewind/to` extension RPC.
 * Always passes `restoreFiles: false` because OpenCode restores workspace files via its own snapshot.
 * When `vibeEntryId` was omitted during `session/prompt`, falls back to `session/load` to recover entry IDs.
 */
export class RewindBridge {
  constructor(
    private readonly client: AcpClient,
    private readonly sessions: VibeSessions,
    private readonly debug?: (message: string, data?: unknown) => void,
  ) {}

  onRevertCommitted(sessionID: string, toMessageID: string): Effect.Effect<void, Error> {
    return Effect.gen({ self: this }, function* () {
      const record = yield* this.sessions.recordOf(sessionID)
      if (!record?.turns?.length) return
      const turn = record.turns.find((t) => t.opencodeMessageId === toMessageID)
      if (!turn) return

      const acpSessionId = yield* this.sessions.resolveLive(sessionID).pipe(Effect.catch((_: Error) => Effect.succeed(undefined)))
      if (!acpSessionId) return

      let vibeEntryId = turn.vibeEntryId
      if (!vibeEntryId) {
        const entryIds = yield* this.sessions.loadEntryIds(sessionID).pipe(Effect.catch((_: Error) => Effect.succeed<string[]>([])))
        const userIndex = Math.floor(turn.groupIndex / 2)
        vibeEntryId = entryIds[userIndex]
      }
      if (!vibeEntryId) return

      yield* Effect.gen({ self: this }, function* () {
        yield* this.client.request("_rewind/to", {
          sessionId: acpSessionId,
          messageId: vibeEntryId,
          restoreFiles: false,
        })
        yield* this.sessions.updateRecord(sessionID, (current) => ({
          ...current,
          compactedSummary: undefined,
          history: current.history.slice(0, turn.groupIndex),
          turns: current.turns?.filter((t) => t.groupIndex < turn.groupIndex),
        }))
      }).pipe(
        Effect.catchCause((cause) =>
          Effect.sync(() =>
            this.debug?.("native rewind failed, will fall back to replay on next turn", String(Cause.squash(cause))),
          ),
        ),
      )
    })
  }
}
