import { afterEach, describe, expect, test } from "vitest"
import { COMPACTION_FAILED_CODE, CONTEXT_TOO_LONG_CODE } from "../src/acp/types"
import { compactionThreshold } from "../src/home-catalog"
import { KIND_HEADER, SESSION_HEADER } from "../src/model"
import { toModel } from "../src/models"
import { assistant, fakeEnv, harness, memoryStore, methods, primaryHeaders, run, system, user } from "./helpers"

const open: { close(): Promise<void> }[] = []
afterEach(async () => {
  await Promise.all(open.splice(0).map((item) => item.close()))
})

function setup(env = fakeEnv(), store = memoryStore()) {
  const h = harness(env, store)
  open.push(h)
  return { env, ...h }
}

describe("compaction lifecycle", () => {
  test("compaction request runs throwaway with system prompt, then compacted summary starts a fresh session and retires the old one", async () => {
    const { env, model, outcomes } = setup()

    // 1. Two normal primary turns on the original Vibe conversation.
    const t1 = await run(model(), [user("turn 1")])
    const t2 = await run(model(), [user("turn 1"), assistant(t1.text), user("turn 2")])
    const originalAcpId = outcomes[0]!.acpSessionId
    expect(outcomes.map((o) => o.mode)).toEqual(["fresh", "continue"])

    // 2. OpenCode fires a compaction request (`kind: "compaction"`) for the same sessionID.
    const comp = await run(
      model(),
      [system("Summarize the conversation concisely"), user("turn 1"), assistant(t1.text), user("turn 2"), assistant(t2.text)],
      { [KIND_HEADER]: "compaction", [SESSION_HEADER]: "ses_1" },
    )
    expect(comp.text).toBe("ok-1")
    expect(outcomes.at(-1)!.mode).toBe("throwaway")
    expect(outcomes.at(-1)!.acpSessionId).not.toBe(originalAcpId)
    // Throwaway compaction prompt includes the system prompt and the no-tools guard.
    const compPrompt = methods(env, "session/prompt").at(-1)!.params.prompt[0].text as string
    expect(compPrompt).toContain("Summarize the conversation concisely")
    expect(compPrompt).toContain("Do not use any tools")
    // Throwaway session is closed immediately; original primary session is still untouched.
    expect(methods(env, "session/close").map((m) => m.params.sessionId)).toContain(outcomes.at(-1)!.acpSessionId)

    // 3. Next primary turn carries the compacted summary replacing the old history.
    const t3 = await run(model(), [assistant("Compacted summary of turns 1-2"), user("turn 3")], primaryHeaders("ses_1"))
    expect(outcomes.at(-1)!.mode).toBe("fresh")
    const replacementAcpId = outcomes.at(-1)!.acpSessionId
    expect(replacementAcpId).not.toBe(originalAcpId)
    // Original primary Vibe session is closed only after the replacement turn succeeded.
    expect(methods(env, "session/close").map((m) => m.params.sessionId)).toContain(originalAcpId)
    // Catch-up history includes the compacted summary, followed by the new user turn.
    const catchUpBlocks = methods(env, "session/prompt").at(-1)!.params.prompt.map((b: any) => b.text).join("\n")
    expect(catchUpBlocks).toContain("<conversation-history>")
    expect(catchUpBlocks).toContain("Compacted summary of turns 1-2")
    expect(catchUpBlocks).toContain("turn 3")

    // 4. Subsequent turn continues on the replacement Vibe session.
    const t4 = await run(
      model(),
      [assistant("Compacted summary of turns 1-2"), user("turn 3"), assistant(t3.text), user("turn 4")],
      primaryHeaders("ses_1"),
    )
    expect(t4.text).toBe("ok-2")
    expect(outcomes.at(-1)!.mode).toBe("continue")
    expect(outcomes.at(-1)!.acpSessionId).toBe(replacementAcpId)
  })

  test("failed replacement turn after compaction keeps the original Vibe session alive until a retry succeeds", async () => {
    const { env, model, outcomes } = setup()

    const t1 = await run(model(), [user("turn 1")])
    const originalAcpId = outcomes[0]!.acpSessionId
    expect(t1.text).toBe("ok-1")

    // Replacement turn fails before Vibe takes the message.
    const failed = await run(model(), [assistant("Compacted summary"), user("script:reject")], primaryHeaders("ses_1"))
    expect(failed.parts.some((p) => p.type === "error")).toBe(true)
    expect(methods(env, "session/close").map((m) => m.params.sessionId)).not.toContain(originalAcpId)

    // Subsequent retry with a valid prompt succeeds and now retires the original session.
    const retried = await run(model(), [assistant("Compacted summary"), user("turn 2")], primaryHeaders("ses_1"))
    expect(retried.text).toBe("ok-1")
    expect(outcomes.at(-1)!.mode).toBe("fresh")
    expect(outcomes.at(-1)!.acpSessionId).not.toBe(originalAcpId)
    expect(methods(env, "session/close").map((m) => m.params.sessionId)).toContain(originalAcpId)
  })

  test("CONTEXT_TOO_LONG and COMPACTION_FAILED surface actionable non-retryable errors", async () => {
    const { model } = setup()

    const tooLong = await run(model(), [user(`script:err${CONTEXT_TOO_LONG_CODE}`)])
    const tooLongErr = (tooLong.parts.find((p) => p.type === "error") as any)?.error as Error
    expect(tooLongErr.message).toContain("context window is full")
    expect(tooLongErr.name).toBe("Error")

    const compFailed = await run(model(), [user(`script:err${COMPACTION_FAILED_CODE}`)])
    const compFailedErr = (compFailed.parts.find((p) => p.type === "error") as any)?.error as Error
    expect(compFailedErr.message).toContain("could not compact")
    expect(compFailedErr.name).toBe("Error")
  })

  test("compactionThreshold aligns toModel().limit.context with Vibe's auto-compact boundary", () => {
    const context = compactionThreshold(128_000)
    expect(context).toBe(68_000)
    const info = toModel({ id: "mistral-large-4-0", name: "Mistral Large 4", context })
    expect(info.limit.context).toBe(68_000)
  })
})
