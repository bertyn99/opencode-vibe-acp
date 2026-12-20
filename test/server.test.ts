import { afterEach, describe, expect, test } from "vitest"
import {
  AcpRpcError,
  AUTH_CHECK_RETRYABLE_CODE,
  AUTH_REQUIRED_CODE,
  COMPACTION_FAILED_CODE,
  CONFIGURATION_ERROR_CODE,
  CONTEXT_TOO_LONG_CODE,
  CONVERSATION_LIMIT_CODE,
  IMAGES_NOT_SUPPORTED_CODE,
  INVALID_IMAGE_ATTACHMENT_CODE,
  MODEL_REQUIRES_UPGRADE_CODE,
  RATE_LIMITED_CODE,
  REFUSAL_CODE,
  SESSION_OPEN_ELSEWHERE_CODE,
  TURN_ALREADY_RUNNING_CODE,
} from "../src/acp/types"
import { friendlyError } from "../src/model"
import { VibeRetryableError } from "../src/sessions"
import { assistant, fakeClient, fakeEnv, harness, memoryStore, methods, run, runEffect, setControl, user } from "./helpers"

const open: { close(): Promise<void> }[] = []
afterEach(async () => {
  await Promise.all(open.splice(0).map((item) => item.close()))
})

function setup(env = fakeEnv(), store = memoryStore()) {
  const h = harness(env, store)
  open.push(h)
  return { env, ...h }
}

describe("vibe-acp 3.2.2 error mapping", () => {
  test.each([
    [AUTH_REQUIRED_CODE, /refused the sign-in or API key/],
    [CONTEXT_TOO_LONG_CODE, /context window is full/],
    [MODEL_REQUIRES_UPGRADE_CODE, /needs a plan upgrade/],
    [SESSION_OPEN_ELSEWHERE_CODE, /already open in another editor/],
    [TURN_ALREADY_RUNNING_CODE, /still running a turn/],
    [IMAGES_NOT_SUPPORTED_CODE, /cannot read images/],
    [INVALID_IMAGE_ATTACHMENT_CODE, /rejected an image attachment/],
    [REFUSAL_CODE, /refused the request/],
    [COMPACTION_FAILED_CODE, /could not compact/],
    [CONFIGURATION_ERROR_CODE, /bad config/],
    [CONVERSATION_LIMIT_CODE, /bad config/],
  ])("friendlyError maps RPC code %i cleanly without marking it retryable", (code, pattern) => {
    const err = friendlyError(new AcpRpcError(code, "bad config"))
    expect(err).toBeInstanceOf(Error)
    expect(err).not.toBeInstanceOf(VibeRetryableError)
    expect(err.message).toMatch(pattern)
  })

  test("friendlyError maps RATE_LIMITED_CODE with usage_limit and resetAt", () => {
    const resetAt = "2026-12-11T16:00:00.000Z"
    const usageLimit = friendlyError(new AcpRpcError(RATE_LIMITED_CODE, "limited", { reason: "usage_limit", resetAt }))
    expect(usageLimit.message).toContain("usage limit reached")
    expect(usageLimit.message).toContain(resetAt)

    const rateLimit = friendlyError(new AcpRpcError(RATE_LIMITED_CODE, "too fast"))
    expect(rateLimit.message).toContain("rate limit hit")
  })

  test("friendlyError maps AUTH_CHECK_RETRYABLE_CODE to VibeRetryableError", () => {
    const err = friendlyError(new AcpRpcError(AUTH_CHECK_RETRYABLE_CODE, "network blip"))
    expect(err).toBeInstanceOf(VibeRetryableError)
    expect(err.message).toContain("could not verify your sign-in right now")
  })

  test("RPC errors streamed through fake-agent surface friendly messages", async () => {
    const { env, model } = setup()
    setControl(env, { errorData: { reason: "usage_limit", resetAt: "2026-12-11T16:00:00.000Z" } })
    const res = await run(model(), [user(`script:err${RATE_LIMITED_CODE}`)])
    const err = (res.parts.find((p) => p.type === "error") as any)?.error as Error
    expect(err.message).toContain("usage limit reached")
    expect(res.finish?.type).toBe("finish")
  })
})

describe("server-side ACP lifecycle", () => {
  test("client.deleteSession sends session/delete and removes the conversation from vibe", async () => {
    const env = fakeEnv()
    const store = memoryStore()
    const first = setup(env, store)
    const one = await run(first.model(), [user("hello")])
    const acpId = methods(env, "session/prompt")[0]!.params.sessionId as string
    expect(acpId).toBeTruthy()
    await runEffect(first.client.deleteSession(acpId))
    expect(methods(env, "session/delete")).toHaveLength(1)
    await first.close()

    // After restart, resume fails with -32602 Session not found and creates a fresh conversation.
    const second = setup(env, store)
    const two = await run(second.model(), [user("hello"), assistant(one.text), user("again")])
    expect(two.text).toBeTruthy()
    expect(second.outcomes[0]!.mode).toBe("fresh")
    expect(methods(env, "session/new")).toHaveLength(2)
  })

  test("client.onUpdate error in one tap does not break stream delivery", async () => {
    const env = fakeEnv()
    const client = fakeClient(env, {
      onUpdate: () => {
        throw new Error("tap exploded")
      },
    })
    open.push({ close: () => runEffect(client.dispose()) })
    await runEffect(client.start())
    const { sessionId } = await runEffect(client.request<{ sessionId: string }>("session/new", { cwd: env.cwd, mcpServers: [] }))
    const chunks: string[] = []
    const unlisten = client.listen(sessionId, (u) => {
      if (u.sessionUpdate === "agent_message_chunk" && (u as any).content?.text) chunks.push((u as any).content.text)
    })
    await runEffect(client.prompt(sessionId, [{ type: "text", text: "hello" }], () => {}))
    unlisten()
    expect(chunks.join("")).toBe("ok-1")
  })
})
