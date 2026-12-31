import { afterEach, describe, expect, test } from "vitest"
import { writeFileSync } from "node:fs"
import type { LanguageModelV3Prompt } from "@ai-sdk/provider"
import { retryDecision } from "../src/plugin"
import { VibeRetryableError } from "../src/sessions"
import type { SessionRecord } from "../src/sync/decide"
import {
  assistant,
  fakeEnv,
  harness,
  memoryStore,
  methods,
  run,
  setControl,
  user,
} from "./helpers"

const open: { close(): Promise<void> }[] = []
afterEach(async () => {
  await Promise.all(open.splice(0).map((item) => item.close()))
})

function setup(env = fakeEnv(), store = memoryStore()) {
  const h = harness(env, store)
  open.push(h)
  return { env, ...h }
}

const record = (store: ReturnType<typeof memoryStore>) => store.data.get("session:ses_1") as SessionRecord | undefined
const promptTexts = (env: ReturnType<typeof fakeEnv>) =>
  methods(env, "session/prompt").map((entry) => entry.params.prompt.map((block: any) => block.text ?? `[${block.type}]`).join("\n"))
const errorOf = (parts: Awaited<ReturnType<typeof run>>["parts"]) => (parts.find((part) => part.type === "error") as any)?.error as Error

async function afterRestart(control: Record<string, unknown>) {
  const env = fakeEnv()
  const store = memoryStore()
  const first = setup(env, store)
  const one = await run(first.model(), [user("hello")])
  await first.close()
  const before = structuredClone(record(store))
  setControl(env, control)
  const second = setup(env, store)
  const prompt: LanguageModelV3Prompt = [user("hello"), assistant(one.text), user("again")]
  return { env, store, first, second, prompt, before }
}

describe("vibe-acp session error compatibility", () => {
  test.each([
    { version: "legacy", code: -32602 },
    { version: "3.2.10", code: -32002 },
  ])("$version Session not found falls back to fresh with catch-up", async ({ code }) => {
    const env = fakeEnv()
    const store = memoryStore()
    const first = setup(env, store)
    const one = await run(first.model(), [user("hello")])
    await first.close()
    writeFileSync(env.state, "{}")
    setControl(env, { resumeNotFoundCode: code })

    const second = setup(env, store)
    const two = await run(second.model(), [user("hello"), assistant(one.text), user("again")])

    expect(two.text).toBeTruthy()
    expect(second.outcomes[0]!.mode).toBe("fresh")
    expect(second.outcomes[0]!.acpSessionId).not.toBe(first.outcomes[0]!.acpSessionId)
    expect(methods(env, "session/new")).toHaveLength(2)
    expect(promptTexts(env).at(-1)).toContain("<conversation-history>")
    expect(methods(env, "session/close").map((entry) => entry.params.sessionId)).not.toContain(first.outcomes[0]!.acpSessionId)
  })

  test("a cwd mismatch is explicit, non-retryable, and leaves the record and conversation untouched", async () => {
    const { env, store, second, prompt, before } = await afterRestart({ resumeCwdMismatch: "C:\\original" })

    const failed = await run(second.model(), prompt)
    const error = errorOf(failed.parts)

    expect(error).toBeDefined()
    expect(error).not.toBeInstanceOf(VibeRetryableError)
    expect(error.name).toBe("VibeSessionCwdError")
    expect(error.message).toContain("belongs to C:\\original, not C:\\work")
    expect(error.message).toMatch(/Nothing was changed/)
    expect(error.message).not.toMatch(/try again/)
    expect(retryDecision(error, 1)).toEqual({ retry: false })
    expect(retryDecision({ type: error.name, message: error.message }, 1)).toEqual({ retry: false })
    expect(record(store)).toEqual(before)
    expect(methods(env, "session/new")).toHaveLength(1)
    expect(methods(env, "session/close")).toHaveLength(0)
    expect(methods(env, "session/prompt")).toHaveLength(1)
  })
})
