// Regression tests for the independent review (C1-C3, M1-M7, minor items).
import { afterEach, describe, expect, test } from "vitest"
import { Effect } from "effect"
import { setTimeout as sleep } from "node:timers/promises"
import type { LanguageModelV3Prompt } from "@ai-sdk/provider"
import { AcpClient } from "../src/acp/client"
import { contentText } from "../src/acp/content"
import { mapUsage } from "../src/convert"
import { createCatalog } from "../src/catalog"
import { decide, type SessionRecord } from "../src/sync/decide"
import { ANY_REPLY, assistantHash, groups, toolInput } from "../src/sync/fingerprint"
import { renderHistory, userContent } from "../src/sync/render"
import {
  assistant,
  echoReply,
  fakeClient,
  fakeEnv,
  harness,
  memoryStore,
  methods,
  primaryHeaders,
  received,
  run,
  runEffect,
  setControl,
  user,
} from "./helpers"

const open: { close(): Promise<void> }[] = []
afterEach(async () => {
  await Promise.all(open.splice(0).map((item) => item.close()))
})
function setup(env = fakeEnv(), store = memoryStore(), options: Parameters<typeof harness>[2] = {}) {
  const h = harness(env, store, options)
  open.push(h)
  return { env, ...h }
}
const record = (store: ReturnType<typeof memoryStore>) => store.data.get("session:ses_1") as SessionRecord | undefined
const promptTexts = (env: ReturnType<typeof fakeEnv>) =>
  methods(env, "session/prompt").map((entry) => entry.params.prompt.map((block: any) => block.text ?? `[${block.type}]`).join("\n"))
const errorOf = (parts: Awaited<ReturnType<typeof run>>["parts"]) => (parts.find((part) => part.type === "error") as any)?.error as Error

describe("C1: a turn that vibe took but did not finish is not sent again", () => {
  test("crash after the prompt was written: the next message continues and only the new text is sent", async () => {
    const env = fakeEnv()
    const { model, outcomes, store } = setup(env)
    const failed = await run(model(), [user("script:crash")])
    expect(errorOf(failed.parts).message).toMatch(/exited unexpectedly/)
    expect(record(store)!.history.at(-1)).toBe(ANY_REPLY)

    const next = await run(model(), [user("script:crash"), user("follow up")])
    expect(next.text).toBe("ok-2")
    expect(outcomes.at(-1)!.mode).toBe("reattached")
    expect(promptTexts(env)).toEqual(["script:crash", "follow up"])
    expect(methods(env, "session/new")).toHaveLength(1)
  })

  test("an RPC error after vibe started answering counts as delivered", async () => {
    const env = fakeEnv()
    const { model, outcomes } = setup(env)
    const failed = await run(model(), [user("script:error-after-chunk")])
    expect(errorOf(failed.parts).message).toMatch(/quota exceeded/)
    await run(model(), [user("script:error-after-chunk"), assistant("started"), user("again")])
    expect(outcomes.at(-1)!.mode).toBe("continue")
    expect(promptTexts(env)).toEqual(["script:error-after-chunk", "again"])
  })

  test("a refusal before vibe took anything leaves no trace, so both messages go out together next time", async () => {
    const env = fakeEnv()
    const { model, store } = setup(env)
    const failed = await run(model(), [user("script:reject")])
    expect(errorOf(failed.parts).message).toMatch(/not signed in|not logged in|refused the sign-in/)
    expect(store.data.size).toBe(0)
    await run(model(), [user("script:reject"), user("script:echo")])
    expect(promptTexts(env).at(-1)).toBe("script:reject\nscript:echo")
  })

  test("an abort before the prompt is written keeps the existing record and conversation untouched", async () => {
    const env = fakeEnv()
    const { model, store, outcomes } = setup(env)
    const one = await run(model(), [user("hello")])
    const before = structuredClone(record(store))
    const abort = new AbortController()
    abort.abort()
    await run(model(), [user("hello"), assistant(one.text), user("second")], primaryHeaders(), abort.signal)
    expect(record(store)).toEqual(before)
    await run(model(), [user("hello"), assistant(one.text), user("second")])
    expect(outcomes.at(-1)!.mode).toBe("continue")
    expect(promptTexts(env)).toEqual(["hello", "second"])
  })

  test("a failure that happens on a replacement conversation records the replacement", async () => {
    const env = fakeEnv()
    const { model, store, outcomes } = setup(env)
    const one = await run(model(), [user("hello")])
    // edited history -> replay into a new conversation, which then dies mid-prompt
    await run(model(), [user("hello?"), assistant(one.text), user("script:error-after-chunk")])
    expect(record(store)!.acpSessionId).not.toBe(outcomes[0]!.acpSessionId)
    expect(record(store)!.history.at(-1)).toBe(ANY_REPLY)
  })
})

describe("C2: reattach failures never destroy the earlier conversation", () => {
  async function afterRestart(control: Record<string, unknown>) {
    const env = fakeEnv()
    const store = memoryStore()
    const first = setup(env, store)
    const one = await run(first.model(), [user("hello")])
    await first.close()
    const before = structuredClone(record(store))
    setControl(env, control)
    const logs: string[] = []
    const second = setup(env, store, { debug: (message) => logs.push(message) })
    const prompt: LanguageModelV3Prompt = [user("hello"), assistant(one.text), user("again")]
    return { env, store, first, second, prompt, before, logs }
  }

  test("the conversation is leased by another instance (-31011): the turn replays into a fresh conversation and the busy one is left alone", async () => {
    const { env, store, first, second, prompt, before } = await afterRestart({ resumeBusy: true })
    const two = await run(second.model(), prompt)
    // The turn itself succeeds — a second OpenCode instance must never fail this session's next prompt.
    expect(two.text).toBeTruthy()
    expect(second.outcomes[0]!.mode).toBe("fresh")
    expect(second.outcomes[0]!.acpSessionId).not.toBe(first.outcomes[0]!.acpSessionId)
    // The replay carries the transcript so the fresh conversation keeps the context.
    const sent = promptTexts(env).at(-1)!
    expect(sent).toContain("<conversation-history>")
    expect(sent).toContain("[user]\nhello")
    // The leased conversation is not closed and the record points at the replacement only after it worked.
    expect(methods(env, "session/close")).toHaveLength(0)
    expect((store.data.get("session:ses_1") as any).acpSessionId).toBe(second.outcomes[0]!.acpSessionId)

    // The replacement conversation (not the leased one) resumes once nothing holds it any more.
    setControl(env, {})
    const third = setup(env, store)
    const resumed = await run(
      third.model(),
      [...prompt, assistant(two.text), user("back")],
    )
    expect(resumed.text).toBe("ok-2")
    expect(third.outcomes[0]!.mode).toBe("reattached")
  })

  test("resume fails for a reason other than 'not found': retryable error, record and conversation untouched, retry succeeds", async () => {
    const { env, store, first, second, prompt, before } = await afterRestart({ failResume: true })
    const failed = await run(second.model(), prompt)
    const error = errorOf(failed.parts)
    expect(error.name).toBe("VibeRetryableError")
    expect(error.message).toMatch(/resume failed/)
    expect(error.message).toMatch(/try again/)
    expect(record(store)).toEqual(before)
    // resume was verified directly; no replacement conversation was created and nothing was closed
    expect(methods(env, "session/new")).toHaveLength(1)
    expect(methods(env, "session/close")).toHaveLength(0)

    setControl(env, {})
    const retried = await run(second.model(), prompt)
    expect(retried.text).toBe("ok-2")
    expect(second.outcomes[0]!.mode).toBe("reattached")
    expect(second.outcomes[0]!.acpSessionId).toBe(first.outcomes[0]!.acpSessionId)
  })

  test("a verified-missing conversation (-32602 Session not found) is replaced without closing the id that no longer exists", async () => {
    const env = fakeEnv()
    const store = memoryStore()
    const first = setup(env, store)
    const one = await run(first.model(), [user("hello")])
    await first.close()
    const { writeFileSync } = await import("node:fs")
    writeFileSync(env.state, "{}")
    const second = setup(env, store)
    await run(second.model(), [user("hello"), assistant(one.text), user("again")])
    expect(second.outcomes[0]!.mode).toBe("fresh")
    expect(methods(env, "session/close")).toHaveLength(0)
  })

  test("the old conversation is retired only after the replacement turn succeeded", async () => {
    const env = fakeEnv()
    const { model, store, outcomes } = setup(env)
    const one = await run(model(), [user("hello")])
    const two = await run(model(), [user("hello"), assistant(one.text), user("second")])
    const before = structuredClone(record(store))
    const oldId = outcomes[0]!.acpSessionId

    // edited history forces a replay, and the replacement is refused
    const failed = await run(model(), [user("hello?"), user("script:reject")])
    expect(errorOf(failed.parts)).toBeDefined()
    expect(record(store)).toEqual(before)
    expect(methods(env, "session/close").map((entry) => entry.params.sessionId)).not.toContain(oldId)

    // the original conversation keeps working
    await run(model(), [user("hello"), assistant(one.text), user("second"), assistant(two.text), user("third")])
    expect(outcomes.at(-1)!.mode).toBe("continue")
    expect(outcomes.at(-1)!.acpSessionId).toBe(oldId)

    // and once a replacement does succeed, the old one is closed
    await run(model(), [user("something else entirely")])
    expect(methods(env, "session/close").map((entry) => entry.params.sessionId)).toContain(oldId)
  })
})

describe("C3 and M5: process lifecycle", () => {
  test("dispose() during the crash backoff does not spawn an orphan", async () => {
    const env = fakeEnv()
    const client = fakeClient(env, { backoffMs: 400 })
    open.push({ close: () => runEffect(client.dispose()) })
    const { sessionId } = await runEffect(client.request<{ sessionId: string }>("session/new", { cwd: "C:\\work", mcpServers: [] }))
    await runEffect(client.prompt(sessionId, [{ type: "text", text: "script:crash" }], () => {})).catch(() => {})
    const restarting = runEffect(client.start()).catch((error: Error) => error)
    await runEffect(client.dispose())
    expect(String(await restarting)).toMatch(/disposed/)
    await sleep(600)
    expect(methods(env, "initialize")).toHaveLength(1)
    // not even a second process was launched
    expect(received(env).filter((entry) => entry.event === "started")).toHaveLength(1)
    expect(client.running).toBe(false)
  })

  test("dispose() while vibe is still initializing kills it and fails the start", async () => {
    const env = fakeEnv()
    setControl(env, { hangInit: true })
    const client = fakeClient(env, { startTimeoutMs: 30_000 })
    const starting = runEffect(client.start()).catch((error: Error) => error)
    await sleep(150)
    await runEffect(client.dispose())
    expect(String(await starting)).toBeTruthy()
    expect(client.running).toBe(false)
  })

  test("an vibe that never answers initialize is killed after startTimeoutMs, and the next start works", async () => {
    const env = fakeEnv()
    setControl(env, { hangInit: true })
    const client = fakeClient(env, { startTimeoutMs: 200 })
    open.push({ close: () => runEffect(client.dispose()) })
    await expect(runEffect(client.start())).rejects.toThrow(/vibe did not finish initializing/)
    expect(client.running).toBe(false)
    setControl(env, {})
    await runEffect(client.start())
    expect(client.running).toBe(true)
  })

  test("stderr in a crash message is first line only and clamped", async () => {
    const env = fakeEnv()
    const client = fakeClient(env)
    open.push({ close: () => runEffect(client.dispose()) })
    const { sessionId } = await runEffect(client.request<{ sessionId: string }>("session/new", { cwd: "C:\\work", mcpServers: [] }))
    const error = await runEffect(client.prompt(sessionId, [{ type: "text", text: "script:crash-noisy" }], () => {})).catch((e: Error) => e)
    expect(String((error as Error).message)).toMatch(/exited unexpectedly \(code 3\)/)
    expect((error as Error).message.length).toBeLessThan(400)
    expect((error as Error).message).not.toContain("second line")
  })
})

describe("M1: tool-role groups are identified by their content", () => {
  const tool = (id: string, value: string, providerOptions?: Record<string, any>): LanguageModelV3Prompt[number] => ({
    role: "tool",
    content: [{ type: "tool-result", toolCallId: id, toolName: "t", output: { type: "text", value, providerOptions }, providerOptions }],
  })
  test("different call id or output gives a different hash; provider options do not matter", () => {
    const base = groups([tool("a", "x")])[0]!.hash
    expect(groups([tool("b", "x")])[0]!.hash).not.toBe(base)
    expect(groups([tool("a", "y")])[0]!.hash).not.toBe(base)
    expect(groups([tool("a", "x", { anthropic: { cache: true } })])[0]!.hash).toBe(base)
  })
})

describe("M2: assistant groups include tool-call identity", () => {
  const withCall = (id: string, name: string, input: unknown): LanguageModelV3Prompt[number] => ({
    role: "assistant",
    content: [{ type: "text", text: "done" }, { type: "tool-call", toolCallId: id, toolName: name, input, providerExecuted: true }],
  })
  const hash = (message: LanguageModelV3Prompt[number]) => groups([message])[0]!.hash

  test("id, name and input all count; key order and string-vs-object input do not", () => {
    const base = hash(withCall("c1", "vibe_write_file", { Path: "a", Content: "b" }))
    expect(hash(withCall("c2", "vibe_write_file", { Path: "a", Content: "b" }))).not.toBe(base)
    expect(hash(withCall("c1", "vibe_read_file", { Path: "a", Content: "b" }))).not.toBe(base)
    expect(hash(withCall("c1", "vibe_write_file", { Path: "a", Content: "c" }))).not.toBe(base)
    expect(hash(withCall("c1", "vibe_write_file", { Content: "b", Path: "a" }))).toBe(base)
    expect(hash(withCall("c1", "vibe_write_file", '{"Content":"b","Path":"a"}'))).toBe(base)
    expect(toolInput('{"b":1,"a":2}')).toBe(toolInput({ a: 2, b: 1 }))
  })

  test("OpenCode's echo of a streamed reply with a tool call continues the same conversation", async () => {
    const env = fakeEnv()
    const { model, outcomes, store } = setup(env)
    const one = await run(model(), [user("script:mixed")])
    expect(record(store)!.history.at(-1)).not.toBe(ANY_REPLY)
    await run(model(), [user("script:mixed"), echoReply(one.parts), user("next")])
    expect(outcomes.map((outcome) => outcome.mode)).toEqual(["fresh", "continue"])
  })

  test("a tampered echo (different tool call) no longer matches", async () => {
    const env = fakeEnv()
    const { model, outcomes } = setup(env)
    const one = await run(model(), [user("script:mixed")])
    const echoed = echoReply(one.parts)
    for (const part of echoed.content) if (part.type === "tool-call") part.toolName = "vibe_other"
    await run(model(), [user("script:mixed"), echoed, user("next")])
    expect(outcomes.at(-1)!.mode).toBe("fresh")
  })

  test("synthetic plan calls (vibe-plan-*) never count: same hash with or without them, and a plan-only reply records nothing", () => {
    const planOnly: LanguageModelV3Prompt[number] = {
      role: "assistant",
      content: [{ type: "tool-call", toolCallId: "vibe-plan-0", toolName: "todowrite", input: '{"todos":[]}', providerExecuted: true }],
    }
    expect(groups([planOnly])).toEqual([])
    const withText: LanguageModelV3Prompt[number] = {
      role: "assistant",
      content: [{ type: "text", text: "done" }, ...planOnly.content],
    }
    expect(groups([withText])[0]!.hash).toBe(assistantHash("done"))
  })

  test("renderHistory drops synthetic plan calls from the replay, but keeps real tool calls", () => {
    const text = renderHistory([
      {
        role: "assistant",
        content: [
          { type: "tool-call", toolCallId: "vibe-plan-0", toolName: "todowrite", input: '{"todos":[]}', providerExecuted: true },
          { type: "tool-result", toolCallId: "vibe-plan-0", toolName: "todowrite", output: { type: "text", value: "[]" } },
          { type: "tool-call", toolCallId: "call_1", toolName: "vibe_bash", input: '{"cmd":"ls"}', providerExecuted: true },
        ],
      },
    ] as LanguageModelV3Prompt)
    expect(text).not.toContain("vibe-plan-0")
    expect(text).toContain("(called tool vibe_bash")
  })
})

describe("M4: an interrupted-reply marker is only valid in the last position", () => {
  const h = (prompt: LanguageModelV3Prompt) => groups(prompt).map((group) => group.hash)
  const saved = (history: string[]): SessionRecord => ({ v: 1, acpSessionId: "a", model: "m", cwd: "c", history })

  test("in the middle it is corrupt, not a wildcard", () => {
    const [u1, u2] = h([user("one"), user("two")])
    const prompt = [user("one"), assistant("anything"), user("two"), assistant("x"), user("next")]
    expect(decide(groups(prompt), saved([u1!, ANY_REPLY, u2!, assistantHash("x")]))).toEqual({ kind: "fresh", reason: "diverged" })
  })

  test("at the end it still matches an assistant group or none", () => {
    const [u1] = h([user("one")])
    expect(decide(groups([user("one"), assistant("part"), user("next")]), saved([u1!, ANY_REPLY])).kind).toBe("continue")
    expect(decide(groups([user("one"), user("next")]), saved([u1!, ANY_REPLY])).kind).toBe("continue")
  })
})

describe("M6: ACP content shapes", () => {
  test("contentText accepts a block, an array, a wrapper and a string", () => {
    expect(contentText({ type: "text", text: "a" })).toBe("a")
    expect(contentText([{ type: "text", text: "a" }, { type: "text", text: "b" }])).toBe("ab")
    expect(contentText({ type: "content", content: { type: "text", text: "w" } })).toBe("w")
    expect(contentText({ type: "resource", resource: { text: "r" } })).toBe("r")
    expect(contentText("s")).toBe("s")
    expect(contentText(undefined)).toBe("")
  })

  test("a reply delivered as an array of blocks is streamed and recorded by its text, not as an interrupted turn", async () => {
    const env = fakeEnv()
    const { model, store, outcomes } = setup(env)
    const one = await run(model(), [user("script:array-content")])
    expect(one.text).toBe("abcd")
    expect(record(store)!.history.at(-1)).toBe(assistantHash("abcd"))
    await run(model(), [user("script:array-content"), assistant("abcd"), user("next")])
    expect(outcomes.at(-1)!.mode).toBe("continue")
  })
})

describe("M7: model catalog refresh", () => {
  test("a failing persist is logged, never thrown, and an unchanged list is not persisted", async () => {
    const logs: string[] = []
    let persisted = 0
    const catalog = createCatalog([{ id: "a", name: "A" }], () => {
      persisted++
      return Effect.fail(new Error("disk full"))
    }, (message) => logs.push(message))
    catalog.update([{ id: "a", name: "A" }])
    expect(persisted).toBe(0)
    catalog.update([
      { id: "a", name: "A" },
      { id: "b", name: "B" },
    ])
    await sleep(20)
    expect(persisted).toBe(1)
    expect(logs).toEqual(["catalog refresh failed"])
    expect(catalog.current()).toEqual([
      { id: "a", name: "A" },
      { id: "b", name: "B" },
    ])
  })

  test("throwaway sessions do not trigger a refresh; chat sessions do; a throwing callback does not break the request", async () => {
    const env = fakeEnv()
    const seen: string[] = []
    const { model } = setup(env, memoryStore(), {
      onChatSession: () => {
        seen.push("chat")
        throw new Error("boom")
      },
    })
    await run(model(), [user("a title please")], { "x-opencode-vibe-acp-kind": "title", "x-opencode-session-id": "ses_1" })
    expect(seen).toEqual([])
    const chat = await run(model(), [user("hello")])
    expect(seen).toEqual(["chat"])
    expect(chat.text).toBe("ok-1")
  })
})

describe("minor items", () => {
  test("m2: usage fields vibe did not send stay undefined, partial usage included", () => {
    expect(mapUsage({ outputTokens: 7 })).toEqual({
      inputTokens: { total: undefined, noCache: undefined, cacheRead: undefined, cacheWrite: undefined },
      outputTokens: { total: 7, text: 7, reasoning: undefined },
    })
    expect(mapUsage({ inputTokens: 10 }).outputTokens).toEqual({ total: undefined, text: undefined, reasoning: undefined })
    expect(mapUsage({ inputTokens: 10 }).inputTokens).toEqual({ total: 10, noCache: 10, cacheRead: 0, cacheWrite: undefined })
    // vibe counts the cache reads inside inputTokens; adding them again would double-count
    expect(mapUsage({ inputTokens: 100, cachedReadTokens: 50, outputTokens: 5, totalTokens: 105 }).inputTokens).toEqual({
      total: 100,
      noCache: 50,
      cacheRead: 50,
      cacheWrite: undefined,
    })
  })

  const fileMessage = (mediaType: string, data: any, filename?: string): LanguageModelV3Prompt[number] => ({
    role: "user",
    content: [{ type: "file", mediaType, data, filename }],
  })

  test("m3: image subtypes are kept, bytes and data: URLs are forwarded, the wildcard becomes png", () => {
    const block = (mediaType: string, data: any) => userContent([fileMessage(mediaType, data)]).blocks[0]
    expect(block("image/jpeg", "QUJD")).toEqual({ type: "image", data: "QUJD", mimeType: "image/jpeg" })
    expect(block("image/svg+xml", "QUJD")).toEqual({ type: "image", data: "QUJD", mimeType: "image/svg+xml" })
    expect(block("image/webp", new Uint8Array([65, 66, 67]))).toEqual({ type: "image", data: "QUJD", mimeType: "image/webp" })
    expect(block("image/*", "QUJD")).toEqual({ type: "image", data: "QUJD", mimeType: "image/png" })
    expect(block("image/*", "data:image/gif;base64,QUJD")).toEqual({ type: "image", data: "QUJD", mimeType: "image/gif" })
    expect(block("image/png", new URL("data:image/png;base64,QUJD"))).toEqual({ type: "image", data: "QUJD", mimeType: "image/png" })
  })

  test("m3: URL images get accurate warnings; other files forward as resource/resource_link blocks", () => {
    const url = userContent([fileMessage("image/png", new URL("https://example.com/a.png"), "a.png")])
    expect(url.warnings[0]).toMatch(/cannot fetch image URLs/)
    expect(url.blocks[0]).toMatchObject({ type: "text" })
    expect(userContent([fileMessage("image/png", "https://example.com/a.png")]).warnings[0]).toMatch(/cannot fetch image URLs/)
    // non-image files are forwarded to vibe (embeddedContext), not dropped with a warning
    const pdf = userContent([fileMessage("application/pdf", "QUJD", "x.pdf")])
    expect(pdf.warnings).toEqual([])
    expect(pdf.blocks[0]).toEqual({ type: "resource", resource: { uri: "file:///x.pdf", mimeType: "application/pdf", blob: "QUJD" } })
    const txt = userContent([fileMessage("text/markdown", Buffer.from("# hi").toString("base64"), "n.md")])
    expect(txt.blocks[0]).toEqual({ type: "resource", resource: { uri: "file:///n.md", mimeType: "text/markdown", text: "# hi" } })
    const link = userContent([fileMessage("application/pdf", new URL("https://example.com/x.pdf"), "x.pdf")])
    expect(link.blocks[0]).toEqual({ type: "resource_link", uri: "https://example.com/x.pdf", name: "x.pdf", mimeType: "application/pdf" })
  })

  test("the new AcpClient option is accepted next to the old ones", () => {
    expect(new AcpClient({ startTimeoutMs: 10, backoffMs: 1 }).running).toBe(false)
  })
})
