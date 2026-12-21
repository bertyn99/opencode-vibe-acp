// Plugin-side pins for the session-audit eval: `bun run audit` (scripts/session-audit.ts)
// grades real OpenCode sessions from the local store against checks F1..F8 and exits 1 on
// failure. Each describe below pins, with the scripted fake agent, the bridge behavior behind
// the same check ID, so a regression fails `bun test` instead of only the next audit.
import { afterEach, describe, expect, test } from "vitest"
import { Effect } from "effect"
import type { LanguageModelV3Prompt } from "@ai-sdk/provider"
import type { ElicitationCreateRequest, PromptUsage, ToolCallUpdate } from "../src/acp/types"
import { AcpRpcError } from "../src/acp/types"
import { ElicitationBridge, type ElicitationHost } from "../src/bridges/elicitation"
import { mapUsage, toolName, UpdateConverter } from "../src/convert"
import { retryDecision } from "../src/plugin"
import { ANY_REPLY } from "../src/sync/fingerprint"
import type { SessionRecord } from "../src/sync/decide"
import { catchUpContent, renderHistory } from "../src/sync/render"
import { sanitizeTitle, VibeRetryableError } from "../src/sessions"
import {
  assistant,
  fakeEnv,
  harness,
  memoryStore,
  methods,
  primaryHeaders,
  run,
  runEffect,
  setControl,
  system,
  types,
  user,
  variant,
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
const configCalls = (env: ReturnType<typeof fakeEnv>) =>
  methods(env, "session/set_config_option").map((entry) => `${entry.params.configId}=${entry.params.value}`)
const errorOf = (parts: Awaited<ReturnType<typeof run>>["parts"]) => (parts.find((part) => part.type === "error") as any)?.error as Error

/** A Vibe tool-call update; `base` is `_meta.tool_name`, the internal name Vibe reports. */
const call = (toolCallId: string, base: string | undefined, status: ToolCallUpdate["status"] = "in_progress"): ToolCallUpdate => ({
  sessionUpdate: status === "pending" || status === "in_progress" ? "tool_call" : "tool_call_update",
  toolCallId,
  kind: "execute",
  status,
  title: "bash: cat a.txt",
  rawInput: { command: "cat a.txt" },
  ...(base === undefined ? {} : { _meta: { tool_name: base } }),
})

describe("F1: one streamed name per tool capability (eval: native vs vibe_ collisions)", () => {
  test("vibe built-ins with an OpenCode view stream under the native name, never a vibe_ twin", () => {
    expect(toolName(call("c1", "bash"))).toBe("bash")
    expect(toolName(call("c1", "read_file"))).toBe("read")
    expect(toolName(call("c1", "write_file"))).toBe("write")
    expect(toolName(call("c1", "skill"))).toBe("skill")
    expect(toolName(call("c1", "agents.spawn"))).toBe("subagent")
  })

  test("qualified Vibe built-ins never acquire a second vibe prefix", () => {
    expect(toolName(call("c1", "vibe.todo"))).toBe("vibe_todo")
    expect(toolName(call("c1", "vibe.web_search"))).toBe("vibe_web_search")
    expect(toolName(call("c1", "vibe.unified_harness_scratchpad"))).toBe("vibe_unified_harness_scratchpad")
    expect(toolName(call("c1", "vibe_todo"))).toBe("vibe_todo")
  })

  test("each capability maps to exactly one name; unknown tools get one sanitized vibe_ name", () => {
    const bases = ["bash", "read_file", "write_file", "skill", "agents.spawn", "edit", "grep", "execute", "webfetch", "mcp__server.tool"]
    const names = bases.map((base) => toolName(call("c1", base)))
    expect(new Set(names).size).toBe(names.length)
    expect(names.slice(5)).toEqual(["vibe_edit", "vibe_grep", "vibe_execute", "vibe_webfetch", "vibe_mcp__server_tool"])
  })

  test("one call keeps one name for its whole life, across repeated updates and fresh converters", () => {
    const converter = new UpdateConverter()
    const fresh = new UpdateConverter()
    const completed = { ...call("c1", "bash", "completed"), rawOutput: { output: "ok" } }
    const a = [...converter.push(call("c1", "bash")), ...converter.push(completed), ...converter.push(completed)]
    const b = fresh.push(call("c1", "bash"))
    const nameOf = (parts: unknown[]) => (parts.find((p) => (p as any).type === "tool-call") as any)?.toolName
    expect(nameOf(a)).toBe("bash")
    expect(nameOf(b)).toBe("bash")
    expect(a.filter((p) => (p as any).type === "tool-result")).toHaveLength(1)
  })

  test("a real turn streams every call under the single native name", async () => {
    const env = fakeEnv()
    const { model } = setup(env)
    const { parts } = await run(model(), [user("script:mixed")])
    expect(parts.filter((p) => p.type === "tool-call").map((p) => (p as any).toolName)).toEqual(["bash"])
    expect(parts.filter((p) => p.type === "tool-result")).toHaveLength(1)
    expect(types(parts)).toContain("finish")
  })
})

describe("F2: bridge failures surface as error+finish, never a swallowed or replayed turn", () => {
  test("an RPC error after vibe started answering ends with error+finish and is never re-sent", async () => {
    const env = fakeEnv()
    const { model, store } = setup(env)
    const failed = await run(model(), [user("script:error-after-chunk")])
    expect(types(failed.parts)).toContain("error")
    expect(types(failed.parts)).toContain("finish")
    expect(errorOf(failed.parts).message).toMatch(/quota exceeded/)
    expect(record(store)!.history.at(-1)).toBe(ANY_REPLY)

    const next = await run(model(), [user("script:error-after-chunk"), assistant("started"), user("again")])
    expect(next.text).toBe("ok-2")
    expect(promptTexts(env)).toEqual(["script:error-after-chunk", "again"])
  })

  test("a refusal before delivery leaves no record, so nothing is replayed later", async () => {
    const env = fakeEnv()
    const { model, store } = setup(env)
    const failed = await run(model(), [user("script:reject")])
    expect(types(failed.parts)).toContain("error")
    expect(types(failed.parts)).toContain("finish")
    expect(store.data.size).toBe(0)
  })

  test("a crash mid-prompt is an error+finish; the next run respawns and works", async () => {
    const env = fakeEnv()
    const { model, store } = setup(env)
    const failed = await run(model(), [user("script:crash")])
    expect(errorOf(failed.parts).message).toMatch(/exited unexpectedly/)
    expect(types(failed.parts)).toContain("finish")
    expect(record(store)!.history.at(-1)).toBe(ANY_REPLY)
    const next = await run(model(), [user("script:crash"), assistant("dying"), user("again")])
    expect(next.text).toBe("ok-2")
  })

  test("aborting a held turn settles with finish(cancelled) and the usage vibe reported", async () => {
    const env = fakeEnv()
    const { model } = setup(env)
    const abort = new AbortController()
    const pending = run(model(), [user("script:slow")], primaryHeaders(), abort.signal)
    // abort only once the prompt reached vibe, so the turn is "delivered" and must settle, not hang
    await new Promise<void>((resolve) => {
      const check = () => (methods(env, "session/prompt").length > 0 ? resolve() : setTimeout(check, 5))
      check()
    })
    abort.abort()
    const { parts, finish } = await pending
    expect(types(parts)).toContain("finish")
    expect(finish!.finishReason).toEqual({ unified: "other", raw: "cancelled" })
    expect(finish!.usage.inputTokens?.total).toBe(100)
  })

  test("a pending elicitation is settled with cancel when the turn aborts, and late replies are no-ops", async () => {
    const created: string[] = []
    const cancelled: string[] = []
    const host: ElicitationHost = {
      form: {
        create: (input) => Effect.sync(() => void created.push(input.id!)),
        cancel: (input) => Effect.sync(() => void cancelled.push(input.formID)),
      },
    }
    const bridge = new ElicitationBridge(host, () => "ses_1")
    const controller = new AbortController()
    const request: ElicitationCreateRequest = {
      sessionId: "acp-1",
      mode: "form",
      message: "Pick a framework",
      requestedSchema: { properties: { framework: { type: "string", title: "Framework" } }, required: ["framework"] },
    }
    const pending = runEffect(bridge.handle(request, controller.signal))
    await new Promise((resolve) => setTimeout(resolve, 10))
    expect(created).toHaveLength(1)
    controller.abort()
    await expect(pending).resolves.toEqual({ action: "cancel" })
    expect(cancelled).toEqual(created)
    bridge.onFormReplied({ id: created[0], answer: { framework: "bun" } })
    await expect(pending).resolves.toEqual({ action: "cancel" })
  })
})

describe("F3: no retry loops and no duplicate results from the bridge", () => {
  test("retryDecision retries only pre-delivery retryables, bounded; delivered failures never replay", () => {
    expect(retryDecision(new VibeRetryableError("vibe could not confirm the earlier conversation"), 2)).toEqual({ retry: true, delay: 2000 })
    expect(retryDecision(new VibeRetryableError("vibe could not confirm the earlier conversation"), 3)).toEqual({ retry: false })
    expect(retryDecision(new AcpRpcError(-32000, "quota exceeded halfway"), 1)).toEqual({ retry: false })
    expect(retryDecision(new Error("vibe exited unexpectedly (code 1)"), 1)).toEqual({ retry: false })
  })

  test("a failed call repeated with identical input yields exactly one error result", () => {
    const converter = new UpdateConverter()
    const failed = { ...call("c1", "bash", "failed"), rawOutput: { stderr: "boom" } }
    const parts = [...converter.push(call("c1", "bash")), ...converter.push(failed), ...converter.push(failed)]
    expect(parts.filter((p) => p.type === "tool-call")).toHaveLength(1)
    const results = parts.filter((p) => p.type === "tool-result") as any[]
    expect(results).toHaveLength(1)
    expect(results[0].isError).toBe(true)
  })
})

describe("F4: one prompt can carry a whole batch of tool calls", () => {
  test("several distinct calls in one turn emit multiple tool-call parts before any finish", () => {
    const converter = new UpdateConverter()
    const done = (id: string, base: string) => ({ ...call(id, base, "completed"), rawOutput: { output: id } })
    const parts = [
      ...converter.push(call("a", "bash")),
      ...converter.push(call("b", "read_file")),
      ...converter.push(done("a", "bash")),
      ...converter.push(done("b", "read_file")),
      ...converter.close(),
    ]
    expect(parts.filter((p) => p.type === "tool-call").map((p) => (p as any).toolCallId)).toEqual(["a", "b"])
    expect(parts.filter((p) => p.type === "tool-result")).toHaveLength(2)
    expect(parts.some((p) => p.type === "finish")).toBe(false)
  })
})

describe("F5: a model switch re-applies the variant and repairs a reset mode", () => {
  test("switching model re-applies thinking and restores the mode the switch reset", async () => {
    const env = fakeEnv()
    setControl(env, { resetModeOnModelSwitch: true })
    const { model, sessions } = setup(env)
    const one = await run(model(), [user("script:config")])
    expect(one.text).toBe("cfg:zai-glm-5-3/max")
    await runEffect(sessions.setMode("ses_1", "auto-approve"))
    expect(sessions.modeOfSession("ses_1")).toBe("auto-approve")

    const two = await run(model("mistral-large-4-0"), [user("script:config"), assistant(one.text), user("script:config")])
    expect(two.text).toBe("cfg:mistral-large-4-0/high")
    const calls = configCalls(env)
    const at = calls.indexOf("model=mistral-large-4-0")
    expect(at).toBeGreaterThan(-1)
    expect(calls.slice(at)).toEqual(["model=mistral-large-4-0", "mode=auto-approve", "thinking=high"])
    expect(sessions.modeOfSession("ses_1")).toBe("auto-approve")
  })

  test("after a restart, resume re-applies model and thinking instead of drifting to defaults", async () => {
    const env = fakeEnv()
    const store = memoryStore()
    const first = setup(env, store)
    const one = await run(first.model("mistral-large-4-0"), [user("script:config")], primaryHeaders(), undefined, variant("low"))
    expect(one.text).toBe("cfg:mistral-large-4-0/low")
    await first.close()
    // an older vibe answers `{}` on resume: the live model/level are unknown and must be re-applied
    setControl(env, { legacyResume: true })
    const second = setup(env, store)
    const two = await run(
      second.model("mistral-large-4-0"),
      [user("script:config"), assistant(one.text), user("script:config")],
      primaryHeaders(),
      undefined,
      variant("low"),
    )
    expect(second.outcomes[0]!.mode).toBe("reattached")
    expect(two.text).toBe("cfg:mistral-large-4-0/low")
    expect(configCalls(env)).toEqual(["model=mistral-large-4-0", "thinking=low", "model=mistral-large-4-0", "thinking=low"])
  })
})

describe("F6: instruction context is never re-injected by the bridge", () => {
  const MARKER = "Instructions from: /repo/AGENTS.md"

  test("replay history drops system messages; the catch-up wrapper appears exactly once", () => {
    const prompt = [system(`${MARKER} one`), system(`${MARKER} two`), user("hello"), assistant("hi"), user("again")] as LanguageModelV3Prompt
    expect(renderHistory(prompt)).not.toContain("AGENTS.md")
    const caught = catchUpContent(prompt, 4)
    const text = caught.blocks.map((block) => ("text" in block ? block.text : "")).join("\n")
    expect(text.split("<conversation-history>").length - 1).toBe(1)
    expect(text).not.toContain("AGENTS.md")
  })

  test("a continuing conversation sends only the new user message, never system blocks", async () => {
    const env = fakeEnv()
    const { model } = setup(env)
    const one = await run(model(), [system(MARKER), user("hello")])
    const two = await run(model(), [system(MARKER), user("hello"), assistant(one.text), user("second")])
    expect(two.text).toBe("ok-2")
    const sent = promptTexts(env)
    expect(sent).toEqual(["hello", "second"])
    expect(sent.join("\n")).not.toContain("AGENTS.md")
  })
})

describe("F7: a raw error string never becomes the vibe conversation title", () => {
  test("sanitizeTitle rejects bridge-error titles, keeps and normalizes real ones", () => {
    expect(sanitizeTitle("MCP server 'inspira-ui' failed to connect: mcp_transport_failed")).toBeUndefined()
    expect(sanitizeTitle("error: something broke")).toBeUndefined()
    expect(sanitizeTitle("   ")).toBeUndefined()
    expect(sanitizeTitle("AGENTS.md setup for opencode-with-vibe")).toBe("AGENTS.md setup for opencode-with-vibe")
    expect(sanitizeTitle("a\n\n   b")).toBe("a b")
    expect(sanitizeTitle("x".repeat(500))).toBe("x".repeat(200))
  })

  test("rename skips error titles and forwards real ones to vibe", async () => {
    const env = fakeEnv()
    const { model, sessions } = setup(env)
    await run(model(), [user("hello")])
    await runEffect(sessions.rename("ses_1", "MCP server 'x' failed to connect: mcp_transport_failed"))
    expect(methods(env, "_session/set_title")).toHaveLength(0)
    await runEffect(sessions.rename("ses_1", "Real session title"))
    const calls = methods(env, "_session/set_title")
    expect(calls).toHaveLength(1)
    expect(calls[0]!.params.title).toBe("Real session title")
  })
})

describe("F8: usage mapping keeps cache reads inside the input total (the eval's cache-hit metric)", () => {
  test("cached reads are a subset of input: noCache is the remainder, never double-counted", () => {
    const usage: PromptUsage = { totalTokens: 105, inputTokens: 100, outputTokens: 5, cachedReadTokens: 50 }
    expect(mapUsage(usage)).toEqual({
      inputTokens: { total: 100, noCache: 50, cacheRead: 50, cacheWrite: undefined },
      outputTokens: { total: 5, text: 5, reasoning: undefined },
    })
    expect(mapUsage({ inputTokens: 80, outputTokens: 0, cachedReadTokens: 80 }).inputTokens).toEqual({
      total: 80,
      noCache: 0,
      cacheRead: 80,
      cacheWrite: undefined,
    })
    expect(mapUsage(undefined).inputTokens).toEqual({ total: undefined, noCache: undefined, cacheRead: undefined, cacheWrite: undefined })
  })

  test("the finish part carries the mapped usage on a real turn", async () => {
    const env = fakeEnv()
    const { model } = setup(env)
    const { finish } = await run(model(), [user("script:usage-cached")])
    expect(finish!.usage.inputTokens).toEqual({ total: 120, noCache: 40, cacheRead: 80, cacheWrite: undefined })
    expect(finish!.usage.outputTokens).toEqual({ total: 30, text: 30, reasoning: undefined })
  })
})
