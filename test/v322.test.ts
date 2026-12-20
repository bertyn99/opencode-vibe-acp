import { afterEach, describe, expect, test } from "vitest"
import { Effect } from "effect"
import type { LanguageModelV3Prompt } from "@ai-sdk/provider"
import { retryDecision, toAcpMcpServers, type McpServerLike } from "../src/plugin"
import { AcpRpcError, type AcpMcpServer } from "../src/acp/types"
import { choosePermission } from "../src/acp/client"
import { probeCatalog } from "../src/probe"
import { userContent } from "../src/sync/render"
import { readCatalog, serializeCatalog } from "../src/catalog"
import { friendlyError, VibeLanguageModel } from "../src/model"
import { VibeRetryableError, VibeSessions } from "../src/sessions"
import {
  FAKE_CATALOG,
  assistant,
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
const configCalls = (env: ReturnType<typeof fakeEnv>) =>
  methods(env, "session/set_config_option").map((entry) => `${entry.params.configId}=${entry.params.value}`)
const errorOf = (parts: any[]) => parts.find((part) => part.type === "error")?.error

describe("1.1 mode repair after a model switch", () => {
  test("a model switch that resets mode from auto-approve to ask sends a follow-up mode restore", async () => {
    const { env, model } = setup()
    setControl(env, { freshMode: "auto-approve", resetModeOnModelSwitch: true })
    const one = await run(model(), [user("script:echo")])
    const prompt: LanguageModelV3Prompt = [user("script:echo"), assistant(one.text), user("script:echo")]
    await run(model("mistral-large-4-0"), prompt)
    const calls = configCalls(env)
    expect(calls).toContain("model=mistral-large-4-0")
    const restore = calls.indexOf("mode=auto-approve")
    expect(restore).toBeGreaterThan(calls.indexOf("model=mistral-large-4-0"))
  })

  test("without a mode reset, no mode repair call is sent", async () => {
    const { env, model } = setup()
    const one = await run(model(), [user("script:echo")])
    const prompt: LanguageModelV3Prompt = [user("script:echo"), assistant(one.text), user("script:echo")]
    await run(model("mistral-large-4-0"), prompt)
    const calls = configCalls(env)
    expect(calls).toContain("model=mistral-large-4-0")
    expect(calls.some((call) => call.startsWith("mode="))).toBe(false)
  })
})

describe("1.2 MCP servers in ACP wire format", () => {
  const entries: (readonly [string, McpServerLike])[] = [
    ["docs", { type: "remote", url: "https://docs.example.com/mcp", headers: { Authorization: "Bearer x" } }],
    ["bare", { type: "remote", url: "https://bare.example.com/mcp" }],
    ["zai", { type: "local", command: ["npx", "-y", "@z_ai/mcp-server"], environment: { Z_AI_MODE: "ZAI" } }],
    ["empty-cmd", { type: "local", command: [] }],
    ["disabled-remote", { type: "remote", url: "https://x.example.com/mcp", disabled: true }],
    ["oauth-remote", { type: "remote", url: "https://y.example.com/mcp", oauth: { client_id: "c" } }],
    ["disabled-local", { type: "local", command: ["run"], disabled: true }],
  ]
  const expected: AcpMcpServer[] = [
    {
      type: "http",
      name: "docs",
      url: "https://docs.example.com/mcp",
      headers: [{ name: "Authorization", value: "Bearer x" }],
    },
    { type: "http", name: "bare", url: "https://bare.example.com/mcp", headers: [] },
    {
      name: "zai",
      command: "npx",
      args: ["-y", "@z_ai/mcp-server"],
      env: [{ name: "Z_AI_MODE", value: "ZAI" }],
    },
  ]

  test("toAcpMcpServers serializes http + stdio, skips disabled/oauth/empty", () => {
    expect(toAcpMcpServers(entries)).toEqual(expected)
  })

  test("toAcpMcpServers excludes servers named in the skip set", () => {
    expect(toAcpMcpServers(entries, new Set(["docs", "zai"]))).toEqual([expected[1]!])
  })

  test("session/new and session/resume both receive the wire format", async () => {
    const env = fakeEnv()
    const store = memoryStore()
    const mcpServers = toAcpMcpServers(entries)
    const first = setup(env, store, { mcpServers })
    const one = await run(first.model(), [user("script:echo")])
    await first.close()
    const second = setup(env, store, { mcpServers })
    const prompt: LanguageModelV3Prompt = [user("script:echo"), assistant(one.text), user("again")]
    await run(second.model(), prompt)
    expect(methods(env, "session/new")[0].params.mcpServers).toEqual(expected)
    expect(methods(env, "session/resume")[0].params.mcpServers).toEqual(expected)
  })
})

describe("1.4 resume hydration", () => {
  test("resume returning matching configOptions causes no redundant set_config_option", async () => {
    const env = fakeEnv()
    const store = memoryStore()
    const first = setup(env, store)
    const one = await run(first.model(), [user("script:echo")])
    await first.close()
    const second = setup(env, store)
    const prompt: LanguageModelV3Prompt = [user("script:echo"), assistant(one.text), user("again")]
    await run(second.model(), prompt)
    expect(second.outcomes.at(-1)!.mode).toBe("reattached")
    expect(methods(env, "session/resume")).toHaveLength(1)
    expect(configCalls(env)).toEqual([])
  })

  test("legacy resume answering `{}` still re-applies model and level", async () => {
    const env = fakeEnv()
    const store = memoryStore()
    const first = setup(env, store)
    const one = await run(first.model(), [user("script:echo")])
    await first.close()
    setControl(env, { legacyResume: true })
    const second = setup(env, store)
    const prompt: LanguageModelV3Prompt = [user("script:echo"), assistant(one.text), user("again")]
    await run(second.model(), prompt)
    expect(second.outcomes.at(-1)!.mode).toBe("reattached")
    expect(configCalls(env)).toEqual(["model=zai-glm-5-3", "thinking=max"])
  })
})

describe("2.1 file attachments forward as ACP resource/resource_link blocks", () => {
  const fileMessage = (mediaType: string, data: any, filename?: string): LanguageModelV3Prompt[number] => ({
    role: "user",
    content: [{ type: "file", mediaType, data, filename }],
  })

  test("text files inline as resource.text, binary as resource.blob, URLs as resource_link", () => {
    const txt = userContent([fileMessage("text/plain", Buffer.from("hello").toString("base64"), "a.txt")])
    expect(txt.warnings).toEqual([])
    expect(txt.blocks[0]).toEqual({ type: "resource", resource: { uri: "file:///a.txt", mimeType: "text/plain", text: "hello" } })
    const pdf = userContent([fileMessage("application/pdf", "QUJD", "x.pdf")])
    expect(pdf.blocks[0]).toEqual({ type: "resource", resource: { uri: "file:///x.pdf", mimeType: "application/pdf", blob: "QUJD" } })
    const link = userContent([fileMessage("application/pdf", new URL("https://example.com/x.pdf"), "x.pdf")])
    expect(link.blocks[0]).toEqual({ type: "resource_link", uri: "https://example.com/x.pdf", name: "x.pdf", mimeType: "application/pdf" })
  })

  test("the resource block reaches session/prompt, and unforwardable attachments warn at stream-start", async () => {
    const { env, model } = setup()
    const file = { type: "file" as const, mediaType: "text/plain", filename: "a.txt", data: Buffer.from("hello").toString("base64") }
    const imgUrl = { type: "file" as const, mediaType: "image/png", data: new URL("https://example.com/a.png") }
    const res = await run(model(), [{ role: "user", content: [file, imgUrl, { type: "text" as const, text: "script:echo" }] }])
    const sent = methods(env, "session/prompt")[0].params.prompt
    expect(JSON.stringify(sent)).toMatch(/"type":"resource"/)
    const start = res.parts.find((part) => part.type === "stream-start")
    expect(JSON.stringify(start && start.type === "stream-start" ? start.warnings : [])).toMatch(/cannot fetch image URLs/)
  })
})

describe("2.2 fast model discovery via _meta.thinking_levels", () => {
  test("no per-model set_config_option when every model option carries _meta.thinking_levels", async () => {
    const env = fakeEnv()
    setControl(env, { metaThinkingLevels: true })
    const client = fakeClient(env)
    const catalog = await runEffect(probeCatalog(client, env.cwd))
    await runEffect(client.dispose())
    expect(methods(env, "session/set_config_option")).toEqual([])
    // active model takes its default from the thinking option's currentValue; others use the last level
    expect(catalog?.map((m) => [m.id, m.thinking?.levels, m.thinking?.default])).toEqual([
      ["mistral-large-4-0", ["low", "medium", "high"], "high"],
      ["mistral-medium-latest", ["off", "high"], "high"],
      ["zai-glm-5-3", ["low", "high", "max"], "max"],
      ["zai-glm-5-3-flash", ["low", "high", "max"], "max"],
    ])
  })

  test("fallback loop still works, and matches category thought_level (3.2.2)", async () => {
    const env = fakeEnv()
    setControl(env, { thoughtLevelCategory: true })
    const client = fakeClient(env)
    const catalog = await runEffect(probeCatalog(client, env.cwd))
    await runEffect(client.dispose())
    expect(methods(env, "session/set_config_option").length).toBe(4)
    expect(catalog?.find((m) => m.id === "mistral-medium-latest")?.thinking).toEqual({ levels: ["off", "high"], default: "high" })
  })

  test("config_option_update keeps the live mode in sync for later repairs", async () => {
    const { env, model } = setup()
    setControl(env, { resetModeOnModelSwitch: true })
    const one = await run(model(), [user("script:config-update")])
    expect(one.text).toContain("mode:auto-approve")
    const prompt: LanguageModelV3Prompt = [user("script:config-update"), assistant(one.text), user("script:echo")]
    await run(model("mistral-large-4-0"), prompt)
    const calls = configCalls(env)
    expect(calls).toContain("model=mistral-large-4-0")
    expect(calls).toContain("mode=auto-approve")
  })
})

describe("3.x OpenCode integration", () => {
  test("3.4 mode option is applied on a new conversation", async () => {
    const { env, model } = setup(fakeEnv(), memoryStore(), { mode: "auto-approve" })
    await run(model(), [user("script:echo")])
    expect(configCalls(env)).toEqual(["mode=auto-approve"])
  })

  test("3.3 session/fork creates a native vibe conversation the child session continues on", async () => {
    const env = fakeEnv()
    const store = memoryStore()
    const { model, sessions } = setup(env, store)
    const one = await run(model(), [user("script:echo")])
    await runEffect(sessions.fork("ses_2", "ses_1"))
    expect(methods(env, "session/fork")).toHaveLength(1)
    expect(store.data.has("session:ses_2")).toBe(true)
    const prompt: LanguageModelV3Prompt = [user("script:echo"), assistant(one.text), user("again")]
    const two = await run(model(), prompt, primaryHeaders("ses_2"))
    expect(two.text.length).toBeGreaterThan(0)
    expect(new Set(methods(env, "session/prompt").map((entry) => entry.params.sessionId)).size).toBe(2)
    expect(methods(env, "session/new")).toHaveLength(1)
  })

  test("3.3 rename forwards the title via _session/set_title", async () => {
    const { env, model, sessions } = setup()
    await run(model(), [user("script:echo")])
    await runEffect(sessions.rename("ses_1", "My chat"))
    const titles = methods(env, "_session/set_title")
    expect(titles).toHaveLength(1)
    expect(titles[0].params.title).toBe("My chat")
  })

  test("3.1 onPermission decides permission requests (ask-mode plumbing)", async () => {
    const env = fakeEnv()
    const client = fakeClient(env, { onPermission: (req) => Effect.succeed(choosePermission(req, "deny")) })
    open.push({ close: () => runEffect(client.dispose()) })
    const sessions = new VibeSessions(client, memoryStore(), {
      cwd: env.cwd,
      idleMs: 0,
      catalog: (id) => FAKE_CATALOG.find((m) => m.id === id),
    })
    const model = new VibeLanguageModel("zai-glm-5-3", { run: (request) => sessions.run(request) })
    const denied = await run(model, [user("script:permission")])
    expect(denied.text).toMatch(/reject_once/)
  })

  test("3.2 retryDecision: bounded retry only for pre-delivery retryables", () => {
    expect(retryDecision(new VibeRetryableError("x"), 1)).toEqual({ retry: true, delay: 2000 })
    expect(retryDecision(new AcpRpcError(-31009, "x"), 2)).toEqual({ retry: true, delay: 2000 })
    expect(retryDecision(friendlyError(new AcpRpcError(-31009, "check failed")), 1)).toEqual({ retry: true, delay: 2000 })
    // OpenCode v2.1 passes serialized SessionError.Error objects (`{ type, message }`) to the retry hook.
    const serialized = { type: "unknown", message: friendlyError(new AcpRpcError(-31009, "check failed")).message }
    expect(retryDecision(serialized, 1)).toEqual({ retry: true, delay: 2000 })
    expect(retryDecision({ type: "VibeRetryableError", message: "anything" }, 1)).toEqual({ retry: true, delay: 2000 })
    expect(retryDecision(new VibeRetryableError("x"), 3)).toEqual({ retry: false })
    expect(retryDecision(new AcpRpcError(-32000, "x"), 1)).toEqual({ retry: false })
    expect(retryDecision(new Error("boom"), 1)).toEqual({ retry: false })
  })

  test("readCatalog preserves stale flag across restarts", () => {
    const stored = serializeCatalog([{ id: "old", name: "Old", stale: true }])
    const loaded = readCatalog(stored)
    expect(loaded).toEqual([{ id: "old", name: "Old", stale: true }])
  })
})

describe("1.5 SESSION_ENDED recovery", () => {
  test("-31013 on resume is treated as missing: a fresh session replays and answers", async () => {
    const env = fakeEnv()
    const store = memoryStore()
    const first = setup(env, store)
    const one = await run(first.model(), [user("script:echo")])
    await first.close()
    setControl(env, { resumeEnded: true })
    const second = setup(env, store)
    const prompt: LanguageModelV3Prompt = [user("script:echo"), assistant(one.text), user("again")]
    const two = await run(second.model(), prompt)
    expect(errorOf(two.parts)).toBeUndefined()
    expect(second.outcomes.at(-1)!.mode).toBe("fresh")
    expect(methods(env, "session/new")).toHaveLength(2)
    expect(two.text.length).toBeGreaterThan(0)
  })
})
