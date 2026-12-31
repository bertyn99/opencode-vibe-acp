import { describe, expect, test } from "vitest"
import type { LanguageModelV3Prompt, LanguageModelV3StreamPart } from "@ai-sdk/provider"
import type { PlanEntry, SessionUpdate } from "../src/acp/types"
import { finishPart, mapUsage, normalizePath, UpdateConverter } from "../src/convert"
import { renderHistory } from "../src/sync/render"

const text = (value: string): SessionUpdate => ({ sessionUpdate: "agent_message_chunk", content: { type: "text", text: value } })
const thought = (value: string): SessionUpdate => ({ sessionUpdate: "agent_thought_chunk", content: { type: "text", text: value } })
const tool = (status: string, extra: Record<string, unknown> = {}): SessionUpdate => ({
  sessionUpdate: status === "completed" || status === "failed" ? "tool_call_update" : "tool_call",
  toolCallId: "c1",
  title: "cat a.txt",
  kind: "execute",
  status,
  rawInput: { command: "cat a.txt" },
  _meta: { tool_name: "bash", effect_kind: "shell" },
  ...extra,
}) as SessionUpdate

function feed(updates: SessionUpdate[]) {
  const converter = new UpdateConverter()
  return [...updates.flatMap((update) => converter.push(update)), ...converter.close()]
}
const kinds = (parts: LanguageModelV3StreamPart[]) => parts.map((part) => part.type)

describe("UpdateConverter", () => {
  test("text deltas share one block and close at the end", () => {
    expect(kinds(feed([text("a"), text("b")]))).toEqual(["text-start", "text-delta", "text-delta", "text-end"])
  })

  test("thought, text, tool, text interleave into separate closed blocks with fresh ids", () => {
    const parts = feed([thought("t"), text("a"), tool("in_progress"), tool("completed"), text("b")])
    expect(kinds(parts)).toEqual([
      "reasoning-start", "reasoning-delta", "reasoning-end",
      "text-start", "text-delta", "text-end",
      "tool-input-start", "tool-input-delta", "tool-input-end", "tool-call", "tool-result",
      "text-start", "text-delta", "text-end",
    ])
    const ids = parts.flatMap((part) => (part.type === "text-start" ? [part.id] : []))
    expect(new Set(ids).size).toBe(2)
  })

  test("repeated tool updates emit one call and one result", () => {
    const parts = feed([tool("in_progress"), tool("pending"), tool("in_progress"), tool("completed"), tool("completed")])
    expect(parts.filter((part) => part.type === "tool-call")).toHaveLength(1)
    expect(parts.filter((part) => part.type === "tool-result")).toHaveLength(1)
  })

  test("tool call is provider-executed, named from `_meta.tool_name`, with canonical input from rawInput", () => {
    const call = feed([tool("in_progress")]).find((part) => part.type === "tool-call")
    expect(call).toMatchObject({ toolName: "bash", providerExecuted: true, input: '{"command":"cat a.txt"}' })
  })

  test("tool name falls back to kind when _meta is absent, and is sanitised", () => {
    const call = feed([tool("in_progress", { _meta: undefined, kind: "web search" })]).find((part) => part.type === "tool-call")
    expect(call).toMatchObject({ toolName: "vibe_web_search" })
  })

  test("failed tool becomes an error result", () => {
    const result = feed([tool("in_progress"), tool("failed")]).find((part) => part.type === "tool-result")
    expect(result).toMatchObject({ isError: true })
  })

  test("shell exit statuses survive as metadata without reclassifying completed calls", () => {
    const cases = [
      [{ exit_code: 0 }, 0],
      [{ returncode: 7 }, 7],
      [{ structured_content: { returncode: 1 } }, 1],
      [{ structuredContent: { exitCode: 2 } }, 2],
    ] as const
    for (const [rawOutput, exitCode] of cases) {
      const result = feed([tool("completed", { rawOutput })]).find((part) => part.type === "tool-result") as any
      expect(result.providerMetadata).toEqual({ vibe: { exitCode } })
      expect(result.isError).toBeUndefined()
    }
  })

  test("a call first seen already completed still yields call then result", () => {
    expect(kinds(feed([tool("completed")])).slice(-2)).toEqual(["tool-call", "tool-result"])
  })

  test("result is text: the content chunks, followed by a unified diff for each diff item", () => {
    const result = feed([
      tool("completed", {
        title: "File /C:/work/a.txt",
        rawOutput: { stdout: "same\n", stderr: "", output: "", truncated: false, exit_code: 0 },
        content: [
          { type: "content", content: { type: "text", text: "same\n" } },
          { type: "diff", path: "/C:/work/a.txt", newText: "hi\n" },
        ],
      }),
    ]).find((part) => part.type === "tool-result") as any
    // The stdout repeats the content text, so only the content is shown; the diff becomes a patch in the text.
    const value = result.result.value as string
    expect(value.startsWith("same\n")).toBe(true)
    expect(value).toContain("Index: C:\\work\\a.txt")
    expect(value).toContain("@@ -0,0 +1,1 @@\n+hi")
  })

  test("diff hunks take their line numbers from the occurrences in rawOutput", () => {
    const result = feed([
      tool("completed", {
        rawOutput: { occurrences: [{ startLine: 4, newStartLine: 7 }] },
        content: [{ type: "diff", path: "/C:/work/a.txt", oldText: "a\nb\n", newText: "a\nc\n" }],
      }),
    ]).find((part) => part.type === "tool-result") as any
    expect(result.result.value).toContain("@@ -4,2 +7,2 @@\n a\n-b\n+c")
  })

  test("a failed tool's error object becomes the result text when there is no content", () => {
    const result = feed([
      tool("in_progress"),
      tool("failed", { rawOutput: { code: -32000, message: "boom" } }),
    ]).find((part) => part.type === "tool-result") as any
    expect(result.result.value).toContain("boom")
  })

  test("subagent input is aliased (`name` to `agent`, first line of the message to `description`)", () => {
    const call = feed([
      {
        sessionUpdate: "tool_call",
        toolCallId: "s1",
        title: "Spawning",
        kind: "agent",
        status: "in_progress",
        rawInput: { name: "researcher", message: "Find the answer\nsecond line" },
        _meta: { tool_name: "agents.spawn" },
      } as SessionUpdate,
    ]).find((part) => part.type === "tool-call") as any
    expect(call.toolName).toBe("subagent")
    expect(JSON.parse(call.input)).toMatchObject({ agent: "researcher", description: "Find the answer", name: "researcher" })
  })

  test("write_file maps to the write view and `file_path` is aliased to `path`", () => {
    const call = feed([
      {
        sessionUpdate: "tool_call",
        toolCallId: "w1",
        title: "Write",
        kind: "edit",
        status: "in_progress",
        rawInput: { file_path: "/C:/work/a.txt", content: "hi\n" },
        _meta: { tool_name: "write_file" },
      } as SessionUpdate,
    ]).find((part) => part.type === "tool-call") as any
    expect(call.toolName).toBe("write")
    expect(JSON.parse(call.input)).toMatchObject({ path: "/C:/work/a.txt" })
  })

  test("huge outputs are truncated", () => {
    const result = feed([tool("completed", { content: [{ type: "content", content: { type: "text", text: "x".repeat(50_000) } }] })]).find(
      (part) => part.type === "tool-result",
    )
    expect(JSON.stringify(result).length).toBeLessThan(10_000)
  })

  test("history replay keeps the persisted shell exit status visible when output is clipped", () => {
    const prompt: LanguageModelV3Prompt = [
      {
        role: "assistant",
        content: [
          {
            type: "tool-result",
            toolCallId: "call-exit",
            toolName: "bash",
            output: { type: "text", value: "x".repeat(2_000) },
            providerOptions: { vibe: { exitCode: 1 } },
          },
        ],
      },
    ]
    expect(renderHistory(prompt)).toContain("[truncated] [exit code 1])")
  })

  test("noise updates produce nothing", () => {
    expect(feed([
      { sessionUpdate: "usage_update" },
      { sessionUpdate: "user_message_chunk", content: { type: "text", text: "echo" } } as SessionUpdate,
      { sessionUpdate: "session_info_update" },
    ])).toEqual([])
  })

  describe("plan updates", () => {
    const plan = (entries: PlanEntry[]): SessionUpdate => ({ sessionUpdate: "plan", entries })
    const call = (parts: LanguageModelV3StreamPart[]) => parts.find((part) => part.type === "tool-call") as any
    const result = (parts: LanguageModelV3StreamPart[]) => parts.find((part) => part.type === "tool-result") as any

    test("a plan becomes a synthetic, already-completed todowrite call", () => {
      const parts = feed([plan([{ content: "read files", status: "completed", priority: "high" }])])
      expect(kinds(parts)).toEqual([
        "tool-input-start", "tool-input-delta", "tool-input-end", "tool-call", "tool-result",
      ])
      expect(call(parts)).toMatchObject({ toolName: "todowrite", providerExecuted: true, dynamic: true })
      expect(JSON.parse(call(parts).input)).toEqual({
        todos: [{ id: "vibe-plan-0", content: "read files", status: "completed", priority: "high" }],
      })
      expect(result(parts)).toMatchObject({ toolName: "todowrite", result: { todos: [{ id: "vibe-plan-0", content: "read files", status: "completed", priority: "high" }] } })
    })

    test("unknown statuses clamp to pending; unknown priorities are dropped", () => {
      const todos = JSON.parse(call(feed([plan([{ content: "a", status: "cancelled" }, { content: "b", status: "weird", priority: "urgent" }])])).input).todos
      expect(todos).toEqual([
        { id: "vibe-plan-0", content: "a", status: "pending" },
        { id: "vibe-plan-1", content: "b", status: "pending" },
      ])
    })

    test("entries without content are dropped; an emptied or empty plan still emits one call", () => {
      const parts = feed([plan([{ content: "", status: "completed" }])])
      expect(JSON.parse(call(parts).input).todos).toEqual([])
    })

    test("vibe re-sends the plan on every change: an identical list emits nothing, any change re-emits the whole list", () => {
      const converter = new UpdateConverter()
      const first = converter.push(plan([{ content: "a", status: "pending" }]))
      expect(converter.push(plan([{ content: "a", status: "pending" }]))).toEqual([])
      const changed = converter.push(plan([{ content: "a", status: "completed" }]))
      expect(changed.filter((part) => part.type === "tool-call")).toHaveLength(1)
      expect(JSON.parse(call(changed).input).todos).toEqual([{ id: "vibe-plan-0", content: "a", status: "completed" }])
      expect(first.filter((part) => part.type === "tool-call")).toHaveLength(1)
    })

    test("an open text block is closed before the plan call; later text starts a new block", () => {
      const parts = feed([text("before"), plan([{ content: "a", status: "pending" }]), text("after")])
      expect(kinds(parts)).toEqual([
        "text-start", "text-delta", "text-end",
        "tool-input-start", "tool-input-delta", "tool-input-end", "tool-call", "tool-result",
        "text-start", "text-delta", "text-end",
      ])
    })
  })
})

test("normalizePath turns vibe's URI-style Windows paths into native ones", () => {
  expect(normalizePath("/C:/Users/me/a b.txt")).toBe("C:\\Users\\me\\a b.txt")
  expect(normalizePath("C:\\already\\fine")).toBe("C:\\already\\fine")
  expect(normalizePath("/usr/bin")).toBe("/usr/bin")
})

describe("usage and finish mapping", () => {
  // `inputTokens` already includes the cached reads (a subset, not an extra); `totalTokens == inputTokens + outputTokens`.
  const usage = { inputTokens: 100, outputTokens: 5, cachedReadTokens: 50, totalTokens: 105 }

  test("cached reads are already part of the input total, so noCache is the remainder", () => {
    expect(mapUsage(usage)).toEqual({
      inputTokens: { total: 100, noCache: 50, cacheRead: 50, cacheWrite: undefined },
      outputTokens: { total: 5, text: 5, reasoning: undefined },
    })
  })

  test("vibe reports no separate thought tokens, so reasoning stays undefined", () => {
    expect(mapUsage({ ...usage, outputTokens: 8, totalTokens: 108 }).outputTokens).toEqual({ total: 8, text: 8, reasoning: undefined })
  })

  test("a full cache hit does not go negative", () => {
    expect(mapUsage({ inputTokens: 10, cachedReadTokens: 10, outputTokens: 1, totalTokens: 11 }).inputTokens).toEqual({
      total: 10,
      noCache: 0,
      cacheRead: 10,
      cacheWrite: undefined,
    })
  })

  test("no usage (cancelled before generation) stays all-undefined", () => {
    const empty = mapUsage(undefined)
    expect(Object.values(empty.inputTokens).every((value) => value === undefined)).toBe(true)
    expect(Object.values(empty.outputTokens).every((value) => value === undefined)).toBe(true)
  })

  test("partial usage: only what vibe sent is filled in", () => {
    expect(mapUsage({ outputTokens: 7 })).toEqual({
      inputTokens: { total: undefined, noCache: undefined, cacheRead: undefined, cacheWrite: undefined },
      outputTokens: { total: 7, text: 7, reasoning: undefined },
    })
    expect(mapUsage({ inputTokens: 10 }).inputTokens).toEqual({ total: 10, noCache: 10, cacheRead: 0, cacheWrite: undefined })
  })

  test.each([
    ["end_turn", "stop"],
    ["max_tokens", "length"],
    ["max_turn_requests", "length"],
    ["refusal", "content-filter"],
    ["cancelled", "other"],
    ["something_new", "other"],
  ] as const)("stopReason %s -> %s, raw preserved", (stopReason, unified) => {
    expect(finishPart({ stopReason }).finishReason).toEqual({ unified, raw: stopReason })
  })
})
