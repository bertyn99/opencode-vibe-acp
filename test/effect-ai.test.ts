import { describe, expect, test } from "vitest"
import type { LanguageModelV3CallOptions, LanguageModelV3Prompt } from "@ai-sdk/provider"
import { Effect, Stream } from "effect"
import type { SessionUpdate } from "../src/acp/types"
import { streamEffectAi, type EffectTransportCall, type TransportDependencies } from "../src/effect-ai"
import { HostStreamAdapter } from "../src/host-adapter"
import { hostCallId } from "../src/host-calls"
import type { RunOutcome, RunRequest } from "../src/sessions"

const outcome = (): RunOutcome => ({
  result: { stopReason: "end_turn", usage: { inputTokens: 10, outputTokens: 2, cachedReadTokens: 4 } },
  mode: "fresh",
  acpSessionId: "acp_1",
  sent: [],
  warnings: [],
})

const prompt = (): LanguageModelV3Prompt => [
  { role: "user", content: [{ type: "text", text: "hello" }] },
]

const options = (input: LanguageModelV3Prompt): LanguageModelV3CallOptions => ({ prompt: input })

async function collect(call: EffectTransportCall, input: LanguageModelV3CallOptions) {
  const events = await Effect.runPromise(Stream.runCollect(streamEffectAi(input, call)))
  return Array.from(events)
}

describe("Effect AI ACP transport", () => {
  test("runs the session pipeline through the custom provider and keeps the host prompt and tools", async () => {
    const input = prompt()
    const tools = [{ name: "subagent", description: "Delegate", inputSchema: { type: "object" } }]
    let seen: RunRequest | undefined
    const dependencies: TransportDependencies = {
      run: (request) =>
        Effect.sync(() => {
          seen = request
          const update: SessionUpdate = {
            sessionUpdate: "agent_message_chunk",
            content: { type: "text", text: "ok" },
          }
          request.onUpdate(update)
          return outcome()
        }),
    }
    const events = await collect(
      {
        dependencies,
        modelId: "model_1",
        sessionID: "ses_1",
        primary: true,
        signal: new AbortController().signal,
        prompt: input,
        tools,
      },
      options(input),
    )

    expect(seen?.prompt).toBe(input)
    expect(seen?.tools).toBe(tools)
    expect(events.some((event) => event.type === "text-delta" && event.text === "ok")).toBe(true)
    expect(events.at(-1)).toMatchObject({ type: "finish", reason: "stop" })
  })

  test("keeps a host call local through both native and AI SDK adapters", async () => {
    const id = hostCallId("test", 1)
    const dependencies: TransportDependencies = {
      run: (request) =>
        Effect.gen(function* () {
          const emitted = yield* request.onHostCall!({
            id,
            tool: "edit",
            input: { path: "/tmp/a.txt", oldString: "a", newString: "b" },
          })
          expect(emitted).toBe(true)
          return outcome()
        }),
    }
    const input = prompt()
    const events = await collect(
      {
        dependencies,
        modelId: "model_1",
        sessionID: "ses_1",
        primary: true,
        signal: new AbortController().signal,
        prompt: input,
        tools: [],
      },
      options(input),
    )

    const nativeCall = events.find((event) => event.type === "tool-call")
    expect(nativeCall).toMatchObject({ id, name: "edit" })
    expect(nativeCall?.providerExecuted).toBeUndefined()
    expect(events.at(-1)).toMatchObject({ type: "finish", reason: "tool-calls" })

    const adapter = new HostStreamAdapter()
    const parts = events.flatMap((event) => adapter.push(event))
    const hostCall = parts.find((part) => part.type === "tool-call")
    expect(hostCall).toMatchObject({ toolCallId: id, toolName: "edit" })
    expect(hostCall?.providerExecuted).toBeUndefined()
    expect(parts.at(-1)?.type).toBe("finish")
  })

  test("preserves a completed shell call's exit code through both stream adapters", async () => {
    const dependencies: TransportDependencies = {
      run: (request) =>
        Effect.sync(() => {
          request.onUpdate({
            sessionUpdate: "tool_call",
            toolCallId: "call-exit",
            title: "false",
            kind: "execute",
            status: "in_progress",
            rawInput: { command: "false" },
            _meta: { tool_name: "bash", effect_kind: "shell" },
          })
          request.onUpdate({
            sessionUpdate: "tool_call_update",
            toolCallId: "call-exit",
            title: "false",
            kind: "execute",
            status: "completed",
            rawOutput: { structured_content: { returncode: 1, stdout: "", stderr: "boom" } },
            content: [{ type: "content", content: { type: "text", text: "boom" } }],
            _meta: { tool_name: "bash", effect_kind: "shell" },
          })
          return outcome()
        }),
    }
    const input = prompt()
    const events = await collect(
      {
        dependencies,
        modelId: "model_1",
        sessionID: "ses_1",
        primary: true,
        signal: new AbortController().signal,
        prompt: input,
        tools: [],
      },
      options(input),
    )

    expect(events.find((event) => event.type === "tool-result")).toMatchObject({
      type: "tool-result",
      id: "call-exit",
      result: { type: "text", value: "boom" },
      native: { vibe: { exitCode: 1 } },
    })
    const adapter = new HostStreamAdapter()
    const parts = events.flatMap((event) => adapter.push(event))
    expect(parts.find((part) => part.type === "tool-result")).toMatchObject({
      type: "tool-result",
      toolCallId: "call-exit",
      result: { type: "text", value: "boom" },
      isError: undefined,
      providerMetadata: { vibe: { exitCode: 1 } },
    })
  })
})
