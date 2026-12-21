import type { LanguageModelV3Prompt, LanguageModelV3StreamPart } from "@ai-sdk/provider"
import { connect } from "node:net"
import { setTimeout as sleep } from "node:timers/promises"
import { Effect } from "effect"
import { afterEach, describe, expect, test } from "vitest"
import { SUBAGENT_TOKEN_ENV, SubagentBridge, subagentBridgeCommand } from "../src/bridges/subagent"
import { isHostCallId } from "../src/host-calls"
import { renderHistory } from "../src/sync/render"
import { assistant, methods, primaryHeaders, readAll, user } from "./helpers"
import { createHost, type FakeOpenCode } from "./support/fake-opencode"

const hosts: FakeOpenCode[] = []

afterEach(async () => {
  await Promise.all(hosts.splice(0).map((host) => host.teardown()))
})

function host(options: Parameters<typeof createHost>[0] = {}) {
  const created = createHost(options)
  hosts.push(created)
  return created
}

const SUBAGENT_TOOL = {
  type: "function" as const,
  name: "subagent",
  description: "Run a task in an OpenCode child session",
  inputSchema: {
    type: "object" as const,
    properties: {
      agent: { type: "string" },
      description: { type: "string" },
      prompt: { type: "string" },
    },
    required: ["agent", "description", "prompt"],
  },
}

async function stream(opencode: FakeOpenCode, prompt: LanguageModelV3Prompt, sessionID: string, abortSignal?: AbortSignal) {
  const { stream } = await opencode.model("zai-glm-5-3").doStream({
    prompt,
    headers: primaryHeaders(sessionID),
    tools: [SUBAGENT_TOOL],
    abortSignal,
  })
  return readAll(stream)
}

function textOf(parts: LanguageModelV3StreamPart[]): string {
  return parts.flatMap((part) => (part.type === "text-delta" ? [part.delta] : [])).join("")
}

function hostCallOf(parts: LanguageModelV3StreamPart[]) {
  const call = parts.find(
    (part): part is Extract<LanguageModelV3StreamPart, { type: "tool-call" }> =>
      part.type === "tool-call" && isHostCallId(part.toolCallId),
  )
  expect(call, "the stream emits OpenCode's native host call").toBeDefined()
  return call!
}

type AssistantMessage = Extract<LanguageModelV3Prompt[number], { role: "assistant" }>

/** OpenCode's echo of a step, preserving client execution for the host call. */
function echoAssistant(parts: LanguageModelV3StreamPart[]): AssistantMessage {
  const content: AssistantMessage["content"] = []
  for (const part of parts) {
    if (part.type === "text-delta") content.push({ type: "text", text: part.delta })
    if (part.type === "reasoning-delta") content.push({ type: "reasoning", text: part.delta })
    if (part.type === "tool-call") {
      content.push({
        type: "tool-call",
        toolCallId: part.toolCallId,
        toolName: part.toolName,
        input: JSON.parse(part.input),
        ...(part.providerExecuted === undefined ? {} : { providerExecuted: part.providerExecuted }),
      })
    }
    if (part.type === "tool-result") {
      content.push({
        type: "tool-result",
        toolCallId: part.toolCallId,
        toolName: part.toolName,
        output: { type: "json", value: part.result },
      })
    }
  }
  return { role: "assistant", content }
}

function continuation(
  original: LanguageModelV3Prompt[number],
  first: LanguageModelV3StreamPart[],
  childSessionID: string,
): LanguageModelV3Prompt {
  const call = hostCallOf(first)
  return [
    original,
    echoAssistant(first),
    {
      role: "tool",
      content: [
        {
          type: "tool-result",
          toolCallId: call.toolCallId,
          toolName: call.toolName,
          output: { type: "json", value: { status: "running", sessionID: childSessionID } },
        },
      ],
    },
  ]
}

describe("OpenCode-native subagent bridge", () => {
  test("is enabled by default and exposes the native subagent tool", async () => {
    const opencode = host()
    await opencode.load()

    const parts = await stream(opencode, [user("hello")], "ses_default")

    expect(parts[0]).toMatchObject({ type: "stream-start", warnings: [] })
    expect(opencode.clientOptions[0]?.env?.VIBE_ENABLE_SUBAGENTS).toBe("false")
    const created = methods(opencode.env, "session/new").at(-1)
    expect((created?.params.mcpServers ?? []).some((server: { name?: string }) => server.name === "opencode-host")).toBe(true)
  })

  test("leaves the default tool warning and MCP descriptors unchanged when explicitly disabled", async () => {
    const opencode = host({ delegateSubagents: false })
    await opencode.load()

    const parts = await stream(opencode, [user("hello")], "ses_opt_out")

    expect(parts[0]).toMatchObject({
      type: "stream-start",
      warnings: [{ type: "unsupported", feature: "tools" }],
    })
    expect(opencode.clientOptions[0]?.env?.VIBE_ENABLE_SUBAGENTS).toBeUndefined()
    const created = methods(opencode.env, "session/new").at(-1)
    expect((created?.params.mcpServers ?? []).some((server: { name?: string }) => server.name === "opencode-host")).toBe(false)
  })

  test("resumes a delayed fork once its real tool list is known", async () => {
    const opencode = host({ delegateSubagents: true })
    await opencode.load()
    const parentID = "ses_delayed_fork_parent"
    const childID = "ses_delayed_fork_child"
    const original = user("hello")
    const parent = await stream(opencode, [original], parentID)

    opencode.emitEvent({
      type: "session.forked",
      location: { directory: opencode.directory },
      data: { sessionID: childID, parentID },
    })
    for (let attempt = 0; attempt < 40 && !opencode.store.has(`session:${childID}`); attempt++) await sleep(20)
    expect(opencode.store.has(`session:${childID}`), "the native fork finished opening").toBe(true)

    // The child's first request supplies the tool list that was unknown when session/fork opened it.
    const child = await stream(
      opencode,
      [original, assistant(textOf(parent)), user("child next")],
      childID,
    )
    expect(textOf(child)).toBe("ok-2")
    const resumes = methods(opencode.env, "session/resume")
    const closes = methods(opencode.env, "session/close")
    expect(resumes).toHaveLength(1)
    expect(closes).toHaveLength(1)
    expect(resumes[0]!.params.sessionId).toBe(closes[0]!.params.sessionId)
    expect(resumes[0]!.params.sessionId).not.toBe(methods(opencode.env, "session/fork")[0]!.params.sessionId)

    const followUp = await stream(
      opencode,
      [original, assistant(textOf(parent)), user("child next"), assistant(textOf(child)), user("child again")],
      childID,
    )
    expect(textOf(followUp)).toBe("ok-3")
    expect(methods(opencode.env, "session/resume")).toHaveLength(1)
    expect(methods(opencode.env, "session/close")).toHaveLength(1)
  }, 20_000)

  test("parks the real MCP call and resumes the same Vibe turn with OpenCode's native result", async () => {
    const opencode = host({ delegateSubagents: true })
    await opencode.load()
    const sessionID = "ses_native_bridge"
    const original = user("script:native-subagent")

    const first = await stream(opencode, [original], sessionID)
    const call = hostCallOf(first)
    expect(call).toMatchObject({ toolName: "subagent", dynamic: true })
    expect(call.providerExecuted).toBeUndefined()
    expect(JSON.parse(call.input)).toEqual({ agent: "general", description: "Native child", prompt: "Do the child task" })
    expect(first.at(-1)).toMatchObject({ type: "finish", finishReason: { unified: "tool-calls" } })
    expect(first.filter((part) => part.type === "tool-call")).toHaveLength(1)
    expect(opencode.clientOptions[0]?.env?.VIBE_ENABLE_SUBAGENTS).toBe("false")
    expect(methods(opencode.env, "session/prompt")).toHaveLength(1)

    const continued = continuation(original, first, "ses_real_child")
    const second = await stream(opencode, continued, sessionID)

    expect(textOf(first)).toBe("parent ")
    expect(textOf(second)).toContain("ses_real_child")
    expect(second.at(-1)).toMatchObject({ type: "finish", finishReason: { unified: "stop" } })
    expect(second.filter((part) => part.type === "tool-call")).toHaveLength(0)
    expect(methods(opencode.env, "session/prompt")).toHaveLength(1)
    const firstTextId = first.find((part) => part.type === "text-start")?.id
    const secondTextId = second.find((part) => part.type === "text-start")?.id
    expect(secondTextId).toBeDefined()
    expect(secondTextId).not.toBe(firstTextId)

    // A duplicate late result is transport cleanup, not another Vibe prompt or history group.
    const late = await stream(opencode, continued, sessionID)
    expect(textOf(late)).toBe("")
    expect(methods(opencode.env, "session/prompt")).toHaveLength(1)

    // The following real user turn continues the recorded conversation; the host round trip is not replayed.
    const followUp = await stream(
      opencode,
      [...continued, assistant(textOf(second)), user("parent next")],
      sessionID,
    )
    expect(textOf(followUp)).toBe("ok-2")
    const prompts = methods(opencode.env, "session/prompt")
    expect(prompts).toHaveLength(2)
    const sent = prompts[1]!.params.prompt.map((block: { text?: string }) => block.text ?? "").join("\n")
    expect(sent).toBe("parent next")
    expect(sent).not.toContain("opencode-system")
  }, 20_000)

  test("discards an in-flight duplicate result without taking over the resumed stream", async () => {
    const opencode = host({ delegateSubagents: true })
    await opencode.load()
    const sessionID = "ses_native_duplicate"
    const original = user("script:native-subagent")

    const first = await stream(opencode, [original], sessionID)
    const continued = continuation(original, first, "ses_duplicate_child")
    const [left, right] = await Promise.all([
      stream(opencode, continued, sessionID),
      stream(opencode, continued, sessionID),
    ])

    const replies = [textOf(left), textOf(right)]
    expect(replies.filter((text) => text.length > 0)).toHaveLength(1)
    expect(replies.find((text) => text.length > 0)).toContain("ses_duplicate_child")
    expect(methods(opencode.env, "session/prompt")).toHaveLength(1)
  }, 20_000)

  test("sends a user message that arrives during the handoff after the shared turn settles", async () => {
    const opencode = host({ delegateSubagents: true })
    await opencode.load()
    const sessionID = "ses_native_follow_up"
    const original = user("script:native-subagent")

    const first = await stream(opencode, [original], sessionID)
    const followUpPromise = stream(
      opencode,
      [original, echoAssistant(first), user("parent next")],
      sessionID,
    )
    await sleep(25)
    const continued = await stream(opencode, continuation(original, first, "ses_follow_up_child"), sessionID)
    const followUp = await followUpPromise

    expect(textOf(continued)).toContain("ses_follow_up_child")
    expect(textOf(followUp)).toContain("ok-2")
    const prompts = methods(opencode.env, "session/prompt")
    expect(prompts).toHaveLength(2)
    const sent = prompts[1]!.params.prompt.map((block: { text?: string }) => block.text ?? "").join("\n")
    expect(sent).toBe("parent next")
  }, 20_000)

  test("cancels a queued follow-up without cancelling the shared turn", async () => {
    const opencode = host({ delegateSubagents: true })
    await opencode.load()
    const sessionID = "ses_native_aborted_follow_up"
    const original = user("script:native-subagent")

    const first = await stream(opencode, [original], sessionID)
    const controller = new AbortController()
    const followUpPromise = stream(
      opencode,
      [original, echoAssistant(first), user("parent next")],
      sessionID,
      controller.signal,
    )
    await sleep(25)
    controller.abort()
    const followUp = await followUpPromise

    expect(followUp.at(-1)).toMatchObject({ type: "finish", finishReason: { unified: "other", raw: "cancelled" } })
    expect(methods(opencode.env, "session/prompt")).toHaveLength(1)

    // The abandoned waiter did not abort the original prompt; its native result still resumes that turn.
    const continued = await stream(opencode, continuation(original, first, "ses_abort_child"), sessionID)
    expect(textOf(continued)).toContain("ses_abort_child")
    expect(methods(opencode.env, "session/prompt")).toHaveLength(1)
  }, 20_000)

  test("resumes the parked call and delivers a steer carried after its result", async () => {
    const opencode = host({ delegateSubagents: true })
    await opencode.load()
    const sessionID = "ses_native_steer"
    const original = user("script:native-subagent")

    const first = await stream(opencode, [original], sessionID)
    const continued = continuation(original, first, "ses_steer_child")
    const steered = await stream(opencode, [...continued, user("parent next")], sessionID)

    expect(textOf(steered)).toContain("ses_steer_child")
    expect(textOf(steered)).toContain("ok-2")
    const prompts = methods(opencode.env, "session/prompt")
    expect(prompts).toHaveLength(2)
    const sent = prompts[1]!.params.prompt.map((block: { text?: string }) => block.text ?? "").join("\n")
    expect(sent).toBe("parent next")
  }, 20_000)

  test("holds the host call until an earlier Vibe-native tool result is on the stream", async () => {
    const opencode = host({ delegateSubagents: true })
    await opencode.load()
    const sessionID = "ses_native_gated"
    const original = user("script:native-subagent-gated")

    const first = await stream(opencode, [original], sessionID)
    const nativeResult = first.findIndex(
      (part) => part.type === "tool-result" && part.toolName === "bash",
    )
    const hostCall = first.findIndex(
      (part) => part.type === "tool-call" && isHostCallId(part.toolCallId),
    )
    expect(nativeResult).toBeGreaterThanOrEqual(0)
    expect(hostCall).toBeGreaterThan(nativeResult)
    expect(first.at(-1)).toMatchObject({ type: "finish", finishReason: { unified: "tool-calls" } })

    const second = await stream(opencode, continuation(original, first, "ses_gated_child"), sessionID)
    expect(textOf(second)).toContain("ses_gated_child")
    expect(second.filter((part) => part.type === "tool-call")).toHaveLength(0)
    expect(methods(opencode.env, "session/prompt")).toHaveLength(1)
  }, 20_000)
})

describe("OpenCode-native subagent bridge handshake", () => {
  test("distinguishes an unknown tool list from a known empty one on hello", async () => {
    const bridge = new SubagentBridge({ script: "unused-in-this-transport-test" })
    await Effect.runPromise(bridge.start())
    const sockets: ReturnType<typeof connect>[] = []
    const open = async (sessionID: string) => {
      const descriptor = bridge.descriptor(sessionID)!
      const port = Number(descriptor.args.find((arg) => arg.startsWith("--port="))!.slice("--port=".length))
      const token = descriptor.env.find((entry) => entry.name === SUBAGENT_TOKEN_ENV)!.value
      const socket = connect(port, "127.0.0.1")
      sockets.push(socket)
      const frames: Record<string, any>[] = []
      let buffer = ""
      socket.setEncoding("utf8")
      socket.on("data", (chunk: string) => {
        buffer += chunk
        for (let index = buffer.indexOf("\n"); index >= 0; index = buffer.indexOf("\n")) {
          const line = buffer.slice(0, index).trim()
          buffer = buffer.slice(index + 1)
          if (line) frames.push(JSON.parse(line))
        }
      })
      await new Promise<void>((resolve) => socket.once("connect", resolve))
      socket.write(`${JSON.stringify({ kind: "hello", session: sessionID, token })}\n`)
      return frames
    }
    const nextFrame = async (frames: Record<string, any>[]) => {
      for (let attempt = 0; attempt < 100 && frames.length === 0; attempt++) await sleep(10)
      expect(frames.length, "the bridge sends a tool frame").toBeGreaterThan(0)
      return frames[0]!
    }

    try {
      const unknownSession = "ses_tools_unknown"
      const unknown = await open(unknownSession)
      await sleep(50)
      expect(unknown, "no list is sent before the host's first tool list arrives").toEqual([])
      await Effect.runPromise(bridge.setTools(unknownSession, [SUBAGENT_TOOL]))
      expect(await nextFrame(unknown)).toMatchObject({ kind: "tools", tools: [{ name: "subagent" }] })

      const emptySession = "ses_tools_known_empty"
      await Effect.runPromise(bridge.setTools(emptySession, []))
      const empty = await open(emptySession)
      expect(await nextFrame(empty)).toMatchObject({ kind: "tools", tools: [] })
    } finally {
      for (const socket of sockets) socket.destroy()
      await Effect.runPromise(bridge.dispose())
    }
  }, 20_000)

  test("uses a script-capable runtime and falls back to node on compiled hosts", () => {
    expect(subagentBridgeCommand("/usr/bin/node")).toBe("/usr/bin/node")
    expect(subagentBridgeCommand("C:\\Tools\\bun.exe")).toBe("C:\\Tools\\bun.exe")
    expect(subagentBridgeCommand("/opt/opencode/opencode2-node")).toBe("node")
    expect(subagentBridgeCommand("C:\\OpenCode\\opencode.exe")).toBe("node")
  })

  test("prunes bridged permission ids on terminal updates and turn release", async () => {
    const bridge = new SubagentBridge({ script: "unused-in-this-transport-test" })
    const sessionID = "ses_permission_pruning"
    const handle = await Effect.runPromise(
      bridge.registerTurn(sessionID, { emit: () => Effect.succeed(false) }),
    )
    const update = (toolCallId: string, status: string) =>
      ({ toolCallId, status, _meta: { tool_name: "mcp_opencode_host.subagent" } }) as any

    try {
      expect(bridge.observeUpdate(sessionID, update("call-terminal", "in_progress"))).toBe(true)
      expect(bridge.ownsPermission(sessionID, "call-terminal")).toBe(true)
      bridge.observeUpdate(sessionID, update("call-terminal", "completed"))
      expect(bridge.ownsPermission(sessionID, "call-terminal")).toBe(false)

      bridge.observeUpdate(sessionID, update("call-release", "in_progress"))
      expect(bridge.ownsPermission(sessionID, "call-release")).toBe(true)
      await Effect.runPromise(handle.release)
      expect(bridge.ownsPermission(sessionID, "call-release")).toBe(false)
    } finally {
      await Effect.runPromise(bridge.dispose())
    }
  })
})

describe("OpenCode-native subagent history", () => {
  test("omits host-only assistant and result messages from fresh replay", () => {
    const toolCallId = "vibe-host-generation-1"
    const replay = renderHistory([
      {
        role: "assistant",
        content: [{ type: "tool-call", toolCallId, toolName: "subagent", input: "{}" }],
      },
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId,
            toolName: "subagent",
            output: { type: "text", value: "child result" },
          },
        ],
      },
      assistant("visible reply"),
    ] as LanguageModelV3Prompt)

    expect(replay).toBe("[assistant]\nvisible reply")
    expect(replay).not.toContain("child result")
    expect(replay).not.toContain(toolCallId)
  })
})
