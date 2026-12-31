// A scripted stand-in for `vibe-acp` 3.1.3: NDJSON JSON-RPC on stdio.
// The behaviour of a prompt is chosen by a `script:<name>` marker in the prompt text (last one wins).
// FAKE_VIBE_LOG   - file that receives one JSON line per request/notification/response seen from the client
// FAKE_VIBE_STATE - file standing in for vibe's on-disk conversations (survives process restarts)
import { spawn } from "node:child_process"
import { appendFileSync, existsSync, readFileSync, writeFileSync } from "node:fs"
import { createInterface } from "node:readline"

const LOG = process.env.FAKE_VIBE_LOG
const STATE = process.env.FAKE_VIBE_STATE
const CONTROL = process.env.FAKE_VIBE_CONTROL

/** The working directory reported by `session/list` unless the test overrides it (`FAKE_VIBE_CWD`). */
const CWD = process.env.FAKE_VIBE_CWD ?? "C:\\work"
/** `usage_update.size`: the context window Vibe reports for the model a conversation runs on. */
const CONTEXT_WINDOW = 202_144

type Conversation = { prompts: number; model: string; level?: string; mode?: string }
const disk: Record<string, Conversation> = STATE && existsSync(STATE) ? JSON.parse(readFileSync(STATE, "utf8")) : {}
const live = new Map<string, Conversation>()
const cancels = new Map<string, () => void>()
const promptSessions = new Map<unknown, string>()
const mcpServers = new Map<string, any[]>()
const waiters = new Map<number, (message: any) => void>()
let nextRequest = 1000

/** Fault injection, re-read on every use so tests can flip it between requests. */
const control = (): Record<string, any> => (CONTROL && existsSync(CONTROL) ? JSON.parse(readFileSync(CONTROL, "utf8")) : {})
let sessionLogLevel: string | null = null
let configLogLevel: string | null | undefined
const logLevelChain = () => {
  const config = configLogLevel === undefined ? (control().logLevel ?? "info") : configLogLevel
  return {
    session: sessionLogLevel,
    env: null,
    config,
    effective: sessionLogLevel ?? config ?? "info",
  }
}
const parseLogLevel = (value: unknown): string | null | undefined => {
  if (value === null) return null
  if (typeof value !== "string") return undefined
  const level = value.toLowerCase()
  return ["debug", "info", "warning", "error", "critical"].includes(level) ? level : undefined
}
const log = (entry: unknown) => LOG && appendFileSync(LOG, JSON.stringify(entry) + "\n")
const save = () => STATE && writeFileSync(STATE, JSON.stringify(disk))
const send = (message: unknown) => process.stdout.write(JSON.stringify(message) + "\n")
const reply = (id: unknown, result: unknown) => send({ jsonrpc: "2.0", id, result })
const fail = (id: unknown, code: number, message: string, data: unknown = null) => send({ jsonrpc: "2.0", id, error: { code, message, data } })
const update = (sessionId: string, body: Record<string, unknown>) =>
  send({ jsonrpc: "2.0", method: "session/update", params: { sessionId, update: body } })
const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

// The real vibe-acp 3.1.3 catalog. The model list is the same for every session; the thinking levels (and their
// defaults) depend on the selected model. `mistral-medium-latest` offers only `off`/`high`; the rest offer three.
type Base = { name: string; levels: string[]; fallback: string }
const BASE: Record<string, Base> = {
  "mistral-large-4-0": { name: "Mistral Large 4", levels: ["low", "medium", "high"], fallback: "high" },
  "mistral-medium-latest": { name: "Mistral Medium 3.5", levels: ["off", "high"], fallback: "high" },
  "zai-glm-5-3": { name: "GLM 5.3 (Mistral Hosted)", levels: ["low", "high", "max"], fallback: "max" },
  "zai-glm-5-3-flash": { name: "GLM 5.3 Flash (Mistral Hosted)", levels: ["low", "high", "max"], fallback: "high" },
}
const MODELS = Object.entries(BASE).map(([value, model]) => ({ value, name: model.name, description: value }))
/** 3.2.2 puts `_meta.thinking_levels` on every model option (behind the `metaThinkingLevels` control flag). */
const modelOptions = () =>
  MODELS.map((option) => ({
    ...option,
    ...(control().metaThinkingLevels ? { _meta: { thinking_levels: BASE[option.value]!.levels } } : {}),
  }))
const MODES = [
  { id: "ask", name: "Ask", description: "Requires approval for tool executions" },
  { id: "accept-edits", name: "Accept Edits", description: "Auto-approves file edits only" },
  {
    id: "smart-approve",
    name: "Smart Approve",
    description: "Classifies each tool call and auto-runs the safe ones, prompting only for risky ones",
  },
  { id: "auto-approve", name: "Auto Approve", description: "Auto-approves all tool executions" },
]
const FRESH = (): Conversation => ({ prompts: 0, model: "zai-glm-5-3", level: "max", mode: control().freshMode ?? "accept-edits" })

const select = (id: string, name: string, category: string, currentValue: string, options: { value: string; name?: string }[]) => ({
  currentValue,
  options,
  id,
  name,
  category,
  type: "select",
})

function configOptions(c: Conversation) {
  const levels = control().noThinking ? [] : BASE[c.model]!.levels
  return [
    select("mode", "Session Mode", "mode", c.mode ?? "accept-edits", MODES.map((mode) => ({ value: mode.id, name: mode.name, description: mode.description }))),
    select("model", "Model", "model", c.model, modelOptions()),
    ...(levels.length
      ? [
          select(
            "thinking",
            "Thinking",
            // 3.2.2 spells the category "thought_level" (behind the `thoughtLevelCategory` control flag).
            control().thoughtLevelCategory ? "thought_level" : "thinking",
            c.level ?? BASE[c.model]!.fallback,
            levels.map((value) => ({ value, name: value.charAt(0).toUpperCase() + value.slice(1) })),
          ),
        ]
      : []),
  ]
}

async function newSession(sessionId: string, conversation: Conversation) {
  update(sessionId, {
    used: 0,
    size: CONTEXT_WINDOW,
    _meta: { steps: 0, promptTokens: 0, completionTokens: 0, cachedTokens: 0, totalTokens: 0, tokensPerSecond: 0, lastTurnDuration: 0, lastTurnTotalTokens: 0 },
    sessionUpdate: "usage_update",
  })
  return {
    sessionId,
    modes: { currentModeId: conversation.mode ?? "accept-edits", availableModes: MODES },
    configOptions: configOptions(conversation),
    _meta: { workspace_trust: { status: "untrusted", details: null } },
  }
}

function request(method: string, params: unknown) {
  const id = nextRequest++
  send({ jsonrpc: "2.0", id, method, params })
  return new Promise<any>((resolve) => waiters.set(id, resolve))
}

/** Calls the plugin's real stdio MCP client, which parks the call on its loopback TCP bridge. */
async function callNativeSubagent(
  sessionId: string,
  input: Record<string, unknown>,
  onCall?: () => void,
): Promise<any> {
  const server = mcpServers.get(sessionId)?.find((entry) => entry.name === "opencode-host")
  if (!server) throw new Error("the session has no opencode-host MCP descriptor")
  const child = spawn(server.command, server.args ?? [], {
    env: {
      ...process.env,
      ...Object.fromEntries((server.env ?? []).map((entry: { name: string; value: string }) => [entry.name, entry.value])),
    },
    stdio: ["pipe", "pipe", "pipe"],
  })
  const pending = new Map<number, { resolve: (value: any) => void; reject: (error: Error) => void }>()
  let nextId = 1
  let buffer = ""
  const fail = (error: Error) => {
    for (const waiter of pending.values()) waiter.reject(error)
    pending.clear()
  }
  child.once("error", fail)
  child.once("exit", (code) => fail(new Error(`subagent bridge exited (${code ?? "signal"})`)))
  child.stderr.on("data", () => {})
  child.stdout.setEncoding("utf8")
  child.stdout.on("data", (chunk: string) => {
    buffer += chunk
    for (let index = buffer.indexOf("\n"); index >= 0; index = buffer.indexOf("\n")) {
      const line = buffer.slice(0, index).trim()
      buffer = buffer.slice(index + 1)
      if (!line) continue
      const message = JSON.parse(line)
      if (message.id === undefined) continue
      const waiter = pending.get(message.id)
      if (!waiter) continue
      pending.delete(message.id)
      if (message.error) waiter.reject(new Error(message.error.message ?? "MCP request failed"))
      else waiter.resolve(message.result)
    }
  })
  const write = (message: unknown) => child.stdin.write(JSON.stringify(message) + "\n")
  const rpc = (method: string, params: unknown) =>
    new Promise<any>((resolve, reject) => {
      const id = nextId++
      pending.set(id, { resolve, reject })
      write({ jsonrpc: "2.0", id, method, params })
    })
  try {
    await rpc("initialize", {
      protocolVersion: "2025-06-18",
      capabilities: {},
      clientInfo: { name: "fake-vibe", version: "1" },
    })
    write({ jsonrpc: "2.0", method: "notifications/initialized" })
    const listed = await rpc("tools/list", {})
    if (!listed.tools?.some((tool: { name?: string }) => tool.name === "subagent")) {
      throw new Error("the bridge did not advertise subagent")
    }
    const calling = rpc("tools/call", { name: "subagent", arguments: input })
    onCall?.()
    return await calling
  } finally {
    child.kill()
  }
}

/** A Vibe tool call: identity lives in `toolCallId`, the internal name in `_meta.tool_name`; there is no top-level `name`. */
const toolCall = (status: string, extra: Record<string, unknown> = {}) => ({
  sessionUpdate: status === "pending" || status === "in_progress" ? "tool_call" : "tool_call_update",
  toolCallId: "call_1",
  title: "bash: cat a.txt",
  kind: "execute",
  status,
  rawInput: { command: "cat a.txt" },
  _meta: { tool_name: "bash", effect_kind: "shell" },
  ...extra,
})

/** Vibe's usage: `inputTokens` already counts `cachedReadTokens`, and `totalTokens == inputTokens + outputTokens`. */
const usage = () => ({ totalTokens: 105, inputTokens: 100, outputTokens: 5, cachedReadTokens: 50 })

function loopIntervalSeconds(value: unknown): number | undefined {
  if (typeof value !== "string") return undefined
  const match = /^(\d+)([smhd])$/.exec(value.toLowerCase())
  if (!match) return undefined
  const unit = { s: 1, m: 60, h: 3600, d: 86_400 }[match[2] as "s" | "m" | "h" | "d"]
  const seconds = Number(match[1]) * unit
  return seconds >= 30 && seconds <= 365 * 86_400 ? seconds : undefined
}

async function prompt(id: unknown, params: any) {
  const sessionId: string = params.sessionId
  const conversation = live.get(sessionId)
  if (!conversation) return fail(id, -32602, `Session not found: ${sessionId}`)
  if ((conversation as { running?: boolean }).running) return fail(id, -32603, "A turn is already running")
  const text: string = (params.prompt ?? []).map((block: any) => block.text ?? "").join("\n")
  const chunk = (value: string) => update(sessionId, { sessionUpdate: "agent_message_chunk", content: { type: "text", text: value } })
  if (text.trim().startsWith("/compact")) {
    if (control().failCompact) return fail(id, -31006, "Compaction failed")
    if (control().compactEmpty) {
      chunk("No conversation history to compact yet.")
      return reply(id, { stopReason: "end_turn", usage: usage() })
    }
    const summary = control().compactSummary ?? "Compacted summary of previous turns."
    update(sessionId, {
      sessionUpdate: "tool_call_update",
      toolCallId: "compact_1",
      status: "completed",
      title: "Compacted conversation history",
      content: [{ type: "content", content: { type: "text", text: summary } }],
    })
    return reply(id, { stopReason: "end_turn", usage: usage() })
  }
  if (text.trim() === "/reload") {
    chunk("Reloaded Vibe configuration and skills.")
    return reply(id, { stopReason: "end_turn", usage: usage() })
  }
  if (text.trim().startsWith("/mcp")) {
    chunk("MCP status: ok")
    return reply(id, { stopReason: "end_turn", usage: usage() })
  }
  const script = [...text.matchAll(/script:([a-z0-9_-]+)/g)].at(-1)?.[1] ?? "echo"
  if (script.startsWith("err-")) {
    const raw = script.slice(4)
    const code = Number(raw.startsWith("-") ? raw : `-${raw}`)
    return fail(id, code, `simulated rpc error ${code}`, control().errorData ?? null)
  }
  // A refusal that arrives before vibe has taken the message (no echo, nothing recorded).
  if (script === "reject") return fail(id, -32000, "not authenticated: please log in")
  conversation.prompts++
  disk[sessionId] = conversation
  save()
  update(sessionId, { sessionUpdate: "session_info_update", title: text.split("\n")[0]?.slice(0, 60) ?? "", updatedAt: new Date().toISOString() })
  update(sessionId, { sessionUpdate: "user_message_chunk", content: { type: "text", text }, messageId: crypto.randomUUID() })
  update(sessionId, {
    used: 100,
    size: control().contextSize ?? CONTEXT_WINDOW,
    sessionUpdate: "usage_update",
    _meta: { steps: 0, promptTokens: 100, completionTokens: 0, cachedTokens: 50, totalTokens: 100, tokensPerSecond: 0, lastTurnDuration: 0, lastTurnTotalTokens: 0 },
  })

  switch (script) {
    case "native-subagent":
    case "native-subagent-gated": {
      const gated = script === "native-subagent-gated"
      const bridgeId = `bridge_${conversation.prompts}`
      const input = { agent: "general", description: "Native child", prompt: "Do the child task" }
      chunk(gated ? "before " : "parent ")
      if (gated) update(sessionId, toolCall("in_progress"))
      update(sessionId, {
        sessionUpdate: "tool_call",
        toolCallId: bridgeId,
        title: "OpenCode subagent",
        kind: "execute",
        status: "in_progress",
        rawInput: input,
        _meta: { tool_name: "mcp_opencode_host.subagent" },
      })
      let markCalled: () => void = () => {}
      const called = new Promise<void>((resolve) => {
        markCalled = resolve
      })
      const calling = callNativeSubagent(sessionId, input, markCalled).then(
        (result) => ({ result }),
        (error) => ({ error }),
      )
      if (gated) {
        // Let the bridge park the MCP call while the earlier native Vibe tool is still open.
        await Promise.race([called, calling.then(() => undefined)])
        await sleep(50)
        update(
          sessionId,
          toolCall("completed", {
            rawOutput: { stdout: "native-ok\n", stderr: "", output: "native-ok\n", truncated: false },
          }),
        )
      }
      const outcome = await calling
      if ("error" in outcome) {
        const message = outcome.error instanceof Error ? outcome.error.message : String(outcome.error)
        update(sessionId, {
          sessionUpdate: "tool_call_update",
          toolCallId: bridgeId,
          status: "failed",
          rawOutput: { error: message },
          _meta: { tool_name: "mcp_opencode_host.subagent" },
        })
        chunk(`bridge-error:${message}`)
      } else {
        update(sessionId, {
          sessionUpdate: "tool_call_update",
          toolCallId: bridgeId,
          status: "completed",
          rawOutput: outcome.result,
          _meta: { tool_name: "mcp_opencode_host.subagent" },
        })
        const text = (outcome.result.content ?? []).map((item: { text?: string }) => item.text ?? "").join("\n")
        chunk(`native:${text}`)
      }
      return reply(id, { stopReason: "end_turn", usage: usage() })
    }
    case "config":
      chunk(`cfg:${conversation.model}/${conversation.level}`)
      return reply(id, { stopReason: "end_turn", usage: usage() })
    case "mixed":
      update(sessionId, { sessionUpdate: "agent_thought_chunk", content: { type: "text", text: "thinking" } })
      chunk("before ")
      update(sessionId, toolCall("in_progress"))
      update(sessionId, toolCall("pending"))
      update(sessionId, toolCall("in_progress"))
      update(sessionId, {
        ...toolCall("completed", {
          rawOutput: { stdout: "", stderr: "", output: "", truncated: false },
          content: [
            { type: "content", content: { type: "text", text: "hi\n" } },
            { type: "diff", path: "/C:/work/a.txt", newText: "hi\n" },
          ],
        }),
      })
      update(sessionId, toolCall("completed", { rawOutput: { stdout: "", stderr: "", output: "", truncated: false } }))
      chunk("after")
      return reply(id, { stopReason: "end_turn", usage: usage() })
    case "fail-tool":
      update(sessionId, toolCall("in_progress"))
      update(
        sessionId,
        toolCall("failed", {
          content: [{ type: "content", content: { type: "text", text: "boom" } }],
          rawOutput: { stdout: "", stderr: "boom\n", output: "", truncated: false },
        }),
      )
      chunk("failed")
      return reply(id, { stopReason: "end_turn", usage: usage() })
    case "permission": {
      const response = await request("session/request_permission", {
        sessionId,
        toolCall: { toolCallId: "call_1" },
        options: [
          { optionId: "allow_once", name: "Allow once", kind: "allow_once" },
          { optionId: "allow_always", name: "Allow for remainder of this session", kind: "allow_always" },
          { optionId: "allow_always_permanent", name: "Always allow", kind: "allow_always" },
          { optionId: "reject_once", name: "Deny", kind: "reject_once" },
        ],
      })
      chunk(`permission:${JSON.stringify(response.result?.outcome ?? response.error)}`)
      return reply(id, { stopReason: "end_turn", usage: usage() })
    }
    case "permission-outside": {
      const response = await request("session/request_permission", {
        sessionId,
        toolCall: { toolCallId: "call_outside_1" },
        options: [
          {
            optionId: "allow_once_outside_workspace",
            name: "Allow once (outside the workspace: /tmp/outside.txt)",
            kind: "allow_once",
          },
          { optionId: "reject_once", name: "Deny", kind: "reject_once" },
        ],
      })
      chunk(`permission:${JSON.stringify(response.result?.outcome ?? response.error)}`)
      return reply(id, { stopReason: "end_turn", usage: usage() })
    }
    case "permission-outside-metadata": {
      const meta = {
        required_permissions: [
          {
            scope: "outside_directory",
            invocation_pattern: "/tmp/outside.txt",
            session_pattern: "vibe-path:exact:/tmp/outside.txt",
            label: "outside workdir (/tmp/outside.txt)",
          },
        ],
      }
      const response = await request("session/request_permission", {
        sessionId,
        toolCall: { toolCallId: "call_outside_metadata_1" },
        options: [
          { optionId: "allow_once", name: "Allow once", kind: "allow_once" },
          {
            optionId: "allow_session_exact",
            name: "Allow exact path for this session",
            kind: "allow_always",
            _meta: meta,
          },
          {
            optionId: "allow_permanent_exact",
            name: "Always allow exact path",
            kind: "allow_always",
            _meta: meta,
          },
          { optionId: "reject_once", name: "Deny", kind: "reject_once" },
        ],
      })
      chunk(`permission:${JSON.stringify(response.result?.outcome ?? response.error)}`)
      return reply(id, { stopReason: "end_turn", usage: usage() })
    }
    case "permission-outside-command": {
      const command = "printf 'outside\\n' > /tmp/outside.txt"
      const meta = {
        required_permissions: [
          {
            scope: "command_pattern",
            invocation_pattern: command,
            session_pattern: command,
            label: "shell syntax requiring approval: redirection",
          },
        ],
      }
      const response = await request("session/request_permission", {
        sessionId,
        toolCall: { toolCallId: "call_outside_command_1" },
        options: [
          { optionId: "allow_once", name: "Allow once", kind: "allow_once" },
          {
            optionId: "allow_always",
            name: "Allow for remainder of this session (this exact command)",
            kind: "allow_always",
            _meta: meta,
          },
          {
            optionId: "allow_always_permanent",
            name: "Always allow (this exact command)",
            kind: "allow_always",
            _meta: meta,
          },
          { optionId: "reject_once", name: "Deny", kind: "reject_once" },
        ],
      })
      chunk(`permission:${JSON.stringify(response.result?.outcome ?? response.error)}`)
      return reply(id, { stopReason: "end_turn", usage: usage() })
    }
    case "unknown-request": {
      const response = await request("fs/read_text_file", { sessionId, path: "x" })
      chunk(`unknown:${response.error?.code}`)
      return reply(id, { stopReason: "end_turn", usage: usage() })
    }
    case "elicit-single": {
      const response = await request("elicitation/create", {
        sessionId,
        toolCallId: "call_elicit_1",
        mode: "form",
        message: "Pick a framework",
        requestedSchema: {
          description: "Framework Choice",
          required: ["framework"],
          properties: {
            framework: {
              type: "string",
              title: "Framework",
              description: "Which framework do you prefer?",
              oneOf: [
                { const: "bun", title: "Bun" },
                { const: "node", title: "Node.js" },
              ],
            },
          },
        },
      })
      chunk(`elicit:${JSON.stringify(response.result ?? response.error)}`)
      return reply(id, { stopReason: "end_turn", usage: usage() })
    }
    case "elicit-multi": {
      const response = await request("elicitation/create", {
        sessionId,
        toolCallId: "call_elicit_2",
        mode: "form",
        message: "Pick features",
        requestedSchema: {
          required: ["features"],
          properties: {
            features: {
              type: "array",
              title: "Features",
              items: {
                anyOf: [
                  { const: "lint", title: "Linter" },
                  { const: "test", title: "Tests" },
                ],
              },
            },
          },
        },
      })
      chunk(`elicit:${JSON.stringify(response.result ?? response.error)}`)
      return reply(id, { stopReason: "end_turn", usage: usage() })
    }
    case "retrying": {
      send({ jsonrpc: "2.0", method: "_session/retrying", params: { sessionId, category: "rate_limit", detail: "Retrying in 1s..." } })
      await sleep(15)
      chunk("recovered")
      return reply(id, { stopReason: "end_turn", usage: usage() })
    }
    case "notice":
      update(sessionId, { sessionUpdate: "notice", severity: "warning", title: "Heads up", description: "something happened" })
      chunk("noted")
      return reply(id, { stopReason: "end_turn", usage: usage() })
    case "delegate-io": {
      const writeRes = await request("fs/write_text_file", { sessionId, path: control().delegatePath ?? "/tmp/vibe-delegate-test.txt", content: "hello-line1\nhello-line2\nhello-line3\n" })
      const readRes = await request("fs/read_text_file", { sessionId, path: control().delegatePath ?? "/tmp/vibe-delegate-test.txt", line: 2, limit: 1 })
      const termCreate = await request("terminal/create", { sessionId, command: "echo", args: ["term-ok"], outputByteLimit: 1024 })
      const terminalId = termCreate.result?.terminalId
      const termWait = terminalId ? await request("terminal/wait_for_exit", { sessionId, terminalId }) : undefined
      const termOut = terminalId ? await request("terminal/output", { sessionId, terminalId }) : undefined
      if (terminalId) await request("terminal/release", { sessionId, terminalId })
      chunk(`io:${JSON.stringify({ write: writeRes.result ?? writeRes.error, read: readRes.result ?? readRes.error, termWait: termWait?.result, termOut: termOut?.result })}`)
      return reply(id, { stopReason: "end_turn", usage: usage() })
    }
    case "slow": {
      chunk("partial")
      let timer: ReturnType<typeof setTimeout> | undefined
      const cancelled = new Promise<void>((resolve) => cancels.set(sessionId, resolve))
      await Promise.race([
        cancelled,
        new Promise<void>((resolve) => {
          timer = setTimeout(resolve, 10_000)
        }),
      ])
      clearTimeout(timer)
      cancels.delete(sessionId)
      // Like vibe: a cancelled turn still reports the usage it had reached.
      return reply(id, { stopReason: "cancelled", usage: usage() })
    }
    case "hold":
      log({ event: "hold-start", sessionId, at: Date.now() })
      ;(conversation as { running?: boolean }).running = true
      await sleep(250)
      delete (conversation as { running?: boolean }).running
      log({ event: "hold-end", sessionId, at: Date.now() })
      chunk("held")
      return reply(id, { stopReason: "end_turn", usage: usage() })
    case "config-update": {
      // 3.2.2 pushes config_option_update when org config or the catalog changes.
      conversation.mode = "auto-approve"
      update(sessionId, { sessionUpdate: "config_option_update", configOptions: configOptions(conversation) })
      chunk(`mode:${conversation.mode}`)
      return reply(id, { stopReason: "end_turn", usage: usage() })
    }
    case "rpc-error":
      return fail(id, -32000, "not authenticated: please log in")
    case "error-after-chunk":
      chunk("started")
      return fail(id, -32000, "quota exceeded halfway")
    case "array-content":
      update(sessionId, { sessionUpdate: "agent_message_chunk", content: [{ type: "text", text: "ab" }, { type: "text", text: "cd" }] })
      return reply(id, { stopReason: "end_turn", usage: usage() })
    case "crash-noisy":
      process.stderr.write("E".repeat(1000) + "\nsecond line that must not be shown\n")
      await sleep(20)
      process.exit(3)
    // eslint-disable-next-line no-fallthrough
    case "crash":
      chunk("dying")
      await sleep(20)
      process.exit(1)
    // eslint-disable-next-line no-fallthrough
    case "plan":
      update(sessionId, {
        sessionUpdate: "plan",
        entries: [
          { content: "Read files", status: "in_progress", priority: "high" },
          { content: "Write tests", status: "pending", priority: "medium" },
        ],
      })
      chunk("planned")
      update(sessionId, {
        sessionUpdate: "plan",
        entries: [
          { content: "Read files", status: "completed", priority: "high" },
          { content: "Write tests", status: "completed", priority: "medium" },
        ],
      })
      return reply(id, { stopReason: "end_turn", usage: usage() })
    case "plan-dup":
      update(sessionId, {
        sessionUpdate: "plan",
        entries: [{ content: "Same step", status: "pending" }],
      })
      update(sessionId, {
        sessionUpdate: "plan",
        entries: [{ content: "Same step", status: "pending" }],
      })
      chunk("deduped")
      return reply(id, { stopReason: "end_turn", usage: usage() })
    case "plan-only":
      update(sessionId, {
        sessionUpdate: "plan",
        entries: [{ content: "Only plan", status: "in_progress" }],
      })
      return reply(id, { stopReason: "end_turn", usage: usage() })
    case "plan-mixed":
      update(sessionId, { sessionUpdate: "agent_thought_chunk", content: { type: "text", text: "planning" } })
      update(sessionId, {
        sessionUpdate: "plan",
        entries: [{ content: "Run command", status: "in_progress", priority: "high" }],
      })
      chunk("before ")
      update(sessionId, toolCall("in_progress"))
      update(sessionId, toolCall("completed", { rawOutput: { stdout: "ok\n", stderr: "", output: "ok\n", truncated: false } }))
      update(sessionId, {
        sessionUpdate: "plan",
        entries: [{ content: "Run command", status: "completed", priority: "high" }],
      })
      chunk("after")
      return reply(id, { stopReason: "end_turn", usage: usage() })
    case "usage-cached":
      chunk("cached")
      return reply(id, {
        stopReason: "end_turn",
        usage: { totalTokens: 150, inputTokens: 120, outputTokens: 30, cachedReadTokens: 80 },
      })
    case "max-tokens":
      chunk("cut")
      return reply(id, { stopReason: "max_tokens", usage: usage() })
    default:
      chunk(`ok-${conversation.prompts}`)
      return reply(id, { stopReason: "end_turn", usage: usage() })
  }
}

const sessions = () =>
  Object.entries(disk)
    .filter(([, conversation]) => conversation.prompts > 0)
    .map(([sessionId]) => ({ sessionId, cwd: CWD, title: "t", updatedAt: new Date().toISOString() }))

log({ event: "started", pid: process.pid })

createInterface({ input: process.stdin }).on("line", (line) => {
  if (!line.trim()) return
  const message = JSON.parse(line)
  log({ direction: "in", ...message })
  if (message.method === undefined) {
    waiters.get(message.id)?.(message)
    waiters.delete(message.id)
    return
  }
  const { id, method, params } = message
  if (Array.isArray(control().unsupportedMethods) && control().unsupportedMethods.includes(method)) {
    return fail(id, -32601, `Method not found: ${method}`)
  }
  switch (method) {
    case "initialize":
      if (control().hangInit) return
      return reply(id, {
        protocolVersion: 1,
        agentCapabilities: {
          loadSession: true,
          promptCapabilities: { image: true, audio: false, embeddedContext: true },
          sessionCapabilities: { list: {}, fork: {}, close: {} },
        },
        authMethods: [{ id: "browser-auth", name: "Sign in through Mistral AI Studio" }],
        agentInfo: { name: "@mistralai/mistral-vibe", title: "Mistral Vibe", version: "3.1.3" },
      })
    case "session/new": {
      const sessionId = crypto.randomUUID()
      const fresh = FRESH()
      live.set(sessionId, fresh)
      mcpServers.set(sessionId, params.mcpServers ?? [])
      return newSession(sessionId, fresh).then((setup) => reply(id, setup))
    }
    case "session/resume": {
      if (control().failResume) return fail(id, -32000, "resume exploded")
      if (control().resumeBusy)
        // The real vibe-acp message when another live process holds the conversation's lease (-31011).
        return fail(id, -31011, "This session is open in another Vibe window. Close it there, then try again.")
      if (control().resumeEnded) return fail(id, -31013, "Session ended")
      // A resumed conversation keeps its history but starts from the default model and thinking level.
      const previous = disk[params.sessionId]
      // Vibe knows only the conversations it still has on disk; 3.2.10 uses standard ACP -32002 for this.
      if (!previous) return fail(id, control().resumeNotFoundCode ?? -32602, `Session not found: ${params.sessionId}`)
      const currentCwd = control().resumeCwdMismatch
      if (typeof currentCwd === "string") {
        return fail(id, -32602, `Session ${params.sessionId} belongs to ${currentCwd}, not ${params.cwd}`)
      }
      const resumed = { ...FRESH(), prompts: previous.prompts }
      live.set(params.sessionId, resumed)
      mcpServers.set(params.sessionId, params.mcpServers ?? [])
      // 3.2.2 answers with the resumed modes/configOptions; 3.1.3 answered `{}` (emulated via legacyResume).
      if (control().legacyResume) return reply(id, {})
      return newSession(params.sessionId, resumed).then(({ modes, configOptions, _meta }) => reply(id, { modes, configOptions, _meta }))
    }
    case "session/list": {
      const c = control()
      if (c.failList) return fail(id, -32000, "list exploded")
      if (c.endlessPages) return reply(id, { sessions: [], nextCursor: String(Number(params.cursor ?? 0) + 1) })
      // Vibe filters by `cwd` and has no cursor: one call answers everything.
      const filtered = sessions().filter((session) => !params.cwd || session.cwd === params.cwd)
      return reply(id, { sessions: filtered })
    }
    case "session/set_config_option": {
      const c = live.get(params.sessionId)
      if (!c) return fail(id, -32602, "Session not found")
      if (params.configId === "model") {
        if (!BASE[params.value]) return fail(id, -32602, `Unknown model: ${params.value}. Available: ${Object.keys(BASE).join(", ")}`)
        c.model = params.value
        c.level = BASE[params.value]!.fallback
        // 3.2.x behavior (behind a flag): switching model resets the session mode.
        if (control().resetModeOnModelSwitch) c.mode = "ask"
      } else if (params.configId === "thinking") {
        if (!BASE[c.model]!.levels.includes(params.value))
          return fail(id, -32602, `Thinking level "${params.value}" is not offered for model "${BASE[c.model]!.name}"`)
        c.level = params.value      } else if (params.configId === "mode") {
        if (!MODES.some((mode) => mode.id === params.value)) return fail(id, -32602, `Invalid mode: ${params.value}`)
        c.mode = params.value
      } else return fail(id, -32602, `Unsupported config option ${params.configId}='${params.value}'`)
      return reply(id, { configOptions: configOptions(c) })
    }
    case "session/fork": {
      // 3.2.2 `session/fork`: a new conversation cloned from the parent's on-disk state.
      const parent = disk[params.sessionId] ?? live.get(params.sessionId)
      if (!parent) return fail(id, -32602, `Session not found: ${params.sessionId}`)
      const sessionId = crypto.randomUUID()
      const forked = { ...parent }
      live.set(sessionId, forked)
      mcpServers.set(sessionId, params.mcpServers ?? [])
      disk[sessionId] = forked
      save()
      return reply(id, { sessionId })
    }
    case "_session/set_title": {
      const c = live.get(params.sessionId) ?? disk[params.sessionId]
      if (!c) return fail(id, -32602, "Session not found")
      return reply(id, {})
    }
    case "_auth/status":
      return reply(id, { authenticated: control().authenticated ?? true, method: "browser-auth", domain: "console.mistral.ai" })
    case "authenticate": {
      if (params?.methodId === "browser-auth-delegated") {
        if (params.action === "start") {
          return reply(id, {
            _meta: {
              "browser-auth-delegated": {
                attemptId: "att_123",
                signInUrl: "https://auth.mistral.ai/login?attempt=att_123",
                expiresAt: new Date(Date.now() + 300_000).toISOString(),
              },
            },
          })
        }
        if (params.action === "complete") {
          if (control().failAuthComplete) return fail(id, -32000, "Authentication timed out")
          return reply(id, {})
        }
      }
      return reply(id, {})
    }
    case "_account/read":
      return reply(id, {
        plan: { name: "Mistral Vibe Pro", kind: "MISTRAL_CODE" },
        budget: { usage_percentage: 42, reset_at: "2026-12-31T00:00:00Z", payg_enabled: false },
        status: "active",
      })
    case "_identity/read":
      return reply(id, { email: "dev@example.com", name: "Dev User", organization: "Acme", workspace: "ws_1" })
    case "_trust/status": {
      const status = (disk[params?.sessionId] as any)?.trusted ?? "untrusted"
      return reply(id, {
        trust_status: status,
        details: status === "untrusted" ? { cwd: CWD, availableDecisions: ["trust_cwd", "decline"] } : null,
      })
    }
    case "_trust/decision": {
      const target = disk[params?.sessionId] as any
      if (!target) return fail(id, -32602, `Session not found: ${params?.sessionId}`)
      if (!["trust_repo", "trust_cwd", "decline"].includes(params?.decision)) {
        return fail(id, -32602, `Invalid workspace trust decision: ${params?.decision}`)
      }
      const status = params.decision === "decline" ? "untrusted" : "trusted"
      target.trusted = status
      save()
      return reply(id, {
        trust_status: status,
        details: status === "untrusted" ? { cwd: CWD, availableDecisions: ["trust_cwd", "decline"] } : null,
      })
    }
    case "_loops/list":
      return reply(id, { loops: (disk[params?.sessionId] as any)?.loops ?? [] })
    case "_loops/create": {
      const target = disk[params?.sessionId] as any
      if (!target) return fail(id, -32602, `Session not found: ${params?.sessionId}`)
      const intervalSeconds = loopIntervalSeconds(params?.interval)
      if (
        intervalSeconds === undefined ||
        typeof params?.prompt !== "string" ||
        !params.prompt.trim() ||
        params.prompt.startsWith("/")
      ) {
        return fail(id, -32602, "Invalid ACP loops request")
      }
      const loop = {
        id: `loop_${(target.loops?.length ?? 0) + 1}`,
        prompt: params.prompt,
        intervalSeconds,
        nextFireAt: Date.now() / 1000 + intervalSeconds,
      }
      target.loops = [...(target.loops ?? []), loop]
      save()
      return reply(id, { loop })
    }
    case "_loops/delete": {
      const target = disk[params?.sessionId] as any
      const loop = (target?.loops ?? []).find((entry: any) => entry.id === params?.loopId)
      if (!target || !loop) return fail(id, -32602, `Loop not found: ${params?.loopId}`)
      target.loops = target.loops.filter((entry: any) => entry.id !== params.loopId)
      save()
      return reply(id, { loop })
    }
    case "_loops/clear": {
      const target = disk[params?.sessionId] as any
      const count = target?.loops?.length ?? 0
      if (target) {
        target.loops = []
        save()
      }
      return reply(id, { count })
    }
    case "_logLevel/read":
      return reply(id, logLevelChain())
    case "_logLevel/write": {
      if (typeof params?.sessionId !== "string" || !params.sessionId) {
        return fail(id, -32602, "Invalid ACP log level write request: sessionId is required")
      }
      if (Object.hasOwn(params, "sessionOverride")) {
        const level = parseLogLevel(params.sessionOverride)
        if (level === undefined) return fail(id, -32602, "Invalid session log level")
        sessionLogLevel = level
      }
      if (Object.hasOwn(params, "configLevel")) {
        const level = parseLogLevel(params.configLevel)
        if (level === undefined) return fail(id, -32602, "Invalid config log level")
        configLogLevel = level
      }
      return reply(id, logLevelChain())
    }
    case "_rewind/to": {
      const c = live.get(params?.sessionId) ?? disk[params?.sessionId]
      if (!c) return fail(id, -32602, `Session not found: ${params?.sessionId}`)
      return reply(id, { rewound: true, restoreFiles: params?.restoreFiles })
    }
    case "logout":
      if (control().failLogout) return fail(id, -32000, "logout failed")
      return reply(id, {})
    case "session/delete": {
      const existed = live.delete(params.sessionId) || params.sessionId in disk
      delete disk[params.sessionId]
      save()
      return existed ? reply(id, {}) : fail(id, -32602, `Session not found: ${params.sessionId}`)
    }
    case "session/close":
      live.delete(params.sessionId)
      return reply(id, {})
    case "session/cancel":
      // A notification, not a request: no reply (real vibe answers -32601 when asked as a request).
      cancels.get(params.sessionId)?.()
      return
    case "$/cancel_request": {
      const targetSession = promptSessions.get(params?.requestId ?? params?.id)
      if (targetSession) cancels.get(targetSession)?.()
      return
    }
    case "session/prompt":
      promptSessions.set(id, params.sessionId)
      void prompt(id, params).finally(() => promptSessions.delete(id))
      return
    default:
      return fail(id, -32601, `Method not found: ${method}`)
  }
})
