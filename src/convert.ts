import type { JSONValue, LanguageModelV3StreamPart, LanguageModelV3Usage } from "@ai-sdk/provider"
import { contentText } from "./acp/content"
import type { PlanUpdate, PromptResult, PromptUsage, SessionUpdate, ToolCallUpdate, UsageUpdate } from "./acp/types"
import { filePatch } from "./diff"
import { canonical } from "./sync/canonical"
import { PLAN_CALL_PREFIX, toolInput, type ToolIdentity } from "./sync/fingerprint"

type Part = LanguageModelV3StreamPart
type Finish = Extract<Part, { type: "finish" }>

const MAX_STRING = 8_000

export interface ConverterOptions {
  /** Called with `usage_update.size`, the only place Vibe states the model's context window. */
  onContext?: (size: number) => void
}

/** Turns Vibe's `session/update` notifications into AI SDK v3 stream parts. */
export class UpdateConverter {
  private seq = 0
  private text: string | undefined
  private reasoning: string | undefined
  private tools = new Map<string, { name: string; resulted: boolean }>()
  private planInput: string | undefined

  constructor(private readonly options: ConverterOptions = {}) {}

  /** Parts produced by one update. Unknown or noisy updates produce none. */
  push(update: SessionUpdate): Part[] {
    switch (update.sessionUpdate) {
      case "agent_message_chunk":
        return this.chunk("text", contentText((update as { content?: unknown }).content))
      case "agent_thought_chunk":
        return this.chunk("reasoning", contentText((update as { content?: unknown }).content))
      case "tool_call":
      case "tool_call_update":
        return this.tool(update as ToolCallUpdate)
      case "plan":
        return this.plan(update as PlanUpdate)
      case "usage_update": {
        const size = (update as UsageUpdate).size
        if (typeof size === "number" && Number.isFinite(size) && size > 0) this.options.onContext?.(size)
        return []
      }
      default:
        // user_message_chunk (echo), session_info_update, available_commands_update, ...
        return []
    }
  }

  /** Closes anything still open. Call before `finish`. */
  close(): Part[] {
    return [...this.endText(), ...this.endReasoning()]
  }

  private chunk(kind: "text" | "reasoning", delta: string | undefined): Part[] {
    if (!delta) return []
    const parts: Part[] = kind === "text" ? this.endReasoning() : this.endText()
    const open = kind === "text" ? this.text : this.reasoning
    if (open === undefined) {
      const id = `${kind}-${this.seq++}`
      if (kind === "text") this.text = id
      else this.reasoning = id
      parts.push({ type: `${kind}-start`, id })
      parts.push({ type: `${kind}-delta`, id, delta })
      return parts
    }
    parts.push({ type: `${kind}-delta`, id: open, delta })
    return parts
  }

  private endText(): Part[] {
    if (this.text === undefined) return []
    const id = this.text
    this.text = undefined
    return [{ type: "text-end", id }]
  }

  private endReasoning(): Part[] {
    if (this.reasoning === undefined) return []
    const id = this.reasoning
    this.reasoning = undefined
    return [{ type: "reasoning-end", id }]
  }

  /**
   * `session_update: "plan"` carries Vibe's whole todo list, re-sent in full on every change. OpenCode's
   * timeline renders todos from the last completed `todowrite` tool call, by that exact name (when the
   * experimental `todo` flag opts in to rendering), so each changed plan becomes a synthetic
   * provider-executed `todowrite` call that is already done.
   */
  private plan(update: PlanUpdate): Part[] {
    const todos = (update.entries ?? []).flatMap((entry, index) => {
      if (!entry.content) return []
      return [
        {
          id: `${PLAN_CALL_PREFIX}${index}`,
          content: entry.content,
          status: entry.status === "in_progress" || entry.status === "completed" ? entry.status : "pending",
          ...(entry.priority === "low" || entry.priority === "medium" || entry.priority === "high"
            ? { priority: entry.priority }
            : {}),
        },
      ]
    })
    const input = JSON.stringify({ todos })
    // Vibe re-sends the plan on every change, touched or not; only a changed list deserves a new call.
    if (input === this.planInput) return []
    this.planInput = input
    const id = `${PLAN_CALL_PREFIX}${this.seq++}`
    return [
      ...this.close(),
      { type: "tool-input-start", id, toolName: "todowrite", providerExecuted: true, dynamic: true },
      { type: "tool-input-delta", id, delta: input },
      { type: "tool-input-end", id },
      { type: "tool-call", toolCallId: id, toolName: "todowrite", input, providerExecuted: true, dynamic: true },
      { type: "tool-result", toolCallId: id, toolName: "todowrite", result: { todos }, dynamic: true },
    ]
  }

  private tool(update: ToolCallUpdate): Part[] {
    if (!update.toolCallId) return []
    const parts: Part[] = []
    let known = this.tools.get(update.toolCallId)
    if (!known) {
      // Text and thoughts before the call are finished; later text starts a new block.
      parts.push(...this.close())
      const name = toolName(update)
      known = { name, resulted: false }
      this.tools.set(update.toolCallId, known)
      // The same input the timeline view for this tool reads under other names; a faithful copy of
      // Vibe's input would render the row unnamed (see `streamInput`).
      const input = streamInput(update)
      parts.push(
        { type: "tool-input-start", id: update.toolCallId, toolName: name, providerExecuted: true, dynamic: true },
        { type: "tool-input-delta", id: update.toolCallId, delta: input },
        { type: "tool-input-end", id: update.toolCallId },
        { type: "tool-call", toolCallId: update.toolCallId, toolName: name, input, providerExecuted: true, dynamic: true },
      )
    }
    const status = update.status
    // Vibe repeats a finished call when it replays a transcript (session/load); one result per call is enough.
    if (!known.resulted && (status === "completed" || status === "failed")) {
      known.resulted = true
      parts.push({
        type: "tool-result",
        toolCallId: update.toolCallId,
        toolName: known.name,
        result: toolResult(update),
        isError: status === "failed" ? true : undefined,
        dynamic: true,
      })
    }
    return parts
  }
}

const STOP_REASONS: Record<string, Finish["finishReason"]["unified"]> = {
  end_turn: "stop",
  max_tokens: "length",
  max_turn_requests: "length",
  refusal: "content-filter",
  error: "error",
}

export function finishPart(result: PromptResult, metadata?: Record<string, string>): Finish {
  return {
    type: "finish",
    usage: mapUsage(result.usage),
    finishReason: { unified: STOP_REASONS[result.stopReason] ?? "other", raw: result.stopReason },
    ...(metadata ? { providerMetadata: { vibe: metadata } } : {}),
  }
}

/**
 * Vibe reports `inputTokens` *including* `cachedReadTokens` (they are a subset, not an extra), and
 * `totalTokens == inputTokens + outputTokens`. Adding the cache reads on top of `inputTokens` — which the agy
 * dialect allowed — would double-count them, so the cache-free part is derived by subtracting.
 * Vibe has no cache-write and no separate thought counter.
 */
export function mapUsage(usage: PromptUsage | undefined): LanguageModelV3Usage {
  const input = usage?.inputTokens
  const cacheRead = usage?.cachedReadTokens
  const output = usage?.outputTokens
  // Fields Vibe did not report stay undefined; zero would claim a measurement that never happened.
  return {
    inputTokens: {
      total: input,
      noCache: input === undefined ? undefined : Math.max(0, input - (cacheRead ?? 0)),
      cacheRead: input === undefined && cacheRead === undefined ? undefined : (cacheRead ?? 0),
      cacheWrite: undefined,
    },
    outputTokens: {
      total: output,
      text: output,
      reasoning: undefined,
    },
  }
}

/** Identity of a tool call as it is streamed to OpenCode, for matching OpenCode's echo of it later. */
export function toolIdentity(update: ToolCallUpdate): ToolIdentity {
  return { id: update.toolCallId, name: toolName(update), input: streamInput(update) }
}

/**
 * The input OpenCode stores and shows for a call: Vibe's own, but with the fields the matching timeline view reads
 * under another name. The file views read the file from `path`, the subagent row titles itself from `agent` and
 * `description` (Vibe's spawn calls them `name` and `message`/`task`/`prompt`), and the skill view reads `id` —
 * a faithful input would render as an unnamed row.
 */
function streamInput(update: ToolCallUpdate): string {
  const raw = update.rawInput
  const base = update.name ?? update._meta?.tool_name ?? update.kind
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return canonical(toolInput(raw))
  const input: Record<string, unknown> = { ...(raw as Record<string, unknown>) }
  if (input.path === undefined) {
    if (typeof input.file_path === "string") input.path = input.file_path
    else if (typeof input.filePath === "string") input.path = input.filePath
  }
  if (base === "agents.spawn") {
    if (input.agent === undefined && typeof input.name === "string") input.agent = input.name
    if (input.description === undefined) {
      const message =
        typeof input.message === "string" ? input.message : typeof input.task === "string" ? input.task : typeof input.prompt === "string" ? input.prompt : undefined
      const firstLine = message?.split("\n")[0]?.trim()
      if (firstLine) input.description = firstLine.slice(0, 120)
    }
  }
  if (base === "skill" && input.id === undefined && typeof input.name === "string") input.id = input.name
  return canonical(input)
}

/**
 * Vibe names its tools only in `_meta.tool_name` (`bash`, `write_file`, ...) and otherwise describes the tool
 * through `kind` (`execute`, `edit`, ...). Without the `_meta` fallback every call would collapse into one name.
 */
export function toolName(update: ToolCallUpdate) {
  const base = update._meta?.tool_name ?? update.kind ?? "tool"
  return NATIVE_NAMES[base] ?? `vibe_${base.replace(/[^a-zA-Z0-9_-]/g, "_")}`
}

/**
 * OpenCode's timeline picks a tool view by exact tool name and falls back to plain text for any name it does not
 * know, so every Vibe tool whose view works from the input we can alias is streamed under that view's name
 * (`bash` also works: OpenCode aliases it to `shell` itself). Only views we can feed are named: without
 * `metadata.files` — which Vibe's provider-executed tools can never supply — the `edit` view hides the body, and
 * the search views never show output, so those keep the `vibe_` prefix and render as text with their results in it.
 */
const NATIVE_NAMES: Record<string, string> = {
  bash: "bash",
  read_file: "read",
  write_file: "write",
  skill: "skill",
  "agents.spawn": "subagent",
}

/** `/C:/Users/me/x` (URI-style path) becomes `C:\Users\me\x`. */
export function normalizePath(path: string) {
  const match = /^\/([A-Za-z]:)[\\/](.*)$/.exec(path)
  return match ? `${match[1]}\\${match[2]!.replace(/\//g, "\\")}` : path
}

/**
 * A tool result as OpenCode stores it: text, not an envelope. A `{type: "json", value}` result would be kept whole
 * and its `text` shown escaped inside the JSON, so the body OpenCode renders is written as text here.
 */
function toolResult(update: ToolCallUpdate): NonNullable<JSONValue> {
  return { type: "text", value: truncateText(resultText(update)) as string }
}

/** What the call printed: its content chunks and edit patches, else the raw output a shell left behind, else the title. */
function resultText(update: ToolCallUpdate) {
  const text: string[] = []
  // `rawOutput.occurrences[i]` is the i-th changed region: the 1-based line it started on before and after the edit.
  const starts = lineStarts(update.rawOutput)
  let region = 0
  for (const item of update.content ?? []) {
    if (item.type === "content") {
      const inner = (item as { content?: { text?: string } }).content
      if (inner?.text) text.push(inner.text)
    } else if (item.type === "diff") {
      const diff = item as { path?: string; newText?: string | null; oldText?: string | null }
      const start = starts[region++]
      if (diff.path) {
        const patch = filePatch(normalizePath(diff.path), diff.oldText, diff.newText, start?.startLine, start?.newStartLine)
        if (patch) text.push(patch.trimEnd())
      }
    }
  }
  if (text.length) return text.join("\n")
  // A failure usually has no content of its own: what Vibe reports is the error object, and it is all there is.
  if (update.status === "failed" && update.rawOutput !== undefined) return JSON.stringify(update.rawOutput)
  const raw = update.rawOutput
  if (raw && typeof raw === "object" && !Array.isArray(raw))
    for (const key of ["output", "stdout", "stderr"]) {
      const value = (raw as Record<string, unknown>)[key]
      if (typeof value === "string" && value) return value
    }
  return update.title?.replace(/(^|\s)\/([A-Za-z]:[\\/])/g, "$1$2") ?? ""
}

/** `rawOutput.occurrences[i]` is the i-th changed region: the 1-based line it started on before and after the edit. */
function lineStarts(raw: unknown) {
  const occurrences =
    raw && typeof raw === "object" && !Array.isArray(raw) ? (raw as { occurrences?: unknown }).occurrences : undefined
  if (!Array.isArray(occurrences)) return []
  return occurrences.map((entry) => {
    const value = entry && typeof entry === "object" ? (entry as Record<string, unknown>) : {}
    return { startLine: lineNumber(value.startLine), newStartLine: lineNumber(value.newStartLine) }
  })
}

const lineNumber = (value: unknown) => (typeof value === "number" && Number.isInteger(value) && value > 0 ? value : undefined)

const truncateText = (text: string) =>
  text.length > MAX_STRING ? `${text.slice(0, MAX_STRING)}… [truncated ${text.length - MAX_STRING} chars]` : text
