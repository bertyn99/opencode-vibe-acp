import type { JSONValue, LanguageModelV3StreamPart, LanguageModelV3Usage } from "@ai-sdk/provider"
import { contentText } from "./acp/content"
import type { PlanUpdate, PromptResult, PromptUsage, SessionUpdate, ToolCallUpdate, UsageUpdate } from "./acp/types"
import { filePatch, filePatchDetails, type PatchRegion } from "./diff"
import {
  editErrorOutcome,
  editPresentationId,
  type EditPresentationOutcome,
  type EditPresentationRegistry,
} from "./edit-presentation"
import type { HostCall } from "./host-calls"
import { rawOutputExitCode } from "./exit-code"
import { PROVIDER_ID } from "./models"
import { canonical } from "./sync/canonical"
import { PLAN_CALL_PREFIX, toolInput, type ToolIdentity } from "./sync/fingerprint"

type Part = LanguageModelV3StreamPart
type Finish = Extract<Part, { type: "finish" }>

const MAX_STRING = 8_000

export interface ConverterOptions {
  /** Called with `usage_update.size`, the only place Vibe states the model's context window. */
  onContext?: (size: number) => void
  /** OpenCode session ID, set for primary requests only. Present only when set: helper turns keep the plain rendering. */
  sessionID?: string
  /** Installed by the plugin when OpenCode's edit executor is wrapped; undefined keeps the markdown fallback. */
  editPresentations?: EditPresentationRegistry
}

/** Turns Vibe's `session/update` notifications into AI SDK v3 stream parts. */
export class UpdateConverter {
  private seq = 0
  private text: string | undefined
  private reasoning: string | undefined
  private tools = new Map<string, { name: string; resulted: boolean; presentation?: string }>()
  private planInput: string | undefined

  constructor(private readonly options: ConverterOptions = {}) {}

  /**
   * Carries this converter's position into a continuation request. The continuation gets a new object so the
   * request that handed off can finish without mutating the state the new stream is using.
   */
  adopt(source: UpdateConverter): void {
    this.seq = source.seq
    this.text = source.text
    this.reasoning = source.reasoning
    this.tools = new Map([...source.tools].map(([id, call]) => [id, { ...call }]))
    this.planInput = source.planInput
  }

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

  /**
   * A call OpenCode must execute itself. Unlike Vibe's provider-executed tools, `providerExecuted` is deliberately
   * absent; the matching finish part uses `tool-calls`, and the native result arrives in a continuation request.
   */
  hostCall(call: HostCall): Part[] {
    const input = canonical(call.input ?? {})
    return [
      ...this.close(),
      { type: "tool-input-start", id: call.id, toolName: call.tool, dynamic: true },
      { type: "tool-input-delta", id: call.id, delta: input },
      { type: "tool-input-end", id: call.id },
      { type: "tool-call", toolCallId: call.id, toolName: call.tool, input, dynamic: true },
    ]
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
      const edit = editInput(update)
      const presentation = edit ? this.beginPresentation(update, edit) : undefined
      if (presentation && edit) {
        // An edit Vibe executed itself, mirrored as a marked LOCAL call named `edit`: OpenCode runs the
        // wrapped executor, which returns Vibe's diff as metadata.files (the native edit view) without
        // touching disk. `providerExecuted` is deliberately absent, as with host calls; no
        // provider-executed twin is emitted, and the terminal update below feeds the executor instead.
        known.presentation = presentation
        const input = canonical(edit)
        parts.push(
          { type: "tool-input-start", id: presentation, toolName: "edit", dynamic: true },
          { type: "tool-input-delta", id: presentation, delta: input },
          { type: "tool-input-end", id: presentation },
          { type: "tool-call", toolCallId: presentation, toolName: "edit", input, dynamic: true },
        )
      } else {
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
    }
    const status = update.status
    // Vibe repeats a finished call when it replays a transcript (session/load); one result per call is enough.
    if (!known.resulted && (status === "completed" || status === "failed")) {
      known.resulted = true
      if (known.presentation) {
        // The marked call's result is published by the wrapped executor, fed here; no provider-executed
        // result is emitted for a presented call.
        this.options.editPresentations?.resolve(known.presentation, presentationOutcome(update, status))
      } else {
        const exitCode = rawOutputExitCode(update.rawOutput)
        parts.push({
          type: "tool-result",
          toolCallId: update.toolCallId,
          toolName: known.name,
          result: toolResult(update),
          isError: status === "failed" ? true : undefined,
          ...(exitCode === undefined ? {} : { providerMetadata: { [PROVIDER_ID]: { exitCode } } }),
          dynamic: true,
        })
      }
    }
    return parts
  }

  /**
   * Marks an edit Vibe executes itself as a native presentation call. Returns the marked call id when the
   * registry accepted it; undefined keeps the plain provider-executed rendering (flag off, helper turn, not
   * an edit, or the executor wrap never applied — `create` fails closed in that last case).
   */
  private beginPresentation(update: ToolCallUpdate, input: EditInput): string | undefined {
    const registry = this.options.editPresentations
    const sessionID = this.options.sessionID
    if (!registry || !sessionID || !update.toolCallId) return undefined
    const id = editPresentationId(sessionID, update.toolCallId)
    return registry.create(id, sessionID) ? id : undefined
  }
}

/**
 * The marked call's input, in the native edit tool's schema shape (`{ path, oldString, newString, replaceAll? }`)
 * so the host's input validation accepts it before the wrapped executor runs.
 */
interface EditInput {
  path: string
  oldString: string
  newString: string
  replaceAll?: boolean
}

/**
 * The native edit input for a Vibe edit call, or undefined when the call keeps the plain provider-executed
 * rendering: not an edit, a write, or a batch edit (one marked call cannot honestly represent several
 * replacements). Vibe reports the input snake_case (older vibe-acp) or camelCase (current by-alias dumps);
 * both spellings are read. The path is normalized like the patches the markdown rendering builds.
 */
function editInput(update: ToolCallUpdate): EditInput | undefined {
  const base = toolBase(update._meta?.tool_name ?? update.kind)
  if (base !== "edit" && base !== "file_system_edit" && update._meta?.effect_kind !== "file_edit") return undefined
  const raw = update.rawInput
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return undefined
  const input = raw as Record<string, unknown>
  if (Array.isArray(input.changes)) return undefined
  const path = textField(input, "file_path", "filePath")
  const oldString = textField(input, "old_string", "oldString")
  const newString = textField(input, "new_string", "newString")
  if (path === undefined || oldString === undefined || newString === undefined) return undefined
  const replaceAll = boolField(input, "replace_all", "replaceAll")
  return { path: normalizePath(path), oldString, newString, ...(replaceAll === true ? { replaceAll: true } : {}) }
}

/** The first string field among the spellings, or undefined. */
function textField(input: Record<string, unknown>, ...names: string[]): string | undefined {
  for (const name of names) {
    const value = input[name]
    if (typeof value === "string") return value
  }
  return undefined
}

/** The first boolean field among the spellings, or undefined. */
function boolField(input: Record<string, unknown>, ...names: string[]): boolean | undefined {
  for (const name of names) {
    const value = input[name]
    if (typeof value === "boolean") return value
  }
  return undefined
}

/**
 * The terminal outcome a marked call's wrapped executor returns: Vibe's diff as `metadata.files` (what the
 * native edit view renders), or an error outcome when the edit failed or reported no diff to show.
 */
function presentationOutcome(update: ToolCallUpdate, status: string): EditPresentationOutcome {
  if (status === "failed") return editErrorOutcome(resultText(update).trim() || "Vibe reported the edit as failed")
  const regions = new Map<string, PatchRegion[]>()
  for (const item of resultItems(update)) {
    if (item.kind !== "diff" || !item.path) continue
    const list = regions.get(item.path) ?? []
    list.push({
      oldText: item.oldText,
      newText: item.newText,
      oldStart: item.start?.startLine,
      newStart: item.start?.newStartLine,
    })
    regions.set(item.path, list)
  }
  const files = [...regions].flatMap(([path, list]) => {
    const details = filePatchDetails(normalizePath(path), list)
    return details ? [details] : []
  })
  if (files.length === 0) return editErrorOutcome("Vibe completed the edit but reported no diff to show")
  const replacements = [...regions.values()].reduce((count, list) => count + list.length, 0)
  return {
    output: `Edited ${files[0]!.file} (${replacements} replacement${replacements === 1 ? "" : "s"})`,
    files,
  }
}

const STOP_REASONS: Record<string, Finish["finishReason"]["unified"]> = {
  end_turn: "stop",
  max_tokens: "length",
  max_turn_requests: "length",
  refusal: "content-filter",
  error: "error",
  "tool-calls": "tool-calls",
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
 * Identity of the marked local call when this update will be presented as a native edit. The session fingerprint
 * must use this same identity on the Vibe side and in OpenCode's echoed history; the local result remains transport.
 */
export function presentationIdentity(
  update: ToolCallUpdate,
  sessionID: string | undefined,
  registry: EditPresentationRegistry | undefined,
): ToolIdentity | undefined {
  if (!sessionID || !registry?.enabled || !update.toolCallId) return undefined
  const edit = editInput(update)
  if (!edit) return undefined
  return { id: editPresentationId(sessionID, update.toolCallId), name: "edit", input: canonical(edit) }
}

/**
 * The input OpenCode stores and shows for a call: Vibe's own, but with the fields the matching timeline view reads
 * under another name. The file views read the file from `path`, the subagent row titles itself from `agent` and
 * `description` (Vibe's spawn calls them `name` and `message`/`task`/`prompt`), and the skill view reads `id` —
 * a faithful input would render as an unnamed row.
 */
function streamInput(update: ToolCallUpdate): string {
  const raw = update.rawInput
  const base = toolBase(update.name ?? update._meta?.tool_name ?? update.kind)
  if (!raw || typeof raw !== "object" || Array.isArray(raw)) return canonical(toolInput(raw))
  const input: Record<string, unknown> = { ...(raw as Record<string, unknown>) }
  if (input.path === undefined) {
    if (typeof input.file_path === "string") input.path = input.file_path
    else if (typeof input.filePath === "string") input.path = input.filePath
  }
  if (base === "agents_spawn") {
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
/**
 * The base name lookups and the `vibe_` prefix use. Vibe reports group tools qualified — `vibe.todo`,
 * `agents.spawn`, `mcp_jdc_cms.get_recipe`, sometimes underscore-spelled — and built-ins bare (`bash`).
 * Strip our own namespace so the prefix below never doubles it, and unify `.`/`_` so one NATIVE_NAMES
 * entry catches both spellings.
 */
function toolBase(raw: string | null | undefined): string {
  return (raw ?? "tool").replace(/^(?:vibe[._])+/, "").replace(/\./g, "_") || "tool"
}

export function toolName(update: ToolCallUpdate) {
  const base = toolBase(update._meta?.tool_name ?? update.kind)
  const name = NATIVE_NAMES[base] ?? `vibe_${base.replace(/[^a-zA-Z0-9_-]/g, "_")}`
  // A child session's call, projected into the parent stream, carries the child's title so its rows
  // stay attributable in the timeline. OpenCode picks a view by exact name, so these render generic.
  const child = update._meta?.child_title?.trim().slice(0, 40).replace(/[^a-zA-Z0-9_-]+/g, "_")
  return child ? `${child}_${name}` : name
}

/**
 * OpenCode's timeline picks a tool view by exact tool name and falls back to plain text for any name it does not
 * know, so every Vibe tool whose view works from the input we can alias is streamed under that view's name
 * (`bash` also works: OpenCode aliases it to `shell` itself). Only views we can feed are named: without
 * `metadata.files` — which Vibe's provider-executed tools can never supply — the `edit` view hides the body, and
 * the search views never show output, so those keep the `vibe_` prefix and render as text with their results in it.
 * Keys are the normalized base from `toolBase` (dots unified to underscores).
 */
const NATIVE_NAMES: Record<string, string> = {
  bash: "bash",
  read_file: "read",
  write_file: "write",
  skill: "skill",
  agents_spawn: "subagent",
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

/** One content item of a tool result, in order: a text chunk or a changed region with its occurrence lines. */
type ResultItem =
  | { kind: "text"; text: string }
  | { kind: "diff"; path?: string; oldText?: string | null; newText?: string | null; start?: { startLine?: number; newStartLine?: number } }

/**
 * The call's content items in order. `rawOutput.occurrences[i]` is the i-th changed region: the 1-based line it
 * started on before and after the edit, so each diff item carries its occurrence by position.
 */
function resultItems(update: ToolCallUpdate): ResultItem[] {
  const starts = lineStarts(update.rawOutput)
  let region = 0
  const items: ResultItem[] = []
  for (const item of update.content ?? []) {
    if (item.type === "content") {
      const inner = (item as { content?: { text?: string } }).content
      if (inner?.text) items.push({ kind: "text", text: inner.text })
    } else if (item.type === "diff") {
      const diff = item as { path?: string; newText?: string | null; oldText?: string | null }
      items.push({ kind: "diff", path: diff.path, oldText: diff.oldText, newText: diff.newText, start: starts[region++] })
    }
  }
  return items
}

/** What the call printed: its content chunks and edit patches, else the raw output a shell left behind, else the title. */
function resultText(update: ToolCallUpdate) {
  const text: string[] = []
  for (const item of resultItems(update)) {
    if (item.kind === "text") text.push(item.text)
    else if (item.path) {
      const patch = filePatch(normalizePath(item.path), item.oldText, item.newText, item.start?.startLine, item.start?.newStartLine)
      if (patch) text.push(patch.trimEnd())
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
