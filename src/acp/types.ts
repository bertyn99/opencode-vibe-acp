// Minimal subset of the Agent Client Protocol (https://agentclientprotocol.com) as spoken by `vibe-acp` 3.1.3.
// Only fields this plugin reads are typed; everything else stays `unknown` and is ignored.

import { Schema } from "effect"
import type { ExitCodeFields } from "../exit-code"

export type JsonObject = Record<string, unknown>

export type ContentBlock =
  | { type: "text"; text: string }
  | { type: "image"; data: string; mimeType: string }
  /** Inline audio (ACP `AudioContent`, sent when the agent advertises `promptCapabilities.audio`). */
  | { type: "audio"; data: string; mimeType: string }
  /** Inlined file content (vibe-acp 3.2.2 `prompt_capabilities.embedded_context`): UTF-8 text or a base64 blob. */
  | { type: "resource"; resource: { uri: string; mimeType?: string; text: string } | { uri: string; mimeType?: string; blob: string } }
  /** A file reference vibe resolves itself (URL). */
  | { type: "resource_link"; uri: string; name: string; mimeType?: string }

export type StopReason = "end_turn" | "max_tokens" | "max_turn_requests" | "refusal" | "cancelled" | (string & {})

/**
 * `session/prompt` usage. `inputTokens` already counts `cachedReadTokens` (they are a subset, not an extra), and
 * `totalTokens` is `inputTokens + outputTokens`. Vibe has no cache-write and no separate thought counter; those
 * fields are only tolerated for compatibility with content produced by the agy dialect and are ignored.
 */
export interface PromptUsage {
  inputTokens?: number
  outputTokens?: number
  cachedReadTokens?: number
  cachedWriteTokens?: number
  thoughtTokens?: number
  totalTokens?: number
}

export interface PromptResult {
  stopReason: StopReason
  usage?: PromptUsage
}

export interface ModelInfo {
  modelId: string
  name: string
}

/** One entry of `configOptions` (`model`, `thinking`, `mode`). Only flat select lists are understood. */
export interface ConfigOption {
  id: string
  name?: string
  category?: string
  currentValue?: string
  options?: { value: string; name?: string; description?: string; _meta?: { thinking_levels?: string[] } }[]
}

/** What `session/new` answers. Vibe also adds `_meta.workspace_trust`, which this plugin does not read. */
export interface SessionSetup {
  sessionId: string
  modes?: { currentModeId?: string; availableModes?: { id: string; name?: string }[] }
  configOptions?: ConfigOption[]
}

/** HTTP MCP server handed to `session/new` / `session/resume` (ACP `Mcp.HttpConfig`; vibe-acp 3.2+). */
export interface AcpHttpMcpServer {
  type: "http"
  name: string
  url: string
  headers: { name: string; value: string }[]
}

/** Local stdio MCP server handed to `session/new` / `session/resume` (ACP `Mcp.StdioConfig`; vibe-acp 3.2+). */
export interface AcpStdioMcpServer {
  name: string
  command: string
  args: string[]
  env: { name: string; value: string }[]
}

export type AcpMcpServer = AcpHttpMcpServer | AcpStdioMcpServer

export type ToolStatus = "pending" | "in_progress" | "completed" | "failed" | (string & {})

export type ToolContent =
  | { type: "diff"; path?: string; newText?: string; oldText?: string | null }
  | { type: "content"; content?: { type?: string; text?: string } }
  | { type: string }

/** Vibe extension on a tool call: the internal tool name and what kind of effect it has. */
export interface ToolMeta {
  tool_name?: string
  effect_kind?: string
  /** Set by the client when a child session's call is projected into the parent stream (ACP subagents RFD). */
  child_title?: string
}

/** `rawOutput` of an `execute` tool call. `output` is the untruncated form Vibe keeps alongside the clamped streams. */
export interface ToolRawOutput extends ExitCodeFields {
  stdout?: string
  stderr?: string
  output?: string
  truncated?: boolean
  /** Current vibe-acp nests the captured shell result here; older transports put these fields at the top level. */
  structured_content?: ExitCodeFields
  structuredContent?: ExitCodeFields
}

/**
 * `tool_call` and `tool_call_update` share a shape. Vibe only sends `toolCallId`, `title`, `kind`, `status`,
 * `rawInput`, `rawOutput`, `content`, `_meta` — there is no top-level name, args or locations on every update.
 */
export interface ToolCallUpdate {
  sessionUpdate: "tool_call" | "tool_call_update"
  toolCallId: string
  /** ACP v1 top-level programmatic tool name; vibe usually fills only the `_meta.tool_name` extension. */
  name?: string | null
  status?: ToolStatus
  kind?: string
  title?: string
  locations?: { path?: string }[]
  rawInput?: unknown
  rawOutput?: unknown
  content?: ToolContent[]
  _meta?: ToolMeta
}

export interface TextChunkUpdate {
  sessionUpdate: "agent_message_chunk" | "agent_thought_chunk" | "user_message_chunk"
  content?: { type?: string; text?: string }
}

/** The only place Vibe states the model's context window: `usage_update.size`. */
export interface UsageUpdate {
  sessionUpdate: "usage_update"
  used?: number
  size?: number
}

/** vibe-acp 3.2.2 pushes this when org config or the model catalog changes. */
export interface ConfigOptionUpdate {
  sessionUpdate: "config_option_update"
  configOptions?: ConfigOption[]
}

/**
 * `session_update: "plan"`: Vibe's whole todo list, re-sent in full on every change (no per-entry updates).
 * vibe-acp 3.2.2 already filters `cancelled` entries out and clamps unknown statuses to `pending`.
 */
export interface PlanEntry {
  content?: string
  status?: "pending" | "in_progress" | "completed" | (string & {})
  priority?: "low" | "medium" | "high" | (string & {})
}

export interface PlanUpdate {
  sessionUpdate: "plan"
  entries?: PlanEntry[]
  _meta?: { effect_entry_id?: string }
}

export interface AvailableCommand {
  name: string
  description?: string
  input?: { hint?: string } | null
}

export interface AvailableCommandsUpdate {
  sessionUpdate: "available_commands_update"
  availableCommands?: AvailableCommand[]
}

/** `session_update: "session_info_update"`: agent-reported session metadata (title, updatedAt). */
export interface SessionInfoUpdate {
  sessionUpdate: "session_info_update"
  title?: string | null
  updatedAt?: string | null
}

/** `session_update: "notice"`: fire-and-forget user-facing message (only sent when we advertise `session.notices`). */
export interface NoticeUpdate {
  sessionUpdate: "notice"
  severity?: "info" | "warning" | "error" | (string & {})
  title?: string
  description?: string | null
}

/** `session_update: "subagent_update"`: lifecycle of a child session (sent when we advertise `subagents`). */
export interface SubagentUpdate {
  sessionUpdate: "subagent_update"
  sessionId?: string
  title?: string | null
  description?: string | null
  state?: { update?: SessionUpdate } | null
  cwd?: string | null
}

/** Any other `session/update` (mode...). */
export interface OtherUpdate {
  sessionUpdate: string
}

export type SessionUpdate =
  | ToolCallUpdate
  | TextChunkUpdate
  | UsageUpdate
  | ConfigOptionUpdate
  | PlanUpdate
  | AvailableCommandsUpdate
  | SessionInfoUpdate
  | NoticeUpdate
  | SubagentUpdate
  | OtherUpdate

export interface ClientCapabilities {
  fs?: { readTextFile?: boolean; writeTextFile?: boolean }
  terminal?: boolean
  session?: {
    /** Advertise `{}` to receive live user-facing `notice` session updates. */
    notices?: Record<string, never>
    [key: string]: unknown
  }
  /** Advertise `{}` so the agent may announce child sessions (`subagent_update`, session references in tool calls). */
  subagents?: Record<string, never>
  elicitation?: { form?: Record<string, never>; url?: Record<string, never> }
  _meta?: {
    "browser-auth-delegated"?: boolean
    "terminal-auth"?: boolean
    [key: string]: unknown
  }
}

/** `sessionCapabilities` subset of the agent's `initialize` response (ACP v1 `AgentCapabilities`). */
export interface AgentSessionCapabilities {
  list?: Record<string, never>
  delete?: Record<string, never>
  close?: Record<string, never>
  resume?: Record<string, never>
  title?: Record<string, never>
  options?: Record<string, never>
  additionalDirectories?: Record<string, never>
  systemPrompt?: Record<string, never>
  notices?: Record<string, never>
  [key: string]: unknown
}

export interface AgentCapabilities {
  loadSession?: boolean
  promptCapabilities?: { image?: boolean; audio?: boolean; embeddedContext?: boolean }
  mcpCapabilities?: { http?: boolean; sse?: boolean }
  sessionCapabilities?: AgentSessionCapabilities
  auth?: unknown
  _meta?: Record<string, unknown>
}

/** One entry of `session/list`. */
export interface SessionInfo {
  sessionId: string
  cwd: string
  additionalDirectories?: string[]
  title?: string | null
  updatedAt?: string | null
}

export interface SessionListResult {
  sessions?: SessionInfo[]
  nextCursor?: string | null
}

/** Response of `session/options` (a snapshot of the config options a session would start with). */
export interface SessionOptionsResult {
  modes?: SessionSetup["modes"]
  configOptions?: ConfigOption[] | null
}

/** `systemPrompt` on session setup requests: content blocks plus the combine mode (always `append` here). */
export interface SystemPromptPayload {
  mode: "append"
  content: { type: "text"; text: string }[]
}

/** One entry of `NewSessionRequest.configOptions` (ACP `InitialSessionConfigOption`): a `set_config_option` call without `sessionId`. */
export interface InitialSessionConfigOption {
  configId: string
  value: string
  type?: string
}

export interface AuthMethodInfo {
  id: string
  name?: string
  description?: string
  _meta?: Record<string, unknown>
}

export interface InitializeResponse {
  protocolVersion?: number
  agentCapabilities?: AgentCapabilities
  agentInfo?: { name?: string; version?: string; title?: string }
  authMethods?: AuthMethodInfo[]
}

export interface ElicitationOption {
  const: string
  title?: string
}

export type ElicitationProperty =
  | { type: "string"; title?: string; description?: string; oneOf?: ElicitationOption[] }
  | { type: "array"; title?: string; description?: string; items?: { anyOf?: ElicitationOption[] } }

export interface FormElicitationCreateRequest {
  message: string
  mode: "form"
  sessionId: string
  toolCallId?: string
  requestedSchema: {
    properties?: Record<string, ElicitationProperty>
    required?: string[]
    description?: string
  }
}

/** URL elicitation: the client directs the user to `url` and answers once they are on their way. */
export interface UrlElicitationCreateRequest {
  mode: "url"
  url: string
  message?: string
  sessionId?: string
  elicitationId?: string
}

export type ElicitationCreateRequest = FormElicitationCreateRequest | UrlElicitationCreateRequest

export type ElicitationResponse =
  | { action: "accept"; content?: Record<string, string | string[]> }
  | { action: "cancel" | "decline" }

export interface FsReadTextFileRequest {
  sessionId: string
  path: string
  line?: number
  limit?: number
}

export interface FsWriteTextFileRequest {
  sessionId: string
  path: string
  content: string
}

export interface TerminalCreateRequest {
  sessionId: string
  command: string
  args?: string[]
  env?: Array<{ name: string; value: string }>
  cwd?: string
  outputByteLimit?: number
}

export interface TerminalIdRequest {
  sessionId: string
  terminalId: string
}

export interface SessionRetryingNotification {
  sessionId?: string
  category?: string
  detail?: string
}

export interface AccountReadResult {
  plan?: { name?: string; kind?: string }
  budget?: { usage_percentage?: number; reset_at?: string; payg_enabled?: boolean }
  status?: string
  [key: string]: unknown
}

export interface IdentityReadResult {
  email?: string
  name?: string
  organization?: string
  workspace?: string
  domain?: string
  [key: string]: unknown
}

export interface TrustStatusResult {
  trust_status?: "trusted" | "session" | "untrusted" | (string & {})
  details?: { cwd?: string; [key: string]: unknown } | null
  [key: string]: unknown
}

export interface LogLevelResult {
  session?: string | null
  env?: string | null
  config?: string | null
  effective?: string
  [key: string]: unknown
}

export interface VibeLoop {
  id?: string
  prompt?: string
  intervalSeconds?: number | null
  cron?: string | null
  nextFireAt?: number
  [key: string]: unknown
}

export interface LoopsCreateResult {
  loop?: VibeLoop
}

export interface LoopsListResult {
  loops?: VibeLoop[]
}

export interface RewindToResult {
  rewound?: boolean
  [key: string]: unknown
}

export interface PermissionOption {
  optionId: string
  name?: string
  /** `allow_once`, `allow_always`, `reject_once`. Vibe has no `reject_always`. */
  kind: "allow_once" | "allow_always" | "reject_once" | (string & {})
  /** Vibe attaches required-permission scope details to session/permanent options. */
  _meta?: Record<string, unknown>
}

export interface PermissionRequest {
  sessionId: string
  /** Vibe usually sends only the id; child-session projections can include the call metadata. */
  toolCall?: {
    toolCallId?: string
    name?: string | null
    kind?: string
    rawInput?: unknown
    _meta?: ToolMeta
  }
  options?: PermissionOption[]
}

/** An error returned by the ACP peer. Kept as a real Error subclass for host serialization and instanceof checks. */
export class AcpRpcError extends Schema.TaggedError<AcpRpcError>()("AcpRpcError", {
  code: Schema.Number,
  message: Schema.String,
  data: Schema.optional(Schema.Unknown),
}) {
  constructor(code: number, message: string, data?: unknown) {
    super({ code, message, data })
  }
}

/** A local transport or lifecycle failure, distinct from an ACP JSON-RPC error response. */
export class AcpClientError extends Schema.TaggedError<AcpClientError>()("AcpClientError", {
  message: Schema.String,
  cause: Schema.optional(Schema.Unknown),
}) {
  constructor(message: string, cause?: unknown) {
    super({ message, cause })
  }
}

export const abortError = (): Error => {
  const error = new Error("The operation was aborted")
  error.name = "AbortError"
  return error
}

export const asError = (cause: unknown): Error => {
  if (cause instanceof Error) return cause
  return new AcpClientError(typeof cause === "string" ? cause : String(cause), cause)
}

/** vibe-acp 3.2.1+ answers a refused API key or sign-in during a prompt with `auth_required` (-32000). */
export const AUTH_REQUIRED_CODE = -32000
/** vibe-acp 3.2.1+ answers "the sign-in cannot be checked right now" with this retryable code (-31009). */
export const AUTH_CHECK_RETRYABLE_CODE = -31009

/** vibe-acp 3.2.2 structured error codes (agent-side; `data` may carry details such as `reason` / `resetAt`). */
export const RATE_LIMITED_CODE = -31001
export const CONFIGURATION_ERROR_CODE = -31002
export const CONVERSATION_LIMIT_CODE = -31003
export const CONTEXT_TOO_LONG_CODE = -31004
export const REFUSAL_CODE = -31005
export const COMPACTION_FAILED_CODE = -31006
export const INVALID_IMAGE_ATTACHMENT_CODE = -31007
export const IMAGES_NOT_SUPPORTED_CODE = -31008
export const TURN_ALREADY_RUNNING_CODE = -31010
export const SESSION_OPEN_ELSEWHERE_CODE = -31011
export const MODEL_REQUIRES_UPGRADE_CODE = -31012
export const SESSION_ENDED_CODE = -31013

/** Plugin version reported to vibe-acp as `clientInfo.version`; kept in sync with package.json. */
export const PLUGIN_VERSION = "0.4.5"
