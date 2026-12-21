import type {
  JSONValue,
  LanguageModelV3FinishReason,
  LanguageModelV3StreamPart,
  LanguageModelV3Usage,
  SharedV3ProviderMetadata,
} from "@ai-sdk/provider"
import type { FinishReason, StreamEvent, ToolResultValue, Usage } from "@opencode/ai/effect"
import type { PromptResult, PromptUsage } from "./acp/types"
import { canonical } from "./sync/canonical"

export type HostPart = LanguageModelV3StreamPart
type Finish = Extract<HostPart, { type: "finish" }>
type NativeFinish = Extract<StreamEvent, { type: "finish" }>

const metadata = (value: unknown) => value as SharedV3ProviderMetadata | undefined

const text = (value: unknown) => (typeof value === "string" ? value : JSON.stringify(value) ?? String(value))

/** Translates the native Effect AI stream into the AI SDK v3 shape OpenCode's plugin boundary requires. */
export class HostStreamAdapter {
  private readonly fragments = new Map<"text" | "reasoning", string>()

  /** Closes text blocks left open by a failed or cancelled transport before the host emits its terminal parts. */
  close(): HostPart[] {
    const parts: HostPart[] = []
    for (const [kind, id] of this.fragments) {
      parts.push(kind === "text" ? { type: "text-end", id } : { type: "reasoning-end", id })
    }
    this.fragments.clear()
    return parts
  }

  push(event: StreamEvent): HostPart[] {
    switch (event.type) {
      case "text-start":
        this.fragments.set("text", event.id)
        return [{ type: "text-start", id: event.id, providerMetadata: metadata(event.native) }]
      case "text-delta":
        return [{ type: "text-delta", id: event.id, delta: event.text, providerMetadata: metadata(event.native) }]
      case "text-end":
        this.fragments.delete("text")
        return [{ type: "text-end", id: event.id, providerMetadata: metadata(event.native) }]
      case "reasoning-start":
        this.fragments.set("reasoning", event.id)
        return [{ type: "reasoning-start", id: event.id, providerMetadata: metadata(event.native) }]
      case "reasoning-delta":
        return [{ type: "reasoning-delta", id: event.id, delta: event.text, providerMetadata: metadata(event.native) }]
      case "reasoning-end":
        this.fragments.delete("reasoning")
        return [{ type: "reasoning-end", id: event.id, providerMetadata: metadata(event.native) }]
      case "tool-input-start":
        return [
          {
            type: "tool-input-start",
            id: event.id,
            toolName: event.name,
            providerExecuted: event.providerExecuted,
            dynamic: true,
            providerMetadata: metadata(event.native),
          },
        ]
      case "tool-input-delta":
        return [{ type: "tool-input-delta", id: event.id, delta: event.text }]
      case "tool-input-end":
        return [{ type: "tool-input-end", id: event.id, providerMetadata: metadata(event.native) }]
      case "tool-call":
        return [
          {
            type: "tool-call",
            toolCallId: event.id,
            toolName: event.name,
            input: canonical(event.input),
            providerExecuted: event.providerExecuted,
            dynamic: true,
            providerMetadata: metadata(event.native),
          },
        ]
      case "tool-result": {
        const result = hostResult(event.result)
        return [
          {
            type: "tool-result",
            toolCallId: event.id,
            toolName: event.name,
            result: result.value,
            isError: result.isError,
            dynamic: true,
            providerMetadata: metadata(event.native),
          },
        ]
      }
      case "finish":
        return [nativeFinishPart(event)]
      default:
        // Step wrappers, raw frames, media and compaction checkpoints have no AI SDK v3 equivalent on this route.
        return []
    }
  }
}

function hostResult(result: ToolResultValue): { value: NonNullable<JSONValue>; isError?: boolean } {
  switch (result.type) {
    case "json":
      return { value: result.value as NonNullable<JSONValue> }
    case "text":
      return { value: { type: "text", value: text(result.value) } }
    case "error":
      return { value: { type: "text", value: text(result.value) }, isError: true }
    case "content":
      return { value: { type: "content", value: result.value } as unknown as NonNullable<JSONValue> }
  }
}

const HOST_REASONS: Record<FinishReason, LanguageModelV3FinishReason["unified"]> = {
  stop: "stop",
  length: "length",
  "tool-calls": "tool-calls",
  "content-filter": "content-filter",
  error: "error",
  unknown: "other",
}

function nativeFinishPart(event: NativeFinish): Finish {
  return {
    type: "finish",
    usage: hostUsage(event.usage),
    finishReason: { unified: HOST_REASONS[event.reason], raw: event.raw ?? event.reason },
    providerMetadata: metadata(event.native),
  }
}

function hostUsage(usage: Usage | undefined): LanguageModelV3Usage {
  return {
    inputTokens: {
      total: usage?.inputTokens,
      noCache: usage?.nonCachedInputTokens,
      cacheRead: usage?.cacheReadInputTokens,
      cacheWrite: usage?.cacheWriteInputTokens,
    },
    outputTokens: {
      total: usage?.outputTokens,
      text: usage?.outputTokens,
      reasoning: usage?.reasoningTokens,
    },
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

/** AI SDK finish for failures and cancellation detected outside the Effect AI transport. */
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
 * `totalTokens == inputTokens + outputTokens`. Adding the cache reads on top of `inputTokens` would double-count them.
 */
export function mapUsage(usage: PromptUsage | undefined): LanguageModelV3Usage {
  const input = usage?.inputTokens
  const cacheRead = usage?.cachedReadTokens
  const output = usage?.outputTokens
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
