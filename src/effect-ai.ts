import type { LanguageModelV3CallOptions, LanguageModelV3Prompt, LanguageModelV3StreamPart } from "@ai-sdk/provider"
import {
  AI,
  ai,
  AIError,
  Api,
  NativeMetadata,
  Provider,
  StreamEvent,
  ToolResultValue,
  type UsageInput,
} from "@opencode/ai/effect"
import { Cause, Effect, Exit, Queue, Schema, Stream } from "effect"
import type { PromptResult, PromptUsage } from "./acp/types"
import { promptFromEffectRequest, toEffectRequest, toolSpecsFromEffectRequest } from "./effect-ai-codec"
import type { EditPresentationRegistry } from "./edit-presentation"
import type { HostCall } from "./host-calls"
import type { HostPart } from "./host-adapter"
import { PROVIDER_ID } from "./models"
import type { RunOutcome, RunRequest } from "./sessions"
import { UpdateConverter } from "./convert"

export interface TransportDependencies {
  run: (request: RunRequest) => Effect.Effect<RunOutcome, Error>
  learn?: (modelId: string, context: number) => void
  editPresentations?: () => EditPresentationRegistry | undefined
}

export interface EffectTransportCall {
  readonly dependencies: TransportDependencies
  readonly modelId: string
  readonly sessionID?: string
  readonly headerAgent?: string
  readonly primary: boolean
  readonly thoughtLevel?: string
  readonly signal: AbortSignal
  /**
   * The prompt OpenCode actually sent. Effect AI normalizes tool history for provider calls (including inserting
   * missing local results), which must not change the host-owned session fingerprint or continuation detection.
   */
  readonly prompt?: LanguageModelV3Prompt
  /** The unnormalized host tool schemas, for the same reason. */
  readonly tools?: RunRequest["tools"]
  /** The original transport failure, retained for the host adapter's friendly error mapping. */
  failure?: unknown
}

/** Runs one OpenCode call through a custom Effect AI provider backed by the Vibe ACP session pipeline. */
export function streamEffectAi(
  options: LanguageModelV3CallOptions,
  call: EffectTransportCall,
): Stream.Stream<StreamEvent, AIError> {
  const api = Api.make({
    name: "vibe-acp",
    kind: "language",
    stream: (request) => acpStream(request, call),
  }).with({ baseURL: "https://vibe-acp.local", metadataKey: PROVIDER_ID })
  const provider = Provider.make({ id: PROVIDER_ID, apis: { language: api } })
  const model = provider().model(call.modelId)
  return ai.stream(toEffectRequest(options, model)).pipe(Stream.provide(AI.layerFetch))
}

function acpStream(request: Parameters<Parameters<typeof Api.make>[0]["stream"]>[0], call: EffectTransportCall) {
  return Stream.callback<StreamEvent, AIError>((queue) =>
    Effect.sync(() => {
      const converter = new UpdateConverter({
        onContext: (size) => call.dependencies.learn?.(call.modelId, size),
        sessionID: call.primary ? call.sessionID : undefined,
        editPresentations: call.primary ? call.dependencies.editPresentations?.() : undefined,
      })
      const native = new NativeEventAdapter()
      let closed = false

      const emit = (parts: readonly LanguageModelV3StreamPart[]) => {
        if (closed) return
        for (const part of parts) {
          for (const event of native.push(part)) Queue.offerUnsafe(queue, event)
        }
      }
      const fail = (cause: Cause.Cause<Error>) => {
        if (closed) return
        emit(converter.close())
        closed = true
        call.failure = Cause.squash(cause)
        Queue.failCauseUnsafe(queue, Cause.die(call.failure))
      }

      const run: RunRequest = {
        sessionID: call.sessionID,
        primary: call.primary,
        modelId: call.modelId,
        thoughtLevel: call.thoughtLevel,
        headerAgent: call.headerAgent,
        prompt: call.prompt ?? promptFromEffectRequest(request),
        converter,
        tools: call.tools ?? toolSpecsFromEffectRequest(request),
        signal: call.signal,
        onUpdate: (update) => emit(converter.push(update)),
        onHostCall: (hostCall: HostCall) =>
          Effect.sync(() => {
            if (closed) return false
            emit(converter.hostCall(hostCall))
            closed = true
            Queue.offerUnsafe(queue, nativeFinish({ stopReason: "tool-calls" }))
            Queue.endUnsafe(queue)
            return true
          }),
      }

      // A host handoff ends this stream while the shared Vibe turn keeps running for its continuation.
      Effect.runFork(
        call.dependencies.run(run).pipe(
          Effect.onExit((exit) =>
            Effect.sync(() => {
              if (Exit.isFailure(exit)) return fail(exit.cause)
              if (closed) return
              emit(converter.close())
              closed = true
              const outcome = exit.value
              Queue.offerUnsafe(
                queue,
                nativeFinish(outcome.result, { conversationId: outcome.acpSessionId, mode: outcome.mode }),
              )
              Queue.endUnsafe(queue)
            }),
          ),
        ),
      )
    }),
  )
}

/** Temporary boundary from the existing converter to native events; removed when the converter emits them directly. */
class NativeEventAdapter {
  private readonly toolNames = new Map<string, string>()

  push(part: HostPart): StreamEvent[] {
    switch (part.type) {
      case "text-start":
        return [StreamEvent.textStart({ id: part.id, native: nativeMetadata(part.providerMetadata) })]
      case "text-delta":
        return [StreamEvent.textDelta({ id: part.id, text: part.delta, native: nativeMetadata(part.providerMetadata) })]
      case "text-end":
        return [StreamEvent.textEnd({ id: part.id, native: nativeMetadata(part.providerMetadata) })]
      case "reasoning-start":
        return [StreamEvent.reasoningStart({ id: part.id, native: nativeMetadata(part.providerMetadata) })]
      case "reasoning-delta":
        return [
          StreamEvent.reasoningDelta({ id: part.id, text: part.delta, native: nativeMetadata(part.providerMetadata) }),
        ]
      case "reasoning-end":
        return [StreamEvent.reasoningEnd({ id: part.id, native: nativeMetadata(part.providerMetadata) })]
      case "tool-input-start":
        this.toolNames.set(part.id, part.toolName)
        return [
          StreamEvent.toolInputStart({
            id: part.id,
            name: part.toolName,
            providerExecuted: part.providerExecuted,
            native: nativeMetadata(part.providerMetadata),
          }),
        ]
      case "tool-input-delta":
        return [
          StreamEvent.toolInputDelta({
            id: part.id,
            name: this.toolNames.get(part.id) ?? "unknown",
            text: part.delta,
          }),
        ]
      case "tool-input-end":
        return [
          StreamEvent.toolInputEnd({
            id: part.id,
            name: this.toolNames.get(part.id) ?? "unknown",
            native: nativeMetadata(part.providerMetadata),
          }),
        ]
      case "tool-call": {
        this.toolNames.set(part.toolCallId, part.toolName)
        return [
          StreamEvent.toolCallText({
            id: part.toolCallId,
            name: part.toolName,
            input: part.input,
            providerExecuted: part.providerExecuted,
            native: nativeMetadata(part.providerMetadata),
          }),
        ]
      }
      case "tool-result":
        return [
          StreamEvent.toolResult({
            id: part.toolCallId,
            name: part.toolName,
            result: part.isError ? errorResult(part.result) : ToolResultValue.make(part.result, "json"),
            providerExecuted: true,
            native: nativeMetadata(part.providerMetadata),
          }),
        ]
      default:
        return []
    }
  }
}

function errorResult(value: unknown): ToolResultValue {
  if (value && typeof value === "object" && !Array.isArray(value)) {
    const record = value as Record<string, unknown>
    if (record.type === "text" || record.type === "json" || record.type === "error") {
      return { type: "error", value: record.value }
    }
  }
  return { type: "error", value }
}

const NATIVE_REASONS: Record<string, "stop" | "length" | "tool-calls" | "content-filter" | "error" | "unknown"> = {
  end_turn: "stop",
  max_tokens: "length",
  max_turn_requests: "length",
  refusal: "content-filter",
  error: "error",
  "tool-calls": "tool-calls",
}

function nativeFinish(result: PromptResult, metadata?: Record<string, string>): StreamEvent {
  return StreamEvent.finish({
    reason: NATIVE_REASONS[result.stopReason] ?? "unknown",
    raw: result.stopReason,
    usage: nativeUsage(result.usage),
    native: metadata ? { vibe: metadata } : undefined,
  })
}

function nativeUsage(usage: PromptUsage | undefined): UsageInput | undefined {
  const input = usage?.inputTokens
  const cacheRead = usage?.cachedReadTokens
  const output = usage?.outputTokens
  const value = {
    inputTokens: input,
    nonCachedInputTokens: input === undefined ? undefined : Math.max(0, input - (cacheRead ?? 0)),
    cacheReadInputTokens: input === undefined && cacheRead === undefined ? undefined : (cacheRead ?? 0),
    outputTokens: output,
    totalTokens: input === undefined || output === undefined ? undefined : input + output,
  }
  return Object.values(value).some((item) => item !== undefined) ? value : undefined
}

function nativeMetadata(value: unknown): NativeMetadata | undefined {
  return Schema.is(NativeMetadata)(value) ? value : undefined
}
