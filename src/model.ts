import { Effect, Stream } from "effect"
import type {
  LanguageModelV3,
  LanguageModelV3CallOptions,
  LanguageModelV3Content,
  LanguageModelV3GenerateResult,
  LanguageModelV3StreamPart,
  LanguageModelV3StreamResult,
  SharedV3Warning,
} from "@ai-sdk/provider"
import {
  AcpRpcError,
  AUTH_CHECK_RETRYABLE_CODE,
  AUTH_REQUIRED_CODE,
  COMPACTION_FAILED_CODE,
  CONFIGURATION_ERROR_CODE,
  CONTEXT_TOO_LONG_CODE,
  CONVERSATION_LIMIT_CODE,
  IMAGES_NOT_SUPPORTED_CODE,
  INVALID_IMAGE_ATTACHMENT_CODE,
  MODEL_REQUIRES_UPGRADE_CODE,
  RATE_LIMITED_CODE,
  REFUSAL_CODE,
  SESSION_OPEN_ELSEWHERE_CODE,
  TURN_ALREADY_RUNNING_CODE,
} from "./acp/types"
import { streamEffectAi, type EffectTransportCall } from "./effect-ai"
import type { EditPresentationRegistry } from "./edit-presentation"
import { finishPart, HostStreamAdapter } from "./host-adapter"
import { PROVIDER_ID as CATALOG_PROVIDER_ID, requestedLevel, THOUGHT_LEVEL_KEY, type CatalogModel } from "./models"
import { userContent } from "./sync/render"
import { VibeRetryableError, type RunOutcome, type RunRequest } from "./sessions"

export const PROVIDER_ID = CATALOG_PROVIDER_ID
/** Set by the `model.request` hook in plugin.ts. */
export const KIND_HEADER = "x-opencode-vibe-acp-kind"
/** Set by the `model.request` hook in plugin.ts when an OpenCode agent is active. */
export const AGENT_HEADER = "x-opencode-vibe-acp-agent"
/** Set by OpenCode itself on every request. */
export const SESSION_HEADER = "x-opencode-session-id"

export interface ModelDependencies {
  run: (request: RunRequest) => Effect.Effect<RunOutcome, Error>
  /** The catalog entry of a base model, used to check the requested thinking level. */
  model?: (modelId: string) => CatalogModel | undefined
  /** Records the context window Vibe reported in `usage_update.size`, so the catalog can show it. */
  learn?: (modelId: string, context: number) => void
  /** Whether the active runtime can delegate to OpenCode's native subagent tool. */
  delegation?: () => boolean
  /** The current generation's edit-presentation registry, when the opt-in flag wrapped OpenCode's edit executor. */
  editPresentations?: () => EditPresentationRegistry | undefined
}

/**
 * The thinking level a request asks for (from the selected variant's settings, which OpenCode delivers under
 * `providerOptions.vibe`), checked against what Vibe offers for the model. A bad level is dropped with a warning,
 * so the model's default applies instead of the request failing.
 */
export function resolveLevel(
  modelId: string,
  options: LanguageModelV3CallOptions["providerOptions"],
  lookup?: ModelDependencies["model"],
): { level?: string; warning?: SharedV3Warning } {
  const requested = requestedLevel(options?.[PROVIDER_ID])
  if (requested === undefined || requested === null || requested === "") return {}
  const level = String(requested)
  if (!lookup) return { level }
  const thinking = lookup(modelId)?.thinking
  if (!thinking) {
    return {
      warning: {
        type: "unsupported",
        feature: THOUGHT_LEVEL_KEY,
        details: `Model "${modelId}" has no thinking levels in Vibe; "${level}" was ignored.`,
      },
    }
  }
  if (!thinking.levels.includes(level)) {
    return {
      warning: {
        type: "unsupported",
        feature: THOUGHT_LEVEL_KEY,
        details: `Thinking level "${level}" is not offered for "${modelId}" (available: ${thinking.levels.join(", ")}); using the default "${thinking.default}".`,
      },
    }
  }
  return { level }
}

export class VibeLanguageModel implements LanguageModelV3 {
  readonly specificationVersion = "v3"
  readonly provider = PROVIDER_ID
  readonly supportedUrls = {}

  constructor(
    readonly modelId: string,
    private readonly dependencies: ModelDependencies,
  ) {}

  async doGenerate(options: LanguageModelV3CallOptions): Promise<LanguageModelV3GenerateResult> {
    const { stream } = await this.doStream(options)
    const content: LanguageModelV3Content[] = []
    const text = new Map<string, string>()
    const reasoning = new Map<string, string>()
    const warnings: SharedV3Warning[] = []
    let finish: Extract<LanguageModelV3StreamPart, { type: "finish" }> | undefined
    const reader = stream.getReader()
    for (let next = await reader.read(); !next.done; next = await reader.read()) {
      const part = next.value
      switch (part.type) {
        case "stream-start":
          warnings.push(...part.warnings)
          break
        case "text-start":
          text.set(part.id, "")
          break
        case "text-delta":
          text.set(part.id, (text.get(part.id) ?? "") + part.delta)
          break
        case "text-end":
          content.push({ type: "text", text: text.get(part.id) ?? "" })
          break
        case "reasoning-start":
          reasoning.set(part.id, "")
          break
        case "reasoning-delta":
          reasoning.set(part.id, (reasoning.get(part.id) ?? "") + part.delta)
          break
        case "reasoning-end":
          content.push({ type: "reasoning", text: reasoning.get(part.id) ?? "" })
          break
        case "tool-call":
        case "tool-result":
          content.push(part)
          break
        case "finish":
          finish = part
          break
        case "error":
          throw part.error
      }
    }
    if (!finish) throw new Error("vibe stream ended without a finish part")
    return { content, finishReason: finish.finishReason, usage: finish.usage, warnings }
  }

  async doStream(options: LanguageModelV3CallOptions): Promise<LanguageModelV3StreamResult> {
    const abort = new AbortController()
    const signal = options.abortSignal ? AbortSignal.any([abort.signal, options.abortSignal]) : abort.signal
    const headers = options.headers ?? {}
    const primary = headers[KIND_HEADER] === "primary"
    let cancelled = false
    let closed = false
    let task: Promise<void> = Promise.resolve()

    const stream = new ReadableStream<LanguageModelV3StreamPart>({
      start: (controller) => {
        const emit = (parts: LanguageModelV3StreamPart[]) => {
          if (cancelled || closed) return
          for (const part of parts) controller.enqueue(part)
        }
        const close = () => {
          if (cancelled || closed) return
          closed = true
          controller.close()
        }
        const warnings: SharedV3Warning[] = []
        const delegation = primary && (this.dependencies.delegation?.() ?? false)
        const unsupported = (options.tools ?? []).filter(
          (tool) => !delegation || tool.type !== "function" || tool.name !== "subagent",
        )
        if (primary && unsupported.length > 0) {
          warnings.push({
            type: "unsupported",
            feature: "tools",
            details: delegation
              ? "Vibe runs its own tools; OpenCode's other tools and agents are not offered to it (configured MCP servers are passed through)."
              : "Vibe runs its own tools; OpenCode's tools and agents are not offered to it (configured MCP servers are passed through).",
          })
        }
        const thinking = resolveLevel(this.modelId, options.providerOptions, this.dependencies.model)
        if (thinking.warning) warnings.push(thinking.warning)
        // Attachment problems are computable upfront, so they reach the stream in `stream-start` warnings
        // instead of being dropped with the run outcome.
        for (const details of userContent(options.prompt).warnings) {
          warnings.push({ type: "unsupported", feature: "attachment", details })
        }
        emit([{ type: "stream-start", warnings }, { type: "response-metadata", modelId: this.modelId }])

        const adapter = new HostStreamAdapter()
        const call: EffectTransportCall = {
          dependencies: this.dependencies,
          modelId: this.modelId,
          sessionID: headers[SESSION_HEADER],
          headerAgent: headers[AGENT_HEADER],
          primary,
          thoughtLevel: thinking.level,
          signal,
          prompt: options.prompt,
          tools: toolSpecs(options.tools),
        }
        let finished = false
        const emitNative = (event: Parameters<HostStreamAdapter["push"]>[0]) => {
          const parts = adapter.push(event)
          if (parts.some((part) => part.type === "finish")) finished = true
          emit(parts)
        }

        // The ACP session pipeline is the custom Effect AI transport. Only this outer adapter remains AI SDK
        // shaped because OpenCode's plugin boundary still requires LanguageModelV3.
        task = Effect.runPromise(
          Stream.runForEach(streamEffectAi(options, call), (event) => Effect.sync(() => emitNative(event))),
        ).then(
          () => {
            if (!finished && !cancelled && !closed) {
              emit([{ type: "error", error: new Error("vibe stream ended without a finish part") }, finishPart({ stopReason: "error" })])
            }
            close()
          },
          (error: unknown) => {
            if (cancelled || closed) return
            emit(adapter.close())
            if (signal.aborted) {
              // Stopped before Vibe took the prompt: end the step cleanly, like a cancelled prompt.
              emit([finishPart({ stopReason: "cancelled" })])
            } else {
              emit([{ type: "error", error: friendlyError(call.failure ?? error) }, finishPart({ stopReason: "error" })])
            }
            close()
          },
        )
      },
      cancel: () => {
        cancelled = true
        abort.abort()
        return task
      },
    })
    return { stream }
  }
}

/** The host's function-tool schemas, unchanged, for the optional native-subagent bridge. */
function toolSpecs(tools: LanguageModelV3CallOptions["tools"]): RunRequest["tools"] {
  const specs: { name: string; description?: string; inputSchema?: unknown }[] = []
  for (const tool of tools ?? []) {
    if (tool.type !== "function" || tool.name.length === 0) continue
    specs.push({
      name: tool.name,
      ...(tool.description ? { description: tool.description } : {}),
      inputSchema: tool.inputSchema,
    })
  }
  return specs
}

/** Short, actionable messages for the failures users actually hit. */
export function friendlyError(error: unknown): Error {
  const message = error instanceof Error ? error.message : String(error)
  if (error instanceof AcpRpcError && error.code === AUTH_REQUIRED_CODE) {
    return new Error(`vibe refused the sign-in or API key: run \`vibe\` once in a terminal to sign in again. (${message})`)
  }
  if (error instanceof AcpRpcError && error.code === AUTH_CHECK_RETRYABLE_CODE) {
    return new VibeRetryableError(`vibe could not verify your sign-in right now; the request can be retried. (${message})`)
  }
  if (error instanceof AcpRpcError) {
    const data = (error.data ?? {}) as Record<string, unknown>
    const resetAt = data.resetAt
    const reset = resetAt ? ` (resets ${new Date(resetAt as string | number).toISOString()})` : ""
    switch (error.code) {
      case RATE_LIMITED_CODE:
        return new Error(
          data.reason === "usage_limit"
            ? `vibe usage limit reached${reset}; pick another model or wait for the reset.`
            : `vibe rate limit hit${reset}; try again shortly. (${message})`,
        )
      case CONTEXT_TOO_LONG_CODE:
        return new Error(`vibe's context window is full; start a new session or compact the conversation. (${message})`)
      case MODEL_REQUIRES_UPGRADE_CODE:
        return new Error(`this model needs a plan upgrade; pick another vibe model. (${message})`)
      case SESSION_OPEN_ELSEWHERE_CODE:
        return new Error(`this vibe session is already open in another editor. (${message})`)
      case TURN_ALREADY_RUNNING_CODE:
        return new Error(`vibe is still running a turn in this session; the prompt was not sent. (${message})`)
      case IMAGES_NOT_SUPPORTED_CODE:
        return new Error(`the selected vibe model cannot read images; remove the image attachments. (${message})`)
      case INVALID_IMAGE_ATTACHMENT_CODE:
        return new Error(`vibe rejected an image attachment. (${message})`)
      case REFUSAL_CODE:
        return new Error(`vibe refused the request. (${message})`)
      case COMPACTION_FAILED_CODE:
        return new Error(`vibe could not compact the conversation. (${message})`)
      case CONFIGURATION_ERROR_CODE:
      case CONVERSATION_LIMIT_CODE:
        return new Error(message)
    }
  }
  if (error instanceof AcpRpcError && /auth|log ?in|sign ?in|credential|unauthenticated|token|expired/i.test(message)) {
    return new Error(`vibe is not signed in: run \`vibe\` once in a terminal to sign in. (${message})`)
  }
  if (error instanceof Error && error.name !== "Error") return error
  return new Error(message.startsWith("vibe") ? message : `vibe: ${message}`)
}
