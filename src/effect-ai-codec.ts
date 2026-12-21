import type {
  JSONValue,
  LanguageModelV3CallOptions,
  LanguageModelV3Message,
  LanguageModelV3Prompt,
  LanguageModelV3ToolResultOutput,
  SharedV3ProviderOptions,
} from "@ai-sdk/provider"
import {
  ai,
  Media,
  MediaPart,
  Message,
  ReasoningPart,
  TextPart,
  ToolCallPart,
  ToolDefinition,
  ToolResultPart,
  ToolResultValue,
  type ContentPart,
  type LanguageModel,
  type LLMRequest,
  type NativeMetadata,
  type ToolMessage,
} from "@opencode/ai/effect"
import type { SubagentToolSpec } from "./bridges/subagent"

type UserContent = Extract<LanguageModelV3Message, { role: "user" }>["content"]
type AssistantContent = Extract<LanguageModelV3Message, { role: "assistant" }>["content"]
type ToolResultContent = Extract<AssistantContent[number], { type: "tool-result" }>
type FilePart = Extract<UserContent[number], { type: "file" }>
type ToolContent = Extract<LanguageModelV3Message, { role: "tool" }>["content"][number]

export type EffectRequestInput = Parameters<typeof ai.request>[0]

const HOST_KEY = "vibe-acp"

const hostFields = (native: NativeMetadata | undefined): Record<string, unknown> | undefined =>
  native?.[HOST_KEY] as Record<string, unknown> | undefined

const withHostFields = (providerOptions: SharedV3ProviderOptions | undefined, fields: Record<string, unknown>) => ({
  ...providerOptions,
  [HOST_KEY]: fields,
})

/** Converts OpenCode's AI SDK call into the input of the internal Effect AI `ai.stream` transport. */
export function toEffectRequest(options: LanguageModelV3CallOptions, model: LanguageModel): EffectRequestInput {
  const system = options.prompt.flatMap((message) => (message.role === "system" ? [message.content] : [])).join("\n\n")
  const messages = options.prompt.filter((message) => message.role !== "system").map(messageInput)
  const tools = (options.tools ?? []).flatMap((tool) =>
    tool.type === "function"
      ? [
          ToolDefinition.make({
            name: tool.name,
            description: tool.description ?? "",
            inputSchema: tool.inputSchema as ToolDefinition.Input["inputSchema"],
          }),
        ]
      : [],
  )
  return {
    model,
    ...(system ? { system } : {}),
    messages,
    tools,
    toolChoice: effectToolChoice(options.toolChoice),
    maxTokens: options.maxOutputTokens,
    temperature: options.temperature,
    stop: options.stopSequences,
    topP: options.topP,
    topK: options.topK,
    presencePenalty: options.presencePenalty,
    frequencyPenalty: options.frequencyPenalty,
    seed: options.seed,
    native: options.providerOptions,
    http: options.headers ? { headers: options.headers as Record<string, string> } : undefined,
  } as EffectRequestInput
}

function effectToolChoice(input: LanguageModelV3CallOptions["toolChoice"]) {
  if (!input) return undefined
  return input.type === "tool" ? { type: "tool" as const, name: input.toolName } : { type: input.type }
}

function messageInput(message: Exclude<LanguageModelV3Message, { role: "system" }>): Message.Input {
  switch (message.role) {
    case "user":
      return Message.make({
        role: "user",
        content: message.content.map((part) =>
          part.type === "text"
            ? TextPart.make(part.text, { native: part.providerOptions })
            : mediaInput(part),
        ),
        native: message.providerOptions,
      })
    case "assistant":
      return Message.make({
        role: "assistant",
        content: message.content.flatMap(assistantInput),
        native: message.providerOptions,
      })
    case "tool":
      return Message.make({ role: "tool", content: message.content.map(toolInput) })
  }
}

function mediaInput(part: FilePart) {
  return MediaPart.make(part.data, {
    mediaType: part.mediaType,
    filename: part.filename,
    native: withHostFields(part.providerOptions, { data: part.data }),
  })
}

function assistantInput(part: AssistantContent[number]): ContentPart[] {
  switch (part.type) {
    case "text":
      return [TextPart.make(part.text, { native: part.providerOptions })]
    case "file":
      return [mediaInput(part)]
    case "reasoning":
      return [ReasoningPart.make(part.text, { native: part.providerOptions })]
    case "tool-call":
      return [
        ToolCallPart.make({
          id: part.toolCallId,
          name: part.toolName,
          input: part.input,
          providerExecuted: part.providerExecuted,
          native: part.providerOptions,
        }),
      ]
    case "tool-result":
      return [toolResultInput(part)]
  }
}

function toolInput(part: ToolContent) {
  if (part.type === "tool-approval-response") {
    return ToolResultPart.make({
      id: part.approvalId,
      name: "tool-approval-response",
      result: { approved: part.approved, reason: part.reason },
      resultType: "json",
      native: withHostFields(part.providerOptions, { approval: { approved: part.approved, reason: part.reason } }),
    })
  }
  return toolResultInput(part)
}

function toolResultInput(part: ToolResultContent) {
  return ToolResultPart.make({
    id: part.toolCallId,
    name: part.toolName,
    result: effectResult(part.output),
    native: withHostFields(part.providerOptions, { output: part.output }),
  })
}

function effectResult(output: LanguageModelV3ToolResultOutput): ToolResultValue {
  switch (output.type) {
    case "text":
      return ToolResultValue.make(output.value, "text")
    case "json":
      return ToolResultValue.make(output.value, "json")
    case "error-text":
    case "error-json":
      return ToolResultValue.make(output.value, "error")
    case "execution-denied":
      return ToolResultValue.make({ reason: output.reason }, "error")
    case "content":
      return ToolResultValue.make(
        output.value.map((item) => {
          if (item.type === "text") return { type: "text", text: item.text }
          if ("data" in item && "mediaType" in item) {
            return {
              type: "file",
              uri: `data:${item.mediaType};base64,${item.data}`,
              mime: item.mediaType,
              name: "filename" in item ? item.filename : undefined,
            }
          }
          if ("url" in item) {
            return {
              type: "file",
              uri: item.url,
              mime: item.type === "image-url" ? "image/*" : "application/octet-stream",
            }
          }
          return { type: "text", text: `[${item.type}]` }
        }),
        "content",
      )
  }
}

/** The host tool schemas carried by a normalized Effect AI request. */
export function toolSpecsFromEffectRequest(request: LLMRequest): SubagentToolSpec[] {
  return request.tools.flatMap((entry) =>
    entry.type === "tool"
      ? [{ name: entry.name, description: entry.description, inputSchema: entry.inputSchema }]
      : [],
  )
}

/** Rebuilds the session-history prompt from the normalized request received by the custom ACP transport. */
export function promptFromEffectRequest(request: LLMRequest): LanguageModelV3Prompt {
  const system = request.system
    .map((part) => part.text)
    .filter(Boolean)
    .join("\n\n")
  const pending: UserContent = []
  const messages = request.messages.flatMap((input, index): LanguageModelV3Message[] => {
    if (input.role !== "tool") return messageOutput(input)
    const lowered = toolMessageOutput(input)
    pending.push(...lowered.media)
    if (request.messages[index + 1]?.role === "tool" || pending.length === 0) return lowered.messages
    const media = [...pending]
    pending.length = 0
    return [
      ...lowered.messages,
      {
        role: "user" as const,
        content: [{ type: "text" as const, text: "Attached media from tool result:" }, ...media],
      },
    ]
  })
  return system ? [{ role: "system", content: system }, ...messages] : messages
}

function messageOutput(input: Exclude<LLMRequest["messages"][number], ToolMessage>): LanguageModelV3Message[] {
  switch (input.role) {
    case "system":
      return []
    case "user":
      return [
        { role: "user", content: input.content.flatMap(userPart), providerOptions: metadataProviderOptions(input.native) },
      ]
    case "assistant":
      return [
        {
          role: "assistant",
          content: input.content.flatMap(assistantPart),
          providerOptions: metadataProviderOptions(input.native),
        },
      ]
  }
}

function toolMessageOutput(input: ToolMessage): { messages: LanguageModelV3Message[]; media: UserContent } {
  const media: UserContent = []
  const content = input.content.flatMap((part): ToolContent[] => {
    const approval = hostFields(part.native)?.approval as { approved?: unknown; reason?: unknown } | undefined
    if (part.name === "tool-approval-response" && approval) {
      return [
        {
          type: "tool-approval-response" as const,
          approvalId: part.id,
          approved: approval.approved === true,
          reason: typeof approval.reason === "string" ? approval.reason : undefined,
          providerOptions: metadataProviderOptions(part.native),
        },
      ]
    }
    if (part.type !== "tool-result" || part.result.type !== "content") return toolResultPart(part)
    const value = part.result.value.filter((item) => {
      if (item.type !== "file") return true
      if (!/^(image|audio|video)\//.test(item.mime) && item.mime !== "application/pdf") return true
      media.push({
        type: "file",
        mediaType: item.mime,
        data: fileData(Media.fromToolFile(item)),
        filename: item.name,
      })
      return false
    })
    return toolResultPart({
      ...part,
      result:
        value.length === 0
          ? { type: "text", value: "Media attached in the following user message." }
          : { ...part.result, value },
    })
  })
  return {
    messages: content.length ? ([{ role: "tool", content }] satisfies LanguageModelV3Message[]) : [],
    media,
  }
}

function userPart(part: ContentPart): UserContent {
  if (part.type === "text")
    return [{ type: "text", text: part.text, providerOptions: metadataProviderOptions(part.native) }]
  if (part.type === "media") return [filePart(part.media, part.filename, part.native)]
  return []
}

function assistantPart(part: ContentPart): AssistantContent {
  switch (part.type) {
    case "text":
      return [{ type: "text", text: part.text, providerOptions: metadataProviderOptions(part.native) }]
    case "media":
      return [filePart(part.media, part.filename, part.native)]
    case "reasoning":
      return [{ type: "reasoning", text: part.text, providerOptions: metadataProviderOptions(part.native) }]
    case "tool-call":
      return [
        {
          type: "tool-call",
          toolCallId: part.id,
          toolName: part.name,
          input: part.input,
          providerExecuted: part.providerExecuted,
          providerOptions: metadataProviderOptions(part.native),
        },
      ]
    case "tool-result":
      return toolResultPart(part)
    default:
      return []
  }
}

function filePart(media: Media.Asset, filename: string | undefined, native: NativeMetadata | undefined) {
  const preserved = hostFields(native)?.data
  return {
    type: "file" as const,
    mediaType: media.mediaType,
    data: (preserved ?? fileData(media)) as FilePart["data"],
    filename,
    providerOptions: metadataProviderOptions(native),
  }
}

function fileData(media: Media.Asset): FilePart["data"] {
  const source = media.source
  if (source.type === "bytes" || source.type === "base64") return source.data
  if (source.type === "url") return new URL(source.url)
  throw new Error(`Vibe cannot forward provider media reference ${source.provider}/${source.id}`)
}

function toolResultPart(part: ContentPart): ToolResultContent[] {
  if (part.type !== "tool-result") return []
  const preserved = hostFields(part.native)?.output as LanguageModelV3ToolResultOutput | undefined
  return [
    {
      type: "tool-result",
      toolCallId: part.id,
      toolName: part.name,
      output: preserved ?? toolOutput(part.result),
      providerOptions: metadataProviderOptions(part.native),
    },
  ]
}

function toolOutput(result: ToolResultValue): LanguageModelV3ToolResultOutput {
  switch (result.type) {
    case "text":
      return { type: "text", value: stringify(result.value) }
    case "error":
      return { type: "error-text", value: stringify(result.value) }
    case "json":
      return { type: "json", value: result.value as JSONValue }
    case "content":
      return {
        type: "content",
        value: result.value.map((item) => {
          if (item.type === "text") return { type: "text", text: item.text }
          const data = /^data:[^;,]+(?:;[^,]*)*;base64,(.*)$/s.exec(item.uri)?.[1]
          const image = item.mime.toLowerCase().startsWith("image/")
          if (data !== undefined)
            return image
              ? { type: "image-data", data, mediaType: item.mime }
              : { type: "file-data", data, mediaType: item.mime, filename: item.name }
          return image ? { type: "image-url", url: item.uri } : { type: "file-url", url: item.uri }
        }),
      }
  }
}

function metadataProviderOptions(input: NativeMetadata | undefined): SharedV3ProviderOptions | undefined {
  if (!input) return undefined
  const { [HOST_KEY]: _, ...providerOptions } = input
  return Object.keys(providerOptions).length > 0 ? (providerOptions as SharedV3ProviderOptions) : undefined
}

const stringify = (value: unknown) => (typeof value === "string" ? value : JSON.stringify(value) ?? String(value))
