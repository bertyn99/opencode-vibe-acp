import { createHmac, randomBytes, timingSafeEqual } from "node:crypto"
import { createServer, type Server, type Socket } from "node:net"
import type { LanguageModelV3Prompt } from "@ai-sdk/provider"
import { Cause, Effect, Exit, Option, Schema, Scope, Semaphore } from "effect"
import type { AcpStdioMcpServer, PermissionRequest, ToolCallUpdate } from "../acp/types"
import { hostCallId, type HostCall } from "../host-calls"

export const SUBAGENT_BRIDGE_SERVER = "opencode-host"
export const SUBAGENT_BRIDGE_PREFIX = "mcp_opencode_host"
export const SUBAGENT_TOOL = "subagent"
export const SUBAGENT_TOKEN_ENV = "VIBE_SUBAGENT_BRIDGE_TOKEN"

/** Uses the current JavaScript runtime when it can run a script; compiled hosts need `node` on PATH. */
export function subagentBridgeCommand(execPath = process.execPath): string {
  const binary = (execPath.split(/[\\/]/).at(-1) ?? "").replace(/\.[^.]+$/, "").toLowerCase()
  return binary === "node" || binary === "nodejs" || binary === "bun" ? execPath : "node"
}

export class SubagentBridgeError extends Schema.TaggedError<SubagentBridgeError>()("SubagentBridgeError", {
  message: Schema.String,
  cause: Schema.optional(Schema.Unknown),
}) {
  constructor(message: string, cause?: unknown) {
    super({ message, cause })
  }
}

export interface SubagentToolSpec {
  readonly name: string
  readonly description?: string
  readonly inputSchema?: unknown
}

export type SubagentContent =
  | { readonly type: "text"; readonly text: string }
  | { readonly type: "image"; readonly data: string; readonly mimeType: string }

export interface SubagentResult {
  readonly content: readonly SubagentContent[]
  readonly isError: boolean
}

export interface SubagentContinuation {
  readonly sessionID: string
  readonly callID: string
  readonly result: SubagentResult
}

/** The live Vibe turn a parked call is handed to. `false` means the call must wait for native tools to settle. */
export interface SubagentTurn {
  emit(call: HostCall): Effect.Effect<boolean, Error>
}

export interface SubagentTurnHandle {
  readonly release: Effect.Effect<void>
}

export interface SubagentBridgeOptions {
  readonly script: string
  readonly command?: string
  readonly debug?: (message: string, data?: unknown) => void
}

interface Connection {
  readonly socket: Socket
  sessionID?: string
  buffer: string
  hello: boolean
}

interface Park {
  readonly sessionID: string
  readonly callID: string
  readonly rpcId: string
  readonly input: unknown
  readonly connection: Connection
  state: "waiting" | "injected"
}

interface TurnRegistration {
  readonly token: symbol
  readonly turn: SubagentTurn
}

const HelloFrame = Schema.Struct({
  kind: Schema.Literal("hello"),
  session: Schema.String,
  token: Schema.String,
})
const CallFrame = Schema.Struct({
  kind: Schema.Literal("call"),
  rpcId: Schema.String,
  tool: Schema.String,
  input: Schema.optional(Schema.Unknown),
})
const CancelFrame = Schema.Struct({
  kind: Schema.Literal("cancel"),
  rpcId: Schema.String,
})
const Frame = Schema.Union([HelloFrame, CallFrame, CancelFrame])
type Frame = typeof Frame.Type

/** Private, loopback-only MCP transport for OpenCode's native subagent tool. */
export class SubagentBridge {
  private readonly secret = randomBytes(32)
  private readonly generation = randomBytes(8).toString("hex")
  private readonly command: string
  private readonly startLock = Semaphore.makeUnsafe(1)
  private server: Server | undefined
  private port: number | undefined
  private readonly sockets = new Set<Socket>()
  private readonly connections = new Map<string, Connection>()
  /** `undefined` is a known empty tool set; an absent key means no host tool list has arrived yet. */
  private readonly tools = new Map<string, SubagentToolSpec | undefined>()
  private readonly turns = new Map<string, TurnRegistration>()
  private readonly parks = new Map<string, Park>()
  private readonly bridgedCallIds = new Map<string, Set<string>>()
  private sequence = 0
  private disposed = false

  constructor(private readonly options: SubagentBridgeOptions) {
    this.command = options.command ?? "node"
  }

  /** Starts the listener and binds its lifetime to the plugin scope. */
  static make(options: SubagentBridgeOptions): Effect.Effect<SubagentBridge, Error, Scope.Scope> {
    return Effect.gen(function* () {
      const bridge = new SubagentBridge(options)
      yield* Effect.acquireRelease(bridge.start(), () => bridge.dispose())
      return bridge
    })
  }

  start(): Effect.Effect<void, Error> {
    return this.startLock.withPermit(
      Effect.suspend(() => {
        if (this.disposed) return Effect.fail(new SubagentBridgeError("The subagent bridge is disposed"))
        if (this.server) return Effect.void
        return Effect.gen({ self: this }, function* () {
          const server = yield* Effect.try({
            try: () => createServer((socket) => this.onSocket(socket)),
            catch: (cause) => new SubagentBridgeError("Could not create the subagent bridge listener", cause),
          })
          this.server = server
          yield* Effect.callback<void, Error>((resume) => {
            const onError = (cause: Error) => {
              resume(Effect.fail(new SubagentBridgeError("Could not bind the subagent bridge listener", cause)))
            }
            server.once("error", onError)
            server.listen(0, "127.0.0.1", () => {
              server.off("error", onError)
              const address = server.address()
              if (!address || typeof address === "string") {
                resume(Effect.fail(new SubagentBridgeError("The subagent bridge did not bind a TCP port")))
                return
              }
              this.port = address.port
              server.on("error", (error) => this.options.debug?.("subagent bridge server error", String(error)))
              resume(Effect.void)
            })
            return Effect.sync(() => server.off("error", onError))
          }).pipe(
            Effect.catch((error: Error) =>
              Effect.gen({ self: this }, function* () {
                this.server = undefined
                this.port = undefined
                server.close()
                return yield* Effect.fail(error)
              }),
            ),
          )
        })
      }),
    )
  }

  /** The per-session stdio descriptor passed on `session/new` and `session/resume`. */
  descriptor(sessionID: string): AcpStdioMcpServer | undefined {
    if (this.disposed || this.port === undefined) return undefined
    return {
      name: SUBAGENT_BRIDGE_SERVER,
      command: this.command,
      args: [this.options.script, `--port=${this.port}`, `--session=${sessionID}`],
      env: [{ name: SUBAGENT_TOKEN_ENV, value: this.token(sessionID) }],
    }
  }

  setTools(sessionID: string, tools: readonly SubagentToolSpec[] | undefined): Effect.Effect<void> {
    return Effect.sync(() => {
      if (tools === undefined) return
      const subagent = tools.find((tool) => tool.name === SUBAGENT_TOOL)
      this.tools.set(sessionID, subagent)
      const connection = this.connections.get(sessionID)
      if (connection) this.sendTools(connection)
    })
  }

  /** Whether the host has supplied this session's tool list, including an explicitly empty list. */
  hasToolList(sessionID: string): boolean {
    return this.tools.has(sessionID)
  }

  instruction(sessionID: string): string | undefined {
    if (!this.tools.get(sessionID)) return undefined
    const example = `async function main() { return await tools.${SUBAGENT_BRIDGE_PREFIX}.${SUBAGENT_TOOL}({ agent: "general", description: "Short task title", prompt: "Task for the child" }) }`
    return [
      "<opencode-system>",
      "OpenCode subagent delegation is enabled for this session. Use OpenCode's native `subagent` tool so its child session is visible and clickable in OpenCode.",
      `Vibe exposes that tool programmatically, not as a top-level tool. Call \`run_typescript\` with \`{"code": ${JSON.stringify(example)}}\`, replacing the example arguments with the task and the host tool's schema.`,
      "Do not call Vibe's native `agents.spawn` or `task` delegation tools. Do not wait or poll for the child: it runs in the background and its result arrives as a later message. Finish the remaining work and end the turn after starting it.",
      "</opencode-system>",
    ].join("\n")
  }

  registerTurn(sessionID: string, turn: SubagentTurn): Effect.Effect<SubagentTurnHandle> {
    return Effect.sync(() => {
      const registration: TurnRegistration = { token: Symbol(sessionID), turn }
      this.turns.set(sessionID, registration)
      let released = false
      return {
        release: Effect.suspend(() => {
          if (released) return Effect.void
          released = true
          return Effect.sync(() => {
            if (this.turns.get(sessionID)?.token !== registration.token) return
            this.turns.delete(sessionID)
            this.bridgedCallIds.delete(sessionID)
            for (const park of this.parksFor(sessionID)) {
              this.failPark(park, new Error("The Vibe turn ended before OpenCode returned the subagent result"))
            }
          })
        }),
      }
    })
  }

  /** Marks and suppresses the ACP announcement of the bridged MCP call itself. */
  observeUpdate(sessionID: string, update: ToolCallUpdate): boolean {
    if (!update.toolCallId || !this.isBridgedName(update._meta?.tool_name ?? update.name ?? update.kind)) return false
    const ids = this.bridgedCallIds.get(sessionID) ?? new Set<string>()
    if (update.status === "completed" || update.status === "failed") ids.delete(update.toolCallId)
    else ids.add(update.toolCallId)
    if (ids.size > 0) this.bridgedCallIds.set(sessionID, ids)
    else this.bridgedCallIds.delete(sessionID)
    return true
  }

  ownsPermission(sessionID: string, toolCall: PermissionRequest["toolCall"] | string): boolean {
    const id = typeof toolCall === "string" ? toolCall : toolCall?.toolCallId
    const name =
      typeof toolCall === "object"
        ? (toolCall?._meta?.tool_name ?? toolCall?.name ?? toolCall?.kind)
        : undefined
    return (id !== undefined && (this.bridgedCallIds.get(sessionID)?.has(id) ?? false)) || this.isBridgedName(name)
  }

  /** Matches the last tool message, wherever it sits; earlier replayed results are history. */
  matchContinuation(sessionID: string, prompt: LanguageModelV3Prompt): SubagentContinuation | undefined {
    for (let index = prompt.length - 1; index >= 0; index--) {
      const message = prompt[index]!
      if (message.role !== "tool") continue
      for (const part of message.content) {
        if (part.type !== "tool-result") continue
        const park = this.parks.get(this.key(sessionID, part.toolCallId))
        if (park) return { sessionID, callID: park.callID, result: resultOf(part) }
      }
      return undefined
    }
    return undefined
  }

  /** Returns false for a late or not-yet-injected result, which the caller must discard or fail closed. */
  resolveContinuation(continuation: SubagentContinuation): Effect.Effect<boolean> {
    return Effect.sync(() => {
      const key = this.key(continuation.sessionID, continuation.callID)
      const park = this.parks.get(key)
      if (!park || park.state !== "injected") return false
      this.parks.delete(key)
      this.replyPark(park, continuation.result)
      return true
    })
  }

  failContinuation(continuation: SubagentContinuation, error: Error): Effect.Effect<void> {
    return Effect.sync(() => {
      const park = this.parks.get(this.key(continuation.sessionID, continuation.callID))
      if (park) this.failPark(park, error)
    })
  }

  /** Injects a call that was waiting for Vibe's other native tool calls to settle. */
  releaseWaiting(sessionID: string): Effect.Effect<boolean, Error> {
    return Effect.suspend(() => {
      const park = this.parksFor(sessionID).find((candidate) => candidate.state === "waiting")
      return park ? this.emitPark(park) : Effect.succeed(false)
    })
  }

  failTurn(sessionID: string, error: Error): Effect.Effect<void> {
    return Effect.sync(() => {
      for (const park of this.parksFor(sessionID)) this.failPark(park, error)
    })
  }

  failSession(sessionID: string, error: Error): Effect.Effect<void> {
    return Effect.sync(() => {
      for (const park of this.parksFor(sessionID)) this.failPark(park, error)
      this.turns.delete(sessionID)
      this.tools.delete(sessionID)
      this.bridgedCallIds.delete(sessionID)
      const connection = this.connections.get(sessionID)
      if (connection) connection.socket.destroy()
      this.connections.delete(sessionID)
    })
  }

  dispose(): Effect.Effect<void> {
    return Effect.sync(() => {
      if (this.disposed) return
      this.disposed = true
      for (const park of [...this.parks.values()]) {
        this.failPark(park, new Error("The subagent bridge was disposed"))
      }
      for (const socket of this.sockets) socket.destroy()
      this.sockets.clear()
      this.connections.clear()
      this.turns.clear()
      this.tools.clear()
      this.bridgedCallIds.clear()
      this.server?.close()
      this.server = undefined
      this.port = undefined
    })
  }

  private isBridgedName(raw: string | null | undefined): boolean {
    const name = (raw ?? "").toLowerCase().replace(/[.-]/g, "_")
    return name.startsWith(`${SUBAGENT_BRIDGE_PREFIX}_`)
  }

  private onSocket(socket: Socket): void {
    if (this.disposed) {
      socket.destroy()
      return
    }
    this.sockets.add(socket)
    const connection: Connection = { socket, buffer: "", hello: false }
    socket.setEncoding("utf8")
    socket.on("data", (chunk: string) => {
      connection.buffer += chunk
      for (let index = connection.buffer.indexOf("\n"); index >= 0; index = connection.buffer.indexOf("\n")) {
        const line = connection.buffer.slice(0, index).trim()
        connection.buffer = connection.buffer.slice(index + 1)
        if (!line) continue
        const frame = decodeFrame(line)
        if (!frame) {
          socket.destroy()
          return
        }
        const exit = Effect.runSyncExit(this.onFrame(connection, frame))
        if (Exit.isFailure(exit)) {
          this.options.debug?.("subagent bridge frame failed", String(Cause.squash(exit.cause)))
          socket.destroy()
          return
        }
        if (socket.destroyed) return
      }
    })
    socket.once("close", () => {
      const exit = Effect.runSyncExit(this.onClose(connection))
      if (Exit.isFailure(exit)) this.options.debug?.("subagent bridge close failed", String(Cause.squash(exit.cause)))
    })
    socket.once("error", () => {})
  }

  private onClose(connection: Connection): Effect.Effect<void> {
    return Effect.sync(() => {
      this.sockets.delete(connection.socket)
      if (connection.sessionID && this.connections.get(connection.sessionID) === connection) {
        this.connections.delete(connection.sessionID)
      }
      for (const park of [...this.parks.values()]) {
        if (park.connection === connection) this.failPark(park, new Error("The subagent bridge connection closed"))
      }
    })
  }

  private onFrame(connection: Connection, frame: Frame): Effect.Effect<void, Error> {
    if (!connection.hello) {
      return Effect.gen({ self: this }, function* () {
        if (frame.kind !== "hello" || !frame.session || !this.validToken(frame.session, frame.token)) {
          connection.socket.destroy()
          return
        }
        connection.hello = true
        connection.sessionID = frame.session
        const previous = this.connections.get(frame.session)
        if (previous && previous !== connection) previous.socket.destroy()
        this.connections.set(frame.session, connection)
        this.sendTools(connection)
      })
    }
    if (frame.kind === "call") return this.onCall(connection, frame)
    if (frame.kind === "cancel") {
      return Effect.sync(() => {
        const park = [...this.parks.values()].find(
          (candidate) => candidate.connection === connection && candidate.rpcId === frame.rpcId,
        )
        if (park) this.failPark(park, new Error("Vibe cancelled the bridged subagent call"))
      })
    }
    return Effect.sync(() => connection.socket.destroy())
  }

  private onCall(connection: Connection, frame: Extract<Frame, { kind: "call" }>): Effect.Effect<void, Error> {
    return Effect.gen({ self: this }, function* () {
      const sessionID = connection.sessionID
      if (!sessionID) {
        connection.socket.destroy()
        return
      }
      const fail = (text: string) =>
        Effect.sync(() => this.reply(connection, frame.rpcId, { content: [{ type: "text", text }], isError: true }))
      if (frame.tool !== SUBAGENT_TOOL || !this.tools.get(sessionID)) {
        return yield* fail(`The bridged tool ${frame.tool} is not advertised for this session`)
      }
      if (this.parksFor(sessionID).length > 0) {
        return yield* fail("A bridged subagent call is already outstanding for this turn")
      }
      const park: Park = {
        sessionID,
        callID: hostCallId(this.generation, ++this.sequence),
        rpcId: frame.rpcId,
        input: frame.input ?? {},
        connection,
        state: "waiting",
      }
      this.parks.set(this.key(sessionID, park.callID), park)
      yield* this.emitPark(park).pipe(Effect.asVoid)
    })
  }

  private emitPark(park: Park): Effect.Effect<boolean, Error> {
    return Effect.gen({ self: this }, function* () {
      const turn = this.turns.get(park.sessionID)?.turn
      if (!turn) {
        this.failPark(park, new Error("There is no live Vibe stream to carry the subagent call"))
        return false
      }
      return yield* turn
        .emit({ id: park.callID, tool: SUBAGENT_TOOL, input: park.input })
        .pipe(
          Effect.tap((injected) =>
            Effect.sync(() => {
              if (injected) park.state = "injected"
            }),
          ),
          Effect.catch((error: Error) =>
            Effect.sync(() => {
              this.failPark(park, error)
              return false
            }),
          ),
        )
    })
  }

  private sendTools(connection: Connection): void {
    if (!connection.sessionID || !this.tools.has(connection.sessionID)) return
    const tool = this.tools.get(connection.sessionID)
    this.send(connection, {
      kind: "tools",
      tools: tool
        ? [
            {
              name: tool.name,
              ...(tool.description ? { description: tool.description } : {}),
              inputSchema: tool.inputSchema ?? { type: "object", properties: {} },
            },
          ]
        : [],
    })
  }

  private reply(connection: Connection, rpcId: string, result: SubagentResult): void {
    this.send(connection, {
      kind: "result",
      rpcId,
      ok: !result.isError,
      ...(result.isError ? { isError: true } : {}),
      content: result.content,
    })
  }

  private replyPark(park: Park, result: SubagentResult): void {
    this.reply(park.connection, park.rpcId, result)
  }

  private failPark(park: Park, error: Error): void {
    if (!this.parks.delete(this.key(park.sessionID, park.callID))) return
    this.replyPark(park, { content: [{ type: "text", text: error.message }], isError: true })
  }

  private parksFor(sessionID: string): Park[] {
    return [...this.parks.values()].filter((park) => park.sessionID === sessionID)
  }

  private key(sessionID: string, callID: string): string {
    return `${sessionID}|${callID}`
  }

  private token(sessionID: string): string {
    return createHmac("sha256", this.secret).update(sessionID).digest("hex")
  }

  private validToken(sessionID: string, token: string): boolean {
    const expected = Buffer.from(this.token(sessionID))
    const actual = Buffer.from(token)
    return expected.length === actual.length && timingSafeEqual(expected, actual)
  }

  private send(connection: Connection, frame: Record<string, unknown>): void {
    if (connection.socket.destroyed) return
    try {
      connection.socket.write(`${JSON.stringify(frame)}\n`)
    } catch (error) {
      this.options.debug?.("subagent bridge send failed", String(error))
    }
  }
}

function decodeFrame(line: string): Frame | undefined {
  try {
    return Option.getOrUndefined(Schema.decodeUnknownOption(Frame)(JSON.parse(line)))
  } catch {
    return undefined
  }
}

type ToolResultPart = Extract<
  Extract<LanguageModelV3Prompt[number], { role: "tool" }>["content"][number],
  { type: "tool-result" }
>

/** Converts an AI SDK tool-result part into the MCP result returned to Vibe. */
function resultOf(part: ToolResultPart): SubagentResult {
  const output = part.output
  switch (output.type) {
    case "text":
      return { content: [{ type: "text", text: output.value }], isError: false }
    case "json":
      return { content: [{ type: "text", text: JSON.stringify(output.value) }], isError: false }
    case "error-text":
      return { content: [{ type: "text", text: output.value }], isError: true }
    case "error-json":
      return { content: [{ type: "text", text: JSON.stringify(output.value) }], isError: true }
    case "execution-denied":
      return {
        content: [{ type: "text", text: output.reason ?? "The tool call was denied." }],
        isError: true,
      }
    case "content": {
      const content: SubagentContent[] = []
      for (const block of output.value) {
        if (block.type === "text") {
          content.push({ type: "text", text: block.text })
        } else if (
          (block.type === "file-data" || block.type === "image-data") &&
          block.mediaType.startsWith("image/")
        ) {
          content.push({ type: "image", data: block.data, mimeType: block.mediaType })
        } else {
          content.push({ type: "text", text: `[attachment: ${block.type}]` })
        }
      }
      return {
        content: content.length > 0 ? content : [{ type: "text", text: "The call completed." }],
        isError: false,
      }
    }
  }
}
