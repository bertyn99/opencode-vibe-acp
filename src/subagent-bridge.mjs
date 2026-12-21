// Stdio MCP client for the plugin's loopback subagent bridge. Vibe spawns this
// script from the `mcpServers` entry; tool calls are parked until the plugin
// returns the result of OpenCode's native execution.
import net from "node:net"
import process from "node:process"

const arg = (name) => {
  const prefix = `--${name}=`
  return process.argv.slice(2).find((value) => value.startsWith(prefix))?.slice(prefix.length)
}

const port = Number(arg("port"))
const session = arg("session")
const token = process.env.VIBE_SUBAGENT_BRIDGE_TOKEN
const socket = net.connect(port, "127.0.0.1")
const parked = new Map()
let tools = null
let connected = false
let buffer = ""
const heldLists = []
let holdTimer
const HOLD_MS = 2000

const answerList = (id) => {
  write({ jsonrpc: "2.0", id, result: { tools: tools ?? [] } })
}
const releaseLists = () => {
  clearTimeout(holdTimer)
  holdTimer = undefined
  for (const id of heldLists.splice(0)) answerList(id)
}
const expireLists = () => {
  if (heldLists.length === 0) return
  process.stderr.write(`bridge: the plugin sent no tool list within ${HOLD_MS} ms; answering empty\n`)
  releaseLists()
}

const write = (message) => process.stdout.write(`${JSON.stringify(message)}\n`)
const send = (frame) => {
  if (connected && !socket.destroyed) socket.write(`${JSON.stringify(frame)}\n`)
}
const answer = (rpcId, result) => {
  const id = parked.get(rpcId)
  parked.delete(rpcId)
  if (id === undefined) return
  write({
    jsonrpc: "2.0",
    id,
    result: {
      content: result.content ?? [{ type: "text", text: "The subagent bridge returned no result" }],
      ...(result.ok === true && result.isError !== true ? {} : { isError: true }),
    },
  })
}
const failAll = (text) => {
  for (const rpcId of [...parked.keys()]) answer(rpcId, { ok: false, content: [{ type: "text", text }] })
}

socket.setEncoding("utf8")
socket.on("connect", () => {
  connected = true
  send({ kind: "hello", token, session })
})
socket.on("data", (chunk) => {
  buffer += chunk
  for (let index = buffer.indexOf("\n"); index >= 0; index = buffer.indexOf("\n")) {
    const line = buffer.slice(0, index).trim()
    buffer = buffer.slice(index + 1)
    if (!line) continue
    let frame
    try {
      frame = JSON.parse(line)
    } catch {
      continue
    }
    if (frame?.kind === "tools") {
      tools = Array.isArray(frame.tools) ? frame.tools : []
      releaseLists()
    } else if (frame?.kind === "result" && typeof frame.rpcId === "string") {
      answer(frame.rpcId, frame)
    }
  }
})
socket.on("close", () => {
  connected = false
  releaseLists()
  failAll("The subagent bridge connection closed before OpenCode returned a result")
})
socket.on("error", () => {})

const handle = (message) => {
  if (message.id === undefined) {
    if (message.method === "notifications/cancelled" && message.params?.requestId !== undefined) {
      const rpcId = String(message.params.requestId)
      if (parked.has(rpcId)) send({ kind: "cancel", rpcId })
    }
    return
  }
  const id = message.id
  switch (message.method) {
    case "initialize":
      write({
        jsonrpc: "2.0",
        id,
        result: {
          protocolVersion: typeof message.params?.protocolVersion === "string" ? message.params.protocolVersion : "2025-06-18",
          capabilities: { tools: { listChanged: false } },
          serverInfo: { name: "opencode-subagent-bridge", version: "1" },
        },
      })
      return
    case "ping":
      write({ jsonrpc: "2.0", id, result: {} })
      return
    case "tools/list":
      if (tools !== null) {
        answerList(id)
        return
      }
      heldLists.push(id)
      if (holdTimer === undefined) holdTimer = setTimeout(expireLists, HOLD_MS)
      return
    case "tools/call": {
      const name = String(message.params?.name ?? "")
      if (tools !== null && !tools.some((tool) => tool.name === name)) {
        write({
          jsonrpc: "2.0",
          id,
          result: {
            content: [{ type: "text", text: `The bridged tool ${name} is not advertised for this session` }],
            isError: true,
          },
        })
        return
      }
      if (!connected) {
        write({
          jsonrpc: "2.0",
          id,
          result: {
            content: [{ type: "text", text: "The subagent bridge is not connected to the plugin" }],
            isError: true,
          },
        })
        return
      }
      const rpcId = String(id)
      parked.set(rpcId, id)
      send({ kind: "call", rpcId, tool: name, input: message.params?.arguments ?? {} })
      return
    }
    default:
      write({ jsonrpc: "2.0", id, error: { code: -32601, message: `method not found: ${String(message.method)}` } })
  }
}

let input = ""
process.stdin.setEncoding("utf8")
process.stdin.on("data", (chunk) => {
  input += chunk
  for (let index = input.indexOf("\n"); index >= 0; index = input.indexOf("\n")) {
    const line = input.slice(0, index).trim()
    input = input.slice(index + 1)
    if (!line) continue
    try {
      handle(JSON.parse(line))
    } catch {
      // Ignore malformed wire input; the peer can retry with a valid frame.
    }
  }
})
process.stdin.on("end", () => process.exit(0))
