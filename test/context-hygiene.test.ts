import { describe, expect, test } from "bun:test"
import { filterMcpNoise, isMcpNoiseText } from "../src/context-hygiene"

/** Real injected formats observed in OpenCode's session DB (ordinal-0 assistant text parts). */
const SINGLE = "MCP server 'inspira-ui' failed to connect: mcp_transport_failed."
const MULTI =
  "MCP server 'inspira-ui' failed to connect: mcp_transport_failed. MCP server 'umami' failed to connect: mcp_transport_failed. MCP server 'xapi' failed to connect: authentication was rejected."
const MANY =
  "MCP server 'clipboard-vision' failed to connect: mcp_transport_failed. MCP server 'inspira-ui' failed to connect: mcp_transport_failed. MCP server 'jdc-cms-dev' failed to connect: mcp_transport_failed. MCP server 'linear' failed to connect: mcp_transport_failed. MCP server 'mcp-image' failed to connect: mcp_transport_failed. MCP server 'mcp-linkedin' failed to connect: mcp_transport_failed. MCP server 'search-console' failed to connect: mcp_transport_failed. MCP server 'zai-mcp-server' failed to connect: mcp_transport_failed."

describe("isMcpNoiseText", () => {
  test("matches the real single- and multi-server injection formats", () => {
    expect(isMcpNoiseText(SINGLE)).toBe(true)
    expect(isMcpNoiseText(MULTI)).toBe(true)
    expect(isMcpNoiseText(MANY)).toBe(true)
    expect(isMcpNoiseText("MCP server 'jdc-cms-dev' failed to connect: mcp_http_error.")).toBe(true)
  })

  test("matches a report without a trailing period", () => {
    expect(isMcpNoiseText("MCP server 'a' failed to connect: mcp_transport_failed")).toBe(true)
  })

  test("keeps genuine replies that open like a report but continue in prose", () => {
    expect(isMcpNoiseText(`${SINGLE} I will retry the connection shortly.`)).toBe(false)
    expect(isMcpNoiseText(`Here is the summary. ${SINGLE}`)).toBe(false)
  })

  test("keeps reasons containing dots rather than risking a false positive", () => {
    expect(isMcpNoiseText("MCP server 'a' failed to connect: ECONNREFUSED 127.0.0.1.")).toBe(false)
  })

  test("rejects empty and unrelated text", () => {
    expect(isMcpNoiseText("")).toBe(false)
    expect(isMcpNoiseText("   ")).toBe(false)
    expect(isMcpNoiseText("hello world")).toBe(false)
  })
})

describe("filterMcpNoise", () => {
  const text = (value: string) => ({ type: "text", text: value })

  test("drops an assistant message left with no content", () => {
    const user = { role: "user", content: [text("hello")] }
    const noise = { role: "assistant", content: [text(MULTI)] }
    const out = filterMcpNoise([user, noise])
    expect(out).toEqual([user])
    expect(out[0]).toBe(user)
  })

  test("strips only the noise part of a mixed assistant message", () => {
    const mixed = {
      role: "assistant",
      content: [text(SINGLE), { type: "reasoning", text: "thinking" }, text("real reply"), { type: "tool-call", toolCallId: "t1" }],
    }
    const out = filterMcpNoise([mixed])
    expect(out).toHaveLength(1)
    expect(out[0]!.content).toEqual([
      { type: "reasoning", text: "thinking" },
      text("real reply"),
      { type: "tool-call", toolCallId: "t1" },
    ])
  })

  test("never touches user messages, even when their text looks like noise", () => {
    const user = { role: "user", content: [text(SINGLE)] }
    expect(filterMcpNoise([user])[0]).toBe(user)
  })

  test("returns untouched messages as the same references", () => {
    const reply = { role: "assistant", content: [text("genuine reply")] }
    const tool = { role: "tool", content: [{ type: "tool-result", toolCallId: "t1" }] }
    const out = filterMcpNoise([reply, tool])
    expect(out[0]).toBe(reply)
    expect(out[1]).toBe(tool)
  })
})
