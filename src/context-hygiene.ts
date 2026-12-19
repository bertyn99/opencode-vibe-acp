/**
 * Hygiene for the request context OpenCode builds before a Vibe request (`session.hook("context")`).
 *
 * OpenCode injects MCP connection failures into the session as synthetic assistant text parts
 * (ordinal 0 of an assistant message, e.g. `MCP server 'x' failed to connect: mcp_transport_failed.
 * MCP server 'y' failed to connect: authentication was rejected.`). Left in place they ride in
 * every later prompt, mislead the model into "fixing" the failure, and can be picked up as the
 * session title. The filter below removes exactly those parts — assistant-role text that is nothing
 * but MCP connection-failure reporting — and drops messages left empty. User messages, tool parts
 * and genuine assistant replies (which merely mention a failure in prose) are never touched.
 */

/** Minimal structural view of a request message, enough for the noise filter. */
export interface ContextMessageLike {
  readonly role: string
  readonly content: unknown
}

/**
 * True when a text is nothing but MCP connection-failure reporting: one or more
 * `MCP server '<name>' failed to connect: <reason>` segments and nothing else. A reason is read as
 * dot-free, so a genuine reply that opens like a report but continues in prose is kept, and a reason
 * containing dots (e.g. `ECONNREFUSED 127.0.0.1`) is left in place rather than risking a false positive.
 */
export function isMcpNoiseText(text: string): boolean {
  let rest = text.trim()
  if (rest === "") return false
  let segments = 0
  while (rest.length > 0) {
    const start = /^\s*MCP server\s+'[^']*'\s+failed to connect:\s*/i.exec(rest)
    if (!start) return false
    segments++
    rest = rest.slice(start[0].length)
    const dot = rest.indexOf(".")
    if (dot === -1) break
    const after = rest.slice(dot + 1).trim()
    if (after === "") break
    if (!/^MCP server\s+'/i.test(after)) return false
    rest = after
  }
  return segments > 0
}

/** True when a content part is a text part carrying nothing but MCP connection-failure reporting. */
function isMcpNoisePart(part: unknown): boolean {
  if (typeof part !== "object" || part === null) return false
  const candidate = part as { readonly type?: unknown; readonly text?: unknown }
  return candidate.type === "text" && typeof candidate.text === "string" && isMcpNoiseText(candidate.text)
}

/**
 * Returns the messages with MCP connection-failure noise removed: matching text parts are stripped
 * from assistant messages, and an assistant message left with no content at all is dropped.
 * Untouched messages are returned as the same object references.
 */
export function filterMcpNoise<M extends ContextMessageLike>(messages: readonly M[]): M[] {
  const kept: M[] = []
  for (const message of messages) {
    if (message.role !== "assistant" || !Array.isArray(message.content)) {
      kept.push(message)
      continue
    }
    const parts = message.content as readonly unknown[]
    const content = parts.filter((part) => !isMcpNoisePart(part))
    if (content.length === parts.length) {
      kept.push(message)
      continue
    }
    if (content.length > 0) kept.push({ ...message, content } as unknown as M)
  }
  return kept
}
