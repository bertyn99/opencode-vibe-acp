import type { ClientCapabilities } from "./types"

export interface CapabilityOptions {
  /** Advertise `elicitation.form` so vibe-acp enables `ask_user_question`. */
  elicitation?: boolean
  /** Advertise `elicitation.url` so the agent may ask the user to open a URL and fill it in. */
  elicitationUrl?: boolean
  /** Advertise `_meta["browser-auth-delegated"]` and `_meta["terminal-auth"]`. */
  auth?: boolean
  /** Advertise `subagents` so the agent may spawn named child sessions (`subagent_update`). */
  subagents?: boolean
  /** Advertise `session.notices` so the agent may send user-facing `notice` session updates. */
  notices?: boolean
  /** Opt-in client-delegated filesystem and terminal capabilities. */
  delegateTools?: { fs?: boolean; terminal?: boolean }
}

/**
 * Builds the `clientCapabilities` object sent during ACP `initialize`.
 * Calling with no arguments (e.g. from the model probe) returns `{}` so probe sessions never advertise UI or tool callbacks.
 */
export function buildClientCapabilities(options: CapabilityOptions = {}): ClientCapabilities {
  const capabilities: ClientCapabilities = {}
  if (options.elicitation) {
    capabilities.elicitation = { form: {} }
  }
  if (options.elicitationUrl && capabilities.elicitation) {
    capabilities.elicitation.url = {}
  }
  if (options.subagents) {
    capabilities.subagents = {}
  }
  if (options.notices) {
    capabilities.session = { notices: {} }
  }
  if (options.delegateTools?.fs) {
    capabilities.fs = { readTextFile: true, writeTextFile: true }
  }
  if (options.delegateTools?.terminal) {
    capabilities.terminal = true
  }
  if (options.auth) {
    capabilities._meta = {
      "browser-auth-delegated": true,
      "terminal-auth": true,
    }
  }
  return capabilities
}
