import type { AcpClient } from "../acp/client"
import {
  AcpRpcError,
  type AccountReadResult,
  type IdentityReadResult,
  type LogLevelResult,
  type TrustStatusResult,
} from "../acp/types"
import type { VibeSessions } from "../sessions"
import type { AgentModeBridge, VibeMode } from "./agent-mode"
import type { ProcessTracker, TrackedProcess } from "./processes"

export interface CommandEditorLike {
  add(command: {
    name: string
    description: string
    execute: (input: { sessionID: string; prompt?: string | { text: string } }) => Promise<void>
  }): void
}

export interface RetryingState {
  category?: string
  detail?: string
}

export interface CommandBridgeDeps {
  client: AcpClient
  sessions: VibeSessions
  agentMode?: AgentModeBridge
  processes?: ProcessTracker
  synthetic: (input: { sessionID: string; text: string; resume?: boolean }) => Promise<void>
  onReload?: () => Promise<void>
  onLogout?: () => Promise<void>
  retryingFor?: (sessionID: string) => RetryingState | undefined
}

const VALID_MODES = ["ask", "accept-edits", "smart-approve", "auto-approve"] as const

export function registerVibeCommands(editor: CommandEditorLike, deps: CommandBridgeDeps) {
  const { client, sessions, synthetic } = deps

  const reply = (sessionID: string, text: string) => synthetic({ sessionID, text, resume: false })

  editor.add({
    name: "vibe-logout",
    description: "Sign Mistral Vibe out (clears its stored credentials)",
    execute: async (input) => {
      const text = await client.logout().then(
        async () => {
          await deps.onLogout?.().catch(() => {})
          return "signed out of Mistral Vibe"
        },
        (error: unknown) => `vibe logout failed: ${formatError(error)}`,
      )
      await reply(input.sessionID, text)
    },
  })

  editor.add({
    name: "vibe-status",
    description: "Show Mistral Vibe sign-in status via ACP `_auth/status`",
    execute: async (input) => {
      const status = await client.request<Record<string, unknown>>("_auth/status", {}).catch((error: unknown) => ({
        error: formatError(error),
      }))
      const sessionId = await sessions.resolveLive(input.sessionID).catch(() => undefined)
      const identity = sessionId
        ? await client.request<IdentityReadResult>("_identity/read", { sessionId }).catch(() => undefined)
        : undefined
      const retrying = deps.retryingFor?.(input.sessionID)
      const parts = [JSON.stringify(status)]
      if (identity?.email || identity?.name) parts.push(`user: ${identity.email ?? identity.name}`)
      if (retrying) parts.push(`retrying: ${[retrying.category, retrying.detail].filter(Boolean).join(" — ") || "active"}`)
      await reply(input.sessionID, `vibe status: ${parts.join(" | ")}`)
    },
  })

  editor.add({
    name: "vibe-mode",
    description: "Show or set the Vibe session mode (ask | accept-edits | smart-approve | auto-approve)",
    execute: async (input) => {
      const arg = promptArgs(input.prompt, "vibe-mode").toLowerCase()
      let message: string
      if (!arg) {
        const current = sessions.modeOfSession(input.sessionID) ?? deps.agentMode?.initialModeFor(input.sessionID)
        message = current
          ? `current vibe mode: ${current} — usage: /vibe-mode <ask|accept-edits|smart-approve|auto-approve>`
          : "usage: /vibe-mode <ask|accept-edits|smart-approve|auto-approve>"
      } else {
        const mode = VALID_MODES.find((candidate): candidate is VibeMode => candidate === arg)
        if (!mode) {
          message = `unknown vibe mode "${arg}" — usage: /vibe-mode <ask|accept-edits|smart-approve|auto-approve>`
        } else {
          deps.agentMode?.markManualOverride(input.sessionID, mode)
          try {
            const applied = await sessions.setMode(input.sessionID, mode)
            message = applied
              ? `vibe mode set to ${applied}`
              : `vibe mode set to ${mode} (will apply when the conversation starts)`
          } catch (error) {
            message = `vibe mode failed: ${formatError(error)}`
          }
        }
      }
      await reply(input.sessionID, message)
    },
  })

  editor.add({
    name: "vibe-usage",
    description: "Show Mistral Vibe plan usage and budget reset window",
    execute: async (input) => {
      try {
        const account = await sessions.withSessionId(input.sessionID, (sessionId) =>
          client.request<AccountReadResult>("_account/read", { sessionId }),
        )
        await reply(input.sessionID, formatAccountUsage(account))
      } catch (error) {
        await reply(input.sessionID, `vibe usage failed: ${formatError(error)}`)
      }
    },
  })

  editor.add({
    name: "vibe-whoami",
    description: "Show signed-in Mistral Vibe identity and plan summary",
    execute: async (input) => {
      try {
        const { identity, account } = await sessions.withSessionId(input.sessionID, async (sessionId) => {
          const [id, acc] = await Promise.all([
            client.request<IdentityReadResult>("_identity/read", { sessionId }),
            client.request<AccountReadResult>("_account/read", { sessionId }).catch(() => undefined),
          ])
          return { identity: id, account: acc }
        })
        const parts = [
          identity.email ?? identity.name ?? "unknown user",
          identity.organization ? `org: ${identity.organization}` : undefined,
          identity.workspace ? `workspace: ${identity.workspace}` : undefined,
          account?.plan?.name ? `plan: ${account.plan.name}` : undefined,
          account?.budget?.usage_percentage !== undefined ? `usage: ${account.budget.usage_percentage}%` : undefined,
        ].filter(Boolean)
        await reply(input.sessionID, `vibe whoami: ${parts.join(" | ")}`)
      } catch (error) {
        await reply(input.sessionID, `vibe whoami failed: ${formatError(error)}`)
      }
    },
  })

  editor.add({
    name: "vibe-reload",
    description: "Reload Mistral Vibe configuration, instructions, skills, and model catalog",
    execute: async (input) => {
      try {
        const res = await sessions.promptOnSession(input.sessionID, "/reload")
        await deps.onReload?.()
        await reply(input.sessionID, res?.text.trim() || "Reloaded Mistral Vibe configuration and model catalog.")
      } catch (error) {
        await reply(input.sessionID, `vibe reload failed: ${formatError(error)}`)
      }
    },
  })

  editor.add({
    name: "vibe-trust",
    description: "Show or set workspace trust status in Mistral Vibe ([trust|untrust])",
    execute: async (input) => {
      const arg = promptArgs(input.prompt, "vibe-trust").toLowerCase()
      try {
        if (arg === "trust" || arg === "untrust" || arg === "trusted" || arg === "untrusted") {
          const decision = arg.startsWith("trust") ? "trusted" : "untrusted"
          const sessionId = await sessions.resolveLive(input.sessionID)
          if (!sessionId) {
            await reply(input.sessionID, "no vibe conversation for this session yet")
            return
          }
          const result = await client.request<TrustStatusResult>("_trust/decision", { sessionId, decision })
          await reply(input.sessionID, `vibe trust: ${result.status ?? decision} (${result.cwd ?? ""})`)
        } else {
          const result = await sessions.withSessionId(input.sessionID, (sessionId) =>
            client.request<TrustStatusResult>("_trust/status", { sessionId }),
          )
          await reply(input.sessionID, `vibe trust: ${result.status ?? "unknown"} (${result.cwd ?? ""})`)
        }
      } catch (error) {
        await reply(input.sessionID, `vibe trust failed: ${formatError(error)}`)
      }
    },
  })

  editor.add({
    name: "vibe-mcp",
    description: "Run Vibe's `/mcp` command on the current session (e.g. `/vibe-mcp status`)",
    execute: async (input) => {
      const arg = promptArgs(input.prompt, "vibe-mcp")
      try {
        const res = await sessions.promptOnSession(input.sessionID, arg ? `/mcp ${arg}` : "/mcp")
        if (!res) {
          await reply(input.sessionID, "no vibe conversation for this session yet")
          return
        }
        await reply(input.sessionID, res.text.trim() || "vibe mcp command completed")
      } catch (error) {
        await reply(input.sessionID, `vibe mcp failed: ${formatError(error)}`)
      }
    },
  })

  editor.add({
    name: "vibe-loops",
    description: "Manage Vibe scheduled prompt loops ([list|create <prompt>|delete <id>|clear])",
    execute: async (input) => {
      const arg = promptArgs(input.prompt, "vibe-loops")
      const [sub = "list", ...rest] = arg.split(/\s+/).filter(Boolean)
      try {
        const sessionId = await sessions.resolveLive(input.sessionID)
        if (!sessionId) {
          await reply(input.sessionID, "no vibe conversation for this session yet")
          return
        }
        if (sub === "clear") {
          await client.request("_loops/clear", { sessionId })
          await reply(input.sessionID, "cleared all vibe loops for this session")
        } else if (sub === "delete" && rest[0]) {
          await client.request("_loops/delete", { sessionId, loopId: rest[0] })
          await reply(input.sessionID, `deleted vibe loop ${rest[0]}`)
        } else if (sub === "create" && rest.length > 0) {
          const created = await client.request<{ id?: string }>("_loops/create", {
            sessionId,
            prompt: rest.join(" "),
          })
          await reply(input.sessionID, `created vibe loop ${created?.id ?? ""}`.trim())
        } else {
          const listed = await client.request<{ loops?: unknown[] }>("_loops/list", { sessionId })
          const count = listed?.loops?.length ?? 0
          await reply(
            input.sessionID,
            count === 0 ? "no active vibe loops" : `vibe loops (${count}): ${JSON.stringify(listed.loops)}`,
          )
        }
      } catch (error) {
        await reply(input.sessionID, `vibe loops failed: ${formatError(error)}`)
      }
    },
  })

  editor.add({
    name: "vibe-loglevel",
    description: "Inspect or set Vibe ACP log level ([debug|info|warning|error])",
    execute: async (input) => {
      const arg = promptArgs(input.prompt, "vibe-loglevel")
      try {
        if (arg) {
          const sessionId = await sessions.resolveLive(input.sessionID)
          const res = await client.request<LogLevelResult>("_logLevel/write", {
            ...(sessionId ? { sessionId } : {}),
            level: arg,
          })
          await reply(input.sessionID, `vibe log level: ${res.level ?? arg}`)
        } else {
          const res = await client.request<LogLevelResult>("_logLevel/read", {})
          await reply(input.sessionID, `vibe log level: ${res.level ?? "unknown"}`)
        }
      } catch (error) {
        await reply(input.sessionID, `vibe loglevel failed: ${formatError(error)}`)
      }
    },
  })

  editor.add({
    name: "vibe-processes",
    description: "List Vibe background processes tracked for this session",
    execute: async (input) => {
      const tracker = deps.processes
      if (!tracker) {
        await reply(input.sessionID, "vibe process tracking is not active")
        return
      }
      const tracked = tracker.list(input.sessionID)
      if (tracked.length === 0) {
        await reply(input.sessionID, "no vibe background processes tracked for this session")
        return
      }
      const lines = tracked.map((p, i) => formatProcessRow(p, i + 1))
      await reply(input.sessionID, `vibe processes (${tracked.length}):\n${lines.join("\n")}`)
    },
  })

  editor.add({
    name: "vibe-process-kill",
    description: "Kill a Vibe background process (<n|id|command>)",
    execute: async (input) => {
      const tracker = deps.processes
      if (!tracker) {
        await reply(input.sessionID, "vibe process tracking is not active")
        return
      }
      const selector = promptArgs(input.prompt, "vibe-process-kill")
      if (!selector) {
        const tracked = tracker.list(input.sessionID)
        const usage =
          tracked.length === 0
            ? "usage: /vibe-process-kill <n|id|command>"
            : `usage: /vibe-process-kill <${tracked.map((_, i) => i + 1).join("|")}|id|command>`
        await reply(input.sessionID, usage)
        return
      }
      const result = await tracker.kill(input.sessionID, selector)
      await reply(input.sessionID, result)
    },
  })
}

/** One line of `/vibe-processes` output: `  1. running  \`nuxt dev\` (id: process-abc…)`. */
function formatProcessRow(p: TrackedProcess, index: number): string {
  const id = p.processId.length > 24 ? `${p.processId.slice(0, 24)}…` : p.processId
  const status = p.status === "exited" && p.exitCode !== undefined ? `exited(${p.exitCode})` : p.status
  return `  ${index}. ${status.padEnd(12)} \`${p.command}\` (id: ${id})`
}

function promptText(prompt: string | { text: string } | undefined): string {
  return typeof prompt === "string" ? prompt : (prompt?.text ?? "")
}

function promptArgs(prompt: string | { text: string } | undefined, commandName: string): string {
  const raw = promptText(prompt).trim()
  const prefix = `/${commandName}`
  if (raw.startsWith(prefix)) return raw.slice(prefix.length).trim()
  return raw
}

function formatAccountUsage(account: AccountReadResult): string {
  const plan = account.plan?.name ?? account.plan?.kind ?? "Vibe"
  const pct = account.budget?.usage_percentage
  const reset = account.budget?.reset_at ? `, resets ${account.budget.reset_at}` : ""
  const payg = account.budget?.payg_enabled ? ", PAYG enabled" : ""
  if (pct !== undefined) return `vibe usage (${plan}): ${pct}%${reset}${payg}`
  return `vibe usage (${plan}): ${JSON.stringify(account)}`
}

function formatError(error: unknown): string {
  if (error instanceof AcpRpcError && error.code === -32601) {
    return "unsupported by this version of vibe-acp (-32601 Method not found)"
  }
  return error instanceof Error ? error.message : String(error)
}
