import { Effect } from "effect"
import type { AcpClient } from "../acp/client"
import {
  AcpRpcError,
  type AccountReadResult,
  type IdentityReadResult,
  type LogLevelResult,
  type LoopsCreateResult,
  type LoopsListResult,
  type TrustStatusResult,
} from "../acp/types"
import type { VibeSessions } from "../sessions"
import type { AgentModeBridge, VibeMode } from "./agent-mode"
import type { ProcessTracker, TrackedProcess } from "./processes"

export interface CommandEditorLike {
  add(command: {
    name: string
    description: string
    execute: (input: { sessionID: string; prompt?: string | { text: string } }) => Effect.Effect<void, unknown>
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
  synthetic: (input: { sessionID: string; text: string; resume?: boolean }) => Effect.Effect<void, unknown>
  onReload?: () => Effect.Effect<void, unknown>
  onLogout?: () => Effect.Effect<void, unknown>
  retryingFor?: (sessionID: string) => RetryingState | undefined
}

const VALID_MODES = ["ask", "accept-edits", "smart-approve", "auto-approve"] as const
const VALID_LOG_LEVELS = new Set(["debug", "info", "warning", "error", "critical"])
const LOG_LEVEL_USAGE = "usage: /vibe-loglevel [debug|info|warning|error|critical|clear]"

export function registerVibeCommands(editor: CommandEditorLike, deps: CommandBridgeDeps) {
  const { client, sessions, synthetic } = deps

  const reply = (sessionID: string, text: string) => synthetic({ sessionID, text, resume: false })

  editor.add({
    name: "vibe-logout",
    description: "Sign Mistral Vibe out (clears its stored credentials)",
    execute: (input) =>
      Effect.gen(function* () {
        const text = yield* Effect.gen(function* () {
          yield* client.logout()
          if (deps.onLogout) yield* deps.onLogout().pipe(Effect.catch((_: unknown) => Effect.void))
          return "signed out of Mistral Vibe"
        }).pipe(Effect.catch((error: Error) => Effect.succeed(`vibe logout failed: ${formatError(error)}`)))
        yield* reply(input.sessionID, text)
      }),
  })

  editor.add({
    name: "vibe-status",
    description: "Show Mistral Vibe sign-in status via ACP `_auth/status`",
    execute: (input) =>
      Effect.gen(function* () {
        const status = yield* client.request<Record<string, unknown>>("_auth/status", {}).pipe(
          Effect.catch((error: Error) => Effect.succeed({ error: formatError(error) })),
        )
        const sessionId = yield* sessions.resolveLive(input.sessionID).pipe(Effect.catch((_: Error) => Effect.succeed(undefined)))
        let identity: IdentityReadResult | undefined
        if (sessionId) {
          identity = yield* client.request<IdentityReadResult>("_identity/read", { sessionId }).pipe(
            Effect.catch((_: Error) => Effect.succeed(undefined)),
          )
        }
        const retrying = deps.retryingFor?.(input.sessionID)
        const parts = [JSON.stringify(status)]
        if (identity?.email || identity?.name) parts.push(`user: ${identity.email ?? identity.name}`)
        if (retrying) parts.push(`retrying: ${[retrying.category, retrying.detail].filter(Boolean).join(" — ") || "active"}`)
        yield* reply(input.sessionID, `vibe status: ${parts.join(" | ")}`)
      }),
  })

  editor.add({
    name: "vibe-mode",
    description: "Show or set the Vibe session mode (ask | accept-edits | smart-approve | auto-approve)",
    execute: (input) =>
      Effect.gen(function* () {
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
            message = yield* sessions.setMode(input.sessionID, mode).pipe(
              Effect.map((applied) =>
                applied
                  ? `vibe mode set to ${applied}`
                  : `vibe mode set to ${mode} (will apply when the conversation starts)`,
              ),
              Effect.catch((error: Error) => Effect.succeed(`vibe mode failed: ${formatError(error)}`)),
            )
          }
        }
        yield* reply(input.sessionID, message)
      }),
  })

  editor.add({
    name: "vibe-usage",
    description: "Show Mistral Vibe plan usage and budget reset window",
    execute: (input) =>
      Effect.gen(function* () {
        const message = yield* sessions
          .withSessionId(input.sessionID, (sessionId) => client.request<AccountReadResult>("_account/read", { sessionId }))
          .pipe(
            Effect.map((account) => formatAccountUsage(account)),
            Effect.catch((error: Error) => Effect.succeed(`vibe usage failed: ${formatError(error)}`)),
          )
        yield* reply(input.sessionID, message)
      }),
  })

  editor.add({
    name: "vibe-whoami",
    description: "Show signed-in Mistral Vibe identity and plan summary",
    execute: (input) =>
      Effect.gen(function* () {
        const message = yield* sessions
          .withSessionId(input.sessionID, (sessionId) =>
            Effect.all(
              [
                client.request<IdentityReadResult>("_identity/read", { sessionId }),
                client.request<AccountReadResult>("_account/read", { sessionId }).pipe(
                  Effect.catch((_: Error) => Effect.succeed(undefined)),
                ),
              ],
              { concurrency: "unbounded" },
            ).pipe(
              Effect.map(([id, acc]) => {
                const parts = [
                  id.email ?? id.name ?? "unknown user",
                  id.organization ? `org: ${id.organization}` : undefined,
                  id.workspace ? `workspace: ${id.workspace}` : undefined,
                  acc?.plan?.name ? `plan: ${acc.plan.name}` : undefined,
                  acc?.budget?.usage_percentage !== undefined ? `usage: ${acc.budget.usage_percentage}%` : undefined,
                ].filter(Boolean)
                return `vibe whoami: ${parts.join(" | ")}`
              }),
            ),
          )
          .pipe(Effect.catch((error: Error) => Effect.succeed(`vibe whoami failed: ${formatError(error)}`)))
        yield* reply(input.sessionID, message)
      }),
  })

  editor.add({
    name: "vibe-reload",
    description: "Reload Mistral Vibe configuration, instructions, skills, and model catalog",
    execute: (input) =>
      Effect.gen(function* () {
        const message = yield* Effect.gen(function* () {
          const res = yield* sessions.promptOnSession(input.sessionID, "/reload")
          if (deps.onReload) yield* deps.onReload()
          return res?.text.trim() || "Reloaded Mistral Vibe configuration and model catalog."
        }).pipe(Effect.catch((error: unknown) => Effect.succeed(`vibe reload failed: ${formatError(error)}`)))
        yield* reply(input.sessionID, message)
      }),
  })

  editor.add({
    name: "vibe-trust",
    description: "Show or set workspace trust status in Mistral Vibe ([trust|untrust])",
    execute: (input) =>
      Effect.gen(function* () {
        const arg = promptArgs(input.prompt, "vibe-trust").toLowerCase()
        const message = yield* Effect.gen(function* () {
          if (arg === "trust" || arg === "untrust" || arg === "trusted" || arg === "untrusted") {
            const trust = arg === "trust" || arg === "trusted"
            const sessionId = yield* sessions.resolveLive(input.sessionID)
            if (!sessionId) return "no vibe conversation for this session yet"
            const result = yield* client.request<TrustStatusResult>("_trust/decision", {
              sessionId,
              decision: trust ? "trust_cwd" : "decline",
            })
            return formatTrustStatus(result, trust ? "trusted" : "untrusted")
          }
          const result = yield* sessions.withSessionId(input.sessionID, (sessionId) =>
            client.request<TrustStatusResult>("_trust/status", { sessionId }),
          )
          return formatTrustStatus(result, "unknown")
        }).pipe(Effect.catch((error: Error) => Effect.succeed(`vibe trust failed: ${formatError(error)}`)))
        yield* reply(input.sessionID, message)
      }),
  })

  editor.add({
    name: "vibe-mcp",
    description: "Run Vibe's `/mcp` command on the current session (e.g. `/vibe-mcp status`)",
    execute: (input) =>
      Effect.gen(function* () {
        const arg = promptArgs(input.prompt, "vibe-mcp")
        const message = yield* Effect.gen(function* () {
          const res = yield* sessions.promptOnSession(input.sessionID, arg ? `/mcp ${arg}` : "/mcp")
          if (!res) return "no vibe conversation for this session yet"
          return res.text.trim() || "vibe mcp command completed"
        }).pipe(Effect.catch((error: Error) => Effect.succeed(`vibe mcp failed: ${formatError(error)}`)))
        yield* reply(input.sessionID, message)
      }),
  })

  editor.add({
    name: "vibe-loops",
    description: "Manage Vibe scheduled prompt loops ([list|create <interval> <prompt>|delete <id>|clear])",
    execute: (input) =>
      Effect.gen(function* () {
        const arg = promptArgs(input.prompt, "vibe-loops")
        const [sub = "list", ...rest] = arg.split(/\s+/).filter(Boolean)
        const message = yield* Effect.gen(function* () {
          const sessionId = yield* sessions.resolveLive(input.sessionID)
          if (!sessionId) return "no vibe conversation for this session yet"
          if (sub === "clear") {
            yield* client.request("_loops/clear", { sessionId })
            return "cleared all vibe loops for this session"
          }
          if (sub === "delete" && rest[0]) {
            yield* client.request("_loops/delete", { sessionId, loopId: rest[0] })
            return `deleted vibe loop ${rest[0]}`
          }
          if (sub === "create") {
            const [interval, ...promptParts] = rest
            if (!interval || promptParts.length === 0) {
              return "usage: /vibe-loops create <interval> <prompt> (for example: 10m check tests)"
            }
            const created = yield* client.request<LoopsCreateResult>("_loops/create", {
              sessionId,
              interval,
              prompt: promptParts.join(" "),
            })
            return `created vibe loop ${created?.loop?.id ?? ""}`.trim()
          }
          const listed = yield* client.request<LoopsListResult>("_loops/list", { sessionId })
          const count = listed?.loops?.length ?? 0
          return count === 0 ? "no active vibe loops" : `vibe loops (${count}): ${JSON.stringify(listed.loops)}`
        }).pipe(Effect.catch((error: Error) => Effect.succeed(`vibe loops failed: ${formatError(error)}`)))
        yield* reply(input.sessionID, message)
      }),
  })

  editor.add({
    name: "vibe-loglevel",
    description: "Inspect or set this Vibe ACP process's log level ([debug|info|warning|error|critical|clear])",
    execute: (input) =>
      Effect.gen(function* () {
        const arg = promptArgs(input.prompt, "vibe-loglevel").toLowerCase()
        const message = yield* Effect.gen(function* () {
          if (arg) {
            if (arg !== "clear" && !VALID_LOG_LEVELS.has(arg)) return LOG_LEVEL_USAGE
            const sessionId = yield* sessions.resolveLive(input.sessionID)
            if (!sessionId) return "no vibe conversation for this session yet"
            const res = yield* client.request<LogLevelResult>("_logLevel/write", {
              sessionId,
              sessionOverride: arg === "clear" ? null : arg,
            })
            return formatLogLevel(res)
          }
          const res = yield* client.request<LogLevelResult>("_logLevel/read", {})
          return formatLogLevel(res)
        }).pipe(Effect.catch((error: Error) => Effect.succeed(`vibe loglevel failed: ${formatError(error)}`)))
        yield* reply(input.sessionID, message)
      }),
  })

  editor.add({
    name: "vibe-processes",
    description: "List Vibe background processes tracked for this session",
    execute: (input) =>
      Effect.gen(function* () {
        const tracker = deps.processes
        if (!tracker) {
          yield* reply(input.sessionID, "vibe process tracking is not active")
          return
        }
        const tracked = tracker.list(input.sessionID)
        if (tracked.length === 0) {
          yield* reply(input.sessionID, "no vibe background processes tracked for this session")
          return
        }
        const lines = tracked.map((p, i) => formatProcessRow(p, i + 1))
        yield* reply(input.sessionID, `vibe processes (${tracked.length}):\n${lines.join("\n")}`)
      }),
  })

  editor.add({
    name: "vibe-process-kill",
    description: "Kill a Vibe background process (<n|id|command>)",
    execute: (input) =>
      Effect.gen(function* () {
        const tracker = deps.processes
        if (!tracker) {
          yield* reply(input.sessionID, "vibe process tracking is not active")
          return
        }
        const selector = promptArgs(input.prompt, "vibe-process-kill")
        if (!selector) {
          const tracked = tracker.list(input.sessionID)
          const usage =
            tracked.length === 0
              ? "usage: /vibe-process-kill <n|id|command>"
              : `usage: /vibe-process-kill <${tracked.map((_, i) => i + 1).join("|")}|id|command>`
          yield* reply(input.sessionID, usage)
          return
        }
        const result = yield* tracker.kill(input.sessionID, selector)
        yield* reply(input.sessionID, result)
      }),
  })
}

/** One line of `/vibe-processes` output, using Vibe's optional description in place of the command. */
function formatProcessRow(p: TrackedProcess, index: number): string {
  const id = p.processId.length > 24 ? `${p.processId.slice(0, 24)}…` : p.processId
  const status = p.status === "exited" && p.exitCode !== undefined ? `exited(${p.exitCode})` : p.status
  const label = p.description ?? p.command
  return `  ${index}. ${status.padEnd(12)} \`${label}\` (id: ${id})`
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

function formatTrustStatus(result: TrustStatusResult, fallback: string): string {
  const status = result.trust_status ?? fallback
  const cwd = result.details?.cwd
  return `vibe trust: ${status}${cwd ? ` (${cwd})` : ""}`
}

function formatLogLevel(result: LogLevelResult): string {
  const tiers = [
    result.session ? `session: ${result.session}` : undefined,
    result.env ? `env: ${result.env}` : undefined,
    result.config ? `config: ${result.config}` : undefined,
  ].filter(Boolean)
  return `vibe log level: ${result.effective ?? "unknown"}${tiers.length > 0 ? ` (${tiers.join(", ")})` : ""}`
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
