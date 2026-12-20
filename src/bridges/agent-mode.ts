import { Effect } from "effect"
import { AcpRpcError } from "../acp/types"

export type VibeMode = "ask" | "accept-edits" | "smart-approve" | "auto-approve"

export interface AgentModeOptions {
  enabled?: boolean
  defaultMode?: VibeMode
  agentModeMap?: Record<string, VibeMode>
  debug?: (message: string, data?: unknown) => void
}

/**
 * Synchronizes OpenCode agent selections (`plan`, `build`, or custom `agentModeMap`) to Vibe's approval policy.
 * `vibe-acp` 3.2.2+ removed the `plan` mode in favor of `"ask"` (`REMOVED_BUILTIN_AGENTS["plan"] = "ask"`).
 */
export class AgentModeBridge {
  private pending = new Map<string, VibeMode>()
  private manualOverrides = new Map<string, VibeMode>()

  constructor(private readonly options: AgentModeOptions = {}) {}

  resolveTargetMode(agent: string): VibeMode | undefined {
    if (this.options.enabled === false) return undefined
    const mapped = this.options.agentModeMap?.[agent]
    if (mapped) return mapped
    if (agent === "plan") return "ask"
    if (agent === "build") return this.options.defaultMode ?? "accept-edits"
    return undefined
  }

  /** Called when the user explicitly runs `/vibe-mode` so their manual choice sticks until the next agent switch. */
  markManualOverride(sessionID: string, mode?: VibeMode) {
    if (mode) this.manualOverrides.set(sessionID, mode)
    else if (this.options.defaultMode) this.manualOverrides.set(sessionID, this.options.defaultMode)
    this.pending.delete(sessionID)
  }

  /** Returns the mode to apply when a new/resumed session is created for `sessionID`. */
  initialModeFor(sessionID: string | undefined, headerAgent?: string): VibeMode | undefined {
    if (!sessionID) return this.options.defaultMode
    const manual = this.manualOverrides.get(sessionID)
    if (manual) return manual
    const pending = this.pending.get(sessionID)
    if (pending) return pending
    if (headerAgent) return this.resolveTargetMode(headerAgent) ?? this.options.defaultMode
    return this.options.defaultMode
  }

  clearSession(sessionID: string) {
    this.pending.delete(sessionID)
    this.manualOverrides.delete(sessionID)
  }

  onAgentSelected(
    sessionID: string,
    agent: string,
    setMode: (sessionID: string, mode: string) => Effect.Effect<string | undefined, Error>,
  ): Effect.Effect<void, Error> {
    if (this.options.enabled === false) return Effect.void
    const target = this.resolveTargetMode(agent)
    if (!target) return Effect.void
    this.manualOverrides.delete(sessionID)
    return Effect.gen({ self: this }, function* () {
      const applied = yield* setMode(sessionID, target)
      if (!applied) {
        this.pending.set(sessionID, target)
      } else {
        this.pending.delete(sessionID)
      }
    }).pipe(
      Effect.catch((error: Error) => {
        // Org policy may restrict e.g. auto-approve; degrade cleanly without breaking the session.
        if (error instanceof AcpRpcError) {
          this.options.debug?.("agent mode switch rejected", { sessionID, agent, target, error: error.message })
          return Effect.void
        }
        return Effect.fail(error)
      }),
    )
  }
}
