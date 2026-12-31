import { execFile } from "node:child_process"
import { Effect } from "effect"
import { asError, type ToolCallUpdate } from "../acp/types"

/** A Vibe background process (tools.process) as seen through ACP tool calls. */
export interface TrackedProcess {
  /** Vibe's process id (`process-…`), when the result carried one; otherwise the tool call id. */
  processId: string
  command: string
  cwd?: string
  /** Optional presentation label supplied by Vibe; never used for process matching or signalling. */
  description?: string
  status: "running" | "stopped" | "exited" | "unknown"
  exitCode?: number
  startedAt: number
}

export interface ProcessRow {
  pid: number
  ppid: number
  args: string
}

export interface ProcessTrackerOptions {
  debug?: (message: string, data?: unknown) => void
  /** Posted into the OpenCode session as a synthetic message (resume: false). */
  notify: (sessionID: string, text: string) => void
  /** OS pid of the vibe-acp child process, when running. */
  childPid: () => number | undefined
  /** Injectable for tests. */
  platform?: NodeJS.Platform
  /** Injectable for tests: lists the OS process table. */
  listProcesses?: () => Promise<ProcessRow[]>
  /** Injectable for tests: sends a signal to one pid. Signal 0 probes existence. */
  signal?: (pid: number, sig: NodeJS.Signals | 0) => void
  /** Injectable for tests. */
  now?: () => number
}

interface PendingStart {
  command: string
  cwd?: string
  description?: string
}

const PROCESS_TOOLS = new Set(["process.start", "process.stop", "process.output", "process.list"])
const KILL_GRACE_MS = 1500

/**
 * Tracks Vibe's background processes (its `process.*` tools) from the ACP tool calls that flow through
 * the bridge, and posts start/stop/exit notes into the OpenCode session as synthetic messages.
 *
 * vibe-acp exposes no process list/kill over ACP and its results carry no OS pid, so the tracker only
 * knows what the model's tool calls reveal. `kill` is therefore best-effort: it walks the OS process
 * tree below the vibe-acp child, matches descendants by command line, and signals the matched subtree.
 * Linux/macOS only; daemonized (reparented) grandchildren are out of reach.
 */
export class ProcessTracker {
  private readonly bySession = new Map<string, Map<string, TrackedProcess>>()
  private readonly pending = new Map<string, PendingStart>()
  private readonly timers = new Set<ReturnType<typeof setTimeout>>()
  private readonly platform: NodeJS.Platform
  private readonly listProcesses: () => Promise<ProcessRow[]>
  private readonly signal: (pid: number, sig: NodeJS.Signals | 0) => void
  private readonly now: () => number

  constructor(private readonly options: ProcessTrackerOptions) {
    this.platform = options.platform ?? process.platform
    this.listProcesses = options.listProcesses ?? defaultListProcesses
    this.signal = options.signal ?? ((pid, sig) => process.kill(pid, sig))
    this.now = options.now ?? Date.now
  }

  /** Feeds one ACP tool call update from a primary turn. Unknown tools are ignored. */
  observe(sessionID: string, update: ToolCallUpdate) {
    const base = update._meta?.tool_name ?? update.name
    if (typeof base !== "string" || !PROCESS_TOOLS.has(base)) return
    if (update.sessionUpdate === "tool_call") {
      if (base === "process.start") {
        const input = parseInput(update.rawInput)
        const command = typeof input?.command === "string" ? input.command : undefined
        if (command) {
          const description = typeof input?.description === "string" ? normalize(input.description) : ""
          this.pending.set(update.toolCallId, {
            command,
            cwd: typeof input?.cwd === "string" ? input.cwd : undefined,
            ...(description ? { description } : {}),
          })
        }
      }
      return
    }
    if (update.status !== "completed" && update.status !== "failed") return
    if (base === "process.start") this.finishStart(sessionID, update)
    else if (base === "process.stop") this.finishStop(sessionID, update)
    else if (base === "process.output") this.finishOutput(sessionID, update)
  }

  /** Tracked processes of one OpenCode session, oldest first. */
  list(sessionID: string): TrackedProcess[] {
    return [...(this.bySession.get(sessionID)?.values() ?? [])]
  }

  /**
   * Best-effort OS kill of a tracked process. `selector` is a 1-based list index, a process id
   * (prefix), or a command substring. Returns a human-readable report; never throws.
   */
  kill(sessionID: string, selector: string): Effect.Effect<string> {
    return Effect.gen({ self: this }, function* () {
      const tracked = this.list(sessionID)
      const target = selectProcess(tracked, selector)
      if (!target) {
        return tracked.length === 0
          ? "no vibe background processes tracked for this session"
          : `no tracked process matches "${selector}" — usage: /vibe-process-kill <${tracked.map((_, i) => i + 1).join("|")}|id|command>`
      }
      if (target.status !== "running" && target.status !== "unknown") {
        return `process already ${target.status}: \`${target.command}\``
      }
      if (this.platform === "win32") {
        return "best-effort kill is not supported on Windows — ask Vibe to stop the process (process.stop)"
      }
      const root = this.options.childPid()
      if (!root) return "vibe-acp is not running, so there is no process tree to search"

      const rows = yield* Effect.tryPromise({
        try: () => this.listProcesses(),
        catch: asError,
      }).pipe(
        Effect.catch((error: Error) => Effect.succeed(`could not list OS processes: ${error.message}`)),
      )
      if (typeof rows === "string") return rows
      const rawNeedle = normalize(target.command)
      const needle = normalizeCommand(target.command)
      if (needle.length < 3) return `command too short to match safely: \`${target.command}\``

      // Descendants of the vibe-acp child only — never the child itself, never unrelated processes.
      const children = new Map<number, ProcessRow[]>()
      for (const row of rows) {
        const list = children.get(row.ppid) ?? []
        list.push(row)
        children.set(row.ppid, list)
      }
      const descendants: ProcessRow[] = []
      const queue = [...(children.get(root) ?? [])]
      while (queue.length > 0) {
        const row = queue.shift()!
        descendants.push(row)
        queue.push(...(children.get(row.pid) ?? []))
      }
      const matches = descendants.filter((row) => {
        const args = normalize(row.args)
        return args.includes(needle) || args.includes(rawNeedle)
      })
      if (matches.length === 0) {
        return `no running OS process below vibe-acp matches \`${target.command}\` — it may have exited on its own (ask Vibe: process.output)`
      }
      // The shallowest match is the shell wrapper vibe-acp spawned; signal its whole subtree so the
      // server grandchildren get the signal directly too (no process-group kill: a shared group could
      // take vibe-acp or this host down with it).
      const depth = new Map<number, number>()
      const walk = (pid: number, d: number): void => {
        depth.set(pid, d)
        for (const child of children.get(pid) ?? []) walk(child.pid, d + 1)
      }
      walk(root, 0)
      matches.sort((a, b) => (depth.get(a.pid) ?? 0) - (depth.get(b.pid) ?? 0))
      const top = matches[0]!
      const subtree = new Set<number>([top.pid])
      const collect = (pid: number): void => {
        for (const child of children.get(pid) ?? []) {
          subtree.add(child.pid)
          collect(child.pid)
        }
      }
      collect(top.pid)

      const signaled = [...subtree]
      for (const pid of signaled) {
        try {
          this.signal(pid, "SIGTERM")
        } catch {}
      }
      const timer = setTimeout(() => {
        this.timers.delete(timer)
        for (const pid of signaled) {
          try {
            this.signal(pid, 0)
            this.signal(pid, "SIGKILL")
          } catch {}
        }
      }, KILL_GRACE_MS)
      timer.unref?.()
      this.timers.add(timer)

      target.status = "stopped"
      const note = `killed OS pid(s) ${signaled.join(", ")} (matched \`${top.args.slice(0, 120)}\`)`
      this.options.notify(sessionID, `[vibe process] stopped by /vibe-process-kill: \`${target.command}\` — ${note}`)
      return `sent SIGTERM to ${signaled.length} process(es) below vibe-acp for \`${target.command}\` (pids ${signaled.join(", ")}); SIGKILL follows after ${KILL_GRACE_MS / 1000}s if any survive. Vibe's own process table still shows it until the model polls process.output.`
    })
  }

  dispose() {
    for (const timer of this.timers) clearTimeout(timer)
    this.timers.clear()
    this.bySession.clear()
    this.pending.clear()
  }

  private finishStart(sessionID: string, update: ToolCallUpdate) {
    const pending = this.pending.get(update.toolCallId)
    this.pending.delete(update.toolCallId)
    if (update.status === "failed" || !pending) return
    const result = parseProcessResult(update)
    const processId = result?.processId ?? update.toolCallId
    const status = result?.status === "running" ? "running" : result?.status === "completed" ? "exited" : "unknown"
    const tracked: TrackedProcess = {
      processId,
      command: pending.command,
      cwd: pending.cwd,
      ...(pending.description ? { description: pending.description } : {}),
      status,
      exitCode: result?.exitCode ?? undefined,
      startedAt: this.now(),
    }
    this.track(sessionID, tracked)
    const label = pending.description ?? pending.command
    if (status === "running") {
      this.options.notify(sessionID, `[vibe process] started: \`${label}\` (id: ${shortId(processId)})`)
    } else if (status === "exited") {
      this.options.notify(
        sessionID,
        `[vibe process] exited immediately (code ${tracked.exitCode ?? "?"}): \`${label}\``,
      )
    }
  }

  private finishStop(sessionID: string, update: ToolCallUpdate) {
    const input = parseInput(update.rawInput)
    const processId = typeof input?.processId === "string" ? input.processId : undefined
    const tracked = processId ? this.find(sessionID, processId) : undefined
    if (!tracked || tracked.status !== "running") return
    tracked.status = "stopped"
    this.options.notify(sessionID, `[vibe process] stopped: \`${tracked.description ?? tracked.command}\``)
  }

  private finishOutput(sessionID: string, update: ToolCallUpdate) {
    const input = parseInput(update.rawInput)
    const processId = typeof input?.processId === "string" ? input.processId : undefined
    const tracked = processId ? this.find(sessionID, processId) : undefined
    if (!tracked || tracked.status !== "running") return
    const result = parseProcessResult(update)
    const exited = result?.status === "completed" || result?.status === "exited" || typeof result?.exitCode === "number"
    if (!exited) return
    tracked.status = "exited"
    tracked.exitCode = result?.exitCode ?? undefined
    this.options.notify(
      sessionID,
      `[vibe process] exited (code ${tracked.exitCode ?? "?"}): \`${tracked.description ?? tracked.command}\``,
    )
  }

  private track(sessionID: string, tracked: TrackedProcess) {
    const map = this.bySession.get(sessionID) ?? new Map<string, TrackedProcess>()
    map.set(tracked.processId, tracked)
    this.bySession.set(sessionID, map)
  }

  private find(sessionID: string, processId: string): TrackedProcess | undefined {
    const map = this.bySession.get(sessionID)
    if (!map) return undefined
    if (map.has(processId)) return map.get(processId)
    for (const [id, tracked] of map) if (id.startsWith(processId) || processId.startsWith(id)) return tracked
    return undefined
  }
}

/** Picks a tracked process by 1-based index, process id prefix, or command substring. */
export function selectProcess(tracked: readonly TrackedProcess[], selector: string): TrackedProcess | undefined {
  const trimmed = selector.trim()
  if (!trimmed) return undefined
  const index = Number(trimmed)
  if (Number.isInteger(index) && index >= 1 && index <= tracked.length) return tracked[index - 1]
  return tracked.find((p) => p.processId === trimmed || p.processId.startsWith(trimmed)) ?? tracked.find((p) => p.command.includes(trimmed))
}

/** The raw input of a tool call, whether vibe sent an object or a JSON string. */
function parseInput(raw: unknown): Record<string, unknown> | undefined {
  if (raw && typeof raw === "object" && !Array.isArray(raw)) return raw as Record<string, unknown>
  if (typeof raw === "string") {
    const parsed = tryJson(raw)
    if (parsed && typeof parsed === "object" && !Array.isArray(parsed)) return parsed as Record<string, unknown>
  }
  return undefined
}

interface ProcessResultFields {
  processId?: string
  status?: string
  exitCode?: number | null
}

/**
 * Extracts process fields from a tool result. Vibe wraps tool output in a JSON envelope
 * (`{"status":"completed","text":"…","output":{"tool_name":"process.start","processId":"…",…}}`)
 * that arrives either as a content text chunk or as rawOutput.
 */
function parseProcessResult(update: ToolCallUpdate): ProcessResultFields | undefined {
  for (const item of update.content ?? []) {
    if (item.type !== "content" || !("content" in item)) continue
    const text = item.content?.text
    if (!text) continue
    const found = findProcessFields(tryJson(text))
    if (found) return found
  }
  const raw = typeof update.rawOutput === "string" ? tryJson(update.rawOutput) : update.rawOutput
  return findProcessFields(raw)
}

function findProcessFields(value: unknown): ProcessResultFields | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined
  const record = value as Record<string, unknown>
  // Nested objects first: the envelope's own `status` is the ACP tool-call status
  // ("completed"/"failed"), not the process status — the real fields live in `output`.
  for (const candidate of [record.output, record.result, record.data, record]) {
    if (!candidate || typeof candidate !== "object" || Array.isArray(candidate)) continue
    const fields = candidate as Record<string, unknown>
    const processId = typeof fields.processId === "string" ? fields.processId : undefined
    const status = typeof fields.status === "string" ? fields.status : undefined
    const exitCode = typeof fields.exitCode === "number" ? fields.exitCode : fields.exitCode === null ? null : undefined
    if (processId !== undefined || status !== undefined || exitCode !== undefined) {
      return { processId, status, exitCode }
    }
  }
  return undefined
}

function tryJson(text: string): unknown {
  try {
    return JSON.parse(text)
  } catch {
    return undefined
  }
}

function normalize(text: string): string {
  return text.replace(/\s+/g, " ").trim()
}

/** Remove shell quote delimiters without evaluating the command; `ps` shows the resulting argv. */
function normalizeCommand(text: string): string {
  let result = ""
  let quote: "'" | '"' | undefined
  let escaped = false
  for (const char of text) {
    if (escaped) {
      result += char
      escaped = false
      continue
    }
    if (char === "\\" && quote !== "'") {
      escaped = true
      continue
    }
    if (quote) {
      if (char === quote) quote = undefined
      else result += char
      continue
    }
    if (char === "'" || char === '"') quote = char
    else result += char
  }
  if (escaped) result += "\\"
  return normalize(result)
}

function shortId(id: string): string {
  return id.length > 24 ? `${id.slice(0, 24)}…` : id
}

/** `ps -eo pid=,ppid=,args=` — portable across Linux and macOS. */
function defaultListProcesses(): Promise<ProcessRow[]> {
  return new Promise((resolve, reject) => {
    execFile("ps", ["-eo", "pid=,ppid=,args="], { maxBuffer: 16 * 1024 * 1024 }, (error, stdout) => {
      if (error) return reject(error)
      const rows: ProcessRow[] = []
      for (const line of stdout.split("\n")) {
        const match = /^\s*(\d+)\s+(\d+)\s+(.*)$/.exec(line)
        if (!match) continue
        rows.push({ pid: Number(match[1]), ppid: Number(match[2]), args: match[3] ?? "" })
      }
      resolve(rows)
    })
  })
}
