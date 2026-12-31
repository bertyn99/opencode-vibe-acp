/**
 * Session-audit eval: grades the OpenCode <-> Vibe ACP bridge against the failure
 * taxonomy from the session audit, using only the local OpenCode store (read-only).
 *
 *   bun run scripts/session-audit.ts [--db PATH] [--provider ID] [--json OUT] [--quiet]
 *
 * Default db: ~/.local/share/opencode/opencode.db. Only sessions whose model used the
 * given provider (default `vibe`, i.e. this plugin) are measured.
 *
 * Each check has an ID (F1..F8) shared with the plugin-side pins in
 * `test/audit-findings.test.ts`. The script prints a per-session table plus a
 * PASS/FAIL line per check and exits 1 when any check fails, so it can gate CI.
 */
import { Database } from "bun:sqlite"
import { writeFileSync } from "node:fs"
import { homedir } from "node:os"
import { join } from "node:path"
import { hostPartExitCode } from "../src/exit-code"

// ---------------------------------------------------------------------------
// args
// ---------------------------------------------------------------------------

const args = process.argv.slice(2)
const arg = (name: string, fallback: string) => {
  const i = args.indexOf(name)
  return i >= 0 && args[i + 1] ? args[i + 1]! : fallback
}
const DB_PATH = arg("--db", join(homedir(), ".local", "share", "opencode", "opencode.db"))
const PROVIDER = arg("--provider", "vibe")
const JSON_OUT = arg("--json", "")
const QUIET = args.includes("--quiet")

// ---------------------------------------------------------------------------
// taxonomy thresholds
// ---------------------------------------------------------------------------

/** A bridged tool call this slow is a bridge stall, not a slow tool (60/90/120s caps seen in the audit). */
const SLOW_CALL_MS = 58_000
/** Calls at/above this are hung turns (elicitation left open for tens of minutes). */
const HUNG_CALL_MS = 600_000
/** Consecutive errored calls with identical name+args that count as a retry loop. */
const RETRY_RUN = 2
/** Consecutive single-tool assistant turns that count as an unbatched loop. */
const UNBATCHED_RUN = 4
/** Marker repetitions in system/synthetic text that count as duplicate context. */
const DUP_MARKER = 2

/** Native OpenCode tool names and their `vibe_`-prefixed twins (same capability, two names). */
const COLLISION_PAIRS: [string, string][] = [
  ["bash", "vibe_bash"],
  ["shell", "vibe_bash"],
  ["read", "vibe_read_file"],
  ["edit", "vibe_edit"],
  ["write", "vibe_write_file"],
  ["grep", "vibe_grep"],
]
const NATIVE = new Set(["shell", "bash", "read", "edit", "write", "grep", "execute", "webfetch", "skill", "subagent", "question", "todowrite", "websearch"])
/** Synthetic OpenCode todo mirrors, not model tool calls. Keep in sync with src/sync/fingerprint.ts. */
const PLAN_CALL_PREFIX = "vibe-plan-"

/** Instruction markers whose repetition inside stored system/synthetic text signals re-injection. */
const CONTEXT_MARKERS = ["AGENTS.md", "runtime_info", "You are running", "available tools have changed"]

// ---------------------------------------------------------------------------
// load
// ---------------------------------------------------------------------------

interface SessionRow {
  id: string
  slug: string | null
  title: string | null
  directory: string | null
  model: string
  cost: number
  tokens_input: number
  tokens_output: number
  tokens_reasoning: number
  tokens_cache_read: number
  tokens_cache_write: number
  summary_additions: number | null
  summary_deletions: number | null
  permission: string | null
  time_created: number
  time_updated: number
}
interface MessageRow {
  id: string
  type: string
  seq: number
  time_created: number
  time_updated: number
  data: string
}
interface PartRow {
  message_id: string
  ordinal: number
  type: string
  call_id: string | null
  time_created: number
  time_updated: number
  data: string
}

const isSyntheticPlan = (part: PartRow) => part.call_id?.startsWith(PLAN_CALL_PREFIX) ?? false

const db = new Database(DB_PATH, { readonly: true })

const sessions = db
  .query(
    `SELECT id, slug, title, directory, model, cost, tokens_input, tokens_output,
            tokens_reasoning, tokens_cache_read, tokens_cache_write,
            summary_additions, summary_deletions, permission, time_created, time_updated
     FROM session_v2
     WHERE json_extract(model, '$.providerID') = ?
     ORDER BY time_updated DESC`,
  )
  .all(PROVIDER) as unknown as SessionRow[]

const messagesOf = (sessionID: string) =>
  db.query(`SELECT id, type, seq, time_created, time_updated, data FROM session_message WHERE session_id = ? ORDER BY seq`).all(sessionID) as unknown as MessageRow[]
const partsOf = (sessionID: string) =>
  db.query(`SELECT message_id, ordinal, type, call_id, time_created, time_updated, data FROM session_part WHERE session_id = ? ORDER BY message_id, ordinal`).all(sessionID) as unknown as PartRow[]

// ---------------------------------------------------------------------------
// per-session metrics
// ---------------------------------------------------------------------------

interface ToolPart {
  name: string
  latencyMs: number
  isError: boolean
  errText: string
  inputHash: number
  filePath: string
  exitCode?: number
}

const hash = (s: string) => {
  let h = 0
  for (let i = 0; i < s.length; i++) h = (h * 31 + s.charCodeAt(i)) | 0
  return h
}

function parseToolPart(p: PartRow): ToolPart {
  let d: Record<string, any> = {}
  try {
    d = JSON.parse(p.data)
  } catch {}
  const state = d.state ?? {}
  const errText = JSON.stringify(state.error ?? d.error ?? "")
  return {
    name: String(d.name ?? ""),
    latencyMs: p.time_updated - p.time_created,
    isError: /error|failed|timeout|timed out/i.test(errText) || state.status === "error",
    errText,
    inputHash: hash(JSON.stringify(state.input ?? {})),
    filePath: String(state.input?.filePath ?? state.input?.path ?? ""),
    exitCode: hostPartExitCode(d),
  }
}

interface TurnModel {
  messageId: string
  model: string
}

interface SessionMetrics {
  id: string
  slug: string
  title: string
  model: string
  turnModels: TurnModel[]
  turns: number
  toolCalls: number
  syntheticPlans: number
  errors: number
  commandErrors: number
  slowCalls: number
  hungCalls: number
  swallowed: number
  retryRuns: number
  maxSingleRun: number
  singleToolTurns: number
  collisions: string[]
  thrash: [string, number][]
  modelSwitches: number
  variantDrift: number
  dupMarkers: Record<string, number>
  titleError: boolean
  input: number
  output: number
  reasoning: number
  cacheRead: number
  /** cache reads against everything the model saw (session input excludes cache reads). */
  cacheHit: number
  reasoningRatio: number
  cost: number
  updated: string
}

const metrics: SessionMetrics[] = []

const parseJson = (data: string): any => {
  try {
    return JSON.parse(data)
  } catch {
    return {}
  }
}

const modelLabel = (value: unknown): string => {
  const model = (typeof value === "string" ? parseJson(value) : value) as any
  return `${model?.id ?? "?"}@${model?.providerID ?? "?"}${model?.variant ? `/${model.variant}` : ""}`
}

for (const s of sessions) {
  const messages = messagesOf(s.id)
  const parts = partsOf(s.id)
  const toolRows = parts.filter((p) => p.type === "tool")
  const realToolRows = toolRows.filter((p) => !isSyntheticPlan(p))
  const toolParts = realToolRows.map(parseToolPart)
  const syntheticPlans = toolRows.length - realToolRows.length

  // F1: the same capability called under both its native and its vibe_ name
  const nameCounts: Record<string, number> = {}
  for (const t of toolParts) nameCounts[t.name] = (nameCounts[t.name] ?? 0) + 1
  const collisions = COLLISION_PAIRS.filter(([a, b]) => (nameCounts[a] ?? 0) > 0 && (nameCounts[b] ?? 0) > 0).map(
    ([a, b]) => `${a}:${nameCounts[a]} vs ${b}:${nameCounts[b]}`,
  )

  // F2: slow / hung bridged calls + swallowed turns (assistant message with no text and no parts)
  const slowCalls = toolParts.filter((t) => t.latencyMs >= SLOW_CALL_MS).length
  const hungCalls = toolParts.filter((t) => t.latencyMs >= HUNG_CALL_MS).length
  const toolPartsByMsg = new Map<string, number>()
  for (const p of toolRows) toolPartsByMsg.set(p.message_id, (toolPartsByMsg.get(p.message_id) ?? 0) + 1)
  let swallowed = 0
  for (const m of messages) {
    if (m.type !== "assistant") continue
    let d: any = {}
    try {
      d = JSON.parse(m.data)
    } catch {}
    const content: any[] = d.content ?? []
    const hasText = content.some((c) => String(c.text ?? "").trim().length > 0) || String(d.text ?? "").trim().length > 0
    if (!hasText && (toolPartsByMsg.get(m.id) ?? 0) === 0 && content.length === 0) swallowed++
  }

  // F3: retry loops (consecutive identical name+input errors) and tool thrashing (re-reads without edits)
  let retryRuns = 0
  let run = 0
  let runKey = ""
  for (const t of toolParts) {
    const key = `${t.name}:${t.inputHash}`
    if (key === runKey && t.isError) run++
    else {
      if (run >= RETRY_RUN) retryRuns++
      run = t.isError ? 1 : 0
      runKey = t.isError ? key : ""
    }
  }
  if (run >= RETRY_RUN) retryRuns++
  const written = new Set(toolParts.filter((t) => /edit|write/i.test(t.name) && t.filePath).map((t) => t.filePath))
  const readCount: Record<string, number> = {}
  for (const t of toolParts) if (/read/i.test(t.name) && t.filePath) readCount[t.filePath] = (readCount[t.filePath] ?? 0) + 1
  const thrash = Object.entries(readCount).filter(([p, c]) => c > 2 && !written.has(p)) as [string, number][]

  // F4: unbatched loops — runs of consecutive assistant turns with exactly one tool call
  const partsByMsg = new Map<string, PartRow[]>()
  for (const p of realToolRows) {
    const a = partsByMsg.get(p.message_id) ?? []
    a.push(p)
    partsByMsg.set(p.message_id, a)
  }
  const assistantSeq = messages.filter((m) => m.type === "assistant")
  let singleToolTurns = 0
  let maxSingleRun = 0
  let cur = 0
  for (const m of assistantSeq) {
    if ((partsByMsg.get(m.id) ?? []).length === 1) {
      singleToolTurns++
      cur++
      maxSingleRun = Math.max(maxSingleRun, cur)
    } else cur = 0
  }

  // F5: model switches, and how many of them also flap the thinking variant
  let modelSwitches = 0
  let variantDrift = 0
  for (const m of messages) {
    if (m.type !== "model-switched") continue
    let d: any = {}
    try {
      d = JSON.parse(m.data)
    } catch {}
    modelSwitches++
    if (d.model?.variant && d.previous?.variant && d.model.variant !== d.previous.variant) variantDrift++
  }

  // F6: duplicate context — repeated instruction markers in stored system/synthetic text
  let sysText = ""
  for (const m of messages) {
    if (m.type !== "system" && m.type !== "synthetic") continue
    let d: any = {}
    try {
      d = JSON.parse(m.data)
    } catch {}
    sysText += "\n" + (d.text ?? m.data)
  }
  const dupMarkers: Record<string, number> = {}
  for (const mk of CONTEXT_MARKERS) {
    const c = sysText.split(mk).length - 1
    if (c > 1) dupMarkers[mk] = c
  }

  // F7: session title is a raw error string (title generation burned on an MCP error)
  const titleError = /failed|error|mcp_transport/i.test(s.title ?? "")

  const turnModels = assistantSeq.map((message) => ({ messageId: message.id, model: modelLabel(parseJson(message.data).model) }))
  const usedModels = [...new Set(turnModels.map((turn) => turn.model))]
  const input = s.tokens_input ?? 0
  const cacheRead = s.tokens_cache_read ?? 0
  metrics.push({
    id: s.id,
    slug: s.slug ?? s.id.slice(0, 12),
    title: (s.title ?? "").slice(0, 80),
    model: usedModels.length > 0 ? usedModels.join(" -> ") : modelLabel(s.model),
    turnModels,
    turns: assistantSeq.length,
    toolCalls: toolParts.length,
    syntheticPlans,
    errors: toolParts.filter((t) => t.isError).length,
    commandErrors: toolParts.filter((t) => t.exitCode !== undefined && t.exitCode !== 0).length,
    slowCalls,
    hungCalls,
    swallowed,
    retryRuns,
    maxSingleRun,
    singleToolTurns,
    collisions,
    thrash,
    modelSwitches,
    variantDrift,
    dupMarkers,
    titleError,
    input,
    output: s.tokens_output ?? 0,
    reasoning: s.tokens_reasoning ?? 0,
    cacheRead,
    cacheHit: input + cacheRead > 0 ? cacheRead / (input + cacheRead) : 0,
    reasoningRatio: s.tokens_output > 0 ? (s.tokens_reasoning ?? 0) / s.tokens_output : 0,
    cost: s.cost ?? 0,
    updated: new Date(s.time_updated).toISOString().slice(0, 16),
  })
}

db.close()
metrics.sort((a, b) => b.input - a.input)

// ---------------------------------------------------------------------------
// grading
// ---------------------------------------------------------------------------

interface Check {
  id: string
  name: string
  fail: boolean
  detail: string
}

const totalTools = metrics.reduce((n, m) => n + m.toolCalls, 0)
const totalSlow = metrics.reduce((n, m) => n + m.slowCalls, 0)
const totalHung = metrics.reduce((n, m) => n + m.hungCalls, 0)
const totalSwallowed = metrics.reduce((n, m) => n + m.swallowed, 0)
const totalCollisions = metrics.reduce((n, m) => n + m.collisions.length, 0)
const totalRetries = metrics.reduce((n, m) => n + m.retryRuns, 0)
const maxThrash = Math.max(0, ...metrics.flatMap((m) => m.thrash.map(([, c]) => c)))
const worstUnbatched = Math.max(0, ...metrics.map((m) => m.maxSingleRun))
const totalDrift = metrics.reduce((n, m) => n + m.variantDrift, 0)
const worstDup = Math.max(0, ...metrics.flatMap((m) => Object.values(m.dupMarkers)))
const titleErrors = metrics.filter((m) => m.titleError).length
const worstReasoning = Math.max(0, ...metrics.filter((m) => m.output > 10_000).map((m) => m.reasoningRatio))

const checks: Check[] = [
  {
    id: "F1",
    name: "tool-name collisions (native vs vibe_ for one capability)",
    fail: totalCollisions > 0,
    detail: `${totalCollisions} colliding name pairs across ${metrics.length} sessions, e.g. ${metrics.flatMap((m) => m.collisions).slice(0, 3).join("; ") || "none"}`,
  },
  {
    id: "F2",
    name: "bridged-call stalls (>=58s) / hung turns (>=10min) / swallowed turns",
    fail: totalHung > 0 || totalSlow > totalTools * 0.05,
    detail: `${totalSlow} slow (${totalTools > 0 ? ((totalSlow / totalTools) * 100).toFixed(1) : 0}% of ${totalTools} tool calls), ${totalHung} hung, ${totalSwallowed} swallowed`,
  },
  {
    id: "F3",
    name: "retry loops (identical errored tool+args) and re-read thrashing",
    fail: totalRetries >= 3 || maxThrash > 5,
    detail: `${totalRetries} retry runs, worst file re-read x${maxThrash} without an edit`,
  },
  {
    id: "F4",
    name: "unbatched single-tool loops",
    fail: worstUnbatched >= 20,
    detail: `worst run ${worstUnbatched} consecutive single-tool turns; ${metrics.reduce((n, m) => n + m.singleToolTurns, 0)}/${metrics.reduce((n, m) => n + m.turns, 0)} turns single-tool overall`,
  },
  {
    id: "F5",
    name: "mode/variant drift on model switch",
    fail: totalDrift > 3,
    detail: `${metrics.reduce((n, m) => n + m.modelSwitches, 0)} model switches, ${totalDrift} with a thinking-variant change`,
  },
  {
    id: "F6",
    name: "duplicate context injection (repeated instruction markers)",
    fail: worstDup > DUP_MARKER,
    detail: `worst marker repetition x${worstDup} (${CONTEXT_MARKERS.join(", ")})`,
  },
  {
    id: "F7",
    name: "error-like session titles (title generation burned on an error)",
    fail: titleErrors > 0,
    detail: `${titleErrors}/${metrics.length} sessions titled with a raw error string`,
  },
  {
    id: "F8",
    name: "token sanity: cache-hit ratio and reasoning/output ratio on real sessions",
    fail: worstReasoning > 0.5,
    detail: `worst reasoning/output ${worstReasoning.toFixed(2)} on sessions with >10k output tokens; cache-hit ${metrics.length > 0 ? ((metrics.reduce((n, m) => n + m.cacheRead, 0) / Math.max(1, metrics.reduce((n, m) => n + m.input + m.cacheRead, 0))) * 100).toFixed(0) : 0}% aggregate`,
  },
]

// ---------------------------------------------------------------------------
// report
// ---------------------------------------------------------------------------

if (!QUIET) {
  console.log(`session-audit eval: ${metrics.length} "${PROVIDER}" sessions from ${DB_PATH}\n`)
  console.log("tools excludes synthetic plan mirrors; err = bridge/tool errors; nonzero = preserved command exit codes != 0")
  console.log("slug | model | turns | tools | plans | err | nonzero | slow | hung | swall | maxRun | cache% | rsn/out | titleErr")
  for (const m of metrics) {
    console.log(
      [m.slug, m.model, m.turns, m.toolCalls, m.syntheticPlans, m.errors, m.commandErrors, m.slowCalls, m.hungCalls, m.swallowed, m.maxSingleRun, `${(m.cacheHit * 100).toFixed(0)}%`, m.reasoningRatio.toFixed(2), m.titleError ? "Y" : ""].join(" | "),
    )
  }
  console.log("")
  for (const c of checks) console.log(`${c.fail ? "FAIL" : "PASS"} ${c.id} ${c.name} — ${c.detail}`)
}

if (JSON_OUT) {
  writeFileSync(JSON_OUT, JSON.stringify({ db: DB_PATH, provider: PROVIDER, sessions: metrics, checks }, null, 2))
  if (!QUIET) console.log(`\nwrote ${JSON_OUT}`)
}

const failed = checks.filter((c) => c.fail)
console.log(`\n${checks.length - failed.length}/${checks.length} checks pass`)
process.exit(failed.length > 0 ? 1 : 0)
