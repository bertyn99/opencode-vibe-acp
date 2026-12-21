/**
 * ACP conformance eval: checks the bridge source (every `.ts` file under `src/`) against the Agent Client
 * Protocol v1 surface (agentclientprotocol/agent-client-protocol, protocolVersion 1) and
 * grades each spec element SUPPORTED / PARTIAL / GAP.
 *
 *   bun run scripts/acp-audit.ts [--src DIR] [--json OUT] [--quiet] [--allow-gaps]
 *
 * Default src: `../src` next to this script. Check IDs (A1..A33) are shared with the pins in
 * `test/acp-audit.test.ts`. The script exits 1 while any check is not fully SUPPORTED
 * (unless --allow-gaps), so it can gate "support the whole spec" work in CI. Importing this
 * module (tests) does not run the eval: the runner is guarded by `import.meta.main`.
 */
import { readdirSync, readFileSync, writeFileSync } from "node:fs"
import { join, relative } from "node:path"

export type AcpStatus = "supported" | "partial" | "gap"

export interface AcpCheck {
  id: string
  /** Spec element, e.g. "ClientCapabilities.subagents" or "session/new". */
  spec: string
  note: string
  /** Every pattern must match somewhere for the check to be SUPPORTED. */
  all?: RegExp[]
  /** At least one must match (alternative proofs of support). */
  any?: RegExp[]
  /** When not SUPPORTED, any of these matching means PARTIAL (known but incomplete). */
  partial?: RegExp[]
}

export const CHECKS: AcpCheck[] = [
  // -- client capabilities advertised in `initialize` -------------------------------
  { id: "A1", spec: "ClientCapabilities.elicitation.form", note: "advertise form elicitation so vibe-acp enables ask_user_question", all: [/capabilities\.elicitation\s*=\s*\{\s*form/] },
  { id: "A2", spec: "ClientCapabilities.elicitation.url", note: "advertise url elicitation (open a URL for the user to fill in)", any: [/elicitation\s*:\s*\{[^}]*\burl\b/, /elicitation\.url\s*=/] },
  { id: "A3", spec: "ClientCapabilities.fs + fs/read_text_file, fs/write_text_file handlers", note: "client-delegated file IO (opt-in via delegateTools option)", all: [/capabilities\.fs\s*=\s*\{[^}]*readTextFile/, /"fs\/read_text_file"/, /"fs\/write_text_file"/] },
  { id: "A4", spec: "ClientCapabilities.terminal + terminal/* handlers", note: "client-delegated shell (create/output/wait_for_exit/kill/release)", all: [/capabilities\.terminal\s*=\s*true/, /"terminal\/create"/, /"terminal\/output"/, /"terminal\/wait_for_exit"/, /"terminal\/kill"/, /"terminal\/release"/] },
  { id: "A5", spec: "ClientCapabilities auth (_meta) + authenticate/logout", note: "delegated browser/terminal auth flow", all: [/browser-auth-delegated/, /"authenticate"/, /"logout"/] },
  { id: "A6", spec: "ClientCapabilities.subagents", note: "advertise subagent support so the agent may spawn named subagent sessions", any: [/capabilities\.subagents\s*=/, /\bsubagents\s*:\s*\{/] },
  // -- session/update variants ------------------------------------------------------
  { id: "A7", spec: "SessionUpdate subagent_update", note: "handle subagent lifecycle updates streamed on session/update", any: [/subagent_update/] },
  // -- agent capabilities read from the initialize result ----------------------------
  { id: "A8", spec: "InitializeResponse.agentCapabilities", note: "read agentCapabilities once and gate optional methods on it (declaration alone does not count)", any: [/\bagentCapabilities\b(?!\s*\?)/] },
  { id: "A9", spec: "session/list gated on sessionCapabilities.list", note: "list Vibe-side conversations only when the agent advertises sessionCapabilities.list", any: [/"session\/list"/, /sessionCapabilities\./] },
  // -- client->agent session methods -------------------------------------------------
  { id: "A10", spec: "session/set_title (standard)", note: "push titles with the standard method; vibe `_session/set_title` may remain as fallback", all: [/"session\/set_title"/], partial: [/"_session\/set_title"/] },
  { id: "A11", spec: "session/delete", note: "delete the Vibe-side conversation with the OpenCode session", all: [/"session\/delete"/] },
  { id: "A12", spec: "session/close", note: "close idle Vibe sessions", all: [/"session\/close"/] },
  { id: "A13", spec: "session/load", note: "load an existing conversation (rewind fallback for entry ids)", all: [/"session\/load"/] },
  { id: "A14", spec: "session/resume", note: "resume a persisted conversation after restart", all: [/"session\/resume"/] },
  { id: "A15", spec: "session/new", note: "start a fresh conversation", all: [/"session\/new"/] },
  { id: "A16", spec: "NewSessionRequest.additionalDirectories", note: "hand the agent extra working directories when it advertises sessionCapabilities.additionalDirectories", any: [/\badditionalDirectories\b/] },
  { id: "A17", spec: "NewSessionRequest.systemPrompt", note: "send a system prompt override on session/new when supported", any: [/\bsystemPrompt\b/] },
  { id: "A18", spec: "NewSessionRequest.configOptions (initial)", note: "seed model/mode/thinking config in the session/new payload itself, not a follow-up set_config_option", any: [/"session\/new"[^\n]{0,200}?\bconfigOptions\b/] },
  { id: "A19", spec: "session/set_config_option", note: "apply model/thinking/mode config options", all: [/"session\/set_config_option"/] },
  { id: "A20", spec: "session/set_mode", note: "switch approval mode via the standard method (config-option fallback is not the spec method)", any: [/"session\/set_mode"/] },
  { id: "A21", spec: "session/options (agent->client)", note: "answer the agent's request for the current config options", any: [/"session\/options"/] },
  { id: "A22", spec: "session/cancel", note: "cancel an in-flight prompt", all: [/"session\/cancel"/] },
  { id: "A23", spec: "session/prompt", note: "send prompts and stream updates", all: [/"session\/prompt"/] },
  // -- prompt content capabilities ----------------------------------------------------
  { id: "A24", spec: "PromptContent image block", note: "forward inline base64 images (advertised via promptCapabilities.image)", all: [/type:\s*"image"/] },
  { id: "A25", spec: "PromptContent audio block", note: "forward audio attachments (promptCapabilities.audio)", any: [/type:\s*"audio"/] },
  { id: "A26", spec: "embeddedContext: resource / resource_link blocks", note: "forward non-image file content inline or by link (promptCapabilities.embeddedContext)", all: [/type:\s*"resource"/, /resource_link/] },
  // -- agent->client requests ----------------------------------------------------------
  { id: "A27", spec: "session/request_permission", note: "answer permission requests (allow/deny/ask)", all: [/"session\/request_permission"/] },
  { id: "A28", spec: "elicitation/create", note: "answer form elicitations", all: [/"elicitation\/create"/] },
  // -- notifications -------------------------------------------------------------------
  { id: "A29", spec: "session_info_update notification", note: "track agent-reported session info changes (title/mode) — a comment mentioning the kind does not count", any: [/case\s+"session_info_update"/, /method\s*===?\s*"session_info_update"/] },
  { id: "A30", spec: "session notices (sessionCapabilities.notices)", note: "surface agent notices to the user", any: [/method\s*===?\s*"notice"/, /type\s*===?\s*"notice"/, /"session\/notice"/] },
  // -- tool call naming -----------------------------------------------------------------
  { id: "A31", spec: "ToolCall.name (spec field) preferred over _meta.tool_name", note: "read the v1 top-level tool name first; keep the vibe _meta extension as fallback only", any: [/\btoolCall\??\.name\b/, /\bupdate\.name\b/, /\bname\s*\?\?\s*[^;\n]*_meta/], partial: [/_meta\?\.tool_name/] },
  // -- protocol -----------------------------------------------------------------------
  { id: "A32", spec: "protocolVersion pinned to 1", note: "stay on ACP v1 (v2 draft is watchlist only)", all: [/protocolVersion:\s*1/] },
  { id: "A33", spec: "Mcp servers forwarded on session/new + session/resume", note: "serialize OpenCode MCP servers into both payloads (vibe-acp 3.2+)", all: [/mcpServers:\s*this\.(?:options\.mcpServers|mcpServersFor\()/] },
]

// ---------------------------------------------------------------------------
// source loading + evaluation
// ---------------------------------------------------------------------------

/** Loads every `.ts` file under `srcDir` into a `{ relativePath: content }` map. */
export function loadSources(srcDir: string): Record<string, string> {
  const out: Record<string, string> = {}
  const walk = (dir: string) => {
    for (const entry of readdirSync(dir, { withFileTypes: true })) {
      const full = join(dir, entry.name)
      if (entry.isDirectory()) walk(full)
      else if (entry.name.endsWith(".ts")) out[relative(srcDir, full)] = readFileSync(full, "utf8")
    }
  }
  walk(srcDir)
  return out
}

export interface AcpHit {
  file: string
  line: number
  text: string
}

/** First few matching lines for a pattern, as `file:line` evidence. */
function findHits(sources: Record<string, string>, re: RegExp): AcpHit[] {
  const hits: AcpHit[] = []
  for (const [file, content] of Object.entries(sources)) {
    const lines = content.split("\n")
    for (let i = 0; i < lines.length; i++) {
      if (re.test(lines[i]!)) {
        hits.push({ file, line: i + 1, text: lines[i]!.trim().slice(0, 110) })
        if (hits.length >= 3) return hits
      }
    }
  }
  return hits
}

export interface AcpResult {
  check: AcpCheck
  status: AcpStatus
  evidence: AcpHit[]
}

export function evaluate(check: AcpCheck, sources: Record<string, string>): AcpResult {
  const blob = Object.values(sources).join("\n")
  const matches = (re: RegExp) => {
    re.lastIndex = 0
    return re.test(blob)
  }
  const all = check.all ?? []
  const any = check.any ?? []
  const partial = check.partial ?? []
  const supported = all.every(matches) && (any.length === 0 || any.some(matches))
  const status: AcpStatus = supported ? "supported" : partial.some(matches) ? "partial" : "gap"
  const evidence: AcpHit[] = []
  for (const re of [...all, ...any, ...partial]) evidence.push(...findHits(sources, re))
  return { check, status, evidence }
}

export function runChecks(sources: Record<string, string>): AcpResult[] {
  return CHECKS.map((check) => evaluate(check, sources))
}

// ---------------------------------------------------------------------------
// runner (not executed on import — tests import CHECKS/runChecks only)
// ---------------------------------------------------------------------------

if (import.meta.main) {
  const args = process.argv.slice(2)
  const arg = (name: string, fallback: string) => {
    const i = args.indexOf(name)
    return i >= 0 && args[i + 1] ? args[i + 1]! : fallback
  }
  const SRC = arg("--src", new URL("../src", import.meta.url).pathname)
  const JSON_OUT = arg("--json", "")
  const QUIET = args.includes("--quiet")
  const ALLOW_GAPS = args.includes("--allow-gaps")

  const sources = loadSources(SRC)
  const results = runChecks(sources)
  const fileCount = Object.keys(sources).length

  if (!QUIET) {
    console.log(`acp-audit eval: ${results.length} spec checks over ${fileCount} source files in ${SRC}\n`)
    for (const r of results) {
      const ev = r.evidence[0] ? ` — ${r.evidence[0].file}:${r.evidence[0].line}` : " — no matching pattern"
      console.log(`${r.status.toUpperCase().padEnd(9)} ${r.check.id} ${r.check.spec}${ev}`)
    }
    const open = results.filter((r) => r.status !== "supported")
    if (open.length > 0) {
      console.log("\nopen items:")
      for (const r of open) console.log(`  ${r.status.toUpperCase()} ${r.check.id} ${r.check.spec} — ${r.check.note}`)
    }
  }

  if (JSON_OUT) {
    writeFileSync(JSON_OUT, JSON.stringify({ src: SRC, results }, null, 2))
    if (!QUIET) console.log(`\nwrote ${JSON_OUT}`)
  }

  const notFull = results.filter((r) => r.status !== "supported")
  console.log(`\n${results.length - notFull.length}/${results.length} checks fully supported`)
  process.exit(notFull.length > 0 && !ALLOW_GAPS ? 1 : 0)
}
