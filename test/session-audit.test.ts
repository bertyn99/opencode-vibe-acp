import { spawnSync } from "node:child_process"
import { mkdtempSync, readFileSync, rmSync } from "node:fs"
import { DatabaseSync } from "node:sqlite"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { fileURLToPath } from "node:url"
import { expect, test } from "vitest"

const SCRIPT = fileURLToPath(new URL("../scripts/session-audit.ts", import.meta.url))
const ROOT = fileURLToPath(new URL("../", import.meta.url))

function createFixture(path: string) {
  const db = new DatabaseSync(path)
  db.exec(`
    CREATE TABLE session_v2 (
      id TEXT PRIMARY KEY, slug TEXT, title TEXT, directory TEXT, model TEXT, cost REAL,
      tokens_input INTEGER, tokens_output INTEGER, tokens_reasoning INTEGER,
      tokens_cache_read INTEGER, tokens_cache_write INTEGER,
      summary_additions INTEGER, summary_deletions INTEGER, permission TEXT,
      time_created INTEGER, time_updated INTEGER
    );
    CREATE TABLE session_message (
      id TEXT PRIMARY KEY, session_id TEXT, type TEXT, seq INTEGER,
      time_created INTEGER, time_updated INTEGER, data TEXT
    );
    CREATE TABLE session_part (
      message_id TEXT, session_id TEXT, ordinal INTEGER, type TEXT, call_id TEXT,
      time_created INTEGER, time_updated INTEGER, data TEXT
    );
  `)
  db.prepare(
    `INSERT INTO session_v2 (
      id, slug, title, directory, model, cost, tokens_input, tokens_output, tokens_reasoning,
      tokens_cache_read, tokens_cache_write, summary_additions, summary_deletions, permission,
      time_created, time_updated
    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
  ).run(
    "ses_fixture",
    "proud-moon",
    "fixture",
    null,
    JSON.stringify({ id: "session-current", providerID: "vibe", variant: "max" }),
    0,
    100,
    0,
    0,
    0,
    0,
    null,
    null,
    null,
    1000,
    2000,
  )

  const insertMessage = (id: string, seq: number, model: Record<string, string>) =>
    db.prepare(
      "INSERT INTO session_message (id, session_id, type, seq, time_created, time_updated, data) VALUES (?, ?, ?, ?, ?, ?, ?)",
    ).run(id, "ses_fixture", "assistant", seq, 1000 + seq, 2000 + seq, JSON.stringify({ id, type: "assistant", model, content: [] }))
  insertMessage("msg_turn_1", 1, { id: "mistral-5-0-nano", providerID: "vibe", variant: "high" })
  insertMessage("msg_turn_2", 2, { id: "mistral-5-0-flash", providerID: "vibe", variant: "max" })

  const insertPart = (messageID: string, ordinal: number, callID: string, data: Record<string, unknown>) =>
    db.prepare(
      "INSERT INTO session_part (message_id, session_id, ordinal, type, call_id, time_created, time_updated, data) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
    ).run(messageID, "ses_fixture", ordinal, "tool", callID, 1000 + ordinal, 1001 + ordinal, JSON.stringify(data))

  for (let index = 0; index < 26; index++) {
    const id = `effect-${index}`
    const native = index === 0 ? { exitCode: 1 } : index === 1 ? { returncode: 0 } : index === 2 ? { exit_code: 0 } : undefined
    insertPart("msg_turn_1", index, id, {
      type: "tool",
      id,
      name: "bash",
      executed: true,
      ...(native ? { native } : {}),
      state: {
        status: "completed",
        input: { command: `command-${index}` },
        content: [{ type: "text", text: index === 0 ? "boom" : "ok" }],
      },
      time: { created: 1000 + index, ran: 1000 + index, completed: 1001 + index },
    })
  }

  const insertPlan = (messageID: string, ordinal: number, index: number) => {
    const id = `vibe-plan-${index}`
    insertPart(messageID, ordinal, id, {
      type: "tool",
      id,
      name: "todowrite",
      executed: true,
      native: { $opencodeJsonResult: true },
      state: {
        status: "completed",
        input: { todos: [] },
        content: [{ type: "text", text: '{"todos":[]}' }],
      },
      time: { created: 1000 + ordinal, ran: 1000 + ordinal, completed: 1001 + ordinal },
    })
  }
  for (let index = 0; index < 3; index++) insertPlan("msg_turn_1", 26 + index, index)
  // A plan-only assistant turn is not a real single-tool turn and is not swallowed.
  insertPlan("msg_turn_2", 0, 3)
  db.close()
}

test("session-audit separates real tools, plan mirrors, command exits, and turn models", () => {
  const directory = mkdtempSync(join(tmpdir(), "vibe-session-audit-"))
  try {
    const database = join(directory, "audit.db")
    const output = join(directory, "report.json")
    createFixture(database)
    const result = spawnSync("bun", [SCRIPT, "--db", database, "--provider", "vibe", "--json", output], {
      cwd: ROOT,
      encoding: "utf8",
    })
    expect(result.error).toBeUndefined()
    expect(result.stderr).toBe("")
    expect(result.status).toBe(0)

    const report = JSON.parse(readFileSync(output, "utf8"))
    expect(report.sessions).toHaveLength(1)
    expect(report.sessions[0]).toMatchObject({
      slug: "proud-moon",
      model: "mistral-5-0-nano@vibe/high -> mistral-5-0-flash@vibe/max",
      turnModels: [
        { messageId: "msg_turn_1", model: "mistral-5-0-nano@vibe/high" },
        { messageId: "msg_turn_2", model: "mistral-5-0-flash@vibe/max" },
      ],
      turns: 2,
      toolCalls: 26,
      syntheticPlans: 4,
      errors: 0,
      commandErrors: 1,
      singleToolTurns: 0,
      maxSingleRun: 0,
      swallowed: 0,
    })
    expect(report.checks.every((check: { fail: boolean }) => !check.fail)).toBe(true)
    expect(result.stdout).toContain("tools | plans | err | nonzero")
    expect(result.stdout).toContain("proud-moon | mistral-5-0-nano@vibe/high -> mistral-5-0-flash@vibe/max | 2 | 26 | 4 | 0 | 1 |")
  } finally {
    rmSync(directory, { recursive: true, force: true })
  }
}, 10_000)
