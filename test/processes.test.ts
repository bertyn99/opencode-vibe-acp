import { describe, expect, it } from "vitest"
import { Effect } from "effect"
import type { ToolCallUpdate } from "../src/acp/types"
import { registerVibeCommands, type CommandEditorLike } from "../src/bridges/commands"
import { ProcessTracker, selectProcess, type ProcessRow, type TrackedProcess } from "../src/bridges/processes"
import { runEffect } from "./helpers"

// ---------------------------------------------------------------------------
// Helpers to build ACP tool call updates the way vibe-acp sends them.
// ---------------------------------------------------------------------------

function update(overrides: Partial<ToolCallUpdate> & { toolCallId: string }): ToolCallUpdate {
  return {
    sessionUpdate: "tool_call",
    status: "in_progress",
    ...overrides,
  }
}

/** `tool_call` (pending/in_progress) for `process.start` with the given command. */
function startPending(callId: string, command: string, cwd?: string, description?: string): ToolCallUpdate {
  return update({
    toolCallId: callId,
    sessionUpdate: "tool_call",
    status: "in_progress",
    rawInput: { command, ...(cwd ? { cwd } : {}), ...(description !== undefined ? { description } : {}) },
    _meta: { tool_name: "process.start" },
  })
}

/** `tool_call_update` (completed) for `process.start`, carrying the result envelope vibe wraps output in. */
function startCompleted(
  callId: string,
  fields: { processId?: string; status?: string; exitCode?: number | null },
): ToolCallUpdate {
  return update({
    toolCallId: callId,
    sessionUpdate: "tool_call_update",
    status: "completed",
    content: [
      {
        type: "content",
        content: {
          type: "text",
          text: JSON.stringify({ status: "completed", output: { tool_name: "process.start", ...fields } }),
        },
      },
    ],
    _meta: { tool_name: "process.start" },
  })
}

function startFailed(callId: string): ToolCallUpdate {
  return update({
    toolCallId: callId,
    sessionUpdate: "tool_call_update",
    status: "failed",
    _meta: { tool_name: "process.start" },
  })
}

/** `tool_call_update` (completed) for `process.stop` / `process.output` with a processId input. */
function processUpdate(tool: string, callId: string, processId: string, resultFields?: Record<string, unknown>): ToolCallUpdate {
  return update({
    toolCallId: callId,
    sessionUpdate: "tool_call_update",
    status: "completed",
    rawInput: { processId },
    ...(resultFields
      ? {
          content: [
            {
              type: "content" as const,
              content: { type: "text", text: JSON.stringify({ status: "completed", output: resultFields }) },
            },
          ],
        }
      : {}),
    _meta: { tool_name: tool },
  })
}

/** A tracker with all OS-touching dependencies injected as test doubles. */
function makeTracker(overrides: {
  notify?: (sessionID: string, text: string) => void
  childPid?: () => number | undefined
  platform?: NodeJS.Platform
  listProcesses?: () => Promise<ProcessRow[]>
  signal?: (pid: number, sig: NodeJS.Signals | 0) => void
  now?: () => number
} = {}) {
  const notifications: { sessionID: string; text: string }[] = []
  const signals: { pid: number; sig: string }[] = []
  const tracker = new ProcessTracker({
    notify: overrides.notify ?? ((sessionID, text) => notifications.push({ sessionID, text })),
    childPid: overrides.childPid ?? (() => 1000),
    platform: overrides.platform ?? "linux",
    listProcesses: overrides.listProcesses ?? (async () => []),
    signal: overrides.signal ?? ((pid, sig) => signals.push({ pid, sig: String(sig) })),
    now: overrides.now ?? (() => 1_000_000),
  })
  return { tracker, notifications, signals }
}

/** Starts and completes a `process.start` call, returning the tracked process id. */
function trackStart(tracker: ProcessTracker, sessionID: string, callId: string, command: string, processId: string, status = "running") {
  tracker.observe(sessionID, startPending(callId, command))
  tracker.observe(sessionID, startCompleted(callId, { processId, status }))
}

// ---------------------------------------------------------------------------
// observe: tracking lifecycle
// ---------------------------------------------------------------------------

describe("ProcessTracker.observe", () => {
  it("tracks a process.start that completes as running and notifies", () => {
    const { tracker, notifications } = makeTracker()
    trackStart(tracker, "ses_1", "call_1", "nuxt dev", "process-abc")

    const list = tracker.list("ses_1")
    expect(list).toHaveLength(1)
    expect(list[0]!.processId).toBe("process-abc")
    expect(list[0]!.command).toBe("nuxt dev")
    expect(list[0]!.status).toBe("running")
    expect(notifications).toHaveLength(1)
    expect(notifications[0]!.text).toContain("started")
    expect(notifications[0]!.text).toContain("nuxt dev")
  })

  it("normalizes an optional description for display and keeps the raw command", () => {
    const { tracker, notifications } = makeTracker()
    tracker.observe("ses_1", startPending("call_1", "nuxt dev", undefined, "  Run   dev server\n"))
    tracker.observe("ses_1", startCompleted("call_1", { processId: "process-abc", status: "running" }))

    const tracked = tracker.list("ses_1")[0]!
    expect(tracked.command).toBe("nuxt dev")
    expect(tracked.description).toBe("Run dev server")
    expect(notifications[0]!.text).toContain("Run dev server")
    expect(notifications[0]!.text).not.toContain("nuxt dev")
  })

  it("treats a blank description as absent", () => {
    const { tracker, notifications } = makeTracker()
    tracker.observe("ses_1", startPending("call_1", "nuxt dev", undefined, "  \n "))
    tracker.observe("ses_1", startCompleted("call_1", { processId: "process-abc", status: "running" }))

    expect(tracker.list("ses_1")[0]!.description).toBeUndefined()
    expect(notifications[0]!.text).toContain("nuxt dev")
  })

  it("tracks a process.start that exits immediately as exited", () => {
    const { tracker, notifications } = makeTracker()
    tracker.observe("ses_1", startPending("call_1", "echo hi"))
    tracker.observe("ses_1", startCompleted("call_1", { processId: "process-xyz", status: "completed", exitCode: 0 }))

    const list = tracker.list("ses_1")
    expect(list[0]!.status).toBe("exited")
    expect(list[0]!.exitCode).toBe(0)
    expect(notifications[0]!.text).toContain("exited immediately")
  })

  it("does not track a failed process.start", () => {
    const { tracker, notifications } = makeTracker()
    tracker.observe("ses_1", startPending("call_1", "nuxt dev"))
    tracker.observe("ses_1", startFailed("call_1"))

    expect(tracker.list("ses_1")).toHaveLength(0)
    expect(notifications).toHaveLength(0)
  })

  it("does not track a process.start completed without a prior pending call", () => {
    const { tracker } = makeTracker()
    tracker.observe("ses_1", startCompleted("call_orphan", { processId: "process-abc", status: "running" }))
    expect(tracker.list("ses_1")).toHaveLength(0)
  })

  it("parses rawInput given as a JSON string", () => {
    const { tracker } = makeTracker()
    tracker.observe(
      "ses_1",
      update({
        toolCallId: "call_1",
        sessionUpdate: "tool_call",
        rawInput: JSON.stringify({ command: "bun run dev" }),
        _meta: { tool_name: "process.start" },
      }),
    )
    tracker.observe("ses_1", startCompleted("call_1", { processId: "process-abc", status: "running" }))
    expect(tracker.list("ses_1")[0]!.command).toBe("bun run dev")
  })

  it("marks a running process as stopped when process.stop completes", () => {
    const { tracker, notifications } = makeTracker()
    trackStart(tracker, "ses_1", "call_1", "nuxt dev", "process-abc")
    notifications.length = 0

    tracker.observe("ses_1", processUpdate("process.stop", "call_2", "process-abc"))

    expect(tracker.list("ses_1")[0]!.status).toBe("stopped")
    expect(notifications).toHaveLength(1)
    expect(notifications[0]!.text).toContain("stopped")
  })

  it("ignores process.stop for an unknown process id", () => {
    const { tracker, notifications } = makeTracker()
    trackStart(tracker, "ses_1", "call_1", "nuxt dev", "process-abc")
    notifications.length = 0

    tracker.observe("ses_1", processUpdate("process.stop", "call_2", "process-unknown"))

    expect(tracker.list("ses_1")[0]!.status).toBe("running")
    expect(notifications).toHaveLength(0)
  })

  it("matches process.stop by process id prefix", () => {
    const { tracker } = makeTracker()
    trackStart(tracker, "ses_1", "call_1", "nuxt dev", "process-abcdefgh")

    tracker.observe("ses_1", processUpdate("process.stop", "call_2", "process-abc"))

    expect(tracker.list("ses_1")[0]!.status).toBe("stopped")
  })

  it("marks a process as exited when process.output reports completion", () => {
    const { tracker, notifications } = makeTracker()
    trackStart(tracker, "ses_1", "call_1", "nuxt dev", "process-abc")
    notifications.length = 0

    tracker.observe(
      "ses_1",
      processUpdate("process.output", "call_2", "process-abc", { status: "completed", exitCode: 1 }),
    )

    const tracked = tracker.list("ses_1")[0]!
    expect(tracked.status).toBe("exited")
    expect(tracked.exitCode).toBe(1)
    expect(notifications[0]!.text).toContain("exited")
    expect(notifications[0]!.text).toContain("code 1")
  })

  it("leaves a process running when process.output shows it still running", () => {
    const { tracker, notifications } = makeTracker()
    trackStart(tracker, "ses_1", "call_1", "nuxt dev", "process-abc")
    notifications.length = 0

    tracker.observe(
      "ses_1",
      processUpdate("process.output", "call_2", "process-abc", { status: "running" }),
    )

    expect(tracker.list("ses_1")[0]!.status).toBe("running")
    expect(notifications).toHaveLength(0)
  })

  it("ignores non-process tool calls", () => {
    const { tracker, notifications } = makeTracker()
    tracker.observe(
      "ses_1",
      update({
        toolCallId: "call_1",
        sessionUpdate: "tool_call",
        rawInput: { command: "cat a.txt" },
        _meta: { tool_name: "bash" },
      }),
    )
    tracker.observe(
      "ses_1",
      update({
        toolCallId: "call_1",
        sessionUpdate: "tool_call_update",
        status: "completed",
        _meta: { tool_name: "bash" },
      }),
    )

    expect(tracker.list("ses_1")).toHaveLength(0)
    expect(notifications).toHaveLength(0)
  })

  it("falls back to the top-level name when _meta.tool_name is absent", () => {
    const { tracker } = makeTracker()
    tracker.observe(
      "ses_1",
      update({
        toolCallId: "call_1",
        sessionUpdate: "tool_call",
        name: "process.start",
        rawInput: { command: "nuxt dev" },
      }),
    )
    tracker.observe(
      "ses_1",
      update({
        toolCallId: "call_1",
        sessionUpdate: "tool_call_update",
        status: "completed",
        name: "process.start",
        content: [
          {
            type: "content",
            content: { type: "text", text: JSON.stringify({ output: { processId: "process-abc", status: "running" } }) },
          },
        ],
      }),
    )

    expect(tracker.list("ses_1")).toHaveLength(1)
  })

  it("reads process fields from rawOutput when content is absent", () => {
    const { tracker } = makeTracker()
    tracker.observe("ses_1", startPending("call_1", "nuxt dev"))
    tracker.observe(
      "ses_1",
      update({
        toolCallId: "call_1",
        sessionUpdate: "tool_call_update",
        status: "completed",
        rawOutput: JSON.stringify({ output: { processId: "process-raw", status: "running" } }),
        _meta: { tool_name: "process.start" },
      }),
    )

    expect(tracker.list("ses_1")[0]!.processId).toBe("process-raw")
  })

  it("keeps sessions isolated", () => {
    const { tracker } = makeTracker()
    trackStart(tracker, "ses_1", "call_1", "nuxt dev", "process-a")
    trackStart(tracker, "ses_2", "call_2", "bun test", "process-b")

    expect(tracker.list("ses_1")).toHaveLength(1)
    expect(tracker.list("ses_1")[0]!.command).toBe("nuxt dev")
    expect(tracker.list("ses_2")).toHaveLength(1)
    expect(tracker.list("ses_2")[0]!.command).toBe("bun test")
    expect(tracker.list("ses_3")).toHaveLength(0)
  })
})

// ---------------------------------------------------------------------------
// list
// ---------------------------------------------------------------------------

describe("ProcessTracker.list", () => {
  it("returns processes oldest first", () => {
    const { tracker } = makeTracker()
    let now = 1000
    const t = new ProcessTracker({
      notify: () => {},
      childPid: () => 1000,
      now: () => now++,
    })
    trackStart(t, "ses_1", "call_1", "first", "process-1")
    trackStart(t, "ses_1", "call_2", "second", "process-2")

    const list = t.list("ses_1")
    expect(list[0]!.command).toBe("first")
    expect(list[1]!.command).toBe("second")
    void tracker
  })
})

// ---------------------------------------------------------------------------
// selectProcess
// ---------------------------------------------------------------------------

describe("selectProcess", () => {
  const tracked: TrackedProcess[] = [
    { processId: "process-aaa", command: "nuxt dev", status: "running", startedAt: 1 },
    { processId: "process-bbb", command: "bun test --watch", status: "running", startedAt: 2 },
    { processId: "process-ccc", command: "echo hi", status: "exited", exitCode: 0, startedAt: 3 },
  ]

  it("selects by 1-based index", () => {
    expect(selectProcess(tracked, "1")?.processId).toBe("process-aaa")
    expect(selectProcess(tracked, "2")?.processId).toBe("process-bbb")
    expect(selectProcess(tracked, "3")?.processId).toBe("process-ccc")
  })

  it("selects by exact process id", () => {
    expect(selectProcess(tracked, "process-bbb")?.command).toBe("bun test --watch")
  })

  it("selects by process id prefix", () => {
    expect(selectProcess(tracked, "process-a")?.command).toBe("nuxt dev")
  })

  it("selects by command substring", () => {
    expect(selectProcess(tracked, "watch")?.processId).toBe("process-bbb")
  })

  it("returns undefined for empty selector", () => {
    expect(selectProcess(tracked, "")).toBeUndefined()
    expect(selectProcess(tracked, "   ")).toBeUndefined()
  })

  it("returns undefined when nothing matches", () => {
    expect(selectProcess(tracked, "nonexistent")).toBeUndefined()
  })

  it("falls through to id/command matching for out-of-range indices", () => {
    // "99" is not a valid index; it should not match anything unless a command contains "99".
    expect(selectProcess(tracked, "99")).toBeUndefined()
  })
})

// ---------------------------------------------------------------------------
// kill
// ---------------------------------------------------------------------------

describe("ProcessTracker.kill", () => {
  const quotedPython = 'python3 -c import time; print("VIBE_STANDALONE_TEST", flush=True); time.sleep(180)'
  /** Process table: vibe-acp child is pid 1000; its descendants form the tree below. */
  const procTable: ProcessRow[] = [
    { pid: 1000, ppid: 1, args: "vibe-acp" },
    { pid: 1001, ppid: 1000, args: "sh -c nuxt dev" },
    { pid: 1002, ppid: 1001, args: "node node_modules/.bin/nuxt dev" },
    { pid: 1003, ppid: 1002, args: "node nuxt-worker" },
    { pid: 1004, ppid: 1000, args: "sh -c bun test --watch" },
    { pid: 1005, ppid: 1004, args: "bun test --watch" },
    { pid: 1006, ppid: 1000, args: quotedPython },
    { pid: 2000, ppid: 1, args: "unrelated-process nuxt dev" }, // not a descendant of 1000
    { pid: 2001, ppid: 1, args: quotedPython }, // same command, but outside the vibe-acp tree
  ]

  function killTracker(signalLog: { pid: number; sig: string }[] = []) {
    const notifications: { sessionID: string; text: string }[] = []
    const tracker = new ProcessTracker({
      notify: (sessionID, text) => notifications.push({ sessionID, text }),
      childPid: () => 1000,
      platform: "linux",
      listProcesses: async () => procTable,
      signal: (pid, sig) => signalLog.push({ pid, sig: String(sig) }),
    })
    return { tracker, notifications }
  }

  it("kills by index: SIGTERMs the matched subtree below vibe-acp", async () => {
    const signalLog: { pid: number; sig: string }[] = []
    const { tracker, notifications } = killTracker(signalLog)
    trackStart(tracker, "ses_1", "call_1", "nuxt dev", "process-a")

    const report = await runEffect(tracker.kill("ses_1", "1"))

    // Shallowest match is pid 1001 (sh -c nuxt dev); its subtree is 1001, 1002, 1003.
    const termed = signalLog.filter((s) => s.sig === "SIGTERM").map((s) => s.pid)
    expect(termed.sort()).toEqual([1001, 1002, 1003])
    // Never the vibe-acp child itself, never the unrelated process.
    expect(termed).not.toContain(1000)
    expect(termed).not.toContain(2000)
    expect(report).toContain("SIGTERM")
    expect(tracker.list("ses_1")[0]!.status).toBe("stopped")
    expect(notifications.some((n) => n.text.includes("stopped by /vibe-process-kill"))).toBe(true)
  })

  it("matches shell-quoted commands without signaling an unrelated identical process", async () => {
    const signalLog: { pid: number; sig: string }[] = []
    const { tracker } = killTracker(signalLog)
    trackStart(
      tracker,
      "ses_1",
      "call_1",
      `python3 -c 'import time; print("VIBE_STANDALONE_TEST", flush=True); time.sleep(180)'`,
      "process-quoted",
    )

    const report = await runEffect(tracker.kill("ses_1", "1"))

    const termed = signalLog.filter((s) => s.sig === "SIGTERM").map((s) => s.pid)
    expect(termed).toEqual([1006])
    expect(termed).not.toContain(1000)
    expect(termed).not.toContain(2001)
    expect(report).toContain("pids 1006")
  })

  it("uses the raw command for selection and OS matching when a description is present", async () => {
    const signalLog: { pid: number; sig: string }[] = []
    const { tracker } = killTracker(signalLog)
    tracker.observe("ses_1", startPending("call_1", "nuxt dev", undefined, "Run dev server"))
    tracker.observe("ses_1", startCompleted("call_1", { processId: "process-a", status: "running" }))

    const report = await runEffect(tracker.kill("ses_1", "nuxt"))

    const termed = signalLog.filter((s) => s.sig === "SIGTERM").map((s) => s.pid)
    expect(termed.sort()).toEqual([1001, 1002, 1003])
    expect(report).toContain("nuxt dev")
  })

  it("kills by command substring", async () => {
    const signalLog: { pid: number; sig: string }[] = []
    const { tracker } = killTracker(signalLog)
    trackStart(tracker, "ses_1", "call_1", "bun test --watch", "process-b")

    await runEffect(tracker.kill("ses_1", "watch"))

    const termed = signalLog.filter((s) => s.sig === "SIGTERM").map((s) => s.pid)
    expect(termed.sort()).toEqual([1004, 1005])
  })

  it("kills by process id prefix", async () => {
    const signalLog: { pid: number; sig: string }[] = []
    const { tracker } = killTracker(signalLog)
    trackStart(tracker, "ses_1", "call_1", "nuxt dev", "process-abc")

    await runEffect(tracker.kill("ses_1", "process-ab"))

    expect(signalLog.some((s) => s.sig === "SIGTERM")).toBe(true)
  })

  it("returns a message when no processes are tracked", async () => {
    const { tracker } = killTracker()
    const report = await runEffect(tracker.kill("ses_1", "1"))
    expect(report).toBe("no vibe background processes tracked for this session")
  })

  it("returns a usage message when nothing matches the selector", async () => {
    const { tracker } = killTracker()
    trackStart(tracker, "ses_1", "call_1", "nuxt dev", "process-a")
    trackStart(tracker, "ses_1", "call_2", "bun test", "process-b")

    const report = await runEffect(tracker.kill("ses_1", "nonexistent"))
    expect(report).toContain("no tracked process matches")
    expect(report).toContain("1|2")
  })

  it("refuses to kill an already-stopped process", async () => {
    const { tracker } = killTracker()
    trackStart(tracker, "ses_1", "call_1", "nuxt dev", "process-a")
    tracker.observe("ses_1", processUpdate("process.stop", "call_2", "process-a"))

    const report = await runEffect(tracker.kill("ses_1", "1"))
    expect(report).toContain("already stopped")
  })

  it("refuses to kill an already-exited process", async () => {
    const { tracker } = killTracker()
    trackStart(tracker, "ses_1", "call_1", "nuxt dev", "process-a")
    tracker.observe("ses_1", processUpdate("process.output", "call_2", "process-a", { status: "completed", exitCode: 0 }))

    const report = await runEffect(tracker.kill("ses_1", "1"))
    expect(report).toContain("already exited")
  })

  it("reports Windows as unsupported", async () => {
    const { tracker } = makeTracker({ platform: "win32" })
    trackStart(tracker, "ses_1", "call_1", "nuxt dev", "process-a")

    const report = await runEffect(tracker.kill("ses_1", "1"))
    expect(report).toContain("not supported on Windows")
  })

  it("reports when vibe-acp is not running (no child pid)", async () => {
    const { tracker } = makeTracker({ childPid: () => undefined })
    trackStart(tracker, "ses_1", "call_1", "nuxt dev", "process-a")

    const report = await runEffect(tracker.kill("ses_1", "1"))
    expect(report).toContain("vibe-acp is not running")
  })

  it("reports when the process table cannot be listed", async () => {
    const { tracker } = makeTracker({
      listProcesses: async () => {
        throw new Error("ps failed")
      },
    })
    trackStart(tracker, "ses_1", "call_1", "nuxt dev", "process-a")

    const report = await runEffect(tracker.kill("ses_1", "1"))
    expect(report).toContain("could not list OS processes")
    expect(report).toContain("ps failed")
  })

  it("refuses commands too short to match safely", async () => {
    const { tracker } = killTracker()
    trackStart(tracker, "ses_1", "call_1", "ls", "process-a")

    const report = await runEffect(tracker.kill("ses_1", "1"))
    expect(report).toContain("too short to match safely")
  })

  it("reports when no OS process below vibe-acp matches the command", async () => {
    const { tracker } = killTracker()
    trackStart(tracker, "ses_1", "call_1", "nonexistent-command-xyz", "process-a")

    const report = await runEffect(tracker.kill("ses_1", "1"))
    expect(report).toContain("no running OS process below vibe-acp matches")
  })

  it("sends SIGKILL after the grace period to survivors", async () => {
    const signalLog: { pid: number; sig: string }[] = []
    const { tracker } = killTracker(signalLog)
    trackStart(tracker, "ses_1", "call_1", "nuxt dev", "process-a")

    await runEffect(tracker.kill("ses_1", "1"))

    // SIGTERM sent immediately.
    expect(signalLog.filter((s) => s.sig === "SIGTERM").length).toBeGreaterThan(0)
    // SIGKILL not yet sent (grace period is 1500ms).
    expect(signalLog.filter((s) => s.sig === "SIGKILL")).toHaveLength(0)

    // Wait past the grace period.
    await new Promise((resolve) => setTimeout(resolve, 1600))

    // Signal 0 probe + SIGKILL sent to each signaled pid.
    const kills = signalLog.filter((s) => s.sig === "SIGKILL").map((s) => s.pid)
    expect(kills.sort()).toEqual([1001, 1002, 1003])
  })

  it("dispose cancels the pending SIGKILL timer", async () => {
    const signalLog: { pid: number; sig: string }[] = []
    const { tracker } = killTracker(signalLog)
    trackStart(tracker, "ses_1", "call_1", "nuxt dev", "process-a")

    await runEffect(tracker.kill("ses_1", "1"))
    tracker.dispose()

    await new Promise((resolve) => setTimeout(resolve, 1600))

    expect(signalLog.filter((s) => s.sig === "SIGKILL")).toHaveLength(0)
  })
})

// ---------------------------------------------------------------------------
// dispose
// ---------------------------------------------------------------------------

describe("ProcessTracker.dispose", () => {
  it("clears tracked processes and pending starts", () => {
    const { tracker } = makeTracker()
    trackStart(tracker, "ses_1", "call_1", "nuxt dev", "process-a")
    tracker.observe("ses_1", startPending("call_2", "bun test"))

    tracker.dispose()

    expect(tracker.list("ses_1")).toHaveLength(0)
    // A late completion for the pending start is ignored after dispose.
    tracker.observe("ses_1", startCompleted("call_2", { processId: "process-b", status: "running" }))
    expect(tracker.list("ses_1")).toHaveLength(0)
  })
})

// ---------------------------------------------------------------------------
// Slash commands (registered directly against a real tracker)
// ---------------------------------------------------------------------------

describe("vibe-processes / vibe-process-kill commands", () => {
  function setup() {
    const notifications: { sessionID: string; text: string }[] = []
    const tracker = new ProcessTracker({
      notify: (sessionID, text) => notifications.push({ sessionID, text }),
      childPid: () => undefined, // no OS kill in command tests
      platform: "linux",
    })
    const commands = new Map<string, Parameters<CommandEditorLike["add"]>[0]>()
    const editor: CommandEditorLike = {
      add: (cmd) => commands.set(cmd.name, cmd),
    }
    const synthetics: { sessionID: string; text: string }[] = []
    registerVibeCommands(editor, {
      client: {} as never,
      sessions: {} as never,
      processes: tracker,
      synthetic: (input) =>
        Effect.sync(() => {
          synthetics.push({ sessionID: input.sessionID, text: input.text })
        }),
    })
    return { tracker, commands, synthetics, notifications }
  }

  it("/vibe-processes lists tracked processes", async () => {
    const { tracker, commands, synthetics } = setup()
    trackStart(tracker, "ses_1", "call_1", "nuxt dev", "process-abc")
    trackStart(tracker, "ses_1", "call_2", "bun test", "process-def")

    await runEffect(commands.get("vibe-processes")!.execute({ sessionID: "ses_1" }))

    expect(synthetics).toHaveLength(1)
    expect(synthetics[0]!.text).toContain("vibe processes (2)")
    expect(synthetics[0]!.text).toContain("nuxt dev")
    expect(synthetics[0]!.text).toContain("bun test")
    expect(synthetics[0]!.text).toContain("1.")
    expect(synthetics[0]!.text).toContain("2.")
  })

  it("/vibe-processes shows a description instead of the command when provided", async () => {
    const { tracker, commands, synthetics } = setup()
    tracker.observe("ses_1", startPending("call_1", "nuxt dev", undefined, "Run dev server"))
    tracker.observe("ses_1", startCompleted("call_1", { processId: "process-abc", status: "running" }))

    await runEffect(commands.get("vibe-processes")!.execute({ sessionID: "ses_1" }))

    expect(synthetics[0]!.text).toContain("Run dev server")
    expect(synthetics[0]!.text).not.toContain("nuxt dev")
  })

  it("/vibe-processes reports when nothing is tracked", async () => {
    const { commands, synthetics } = setup()
    await runEffect(commands.get("vibe-processes")!.execute({ sessionID: "ses_1" }))
    expect(synthetics[0]!.text).toBe("no vibe background processes tracked for this session")
  })

  it("/vibe-processes shows exit codes for exited processes", async () => {
    const { tracker, commands, synthetics } = setup()
    tracker.observe("ses_1", startPending("call_1", "echo hi"))
    tracker.observe("ses_1", startCompleted("call_1", { processId: "process-a", status: "completed", exitCode: 0 }))

    await runEffect(commands.get("vibe-processes")!.execute({ sessionID: "ses_1" }))

    expect(synthetics[0]!.text).toContain("exited(0)")
  })

  it("/vibe-process-kill without args shows usage with indices", async () => {
    const { tracker, commands, synthetics } = setup()
    trackStart(tracker, "ses_1", "call_1", "nuxt dev", "process-a")
    trackStart(tracker, "ses_1", "call_2", "bun test", "process-b")

    await runEffect(commands.get("vibe-process-kill")!.execute({ sessionID: "ses_1", prompt: "/vibe-process-kill" }))

    expect(synthetics[0]!.text).toContain("usage: /vibe-process-kill <1|2|id|command>")
  })

  it("/vibe-process-kill without args and no processes shows plain usage", async () => {
    const { commands, synthetics } = setup()
    await runEffect(commands.get("vibe-process-kill")!.execute({ sessionID: "ses_1" }))
    expect(synthetics[0]!.text).toBe("usage: /vibe-process-kill <n|id|command>")
  })

  it("/vibe-process-kill relays the tracker report", async () => {
    const { tracker, commands, synthetics } = setup()
    trackStart(tracker, "ses_1", "call_1", "nuxt dev", "process-a")

    // childPid is undefined in this setup, so kill reports that.
    await runEffect(commands.get("vibe-process-kill")!.execute({ sessionID: "ses_1", prompt: "/vibe-process-kill 1" }))

    expect(synthetics[0]!.text).toContain("vibe-acp is not running")
  })

  it("/vibe-process-kill strips the command prefix from the prompt", async () => {
    const { tracker, commands, synthetics } = setup()
    trackStart(tracker, "ses_1", "call_1", "nuxt dev", "process-a")

    await runEffect(commands.get("vibe-process-kill")!.execute({ sessionID: "ses_1", prompt: "/vibe-process-kill nuxt" }))

    // "nuxt" matched the command substring; childPid undefined so the report says so.
    expect(synthetics[0]!.text).toContain("vibe-acp is not running")
  })

  it("commands degrade gracefully when no tracker is wired", async () => {
    const commands = new Map<string, Parameters<CommandEditorLike["add"]>[0]>()
    const editor: CommandEditorLike = { add: (cmd) => commands.set(cmd.name, cmd) }
    const synthetics: { sessionID: string; text: string }[] = []
    registerVibeCommands(editor, {
      client: {} as never,
      sessions: {} as never,
      synthetic: (input) =>
        Effect.sync(() => {
          synthetics.push({ sessionID: input.sessionID, text: input.text })
        }),
    })

    await runEffect(commands.get("vibe-processes")!.execute({ sessionID: "ses_1" }))
    expect(synthetics[0]!.text).toBe("vibe process tracking is not active")

    await runEffect(commands.get("vibe-process-kill")!.execute({ sessionID: "ses_1", prompt: "1" }))
    expect(synthetics[1]!.text).toBe("vibe process tracking is not active")
  })
})
