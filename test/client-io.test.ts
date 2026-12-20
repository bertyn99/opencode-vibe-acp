import { afterEach, describe, expect, it } from "vitest"
import { mkdtempSync, readFileSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { ClientIoBridge } from "../src/bridges/client-io"
import { createHost } from "./support/fake-opencode"
import { primaryHeaders, runEffect, user } from "./helpers"

describe("client-delegated tools (opt-in delegateTools)", () => {
  const hosts: ReturnType<typeof createHost>[] = []
  const dirs: string[] = []
  const host = (...args: Parameters<typeof createHost>) => {
    const h = createHost(...args)
    hosts.push(h)
    return h
  }

  afterEach(async () => {
    await Promise.all(hosts.splice(0).map((h) => h.teardown()))
    for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true })
  })

  it("does not advertise fs or terminal capabilities by default", async () => {
    const h = host()
    await h.load()
    await h.ask("zai-glm-5-3", [user("hi")], primaryHeaders("ses_1"))

    const init = readFileSync(h.env.log, "utf8")
      .trim()
      .split("\n")
      .map((line) => JSON.parse(line))
      .find((entry) => entry.method === "initialize")
    expect(init.params.clientCapabilities.fs).toBeUndefined()
    expect(init.params.clientCapabilities.terminal).toBeUndefined()
  })

  it("handles fs/* and terminal/* round-trips when delegateTools is enabled", async () => {
    const workDir = mkdtempSync(join(tmpdir(), "vibe-io-test-"))
    dirs.push(workDir)
    const targetFile = join(workDir, "nested", "sample.txt")

    const h = host({ delegateTools: { fs: true, terminal: true } })
    await h.load()
    await h.ask("zai-glm-5-3", [user("hi")], primaryHeaders("ses_1"))

    // Configure target file path on fake-agent control
    const { writeFileSync } = await import("node:fs")
    writeFileSync(h.env.control, JSON.stringify({ delegatePath: targetFile }))

    const res = await h.ask("zai-glm-5-3", [user("hi"), { role: "assistant", content: [{ type: "text", text: "ok-1" }] }, user("script:delegate-io")], primaryHeaders("ses_1"))
    expect(res.text).toContain('"content":"hello-line2"')
    expect(res.text).toContain('"exitCode":0')
    expect(res.text).toContain("term-ok")
    expect(readFileSync(targetFile, "utf8")).toContain("hello-line1")
  })

  it("truncates terminal output at outputByteLimit and kills processes on dispose", async () => {
    const bridge = new ClientIoBridge({ fs: false, terminal: true, defaultCwd: process.cwd() })
    const created = (await runEffect(bridge.handle(
      "terminal/create",
      { sessionId: "s1", command: process.execPath, args: ["-e", "process.stdout.write('abcdefghij')"], outputByteLimit: 4 },
      new AbortController().signal,
    ))) as { terminalId: string }

    const wait = (await runEffect(bridge.handle("terminal/wait_for_exit", { sessionId: "s1", terminalId: created.terminalId }, new AbortController().signal))) as { exitCode: number }
    expect(wait.exitCode).toBe(0)

    const out = (await runEffect(bridge.handle("terminal/output", { sessionId: "s1", terminalId: created.terminalId }, new AbortController().signal))) as {
      output: string
      truncated: boolean
      exitStatus?: { exitCode: number | null; signal: string | null }
    }
    expect(out.truncated).toBe(true)
    expect(out.output).toBe("ghij")
    expect(out.exitStatus).toEqual({ exitCode: 0, signal: null })

    bridge.dispose()
  })

  it("rejects terminal/wait_for_exit immediately when signal is already aborted", async () => {
    const bridge = new ClientIoBridge({ fs: false, terminal: true, defaultCwd: process.cwd() })
    const created = (await runEffect(bridge.handle(
      "terminal/create",
      { sessionId: "s1", command: process.execPath, args: ["-e", "setTimeout(() => {}, 5000)"] },
      new AbortController().signal,
    ))) as { terminalId: string }

    const ac = new AbortController()
    ac.abort()
    await expect(
      runEffect(bridge.handle("terminal/wait_for_exit", { sessionId: "s1", terminalId: created.terminalId }, ac.signal)),
    ).rejects.toThrow("Terminal wait aborted")

    bridge.dispose()
  })
})
