import { afterEach, describe, expect, it } from "vitest"
import { readFileSync } from "node:fs"
import { createHost } from "./support/fake-opencode"
import { primaryHeaders, user } from "./helpers"

const setModeCalls = (logPath: string) =>
  readFileSync(logPath, "utf8")
    .trim()
    .split("\n")
    .map((line) => JSON.parse(line))
    .filter((entry) => entry.method === "session/set_config_option" && entry.params?.configId === "mode")
    .map((entry) => entry.params.value as string)

describe("agent mode mapping (session.agent.selected -> Vibe approval policy)", () => {
  const hosts: ReturnType<typeof createHost>[] = []
  const host = (...args: Parameters<typeof createHost>) => {
    const h = createHost(...args)
    hosts.push(h)
    return h
  }

  afterEach(async () => {
    await Promise.all(hosts.splice(0).map((h) => h.teardown()))
  })

  it("maps plan -> ask and build -> default mode on live sessions", async () => {
    const h = host({ mode: "smart-approve" })
    await h.load()
    await h.ask("zai-glm-5-3", [user("hi")], primaryHeaders("ses_1"))

    h.emitEvent({
      type: "session.agent.selected",
      location: { directory: h.directory },
      data: { sessionID: "ses_1", agent: "plan" },
    })
    await new Promise((r) => setTimeout(r, 40))

    h.emitEvent({
      type: "session.agent.selected",
      location: { directory: h.directory },
      data: { sessionID: "ses_1", agent: "build" },
    })
    await new Promise((r) => setTimeout(r, 40))

    expect(setModeCalls(h.env.log)).toEqual(["smart-approve", "ask", "smart-approve"])
  })

  it("stores pre-first-turn agent selection without spawning vibe-acp early, and applies it on first turn", async () => {
    const h = host({ mode: "accept-edits" })
    await h.load()

    h.emitEvent({
      type: "session.agent.selected",
      location: { directory: h.directory },
      data: { sessionID: "ses_1", agent: "plan" },
    })
    await new Promise((r) => setTimeout(r, 20))
    expect(h.clients.every((c) => !c.running)).toBe(true)

    await h.ask("zai-glm-5-3", [user("hi")], primaryHeaders("ses_1"))
    expect(setModeCalls(h.env.log)).toEqual(["ask"])
  })

  it("supports custom agentModeMap and preserves /vibe-mode manual overrides until next agent switch", async () => {
    const h = host({ mode: "accept-edits", agentModeMap: { reviewer: "ask",shipper: "auto-approve" } })
    await h.load()
    await h.ask("zai-glm-5-3", [user("hi")], primaryHeaders("ses_1"))

    await h.runCommand("vibe-mode", { sessionID: "ses_1", prompt: "/vibe-mode auto-approve" })
    h.emitEvent({
      type: "session.agent.selected",
      location: { directory: h.directory },
      data: { sessionID: "ses_1", agent: "reviewer" },
    })
    await new Promise((r) => setTimeout(r, 40))

    expect(setModeCalls(h.env.log)).toEqual(["auto-approve", "ask"])
  })

  it("supports pre-session /vibe-mode without spawning vibe-acp early and applies it on first turn", async () => {
    const h = host({ mode: "accept-edits" })
    await h.load()

    await h.runCommand("vibe-mode", { sessionID: "ses_1", prompt: "/vibe-mode auto-approve" })
    expect(h.clients.every((c) => !c.running)).toBe(true)
    expect(h.synthetics.at(-1)?.text).toContain("vibe mode set to auto-approve")

    await h.ask("zai-glm-5-3", [user("hi")], primaryHeaders("ses_1"))
    expect(setModeCalls(h.env.log)).toEqual(["auto-approve"])
  })
})
