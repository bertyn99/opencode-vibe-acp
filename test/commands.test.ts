import { afterEach, describe, expect, it } from "vitest"
import { writeFileSync } from "node:fs"
import { createHost } from "./support/fake-opencode"
import { primaryHeaders, user } from "./helpers"

describe("extended server commands & notifications", () => {
  const hosts: ReturnType<typeof createHost>[] = []
  const host = (...args: Parameters<typeof createHost>) => {
    const h = createHost(...args)
    hosts.push(h)
    return h
  }

  afterEach(async () => {
    await Promise.all(hosts.splice(0).map((h) => h.teardown()))
  })

  it("/vibe-usage and /vibe-whoami work even before the first prompt (via scratch session)", async () => {
    const h = host()
    await h.load()

    await h.runCommand("vibe-usage", { sessionID: "ses_1" })
    await h.runCommand("vibe-whoami", { sessionID: "ses_1" })

    expect(h.synthetics[0]?.text).toContain("Mistral Vibe Pro")
    expect(h.synthetics[0]?.text).toContain("42%")
    expect(h.synthetics[1]?.text).toContain("dev@example.com")
    expect(h.synthetics[1]?.text).toContain("Acme")
  })

  it("/vibe-reload, /vibe-trust, /vibe-mcp, /vibe-loops, /vibe-loglevel work on an active session", async () => {
    const h = host()
    await h.load()
    await h.ask("zai-glm-5-3", [user("hi")], primaryHeaders("ses_1"))

    await h.runCommand("vibe-reload", { sessionID: "ses_1" })
    await h.runCommand("vibe-trust", { sessionID: "ses_1", prompt: "/vibe-trust trust" })
    await h.runCommand("vibe-mcp", { sessionID: "ses_1", prompt: "/vibe-mcp status" })
    await h.runCommand("vibe-loops", { sessionID: "ses_1", prompt: "/vibe-loops create check tests" })
    await h.runCommand("vibe-loops", { sessionID: "ses_1", prompt: "/vibe-loops list" })
    await h.runCommand("vibe-loglevel", { sessionID: "ses_1", prompt: "/vibe-loglevel debug" })

    const texts = h.synthetics.map((s) => s.text)
    expect(texts[0]).toContain("Reloaded Vibe configuration")
    expect(texts[1]).toContain("trusted")
    expect(texts[2]).toContain("MCP status: ok")
    expect(texts[3]).toContain("created vibe loop loop_1")
    expect(texts[4]).toContain("vibe loops (1)")
    expect(texts[5]).toContain("vibe log level: debug")
  })

  it("degrades gracefully when an older vibe-acp returns -32601 Method not found", async () => {
    const h = host()
    writeFileSync(h.env.control, JSON.stringify({ unsupportedMethods: ["_account/read"] }))
    await h.load()

    await h.runCommand("vibe-usage", { sessionID: "ses_1" })
    expect(h.synthetics[0]?.text).toContain("unsupported by this version of vibe-acp")
  })

  it("handles _session/retrying notifications without breaking the turn", async () => {
    const h = host()
    await h.load()
    const res = await h.ask("zai-glm-5-3", [user("script:retrying")], primaryHeaders("ses_1"))
    expect(res.text).toBe("recovered")
  })
})
