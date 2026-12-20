import { afterEach, describe, expect, it } from "vitest"
import { readFileSync } from "node:fs"
import { createHost } from "./support/fake-opencode"
import { primaryHeaders, user } from "./helpers"

describe("native auth integration (ctx.integration.transform)", () => {
  const hosts: ReturnType<typeof createHost>[] = []
  const host = (...args: Parameters<typeof createHost>) => {
    const h = createHost(...args)
    hosts.push(h)
    return h
  }

  afterEach(async () => {
    await Promise.all(hosts.splice(0).map((h) => h.teardown()))
  })

  it("registers browser-auth-delegated oauth, vibe-setup command, and MISTRAL_API_KEY env methods", async () => {
    const h = host()
    await h.load()

    const methods = h.integrationMethods.get("vibe")
    expect(methods).toBeDefined()
    expect(methods?.has("vibe-browser")).toBe(true)
    expect(methods?.has("vibe-setup")).toBe(true)
    expect(methods?.has("env")).toBe(true)

    const oauth = methods!.get("vibe-browser")!
    const auth = await oauth.authorize({})
    expect(auth.url).toBe("https://auth.mistral.ai/login?attempt=att_123")
    expect(auth.mode).toBe("auto")

    const credential = await auth.callback
    expect(credential.type).toBe("oauth")

    // Revoke calls ACP logout
    await oauth.revoke(credential)
    const logouts = readFileSync(h.env.log, "utf8")
      .trim()
      .split("\n")
      .map((line) => JSON.parse(line))
      .filter((entry) => entry.method === "logout")
    expect(logouts).toHaveLength(1)
  })

  it("reports AUTH_REQUIRED_CODE to integration.connection.status when an active connection exists", async () => {
    const h = host()
    h.activeIntegration = { integrationID: "vibe", methodID: "vibe-browser" }
    await h.load()

    const res = await h.ask("zai-glm-5-3", [user("script:reject")], primaryHeaders("ses_1"))
    expect(res.parts.some((p) => p.type === "error")).toBe(true)
    await new Promise((r) => setTimeout(r, 20))

    expect(
      h.integrationStatuses.some(
        (s) =>
          s.integrationID === "vibe" &&
          (s as { connection?: unknown }).connection !== undefined &&
          (s.status as { status?: string; message?: string } | undefined)?.status === "needs_auth",
      ),
    ).toBe(true)

    // Subsequent successful turn clears status
    await h.ask("zai-glm-5-3", [user("hello")], primaryHeaders("ses_1"))
    await new Promise((r) => setTimeout(r, 20))
    const last = h.integrationStatuses.at(-1) as { connection?: unknown; status?: unknown } | undefined
    expect(last?.connection).toBeDefined()
    expect(last?.status).toBeUndefined()
  })
})
