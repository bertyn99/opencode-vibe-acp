import { afterEach, describe, expect, it } from "vitest"
import { writeFileSync } from "node:fs"
import { createHost } from "./support/fake-opencode"
import { assistant, primaryHeaders, user } from "./helpers"

describe("native compaction hook (session.hook('compaction') -> Vibe /compact)", () => {
  const hosts: ReturnType<typeof createHost>[] = []
  const host = (...args: Parameters<typeof createHost>) => {
    const h = createHost(...args)
    hosts.push(h)
    return h
  }

  afterEach(async () => {
    await Promise.all(hosts.splice(0).map((h) => h.teardown()))
  })

  it("compacts in-place and continues the same acpSessionId on the next turn without replaying", async () => {
    const h = host()
    writeFileSync(h.env.control, JSON.stringify({ compactSummary: "User asked about Bun tests and got ok-1." }))
    await h.load()

    const first = await h.ask("zai-glm-5-3", [user("hello")], primaryHeaders("ses_1"))
    expect(first.text).toBe("ok-1")

    const hookEvent: Record<string, unknown> = { sessionID: "ses_1", result: undefined }
    await h.runAsyncHook("compaction", hookEvent)
    expect(hookEvent.result).toEqual({ summary: "User asked about Bun tests and got ok-1." })

    // Next turn starts with OpenCode's compacted summary message + new user prompt
    const second = await h.ask(
      "zai-glm-5-3",
      [assistant("Compaction summary:\nUser asked about Bun tests and got ok-1."), user("next step")],
      primaryHeaders("ses_1"),
    )
    // Should continue in the same conversation (prompts == 2), not replay!
    expect(second.text).toBe("ok-2")
  })

  it("leaves event.result unset when no Vibe conversation exists yet", async () => {
    const h = host()
    await h.load()

    const hookEvent: Record<string, unknown> = { sessionID: "ses_new", result: undefined }
    await h.runAsyncHook("compaction", hookEvent)
    expect(hookEvent.result).toBeUndefined()
  })

  it("falls back cleanly when /compact fails (-31006) without corrupting the stored session", async () => {
    const h = host()
    await h.load()

    const first = await h.ask("zai-glm-5-3", [user("hello")], primaryHeaders("ses_1"))
    expect(first.text).toBe("ok-1")

    writeFileSync(h.env.control, JSON.stringify({ failCompact: true }))
    const hookEvent: Record<string, unknown> = { sessionID: "ses_1", result: undefined }
    await h.runAsyncHook("compaction", hookEvent)
    expect(hookEvent.result).toBeUndefined()

    // Normal continuation still works
    const second = await h.ask("zai-glm-5-3", [user("hello"), assistant("ok-1"), user("more")], primaryHeaders("ses_1"))
    expect(second.text).toBe("ok-2")
  })
})
