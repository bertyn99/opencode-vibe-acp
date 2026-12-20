import { afterEach, describe, expect, it } from "vitest"
import { readFileSync } from "node:fs"
import { createHost } from "./support/fake-opencode"
import { assistant, primaryHeaders, user } from "./helpers"

describe("rewind sync (session.revert.committed -> _rewind/to)", () => {
  const hosts: ReturnType<typeof createHost>[] = []
  const host = (...args: Parameters<typeof createHost>) => {
    const h = createHost(...args)
    hosts.push(h)
    return h
  }

  afterEach(async () => {
    await Promise.all(hosts.splice(0).map((h) => h.teardown()))
  })

  it("calls _rewind/to with restoreFiles: false and truncates SessionRecord history", async () => {
    const h = host()
    await h.load()

    h.runHook("prompt", { sessionID: "ses_1", messageID: "msg_1" })
    const r1 = await h.ask("zai-glm-5-3", [user("first")], primaryHeaders("ses_1"))
    expect(r1.text).toBe("ok-1")

    h.runHook("prompt", { sessionID: "ses_1", messageID: "msg_2" })
    const r2 = await h.ask("zai-glm-5-3", [user("first"), assistant("ok-1"), user("second")], primaryHeaders("ses_1"))
    expect(r2.text).toBe("ok-2")

    h.emitEvent({
      type: "session.revert.committed",
      location: { directory: h.directory },
      data: { sessionID: "ses_1", to: "msg_2" },
    })
    await new Promise((r) => setTimeout(r, 50))

    const rewinds = readFileSync(h.env.log, "utf8")
      .trim()
      .split("\n")
      .map((line) => JSON.parse(line))
      .filter((entry) => entry.method === "_rewind/to")
    expect(rewinds).toHaveLength(1)
    expect(rewinds[0].params.restoreFiles).toBe(false)
    expect(typeof rewinds[0].params.messageId).toBe("string")

    // Next turn after reverting msg_2 continues from msg_1 without replaying
    h.runHook("prompt", { sessionID: "ses_1", messageID: "msg_3" })
    const r3 = await h.ask("zai-glm-5-3", [user("first"), assistant("ok-1"), user("replacement")], primaryHeaders("ses_1"))
    expect(r3.text).toBe("ok-3")
  })
})
