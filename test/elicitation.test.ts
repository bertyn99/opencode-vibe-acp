import { afterEach, describe, expect, it } from "vitest"
import { readFileSync } from "node:fs"
import { createHost } from "./support/fake-opencode"
import { primaryHeaders, user } from "./helpers"

describe("elicitation bridge (ask_user_question <-> ctx.session.form)", () => {
  const hosts: ReturnType<typeof createHost>[] = []
  const host = (...args: Parameters<typeof createHost>) => {
    const h = createHost(...args)
    hosts.push(h)
    return h
  }

  afterEach(async () => {
    await Promise.all(hosts.splice(0).map((h) => h.teardown()))
  })

  it("advertises elicitation.form by default and bridges single-select + custom answers", async () => {
    const h = host()
    await h.load()

    const turn = h.ask("zai-glm-5-3", [user("script:elicit-single")])
    // Wait until the form is created
    await new Promise<void>((resolve) => {
      const check = () => (h.forms.size > 0 ? resolve() : setTimeout(check, 5))
      check()
    })

    const form = [...h.forms.values()][0]!
    expect(form.title).toBe("Framework Choice")
    expect(form.fields).toHaveLength(1)
    expect(form.fields[0]).toMatchObject({
      key: "framework",
      type: "string",
      required: true,
      custom: true,
    })

    // Custom free-text "Other" answer
    h.replyForm(form.id, { framework: "deno" })
    const result = await turn
    expect(result.text).toContain('{"action":"accept","content":{"framework":"deno"}}')

    const init = readFileSync(h.env.log, "utf8")
      .trim()
      .split("\n")
      .map((line) => JSON.parse(line))
      .find((entry) => entry.method === "initialize")
    expect(init.params.clientCapabilities.elicitation).toEqual({ form: {} })
  })

  it("bridges multi-select with minItems: 1 and rejects empty required answers", async () => {
    const h = host()
    await h.load()

    const turn = h.ask("zai-glm-5-3", [user("script:elicit-multi")])
    await new Promise<void>((resolve) => {
      const check = () => (h.forms.size > 0 ? resolve() : setTimeout(check, 5))
      check()
    })

    const form = [...h.forms.values()][0]!
    expect(form.fields[0]).toMatchObject({
      key: "features",
      type: "multiselect",
      minItems: 1,
      required: true,
      custom: true,
    })

    h.replyForm(form.id, { features: ["lint", "test"] })
    const result = await turn
    expect(result.text).toContain('{"action":"accept","content":{"features":["lint","test"]}}')
  })

  it("returns action: cancel when the user cancels the form", async () => {
    const h = host()
    await h.load()

    const turn = h.ask("zai-glm-5-3", [user("script:elicit-single")])
    await new Promise<void>((resolve) => {
      const check = () => (h.forms.size > 0 ? resolve() : setTimeout(check, 5))
      check()
    })

    const form = [...h.forms.values()][0]!
    h.cancelForm(form.id)
    const result = await turn
    expect(result.text).toContain('{"action":"cancel"}')
  })

  it("settles the answer when the reply event carries a different location", async () => {
    const h = host()
    await h.load()

    const turn = h.ask("zai-glm-5-3", [user("script:elicit-single")])
    await new Promise<void>((resolve) => {
      const check = () => (h.forms.size > 0 ? resolve() : setTimeout(check, 5))
      check()
    })

    const form = [...h.forms.values()][0]!
    // OpenCode stamps form events with the location that owns the form, which is not necessarily the
    // directory this plugin instance runs in. The bridge settles by form ID alone, so the answer must
    // still reach the pending `elicitation/create` instead of leaving the ACP turn hanging.
    h.emitEvent({
      type: "form.replied",
      location: { directory: "/somewhere/else" },
      data: { id: form.id, sessionID: form.sessionID, answer: { framework: "deno" } },
    })
    const result = await turn
    expect(result.text).toContain('{"action":"accept","content":{"framework":"deno"}}')
  })

  it("cancels open OpenCode forms when the turn aborts", async () => {
    const h = host()
    await h.load()

    const abort = new AbortController()
    const turn = h.ask("zai-glm-5-3", [user("script:elicit-single")], primaryHeaders("ses_1"), abort.signal)
    await new Promise<void>((resolve) => {
      const check = () => (h.forms.size > 0 ? resolve() : setTimeout(check, 5))
      check()
    })

    const form = [...h.forms.values()][0]!
    abort.abort()
    await turn.catch(() => {})
    expect(form.cancelled).toBe(true)
  })

  it("omits elicitation capability when elicitation: false", async () => {
    const h = host({ elicitation: false })
    await h.load()
    await h.ask("zai-glm-5-3", [user("hello")])
    const init = readFileSync(h.env.log, "utf8")
      .trim()
      .split("\n")
      .map((line) => JSON.parse(line))
      .find((entry) => entry.method === "initialize")
    expect(init.params.clientCapabilities.elicitation).toBeUndefined()
  })
})
