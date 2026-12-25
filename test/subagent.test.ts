import { afterEach, describe, expect, test } from "vitest"
import { setTimeout as sleep } from "node:timers/promises"
import { KIND_HEADER, SESSION_HEADER } from "../src/model"
import { createHost, type FakeOpenCode } from "./support/fake-opencode"
import { assistant, fakeEnv, methods, run, user, variant } from "./helpers"

const hosts: FakeOpenCode[] = []

afterEach(async () => {
  await Promise.all(hosts.splice(0).map((host) => host.teardown()))
})

function host(options: Parameters<typeof createHost>[0] = {}, env = fakeEnv()) {
  const created = createHost(options, env)
  hosts.push(created)
  return created
}

describe("subagent sessions", () => {
  test("parent and subagent run concurrently on distinct models & thinking levels without stream cross-talk", async () => {
    const opencode = host()
    await opencode.load()

    const [parent, child] = await Promise.all([
      run(
        opencode.model("mistral-large-4-0") as never,
        [user("script:hold parent")],
        { [KIND_HEADER]: "primary", [SESSION_HEADER]: "ses_parent" },
        undefined,
        variant("low"),
      ),
      run(
        opencode.model("mistral-medium-latest") as never,
        [user("script:config")],
        { [KIND_HEADER]: "primary", [SESSION_HEADER]: "ses_subagent_1" },
        undefined,
        variant("off"),
      ),
    ])

    expect(parent.text).toBe("held")
    expect(child.text).toBe("cfg:mistral-medium-latest/off")
    expect(opencode.store.has("session:ses_parent")).toBe(true)
    expect(opencode.store.has("session:ses_subagent_1")).toBe(true)

    const parentRecord = opencode.store.get("session:ses_parent") as { acpSessionId: string }
    const childRecord = opencode.store.get("session:ses_subagent_1") as { acpSessionId: string }
    expect(parentRecord.acpSessionId).not.toBe(childRecord.acpSessionId)
  })

  test("forked subagent gets its own Vibe conversation and diverges cleanly from parent", async () => {
    const opencode = host()
    await opencode.load()

    const p1 = await opencode.ask("zai-glm-5-3", [user("parent turn 1")], {
      [KIND_HEADER]: "primary",
      [SESSION_HEADER]: "ses_parent",
    })
    expect(p1.text).toBe("ok-1")

    opencode.emitEvent({
      type: "session.forked",
      location: { directory: opencode.directory },
      data: { sessionID: "ses_subagent_fork", parentID: "ses_parent" },
    })
    for (let i = 0; i < 40 && !opencode.store.has("session:ses_subagent_fork"); i++) await sleep(20)
    expect(opencode.store.has("session:ses_subagent_fork")).toBe(true)

    const [p2, c2] = await Promise.all([
      opencode.ask("zai-glm-5-3", [user("parent turn 1"), assistant(p1.text), user("parent turn 2")], {
        [KIND_HEADER]: "primary",
        [SESSION_HEADER]: "ses_parent",
      }),
      opencode.ask("zai-glm-5-3", [user("parent turn 1"), assistant(p1.text), user("subagent task")], {
        [KIND_HEADER]: "primary",
        [SESSION_HEADER]: "ses_subagent_fork",
      }),
    ])

    expect(p2.text).toBe("ok-2")
    expect(c2.text).toBe("ok-2")
    const prompts = methods(opencode.env, "session/prompt")
    const sentToParent = prompts.filter((p) => p.params.prompt[0].text === "parent turn 2")
    const sentToChild = prompts.filter((p) => p.params.prompt[0].text === "subagent task")
    expect(sentToParent[0]!.params.sessionId).not.toBe(sentToChild[0]!.params.sessionId)
  })

  test("aborting a subagent mid-flight leaves a concurrent parent session intact and responsive", async () => {
    const opencode = host()
    await opencode.load()

    const abort = new AbortController()
    const parentPending = opencode.ask("zai-glm-5-3", [user("script:hold")], {
      [KIND_HEADER]: "primary",
      [SESSION_HEADER]: "ses_parent",
    })
    const childPending = opencode.ask(
      "zai-glm-5-3",
      [user("script:slow")],
      { [KIND_HEADER]: "primary", [SESSION_HEADER]: "ses_sub_abort" },
      abort.signal,
    )
    // A fixed delay can abort during session/new setup, before Vibe receives the child prompt.
    for (
      let i = 0;
      i < 200 && !methods(opencode.env, "session/prompt").some((entry) => entry.params.prompt[0]?.text === "script:slow");
      i++
    ) {
      await sleep(5)
    }
    abort.abort()
    const [parentHold, aborted] = await Promise.all([parentPending, childPending])
    expect(parentHold.text).toBe("held")
    expect(aborted.text).toBe("partial")
    expect((aborted.finish as any).finishReason.unified).toBe("other")

    // Parent continues normally without any catch-up or disruption.
    const p2 = await opencode.ask("zai-glm-5-3", [user("script:hold"), assistant(parentHold.text), user("parent next")], {
      [KIND_HEADER]: "primary",
      [SESSION_HEADER]: "ses_parent",
    })
    expect(p2.text).toBe("ok-2")
  })

  test("deleting a subagent session cleans up only the child's Vibe session and storage entry", async () => {
    const opencode = host()
    await opencode.load()

    const p1 = await opencode.ask("zai-glm-5-3", [user("parent")], {
      [KIND_HEADER]: "primary",
      [SESSION_HEADER]: "ses_parent",
    })
    await opencode.ask("zai-glm-5-3", [user("child")], {
      [KIND_HEADER]: "primary",
      [SESSION_HEADER]: "ses_sub_del",
    })

    const parentRecord = opencode.store.get("session:ses_parent") as { acpSessionId: string }
    const childRecord = opencode.store.get("session:ses_sub_del") as { acpSessionId: string }

    opencode.emitEvent({
      type: "session.deleted",
      location: { directory: opencode.directory },
      data: { sessionID: "ses_sub_del" },
    })
    for (let i = 0; i < 40 && methods(opencode.env, "session/delete").length === 0; i++) await sleep(20)

    expect(methods(opencode.env, "session/delete")[0]!.params.sessionId).toBe(childRecord.acpSessionId)
    expect(opencode.store.has("session:ses_sub_del")).toBe(false)
    expect((opencode.store.get("session:ses_parent") as { acpSessionId: string }).acpSessionId).toBe(parentRecord.acpSessionId)

    const p2 = await opencode.ask("zai-glm-5-3", [user("parent"), assistant(p1.text), user("still alive")], {
      [KIND_HEADER]: "primary",
      [SESSION_HEADER]: "ses_parent",
    })
    expect(p2.text).toBe("ok-2")
  })

  test("permission: 'ask' attributes requests to the exact parent or subagent sessionID", async () => {
    const opencode = host({ permission: "ask" })
    opencode.permissionHandler = async (input) => {
      if (input.sessionID === "ses_subagent_perm") throw new Error("deny subagent")
    }
    await opencode.load()

    const [parent, subagent] = await Promise.all([
      opencode.ask("zai-glm-5-3", [user("script:permission")], {
        [KIND_HEADER]: "primary",
        [SESSION_HEADER]: "ses_parent",
      }),
      opencode.ask("zai-glm-5-3", [user("script:permission")], {
        [KIND_HEADER]: "primary",
        [SESSION_HEADER]: "ses_subagent_perm",
      }),
    ])

    expect(parent.text).toContain("allow_once")
    expect(subagent.text).toContain("reject_once")
    const seen = opencode.permissionCalls.map((call) => call.sessionID).sort()
    expect(seen).toEqual(["ses_parent", "ses_subagent_perm"])
  })
})
