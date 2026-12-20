import { afterEach, describe, expect, test } from "vitest"
import { echoReply, fakeEnv, harness, memoryStore, methods, primaryHeaders, run, user } from "./helpers"

const open: { close(): Promise<void> }[] = []
afterEach(async () => {
  await Promise.all(open.splice(0).map((item) => item.close()))
})

function setup(env = fakeEnv(), store = memoryStore()) {
  const h = harness(env, store)
  open.push(h)
  return { env, ...h }
}

describe("todo / plan end-to-end", () => {
  test("plan updates stream as synthetic todowrite tool calls and echoReply preserves session continuity", async () => {
    const { env, model, outcomes } = setup()

    const one = await run(model(), [user("script:plan")])
    expect(one.text).toBe("planned")
    const todoCalls = one.parts.filter((p) => p.type === "tool-call" && p.toolName === "todowrite")
    expect(todoCalls).toHaveLength(2)
    expect(JSON.parse((todoCalls[0] as any).input)).toEqual({
      todos: [
        { id: "vibe-plan-0", content: "Read files", status: "in_progress", priority: "high" },
        { id: "vibe-plan-1", content: "Write tests", status: "pending", priority: "medium" },
      ],
    })
    expect(JSON.parse((todoCalls[1] as any).input)).toEqual({
      todos: [
        { id: "vibe-plan-0", content: "Read files", status: "completed", priority: "high" },
        { id: "vibe-plan-1", content: "Write tests", status: "completed", priority: "medium" },
      ],
    })

    // Next turn echoes back the streamed reply including the synthetic todowrite calls & results.
    // Fingerprinting must ignore `vibe-plan-*` so the session continues rather than replaying!
    const two = await run(model(), [user("script:plan"), echoReply(one.parts), user("next task")])
    expect(two.text).toBe("ok-2")
    expect(outcomes.map((o) => o.mode)).toEqual(["fresh", "continue"])
    expect(methods(env, "session/prompt")).toHaveLength(2)
  })

  test("identical repeated plan updates are deduplicated end-to-end", async () => {
    const { model } = setup()
    const res = await run(model(), [user("script:plan-dup")])
    expect(res.text).toBe("deduped")
    const todoCalls = res.parts.filter((p) => p.type === "tool-call" && p.toolName === "todowrite")
    expect(todoCalls).toHaveLength(1)
  })

  test("interleaved reasoning, plan, real tool call, and text stream in valid order and continue on next turn", async () => {
    const { model, outcomes } = setup()
    const one = await run(model(), [user("script:plan-mixed")])
    expect(one.text).toBe("before after")

    const toolNames = one.parts.filter((p) => p.type === "tool-call").map((p: any) => p.toolName)
    expect(toolNames).toEqual(["todowrite", "bash", "todowrite"])

    const two = await run(model(), [user("script:plan-mixed"), echoReply(one.parts), user("follow up")])
    expect(two.text).toBe("ok-2")
    expect(outcomes.map((o) => o.mode)).toEqual(["fresh", "continue"])
  })

  test("plan-only turns emit todowrite tool-call and tool-result payloads with no text", async () => {
    const { model } = setup()
    const res = await run(model(), [user("script:plan-only")])
    expect(res.text).toBe("")
    const todoCalls = res.parts.filter((p) => p.type === "tool-call" && p.toolName === "todowrite")
    const todoResults = res.parts.filter((p) => p.type === "tool-result" && p.toolName === "todowrite")
    expect(todoCalls).toHaveLength(1)
    expect(todoResults).toHaveLength(1)
    expect((todoResults[0] as any).result).toEqual({
      todos: [{ id: "vibe-plan-0", content: "Only plan", status: "in_progress" }],
    })
  })

  test("doGenerate collects synthetic todowrite tool calls alongside text", async () => {
    const { model } = setup()
    const result = await model().doGenerate({
      prompt: [user("script:plan")],
      headers: primaryHeaders("ses_gen"),
    })
    const calls = result.content.filter((c) => c.type === "tool-call")
    const results = result.content.filter((c) => c.type === "tool-result")
    expect(calls).toHaveLength(2)
    expect(results).toHaveLength(2)
    expect(result.finishReason.unified).toBe("stop")
  })
})
