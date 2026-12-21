import { describe, expect, test } from "vitest"
import type { LanguageModelV3Prompt, LanguageModelV3StreamPart } from "@ai-sdk/provider"
import { Effect, Exit } from "effect"
import type { ToolCallUpdate } from "../src/acp/types"
import { presentationIdentity, UpdateConverter } from "../src/convert"
import {
  EditPresentationRegistry,
  editErrorOutcome,
  editPresentationId,
  wrapEditExecutor,
} from "../src/edit-presentation"
import { assistantHash, groups } from "../src/sync/fingerprint"
import { fakeEnv, harness, memoryStore, received, user } from "./helpers"

const editStart = (extra: Record<string, unknown> = {}): ToolCallUpdate =>
  ({
    sessionUpdate: "tool_call",
    toolCallId: "c1",
    kind: "edit",
    status: "in_progress",
    rawInput: { file_path: "/tmp/a.txt", old_string: "a", new_string: "b" },
    _meta: { tool_name: "edit", effect_kind: "file_edit" },
    ...extra,
  }) as ToolCallUpdate

const editDone = (extra: Record<string, unknown> = {}): ToolCallUpdate =>
  ({
    ...editStart(),
    sessionUpdate: "tool_call_update",
    status: "completed",
    rawOutput: { occurrences: [{ startLine: 1, newStartLine: 1 }] },
    content: [{ type: "diff", path: "/tmp/a.txt", oldText: "a", newText: "b" }],
    ...extra,
  }) as ToolCallUpdate

const callPart = (parts: LanguageModelV3StreamPart[]) => parts.find((part) => part.type === "tool-call") as any
const resultPart = (parts: LanguageModelV3StreamPart[]) => parts.find((part) => part.type === "tool-result") as any

const executeMarked = (registry: EditPresentationRegistry, id: string, fallback: () => Effect.Effect<any>) =>
  wrapEditExecutor(registry, fallback as never)({ path: "/tmp/a.txt", oldString: "a", newString: "b" }, { id } as never)

describe("native edit presentation", () => {
  test("keeps the markdown provider-executed fallback when the opt-in is off", () => {
    const converter = new UpdateConverter()
    const parts = [...converter.push(editStart()), ...converter.push(editDone()), ...converter.close()]
    expect(callPart(parts)).toMatchObject({ toolCallId: "c1", toolName: "vibe_edit", providerExecuted: true })
    expect(resultPart(parts)).toBeDefined()
  })

  test("emits a marked local edit and returns Vibe's diff as metadata.files without calling the real editor", async () => {
    const registry = new EditPresentationRegistry()
    registry.enable()
    const converter = new UpdateConverter({ sessionID: "ses_1", editPresentations: registry })
    const parts = [...converter.push(editStart()), ...converter.push(editDone()), ...converter.close()]
    const id = editPresentationId("ses_1", "c1")

    expect(callPart(parts)).toMatchObject({ toolCallId: id, toolName: "edit", dynamic: true })
    expect(callPart(parts).providerExecuted).toBeUndefined()
    expect(resultPart(parts)).toBeUndefined()

    let fallbacks = 0
    const result = (await Effect.runPromise(
      executeMarked(registry, id, () => {
        fallbacks++
        return Effect.succeed({ output: "real editor" })
      }),
    )) as any
    expect(fallbacks).toBe(0)
    expect(result.output).toBe("Edited /tmp/a.txt (1 replacement)")
    expect(result.metadata.files).toHaveLength(1)
    expect(result.metadata.files[0]).toMatchObject({
      file: "/tmp/a.txt",
      additions: 1,
      deletions: 1,
      status: "modified",
    })
    expect(result.metadata.files[0].patch).toContain("-a\n+b")
    expect(registry.get(id)).toBeUndefined()
  })

  test("supports custom file-edit providers and leaves batch edits on the fallback", () => {
    const registry = new EditPresentationRegistry()
    registry.enable()
    const custom = new UpdateConverter({ sessionID: "ses_1", editPresentations: registry })
    const customParts = custom.push(
      editStart({ _meta: { tool_name: "arbitrary_edit_provider", effect_kind: "file_edit" } }),
    )
    expect(callPart(customParts).toolCallId).toBe(editPresentationId("ses_1", "c1"))

    const batch = new UpdateConverter({ sessionID: "ses_1", editPresentations: registry })
    const batchParts = batch.push(
      editStart({ rawInput: { file_path: "/tmp/a.txt", changes: [{ old_string: "a", new_string: "b" }] } }),
    )
    expect(callPart(batchParts)).toMatchObject({ toolCallId: "c1", toolName: "vibe_edit", providerExecuted: true })
  })

  test("uses the marked identity on both sides of the session fingerprint", () => {
    const registry = new EditPresentationRegistry()
    registry.enable()
    const identity = presentationIdentity(editStart(), "ses_1", registry)!
    const prompt = [
      {
        role: "assistant",
        content: [{ type: "tool-call", toolCallId: identity.id, toolName: identity.name, input: identity.input }],
      },
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: identity.id,
            toolName: identity.name,
            output: { type: "text", value: "ok" },
          },
        ],
      },
    ] as LanguageModelV3Prompt

    expect(groups(prompt).map((group) => group.hash)).toEqual([assistantHash("", [identity])])
  })

  test("settles an unfinished presentation instead of leaving its executor pending", async () => {
    const registry = new EditPresentationRegistry()
    registry.enable()
    const id = editPresentationId("ses_1", "c1")
    expect(registry.create(id, "ses_1")).toBe(true)
    registry.settleSession("ses_1", editErrorOutcome("turn ended"))

    const exit = await Effect.runPromise(
      Effect.exit(
        executeMarked(registry, id, () => Effect.succeed({ output: "real editor" })),
      ),
    )
    expect(Exit.isFailure(exit)).toBe(true)
  })

  test("settles presentations when the primary turn ends", async () => {
    const env = fakeEnv()
    const registry = new EditPresentationRegistry()
    registry.enable()
    const h = harness(env, memoryStore(), { editPresentations: registry })
    const converter = new UpdateConverter({ sessionID: "ses_1", editPresentations: registry })
    ;(h.client as any).prompt = (_sessionId: string, _blocks: unknown, onUpdate: (update: ToolCallUpdate) => void, _signal: AbortSignal, onSent?: () => void) => {
      onSent?.()
      onUpdate(editStart())
      return Effect.succeed({ stopReason: "end_turn" })
    }

    try {
      await Effect.runPromise(
        h.sessions.run({
          sessionID: "ses_1",
          primary: true,
          modelId: "zai-glm-5-3",
          prompt: [user("hello")],
          signal: new AbortController().signal,
          onUpdate: (update) => {
            converter.push(update)
          },
        }),
      )
      const id = editPresentationId("ses_1", "c1")
      expect((registry.get(id) as any)?.settled).toBe(true)
    } finally {
      await h.close()
    }
  })

  test("absorbs a marked edit result without sending another ACP prompt", async () => {
    const env = fakeEnv()
    const h = harness(env, memoryStore())
    const id = editPresentationId("ses_1", "c1")
    const prompt = [
      user("earlier"),
      {
        role: "assistant",
        content: [
          {
            type: "tool-call",
            toolCallId: id,
            toolName: "edit",
            input: JSON.stringify({ path: "/tmp/a.txt", oldString: "a", newString: "b" }),
          },
        ],
      },
      {
        role: "tool",
        content: [
          {
            type: "tool-result",
            toolCallId: id,
            toolName: "edit",
            output: { type: "text", value: "Edited /tmp/a.txt" },
          },
        ],
      },
    ] as LanguageModelV3Prompt

    try {
      const outcome = await Effect.runPromise(
        h.sessions.run({
          sessionID: "ses_1",
          primary: true,
          modelId: "zai-glm-5-3",
          prompt,
          signal: new AbortController().signal,
          onUpdate: () => {},
        }),
      )
      expect(outcome.result.stopReason).toBe("tool-calls")
      expect(outcome.sent).toEqual([])
      expect(received(env)).toEqual([])
    } finally {
      await h.close()
    }
  })
})
