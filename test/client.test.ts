import { afterEach, describe, expect, test } from "vitest"
import { readFileSync } from "node:fs"
import { AcpClient, choosePermission } from "../src/acp/client"
import { AcpRpcError, type SessionUpdate } from "../src/acp/types"
import { fakeClient, fakeEnv, methods, received, runEffect } from "./helpers"

const clients: AcpClient[] = []
afterEach(async () => {
  await Promise.all(clients.splice(0).map((client) => runEffect(client.dispose())))
})
const make = (...args: Parameters<typeof fakeClient>) => {
  const client = fakeClient(...args)
  clients.push(client)
  return client
}

async function promptText(client: AcpClient, text: string, signal?: AbortSignal) {
  const { sessionId } = await runEffect(
    client.request<{ sessionId: string }>("session/new", { cwd: "C:\\work", mcpServers: [] }),
  )
  const updates: SessionUpdate[] = []
  const result = await runEffect(client.prompt(sessionId, [{ type: "text", text }], (update) => updates.push(update), signal))
  const reply = updates.flatMap((update) => (update.sessionUpdate === "agent_message_chunk" ? [(update as any).content.text] : [])).join("")
  return { sessionId, result, reply, updates }
}

describe("AcpClient", () => {
  test("starts lazily, initializes without fs/terminal capabilities, and routes updates per session", async () => {
    const env = fakeEnv()
    const client = make(env)
    expect(client.running).toBe(false)
    const { result, reply } = await promptText(client, "hello")
    expect(client.running).toBe(true)
    expect(reply).toBe("ok-1")
    expect(result).toMatchObject({ stopReason: "end_turn", usage: { inputTokens: 100 } })
    const init = methods(env, "initialize")[0]
    expect(init.params.clientCapabilities).toEqual({})
  })

  test("initialize reports the current package version", async () => {
    const env = fakeEnv()
    await runEffect(make(env).start())
    const pkg = JSON.parse(readFileSync(new URL("../package.json", import.meta.url), "utf8")) as { version: string }
    expect(methods(env, "initialize")[0]?.params.clientInfo).toEqual({
      name: "@yggdraz/opencode-vibe-acp",
      version: pkg.version,
    })
  })

  test("auto-allow picks allow_once, never a standing approval", async () => {
    const env = fakeEnv()
    const { reply } = await promptText(make(env), "script:permission")
    // allow_once is preferred so a standing "always allow" is never written to the user's config
    expect(reply).toBe('permission:{"outcome":"selected","optionId":"allow_once"}')
  })

  test("auto-allow never picks allow_always_permanent when allow_once is offered", async () => {
    const env = fakeEnv()
    const { reply } = await promptText(make(env), "script:permission")
    expect(reply).not.toBe('permission:{"outcome":"selected","optionId":"allow_always_permanent"}')
    expect(reply).not.toBe('permission:{"outcome":"selected","optionId":"allow_always"}')
  })

  test("deny mode picks the reject option", async () => {
    const env = fakeEnv()
    const { reply } = await promptText(make(env, { permission: "deny" }), "script:permission")
    expect(reply).toBe('permission:{"outcome":"selected","optionId":"reject_once"}')
  })

  test("unknown client-side requests get -32601", async () => {
    const env = fakeEnv()
    const { reply } = await promptText(make(env), "script:unknown-request")
    expect(reply).toBe("unknown:-32601")
  })

  test("JSON-RPC errors reject with AcpRpcError", async () => {
    const error = await promptText(make(fakeEnv()), "script:rpc-error").catch((e) => e)
    expect(error).toBeInstanceOf(AcpRpcError)
    expect(error.code).toBe(-32000)
  })

  test("aborting sends session/cancel and $/cancel_request as notifications and resolves with the agent's cancelled result", async () => {
    const env = fakeEnv()
    const abort = new AbortController()
    setTimeout(() => abort.abort(), 150)
    const { result, reply } = await promptText(make(env), "script:slow", abort.signal)
    expect(result).toMatchObject({ stopReason: "cancelled", usage: { inputTokens: 100 } })
    expect(reply).toBe("partial")
    // a notification has no id; as a request vibe-acp answers -32601
    expect(methods(env, "session/cancel")).toHaveLength(1)
    expect(methods(env, "session/cancel")[0]!.id).toBeUndefined()
    const promptId = methods(env, "session/prompt")[0]!.id
    expect(methods(env, "$/cancel_request")).toHaveLength(1)
    expect(methods(env, "$/cancel_request")[0]!.id).toBeUndefined()
    expect(methods(env, "$/cancel_request")[0]!.params).toEqual({ requestId: promptId })
  })

  test("onUpdate tap sees routed session updates", async () => {
    const env = fakeEnv()
    const seen: string[] = []
    await promptText(make(env, { onUpdate: (sessionId, update) => seen.push(`${sessionId}:${update.sessionUpdate}`) }), "hello")
    expect(seen.some((entry) => entry.endsWith(":agent_message_chunk"))).toBe(true)
  })

  test("an already-aborted signal never sends the prompt", async () => {
    const env = fakeEnv()
    const abort = new AbortController()
    abort.abort()
    const error = await promptText(make(env), "hello", abort.signal).catch((e) => e)
    expect(error.name).toBe("AbortError")
    expect(methods(env, "session/prompt")).toHaveLength(0)
    expect(methods(env, "session/cancel")).toHaveLength(0)
  })

  test("a crash mid-prompt rejects the prompt, and the next request respawns the process", async () => {
    const env = fakeEnv()
    const client = make(env)
    const error = await promptText(client, "script:crash").catch((e) => e)
    expect(String(error.message)).toMatch(/vibe exited unexpectedly/)
    const generation = client.generation
    const { reply } = await promptText(client, "hello")
    expect(reply).toBe("ok-1")
    expect(client.generation).toBe(generation + 1)
    expect(methods(env, "initialize")).toHaveLength(2)
  })

  test("a missing executable gives an actionable error", async () => {
    const client = new AcpClient({ command: "definitely-not-vibe-xyz", backoffMs: 1 })
    clients.push(client)
    await expect(runEffect(client.start())).rejects.toThrow(/vibe executable not found/)
  })

  test("dispose closes stdin so the child exits, and the client refuses further work", async () => {
    const client = make(fakeEnv())
    await runEffect(client.start())
    await runEffect(client.dispose())
    expect(client.running).toBe(false)
    await expect(runEffect(client.start())).rejects.toThrow(/disposed/)
  })

  test("nothing but the client's own messages is written to the fake agent's log for unknown replies", async () => {
    const env = fakeEnv()
    await promptText(make(env), "script:permission")
    const replies = received(env).filter((entry) => entry.id >= 1000)
    expect(replies).toHaveLength(1)
    // vibe reads the nested outcome, not a flat {outcome, optionId}
    expect(replies[0].result.outcome.optionId).toBe("allow_once")
  })
})

describe("choosePermission", () => {
  const options = [
    { optionId: "once", kind: "allow_once" },
    { optionId: "always", kind: "allow_always" },
    { optionId: "no", kind: "reject_once" },
  ]
  test("allow prefers allow_once, never allow_always*", () => {
    expect(choosePermission({ sessionId: "s", options }, "allow")).toEqual({ outcome: "selected", optionId: "once" })
    expect(choosePermission({ sessionId: "s", options: [options[0]!] }, "allow")).toEqual({ outcome: "selected", optionId: "once" })
    // even with only the two allow_always* options available, allow_once is not invented, so the first is used:
    // this is a documented fallback, not a preference for standing approval
    const alwaysOnly = [
      { optionId: "always", kind: "allow_always" },
      { optionId: "always_permanent", kind: "allow_always" },
    ]
    expect(choosePermission({ sessionId: "s", options: alwaysOnly }, "allow")).toEqual({ outcome: "selected", optionId: "always" })
  })
  test("3.2.2 path-scoped permanent grants are never selected", () => {
    const permanentOnly = [
      { optionId: "allow_permanent_exact", kind: "allow_always" },
      { optionId: "allow_permanent_directory_recursive", kind: "allow_always" },
    ]
    expect(choosePermission({ sessionId: "s", options: permanentOnly }, "allow")).toEqual({ outcome: "cancelled" })
    const sessionScoped = [
      { optionId: "allow_session_exact", kind: "allow_always" },
      { optionId: "allow_session_directory_recursive", kind: "allow_always" },
      { optionId: "allow_permanent_exact", kind: "allow_always" },
    ]
    expect(choosePermission({ sessionId: "s", options: sessionScoped }, "allow")).toEqual({
      outcome: "selected",
      optionId: "allow_session_exact",
    })
  })
  test("3.2.8 outside-workspace grants require explicit interactive approval", () => {
    const outside = [
      { optionId: "allow_once_outside_workspace", kind: "allow_once" },
      { optionId: "reject_once", kind: "reject_once" },
    ]
    expect(choosePermission({ sessionId: "s", options: outside }, "allow")).toEqual({ outcome: "cancelled" })
    expect(choosePermission({ sessionId: "s", options: outside }, "allow", true)).toEqual({
      outcome: "selected",
      optionId: "allow_once_outside_workspace",
    })
    expect(choosePermission({ sessionId: "s", options: outside }, "deny")).toEqual({
      outcome: "selected",
      optionId: "reject_once",
    })
  })
  test("3.2.9 outside-scope metadata fails closed and never selects a standing grant", () => {
    const meta = {
      required_permissions: [
        {
          scope: "outside_directory",
          invocation_pattern: "/tmp/outside.txt",
          session_pattern: "vibe-path:exact:/tmp/outside.txt",
          label: "outside workdir (/tmp/outside.txt)",
        },
      ],
    }
    const outside = [
      { optionId: "allow_once", kind: "allow_once" },
      { optionId: "allow_session_exact", kind: "allow_always", _meta: meta },
      { optionId: "allow_permanent_exact", kind: "allow_always", _meta: meta },
      { optionId: "reject_once", kind: "reject_once" },
    ]
    expect(choosePermission({ sessionId: "s", options: outside }, "allow")).toEqual({ outcome: "cancelled" })
    expect(choosePermission({ sessionId: "s", options: outside }, "allow", true)).toEqual({
      outcome: "selected",
      optionId: "allow_once",
    })
    expect(choosePermission({ sessionId: "s", options: outside }, "deny")).toEqual({
      outcome: "selected",
      optionId: "reject_once",
    })
    expect(choosePermission({ sessionId: "s", options: outside.slice(1) }, "allow", true)).toEqual({
      outcome: "cancelled",
    })
  })
  test("3.2.9 command-scope outside writes fail closed with workspace context", () => {
    const commandOptions = (command: string) => {
      const meta = {
        required_permissions: [
          {
            scope: "command_pattern",
            invocation_pattern: command,
            session_pattern: command,
            label: "shell syntax requiring approval: redirection",
          },
        ],
      }
      return [
        { optionId: "allow_once", kind: "allow_once" },
        { optionId: "allow_always", kind: "allow_always", _meta: meta },
        { optionId: "allow_always_permanent", kind: "allow_always", _meta: meta },
        { optionId: "reject_once", kind: "reject_once" },
      ]
    }
    const cwd = "/tmp/workspace"
    const outside = commandOptions("printf 'outside\\n' > /tmp/outside.txt")
    expect(choosePermission({ sessionId: "s", options: outside }, "allow", false, cwd)).toEqual({
      outcome: "cancelled",
    })
    expect(choosePermission({ sessionId: "s", options: outside }, "allow", true, cwd)).toEqual({
      outcome: "selected",
      optionId: "allow_once",
    })
    expect(choosePermission({ sessionId: "s", options: outside }, "deny", false, cwd)).toEqual({
      outcome: "selected",
      optionId: "reject_once",
    })
    expect(
      choosePermission(
        { sessionId: "s", options: commandOptions("printf 'inside\\n' > /tmp/workspace/result.txt") },
        "allow",
        false,
        cwd,
      ),
    ).toEqual({ outcome: "selected", optionId: "allow_once" })
    expect(
      choosePermission({ sessionId: "s", options: commandOptions("printf x > ../outside.txt") }, "allow", false, cwd),
    ).toEqual({ outcome: "cancelled" })
    expect(
      choosePermission({ sessionId: "s", options: commandOptions("curl https://example.com") }, "allow", false, cwd),
    ).toEqual({ outcome: "selected", optionId: "allow_once" })
    expect(
      choosePermission(
        {
          sessionId: "s",
          toolCall: { rawInput: { command: "printf x > /tmp/outside.txt" } },
          options: [
            { optionId: "allow_once", kind: "allow_once" },
            { optionId: "reject_once", kind: "reject_once" },
          ],
        },
        "allow",
        false,
        cwd,
      ),
    ).toEqual({ outcome: "cancelled" })
  })
  test("deny picks a reject option, cancelled when none", () => {
    expect(choosePermission({ sessionId: "s", options }, "deny")).toEqual({ outcome: "selected", optionId: "no" })
    expect(choosePermission({ sessionId: "s", options: [options[0]!] }, "deny")).toEqual({ outcome: "cancelled" })
    expect(choosePermission({ sessionId: "s" }, "allow")).toEqual({ outcome: "cancelled" })
  })
})
