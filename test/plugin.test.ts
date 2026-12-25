import { afterEach, describe, expect, test } from "vitest"
import { setTimeout as sleep } from "node:timers/promises"
import { Effect } from "effect"
import { writeFileSync } from "node:fs"
import { join } from "node:path"
import defaultPlugin from "../server"
import { createPlugin, runEffectPlugin } from "../src/plugin"
import { peek, runtimeKey } from "../src/runtime"
import { KIND_HEADER, SESSION_HEADER } from "../src/model"
import { createHost, type FakeOpenCode } from "./support/fake-opencode"
import { assistant, fakeEnv, methods, setControl, user } from "./helpers"

const hosts: FakeOpenCode[] = []

afterEach(async () => {
  await Promise.all(hosts.splice(0).map((host) => host.teardown()))
})

function host(options: Parameters<typeof createHost>[0] = {}, env = fakeEnv(), store = new Map<string, unknown>()) {
  const created = createHost(options, env, store)
  hosts.push(created)
  return created
}

describe("server entrypoint", () => {
  test("server.ts re-exports the default @yggdraz/opencode-vibe-acp plugin", () => {
    expect(defaultPlugin.id).toBe("@yggdraz/opencode-vibe-acp")
    expect(typeof defaultPlugin.effect).toBe("function")
  })
})

describe("plugin setup & provider registration", () => {
  test("registers vibe provider with home-catalog limits and hidden flags", async () => {
    const opencode = host()
    writeFileSync(
      join(opencode.probeHome, "model_catalog_cache.json"),
      JSON.stringify({
        hash1: {
          payload: {
            models: [
              { id: "mistral-large-4-0", max_context_length: 128_000 },
              { id: "zai-glm-5-3", max_context_length: 202_144 },
            ],
          },
        },
      }),
    )
    writeFileSync(
      join(opencode.probeHome, "experiment_eval_cache.json"),
      JSON.stringify({
        hash1: {
          stored_at_timestamp: "2026-12-11T00:00:00Z",
          payload: {
            features: {
              vibe_cli_model_catalog_filter: {
                defaultValue: { hide: ["zai-glm-5-3-flash"] },
              },
            },
          },
        },
      }),
    )

    await opencode.load()

    const vibe = opencode.providers.get("vibe")
    expect(vibe).toBeDefined()
    expect(vibe!.info.activation).toBe("enabled")
    const large = vibe!.models.find((m) => m.id === "mistral-large-4-0")
    const flash = vibe!.models.find((m) => m.id === "zai-glm-5-3-flash")
    // 128_000 -> compactionThreshold = 68_000
    expect((large as any).limit.context).toBe(68_000)
    expect((large as any).enabled).toBe(true)
    expect((flash as any).enabled).toBe(false)
    expect((flash as any).status).toBe("active")
  })

  test("mcp.transform replaces servers in place on reload without duplicating and disposes on teardown", async () => {
    const opencode = host({ delegateSubagents: false })
    opencode.mcpEntries = [["docs", { type: "remote", url: "https://docs.example.com/mcp" }]]
    const cleanup = await opencode.load()

    await opencode.ask("zai-glm-5-3", [user("hello")])
    expect(methods(opencode.env, "session/new")[0].params.mcpServers).toEqual([
      { type: "http", name: "docs", url: "https://docs.example.com/mcp", headers: [] },
    ])

    // Reload MCP with a new list; the next session must see only the new list, not docs + zai.
    opencode.reloadMcp([["zai", { type: "local", command: ["npx", "zai"] }]])
    await opencode.ask("zai-glm-5-3", [user("hello 2")], { [KIND_HEADER]: "primary", [SESSION_HEADER]: "ses_2" })
    expect(methods(opencode.env, "session/new")[1].params.mcpServers).toEqual([
      { name: "zai", command: "npx", args: ["zai"], env: [] },
    ])

    await cleanup()
    expect(opencode.mcpDisposeCount).toBe(1)
  })

  test("failed integration transform does not prevent registering the vibe provider", async () => {
    const opencode = host()
    const plugin = createPlugin()
    const ctx = opencode.ctx()
    ;(ctx as any).integration.transform = () =>
      Effect.sync(() => {
        throw new Error("IntegrationNotFoundError")
      })
    const cleanup = await runEffectPlugin(plugin, ctx)
    expect(opencode.providers.get("vibe")).toBeDefined()
    await cleanup?.()
  })

  test("failed setup disposes mcpRegistration and leaves no leaked runtime", async () => {
    const opencode = host()
    const plugin = createPlugin()
    const ctx = opencode.ctx()
    ;(ctx as any).session.hook = () =>
      Effect.sync(() => {
        throw new Error("boom")
      })
    await expect(runEffectPlugin(plugin, ctx)).rejects.toThrow("boom")
    expect(opencode.mcpDisposeCount).toBe(1)
    expect(peek(runtimeKey("@yggdraz/opencode-vibe-acp", opencode.directory))).toBeUndefined()
  })
})

describe("plugin hooks", () => {
  test("model.request sets kind and session headers", async () => {
    const opencode = host()
    await opencode.load()
    const event = opencode.runHook("model.request", {
      sessionID: "ses_abc",
      kind: "compaction",
      headers: {} as Record<string, string>,
    })
    expect(event.headers[KIND_HEADER]).toBe("compaction")
    expect(event.headers[SESSION_HEADER]).toBe("ses_abc")
  })

  test("retry hook matches serialized SessionError.Error and bounds attempts", async () => {
    const opencode = host()
    await opencode.load()
    const retryable = opencode.runHook("retry", {
      error: { type: "VibeRetryableError", message: "vibe could not verify your sign-in right now" },
      attempt: 1,
      decision: { retry: false } as { retry: boolean; delay?: number },
    })
    expect(retryable.decision).toEqual({ retry: true, delay: 2000 })

    const exhausted = opencode.runHook("retry", {
      error: { type: "VibeRetryableError", message: "vibe could not verify your sign-in right now" },
      attempt: 3,
      decision: { retry: false },
    })
    expect(exhausted.decision).toEqual({ retry: false })
  })

  test("experimental.model.resolve routes title requests when titleModel is configured", async () => {
    const opencode = host({ titleModel: "zai-glm-5-3-flash" })
    await opencode.load()

    const titleEvent = opencode.runHook("experimental.model.resolve", {
      kind: "title",
      model: { providerID: "vibe", id: "mistral-large-4-0" },
    })
    expect(titleEvent.model).toEqual({ providerID: "vibe", id: "zai-glm-5-3-flash" })

    const primaryEvent = opencode.runHook("experimental.model.resolve", {
      kind: "primary",
      model: { providerID: "vibe", id: "mistral-large-4-0" },
    })
    expect(primaryEvent.model).toEqual({ providerID: "vibe", id: "mistral-large-4-0" })
  })
})

describe("plugin commands & events", () => {
  test("/vibe-status, /vibe-mode, and /vibe-logout emit synthetic messages", async () => {
    const opencode = host()
    await opencode.load()

    // Ensure a live vibe session exists for ses_cmd
    await opencode.ask("zai-glm-5-3", [user("hello")], { [KIND_HEADER]: "primary", [SESSION_HEADER]: "ses_cmd" })

    await opencode.runCommand("vibe-status", { sessionID: "ses_cmd" })
    expect(opencode.synthetics.at(-1)).toMatchObject({
      sessionID: "ses_cmd",
      resume: false,
    })
    expect(opencode.synthetics.at(-1)!.text).toContain('"authenticated":true')

    await opencode.runCommand("vibe-mode", { sessionID: "ses_cmd", prompt: { text: "/vibe-mode auto-approve" } })
    expect(opencode.synthetics.at(-1)).toEqual({
      sessionID: "ses_cmd",
      text: "vibe mode set to auto-approve",
      resume: false,
    })

    await opencode.runCommand("vibe-mode", { sessionID: "ses_cmd", prompt: { text: "/vibe-mode invalid" } })
    expect(opencode.synthetics.at(-1)!.text).toContain("usage: /vibe-mode")

    await opencode.runCommand("vibe-logout", { sessionID: "ses_cmd" })
    expect(opencode.synthetics.at(-1)).toEqual({
      sessionID: "ses_cmd",
      text: "signed out of Mistral Vibe",
      resume: false,
    })

    setControl(opencode.env, { failLogout: true })
    await opencode.runCommand("vibe-logout", { sessionID: "ses_cmd" })
    expect(opencode.synthetics.at(-1)!.text).toContain("vibe logout failed:")
  })

  test("main client advertises subagents + session.notices and routes notices to synthetic messages", async () => {
    const opencode = host()
    await opencode.load()

    // clients[0] is the main client, clients[1] the model-discovery probe (which advertises nothing).
    const mainCaps = (opencode.clients[0] as any).options.clientCapabilities
    expect(mainCaps.subagents).toEqual({})
    expect(mainCaps.session).toEqual({ notices: {} })
    const probeCaps = (opencode.clients[1] as any).options.clientCapabilities
    expect(probeCaps.subagents).toBeUndefined()
    expect(probeCaps.session).toBeUndefined()

    await opencode.ask("zai-glm-5-3", [user("script:notice")], { [KIND_HEADER]: "primary", [SESSION_HEADER]: "ses_notice" })
    for (let i = 0; i < 40 && opencode.synthetics.length === 0; i++) await sleep(20)
    expect(opencode.synthetics.at(-1)).toEqual({
      sessionID: "ses_notice",
      text: "[vibe warning] Heads up: something happened",
      resume: false,
    })
  })

  test("event.subscribe forwards rename, fork, and delete only for matching directory", async () => {
    const opencode = host()
    await opencode.load()

    const one = await opencode.ask("zai-glm-5-3", [user("hello")], { [KIND_HEADER]: "primary", [SESSION_HEADER]: "ses_ev" })
    expect(one.text).toBe("ok-1")

    // Event from another directory is ignored.
    opencode.emitEvent({
      type: "session.deleted",
      location: { directory: "/other/dir" },
      data: { sessionID: "ses_ev" },
    })
    await sleep(30)
    expect(methods(opencode.env, "session/delete")).toHaveLength(0)

    opencode.emitEvent({
      type: "session.renamed",
      location: { directory: opencode.directory },
      data: { sessionID: "ses_ev", title: "My Title" },
    })
    opencode.emitEvent({
      type: "session.forked",
      location: { directory: opencode.directory },
      data: { sessionID: "ses_ev_child", parentID: "ses_ev" },
    })
    for (let i = 0; i < 40 && methods(opencode.env, "session/fork").length === 0; i++) await sleep(20)
    expect(methods(opencode.env, "_session/set_title")[0].params.title).toBe("My Title")
    expect(methods(opencode.env, "session/fork")).toHaveLength(1)

    opencode.emitEvent({
      type: "session.deleted",
      location: { directory: opencode.directory },
      data: { sessionID: "ses_ev" },
    })
    for (let i = 0; i < 40 && methods(opencode.env, "session/delete").length === 0; i++) await sleep(20)
    expect(methods(opencode.env, "session/delete")).toHaveLength(1)
    expect(opencode.store.has("session:ses_ev")).toBe(false)
    // Child fork continues independently after parent deletion.
    const child = await opencode.ask(
      "zai-glm-5-3",
      [user("hello"), assistant(one.text), user("child follow-up")],
      { [KIND_HEADER]: "primary", [SESSION_HEADER]: "ses_ev_child" },
    )
    expect(child.text).toBe("ok-2")
  })

  test("permission: 'ask' routes to ctx.permission.assert and denies when rejected", async () => {
    const opencode = host({ permission: "ask" })
    await opencode.load()

    const allowed = await opencode.ask("zai-glm-5-3", [user("script:permission")], {
      [KIND_HEADER]: "primary",
      [SESSION_HEADER]: "ses_perm",
    })
    expect(allowed.text).toContain("allow_once")
    expect(opencode.permissionCalls).toHaveLength(1)
    expect(opencode.permissionCalls[0]!.sessionID).toBe("ses_perm")

    opencode.permissionHandler = async () => {
      throw new Error("user denied")
    }
    const denied = await opencode.ask(
      "zai-glm-5-3",
      [user("script:permission"), assistant(allowed.text), user("script:permission")],
      { [KIND_HEADER]: "primary", [SESSION_HEADER]: "ses_perm" },
    )
    expect(denied.text).toContain("reject_once")
  })

  test("permission: 'allow' never auto-approves an outside-workspace operation", async () => {
    const opencode = host({ permission: "allow" })
    await opencode.load()

    const result = await opencode.ask("zai-glm-5-3", [user("script:permission-outside")], {
      [KIND_HEADER]: "primary",
      [SESSION_HEADER]: "ses_outside_allow",
    })

    expect(result.text).toContain("cancelled")
    expect(result.text).not.toContain("allow_once_outside_workspace")
    expect(opencode.permissionCalls).toHaveLength(0)
  })

  test("permission: 'ask' selects an outside-workspace grant only after OpenCode approves", async () => {
    const opencode = host({ permission: "ask" })
    await opencode.load()

    const allowed = await opencode.ask("zai-glm-5-3", [user("script:permission-outside")], {
      [KIND_HEADER]: "primary",
      [SESSION_HEADER]: "ses_outside_ask",
    })
    expect(allowed.text).toContain("allow_once_outside_workspace")
    expect(opencode.permissionCalls).toHaveLength(1)
    expect(opencode.permissionCalls[0]!.sessionID).toBe("ses_outside_ask")

    opencode.permissionHandler = async () => {
      throw new Error("user denied")
    }
    const denied = await opencode.ask(
      "zai-glm-5-3",
      [user("script:permission-outside"), assistant(allowed.text), user("script:permission-outside")],
      { [KIND_HEADER]: "primary", [SESSION_HEADER]: "ses_outside_ask" },
    )
    expect(denied.text).toContain("reject_once")
    expect(opencode.permissionCalls).toHaveLength(2)
  })

  test("permission: 'allow' fails closed for Vibe 3.2.9 outside-scope metadata", async () => {
    const opencode = host({ permission: "allow" })
    await opencode.load()

    const result = await opencode.ask("zai-glm-5-3", [user("script:permission-outside-metadata")], {
      [KIND_HEADER]: "primary",
      [SESSION_HEADER]: "ses_outside_metadata_allow",
    })

    expect(result.text).toContain("cancelled")
    expect(result.text).not.toContain("allow_once")
    expect(opencode.permissionCalls).toHaveLength(0)
  })

  test("permission: 'ask' approves only allow_once for outside-scope metadata", async () => {
    const opencode = host({ permission: "ask" })
    await opencode.load()

    const allowed = await opencode.ask("zai-glm-5-3", [user("script:permission-outside-metadata")], {
      [KIND_HEADER]: "primary",
      [SESSION_HEADER]: "ses_outside_metadata_ask",
    })
    expect(allowed.text).toContain('"optionId":"allow_once"')
    expect(allowed.text).not.toContain("allow_session_exact")
    expect(allowed.text).not.toContain("allow_permanent_exact")
    expect(opencode.permissionCalls).toHaveLength(1)

    opencode.permissionHandler = async () => {
      throw new Error("user denied")
    }
    const denied = await opencode.ask(
      "zai-glm-5-3",
      [user("script:permission-outside-metadata"), assistant(allowed.text), user("script:permission-outside-metadata")],
      { [KIND_HEADER]: "primary", [SESSION_HEADER]: "ses_outside_metadata_ask" },
    )
    expect(denied.text).toContain("reject_once")
    expect(opencode.permissionCalls).toHaveLength(2)
  })

  test("permission: 'allow' fails closed for command-scope outside writes", async () => {
    const opencode = host({ permission: "allow" })
    await opencode.load()

    const result = await opencode.ask("zai-glm-5-3", [user("script:permission-outside-command")], {
      [KIND_HEADER]: "primary",
      [SESSION_HEADER]: "ses_outside_command_allow",
    })

    expect(result.text).toContain("cancelled")
    expect(result.text).not.toContain("allow_once")
    expect(opencode.permissionCalls).toHaveLength(0)
  })

  test("permission: 'ask' approves only allow_once for command-scope outside writes", async () => {
    const opencode = host({ permission: "ask" })
    await opencode.load()

    const allowed = await opencode.ask("zai-glm-5-3", [user("script:permission-outside-command")], {
      [KIND_HEADER]: "primary",
      [SESSION_HEADER]: "ses_outside_command_ask",
    })
    expect(allowed.text).toContain('"optionId":"allow_once"')
    expect(allowed.text).not.toContain("allow_always")
    expect(opencode.permissionCalls).toHaveLength(1)

    opencode.permissionHandler = async () => {
      throw new Error("user denied")
    }
    const denied = await opencode.ask(
      "zai-glm-5-3",
      [user("script:permission-outside-command"), assistant(allowed.text), user("script:permission-outside-command")],
      { [KIND_HEADER]: "primary", [SESSION_HEADER]: "ses_outside_command_ask" },
    )
    expect(denied.text).toContain("reject_once")
    expect(opencode.permissionCalls).toHaveLength(2)
  })

  test("permission: 'deny' rejects tool permissions without prompting ctx.permission.assert", async () => {
    const opencode = host({ permission: "deny" })
    await opencode.load()

    const denied = await opencode.ask("zai-glm-5-3", [user("script:permission")], {
      [KIND_HEADER]: "primary",
      [SESSION_HEADER]: "ses_perm_deny",
    })
    expect(denied.text).toContain("reject_once")
    expect(opencode.permissionCalls).toHaveLength(0)
  })
})
