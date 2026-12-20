// Regression tests for the "vibe ACP client is disposed" bug: OpenCode keeps SDKs and language models across plugin
// reloads (core/src/aisdk.ts `sdks`/`languages` maps are never cleared), so a model created by an older plugin
// generation must still reach the live runtime, and reloads must never leave two vibe processes behind.
import { afterEach, describe, expect, test } from "vitest"
import { setTimeout as sleep } from "node:timers/promises"
import type { Plugin } from "@opencode/plugin/effect"
import { Effect } from "effect"
import { createPlugin, runEffectPlugin } from "../src/plugin"
import { install, peek, resolve, runtimeKey, type Runtime } from "../src/runtime"
import { VibeRetryableError } from "../src/sessions"
import { assistant, fakeClient, fakeEnv, methods, primaryHeaders, received, run, runEffect, user, type FakeEnv } from "./helpers"
import { createHost, type FakeOpenCode } from "./support/fake-opencode"

type Ctx = Parameters<Plugin.Plugin["effect"]>[0]

const hosts: FakeOpenCode[] = []
afterEach(async () => {
  await Promise.all(hosts.splice(0).map((host) => host.teardown()))
})
function host(env = fakeEnv()) {
  const created = createHost({}, env)
  hosts.push(created)
  return created
}
const ask = (opencode: FakeOpenCode, modelID: string, prompt: Parameters<typeof run>[1]) =>
  run(opencode.model(modelID) as never, prompt, primaryHeaders("ses_reload"))
const alive = (pid: number) => {
  try {
    process.kill(pid, 0)
    return true
  } catch {
    return false
  }
}
const livePids = (env: FakeEnv) => received(env).filter((entry) => entry.event === "started").map((entry) => entry.pid as number).filter(alive)
async function settle(env: FakeEnv, expected: number) {
  for (let i = 0; i < 60 && livePids(env).length !== expected; i++) await sleep(50)
  return livePids(env).length
}
const errorOf = (parts: Awaited<ReturnType<typeof run>>["parts"]) => (parts.find((part) => part.type === "error") as any)?.error as Error

describe("a plugin reload", () => {
  test("a language model cached before the reload keeps working after it (the reported bug)", async () => {
    const opencode = host()
    const cleanup1 = await opencode.load()
    const first = await ask(opencode, "mistral-medium-latest", [user("hello")])
    expect(first.text).toBe("ok-1")

    // hot reload: the old generation is torn down, a new one is set up; OpenCode's caches stay as they are
    await cleanup1()
    await opencode.load()

    const second = await ask(opencode, "mistral-medium-latest", [user("hello"), assistant(first.text), user("again")])
    expect(errorOf(second.parts)?.message).toBeUndefined()
    expect(second.text).toBe("ok-2")
  })

  test("the same conversation continues on the new generation: resumed, not recreated", async () => {
    const opencode = host()
    const cleanup1 = await opencode.load()
    const first = await ask(opencode, "mistral-medium-latest", [user("hello")])
    await cleanup1()
    await opencode.load()
    await ask(opencode, "mistral-medium-latest", [user("hello"), assistant(first.text), user("again")])
    // (one more `session/new` is the prompt-free model discovery probe, which sends no prompt)
    const prompted = methods(opencode.env, "session/prompt")
    expect(prompted.map((entry) => entry.params.prompt[0].text)).toEqual(["hello", "again"])
    expect(new Set(prompted.map((entry) => entry.params.sessionId)).size).toBe(1)
    expect(methods(opencode.env, "session/resume").map((entry) => entry.params.sessionId)).toEqual([prompted[0].params.sessionId])
  })

  test("a model that was never used before the reload works too, including when switching model in a session", async () => {
    const opencode = host()
    const cleanup1 = await opencode.load()
    const first = await ask(opencode, "mistral-large-4-0", [user("hello")])
    await cleanup1()
    await opencode.load()
    const second = await ask(opencode, "mistral-medium-latest", [user("hello"), assistant(first.text), user("script:config")])
    // after a model switch, the plugin intentionally reapplies the model's default thinking level
    expect(second.text).toBe("cfg:mistral-medium-latest/high")
  })

  test("only one vibe process is alive afterwards, whichever order cleanup and setup run in", async () => {
    for (const order of ["cleanup-first", "setup-first"] as const) {
      const opencode = host()
      const cleanup1 = await opencode.load()
      const first = await ask(opencode, "mistral-medium-latest", [user("hello")])
      if (order === "cleanup-first") {
        await cleanup1()
        await opencode.load()
      } else {
        await opencode.load()
        await cleanup1()
      }
      const second = await ask(opencode, "mistral-medium-latest", [user("hello"), assistant(first.text), user("again")])
      expect(second.text).toBe("ok-2")
      expect(await settle(opencode.env, 1)).toBe(1)
    }
  })

  test("a generation whose cleanup never ran is retired by its successor, so no process is orphaned", async () => {
    const opencode = host()
    await opencode.load()
    const first = await ask(opencode, "mistral-medium-latest", [user("hello")])
    expect(livePids(opencode.env)).toHaveLength(1)
    await opencode.load() // no cleanup for generation 1
    const second = await ask(opencode, "mistral-medium-latest", [user("hello"), assistant(first.text), user("again")])
    expect(second.text).toBe("ok-2")
    expect(opencode.clients[0]!.running).toBe(false)
    expect(await settle(opencode.env, 1)).toBe(1)
  })

  test("a request that arrives while the plugin is unloaded fails with an actionable, retryable message", async () => {
    const opencode = host()
    const cleanup1 = await opencode.load()
    await ask(opencode, "mistral-medium-latest", [user("hello")])
    await cleanup1()
    const failed = await ask(opencode, "mistral-medium-latest", [user("hello again")])
    const error = errorOf(failed.parts)
    expect(error.name).toBe("VibeRetryableError")
    expect(error.message).toMatch(/not active.*Reload the OpenCode configuration or restart OpenCode/)
    expect(failed.parts.at(-1)?.type).toBe("finish")
    expect(await settle(opencode.env, 0)).toBe(0)
  })

  test("a setup that fails leaves no runtime and no process behind", async () => {
    const opencode = host()
    const plugin = createPlugin({
      createClient: (options) => {
        const client = fakeClient(opencode.env, { cwd: options.cwd })
        opencode.clients.push(client)
        return client
      },
    })
    const ctx = (opencode as any).ctx() as Ctx
    ;(ctx as any).session.hook = () =>
      Effect.sync(() => {
        throw new Error("host refused the hook")
      })
    await expect(runEffectPlugin(plugin, ctx)).rejects.toThrow(/host refused the hook/)
    expect(peek(runtimeKey("@yggdraz/opencode-vibe-acp", opencode.directory))).toBeUndefined()
    expect(opencode.clients[0]!.running).toBe(false)
  })

  test("two projects have separate runtimes: reloading one does not touch the other", async () => {
    const a = host()
    const b = host()
    const cleanupA = await a.load()
    await b.load()
    const first = await ask(b, "mistral-medium-latest", [user("hello")])
    await cleanupA()
    await a.load()
    const second = await ask(b, "mistral-medium-latest", [user("hello"), assistant(first.text), user("again")])
    expect(second.text).toBe("ok-2")
    expect(methods(b.env, "session/resume")).toHaveLength(0)
    expect(b.clients[0]!.running).toBe(true)
  })
})

describe("runtime registry", () => {
  const fake = (): Runtime & { disposals: number } => {
    let disposed = false
    const runtime = {
      disposals: 0,
      run: () => Effect.fail(new Error("not used")),
      model: () => undefined,
      learn: () => {},
      disposed: () => disposed,
      dispose: () =>
        Effect.sync(() => {
          disposed = true
          runtime.disposals++
        }),
    }
    return runtime
  }

  test("installing a second runtime retires the first; the first one's late cleanup does not evict the second", async () => {
    const key = runtimeKey("t", `registry-${Math.random()}`)
    const one = fake()
    const two = fake()
    const releaseOne = install(key, one)
    const releaseTwo = install(key, two)
    await sleep(10)
    expect(one.disposals).toBe(1)
    expect(resolve(key)).toBe(two)
    await runEffect(releaseOne())
    expect(resolve(key)).toBe(two)
    await runEffect(releaseTwo())
    expect(peek(key)).toBeUndefined()
  })

  test("resolve explains itself when nothing is installed or the runtime is already disposed", async () => {
    const key = runtimeKey("t", `registry-${Math.random()}`)
    expect(() => resolve(key)).toThrow(VibeRetryableError)
    expect(() => resolve(key)).toThrow(/not active/)
    const gone = fake()
    install(key, gone)
    await runEffect(gone.dispose())
    expect(() => resolve(key)).toThrow(/reloading/)
    expect(peek(key)).toBeUndefined()
  })
})
