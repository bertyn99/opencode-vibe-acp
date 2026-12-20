import { afterEach, describe, expect, test } from "vitest"
import { setTimeout as sleep } from "node:timers/promises"
import { Effect } from "effect"
import { writeFileSync } from "node:fs"
import { join } from "node:path"
import { createCatalog, discoverOnce, readCatalog, serializeCatalog } from "../src/catalog"
import { DEFAULT_CATALOG, type CatalogModel } from "../src/models"
import { KIND_HEADER, SESSION_HEADER } from "../src/model"
import { createHost, type FakeOpenCode } from "./support/fake-opencode"
import { fakeEnv, setControl, user } from "./helpers"

const hosts: FakeOpenCode[] = []

afterEach(async () => {
  await Promise.all(hosts.splice(0).map((host) => host.teardown()))
})

describe("catalog.v2 persistence & cache lifecycle", () => {
  test("readCatalog rejects wrong storage version and malformed payloads, preserves valid entries", () => {
    expect(readCatalog(undefined)).toBeUndefined()
    expect(readCatalog({ v: 1, models: DEFAULT_CATALOG })).toBeUndefined()
    expect(readCatalog({ v: 2, models: "not-an-array" })).toBeUndefined()
    expect(readCatalog({ v: 2, models: [{ id: 123, name: "bad" }] })).toBeUndefined()

    const saved = serializeCatalog([
      {
        id: "m1",
        name: "Model 1",
        thinking: { levels: ["low", "high"], default: "high" },
        context: 104_000,
        stale: true,
      },
    ])
    expect(readCatalog(saved)).toEqual([
      {
        id: "m1",
        name: "Model 1",
        thinking: { levels: ["low", "high"], default: "high" },
        context: 104_000,
        stale: true,
      },
    ])
  })

  test("authoritative vs non-authoritative updates, stale recovery, and context preservation", async () => {
    const persisted: CatalogModel[][] = []
    const catalog = createCatalog(
      [
        { id: "m1", name: "M1", context: 150_000 },
        { id: "m2", name: "M2", context: 100_000 },
      ],
      (next) => Effect.sync(() => void persisted.push(next)),
    )

    // Non-authoritative update that drops m2 is rejected.
    catalog.update([{ id: "m1", name: "M1" }], { authoritative: false })
    expect(catalog.current().map((m) => m.id)).toEqual(["m1", "m2"])
    expect(persisted).toHaveLength(0)

    // Authoritative update marks dropped m2 as stale while preserving m1's learned context.
    catalog.update([{ id: "m1", name: "M1" }], { authoritative: true })
    expect(catalog.find("m1")?.context).toBe(150_000)
    expect(catalog.find("m2")?.stale).toBe(true)
    expect(persisted).toHaveLength(1)

    // Re-listing m2 clears stale.
    catalog.update([
      { id: "m1", name: "M1" },
      { id: "m2", name: "M2" },
    ])
    expect(catalog.find("m2")?.stale).toBeUndefined()
  })

  test("discoverOnce runs once on success and retries after failure", async () => {
    let calls = 0
    let shouldFail = true
    const applied: CatalogModel[][] = []
    const trigger = discoverOnce(
      () =>
        Effect.suspend(() => {
          calls++
          if (shouldFail) return Effect.fail(new Error("probe failed"))
          return Effect.succeed([{ id: "m1", name: "M1" }])
        }),
      (models) => applied.push(models),
    )

    trigger()
    await sleep(10)
    expect(calls).toBe(1)
    expect(applied).toHaveLength(0)

    // Retry allowed after failure
    shouldFail = false
    trigger()
    trigger() // second concurrent call ignored while running/done
    await sleep(10)
    expect(calls).toBe(2)
    expect(applied).toHaveLength(1)
  })
})

describe("plugin caching & provider reload integration", () => {
  test("startup overlays home-catalog limits and hidden flags onto cached catalog.v2", async () => {
    const store = new Map<string, unknown>([
      [
        "catalog.v2",
        serializeCatalog([
          { id: "mistral-large-4-0", name: "Mistral Large 4", context: 999_999 },
          { id: "mistral-medium-latest", name: "Mistral Medium 3.5" },
        ]),
      ],
    ])
    const opencode = createHost({}, fakeEnv(), store)
    hosts.push(opencode)
    writeFileSync(
      join(opencode.probeHome, "model_catalog_cache.json"),
      JSON.stringify({
        hash1: { payload: { models: [{ id: "mistral-large-4-0", max_context_length: 128_000 }] } },
      }),
    )
    writeFileSync(
      join(opencode.probeHome, "experiment_eval_cache.json"),
      JSON.stringify({
        hash1: {
          stored_at_timestamp: "2026-12-11T00:00:00Z",
          payload: { features: { vibe_cli_model_catalog_filter: { defaultValue: { hide: ["mistral-medium-latest"] } } } },
        },
      }),
    )
    await opencode.load()

    const vibe = opencode.providers.get("vibe")!
    const large = vibe.models.find((m) => m.id === "mistral-large-4-0") as any
    const medium = vibe.models.find((m) => m.id === "mistral-medium-latest") as any
    // Home catalog limit overrides stale cached 999_999 -> 68_000
    expect(large.limit.context).toBe(68_000)
    expect(medium.enabled).toBe(false)
  })

  test("usage_update.size updates catalog cache and triggers provider.reload when changed", async () => {
    const opencode = createHost({}, fakeEnv())
    hosts.push(opencode)
    setControl(opencode.env, { contextSize: 131_072 })
    await opencode.load()
    const initialReloads = opencode.reloadCount

    await opencode.ask("zai-glm-5-3", [user("hello")], { [KIND_HEADER]: "primary", [SESSION_HEADER]: "ses_cache" })
    for (let i = 0; i < 40 && opencode.reloadCount <= initialReloads; i++) await sleep(20)

    expect(opencode.reloadCount).toBeGreaterThan(initialReloads)
    const cached = readCatalog(opencode.store.get("catalog.v2"))?.find((m) => m.id === "zai-glm-5-3")
    expect(cached?.context).toBe(131_072)
    const reloadedModel = opencode.providers.get("vibe")!.models.find((m) => m.id === "zai-glm-5-3") as any
    expect(reloadedModel.limit.context).toBe(131_072)
  })

  test("prompt-caching usage subtracts cachedReadTokens from inputTokens", async () => {
    const opencode = createHost({}, fakeEnv())
    hosts.push(opencode)
    await opencode.load()

    const res = await opencode.ask("zai-glm-5-3", [user("script:usage-cached")], {
      [KIND_HEADER]: "primary",
      [SESSION_HEADER]: "ses_usage",
    })
    expect((res.finish as any).usage).toEqual({
      inputTokens: {
        total: 120,
        noCache: 40,
        cacheRead: 80,
        cacheWrite: undefined,
      },
      outputTokens: {
        total: 30,
        text: 30,
        reasoning: undefined,
      },
    })
  })
})
