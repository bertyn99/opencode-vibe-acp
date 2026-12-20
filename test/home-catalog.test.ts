import { describe, expect, test, afterEach } from "vitest"
import { mkdtempSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { compactionThreshold, readCatalogueLimits, readHiddenModels } from "../src/home-catalog"

describe("compaction threshold", () => {
  test("a large window compacts at the 256k cap", () => {
    expect(compactionThreshold(1_048_576)).toBe(256_000)
  })

  test("a mid-size window compacts 60k below the window", () => {
    expect(compactionThreshold(262_144)).toBe(202_144)
  })

  test("small windows clamp to Vibe's threshold_bounds minimum", () => {
    expect(compactionThreshold(64_000)).toBe(32_000)
    expect(compactionThreshold(40_000)).toBe(20_000)
    expect(compactionThreshold(16_000)).toBe(10_000)
  })

  test("nonsense windows yield no limit", () => {
    expect(compactionThreshold(0)).toBe(0)
    expect(compactionThreshold(-5)).toBe(0)
    expect(compactionThreshold(Number.NaN)).toBe(0)
  })
})

describe("readCatalogueLimits", () => {
  let home: string | undefined
  afterEach(() => {
    if (home) rmSync(home, { recursive: true, force: true })
    home = undefined
  })

  const write = (json: string) => {
    home ??= mkdtempSync(join(tmpdir(), "home-catalog-"))
    writeFileSync(join(home, "model_catalog_cache.json"), json)
  }

  test("a missing or unreadable cache means no limits", () => {
    expect(readCatalogueLimits(mkdtempSync(join(tmpdir(), "home-catalog-")))).toBeUndefined()
    expect(readCatalogueLimits(join(tmpdir(), "home-catalog-missing-dir"))).toBeUndefined()
  })

  test("an explicit auto_compact_threshold wins over the window", () => {
    write(JSON.stringify({
      hash1: { payload: { models: [{ id: "zai-glm-5-3-flash", max_context_length: 1_048_576, parameters: { auto_compact_threshold: 400_000 } }] } },
    }))
    expect(readCatalogueLimits(home!)!.get("zai-glm-5-3-flash")).toBe(400_000)
  })

  test("without an explicit threshold the default compaction threshold of the window is used", () => {
    write(JSON.stringify({
      hash1: { payload: { models: [{ id: "free", max_context_length: 262_144, parameters: {} }] } },
    }))
    expect(readCatalogueLimits(home!)!.get("free")).toBe(202_144)
  })

  test("models without a usable id or window are skipped, and an all-empty cache means no limits", () => {
    write(JSON.stringify({
      hash1: { payload: { models: [{ max_context_length: 100 }, "junk", { id: "no-window" }] } },
      hash2: { payload: {} },
    }))
    expect(readCatalogueLimits(home!)).toBeUndefined()
  })

  test("multiple hashed entries all contribute", () => {
    write(JSON.stringify({
      hash1: { payload: { models: [{ id: "a", max_context_length: 262_144 }] } },
      hash2: { payload: { models: [{ id: "b", parameters: { auto_compact_threshold: 400_000 } }] } },
    }))
    const limits = readCatalogueLimits(home!)!
    expect(limits.get("a")).toBe(202_144)
    expect(limits.get("b")).toBe(400_000)
  })
})

describe("readHiddenModels", () => {
  let home: string | undefined
  afterEach(() => {
    if (home) rmSync(home, { recursive: true, force: true })
    home = undefined
  })

  const write = (file: string, json: string) => {
    home ??= mkdtempSync(join(tmpdir(), "home-catalog-"))
    writeFileSync(join(home, file), json)
  }

  const filterEntry = (hide: unknown, stamp: string) => ({
    stored_at_timestamp: stamp,
    payload: { features: { vibe_cli_model_catalog_filter: { defaultValue: { hide } } } },
  })

  test("no experiment state means do not filter", () => {
    expect(readHiddenModels(mkdtempSync(join(tmpdir(), "home-catalog-")))).toBeUndefined()
    expect(readHiddenModels(join(tmpdir(), "home-catalog-missing-dir"))).toBeUndefined()
  })

  test("the filter's hidden ids are returned", () => {
    write("experiment_eval_cache.json", JSON.stringify({ h1: filterEntry(["a", "b"], "100") }))
    expect(readHiddenModels(home!)).toEqual(["a", "b"])
  })

  test("the newest snapshot wins, across both files", () => {
    write("experiment_eval_cache.json", JSON.stringify({ h1: filterEntry(["old"], "100") }))
    write("experiment_held_eval_cache.json", JSON.stringify({ h2: filterEntry(["new"], "200") }))
    expect(readHiddenModels(home!)).toEqual(["new"])
  })

  test("entries sharing the newest timestamp merge", () => {
    write("experiment_eval_cache.json", JSON.stringify({ h1: filterEntry(["a"], "200"), h2: filterEntry(["b"], "100") }))
    write("experiment_held_eval_cache.json", JSON.stringify({ h3: filterEntry(["c"], "200") }))
    expect(readHiddenModels(home!)).toEqual(["a", "c"])
  })

  test("entries without the filter, a hide list, or usable ids contribute nothing", () => {
    write("experiment_eval_cache.json", JSON.stringify({
      h1: { payload: { features: {} } },
      h2: { payload: { features: { vibe_cli_model_catalog_filter: { defaultValue: {} } } } },
      h3: filterEntry([1, null, "", "keep"], "300"),
    }))
    expect(readHiddenModels(home!)).toEqual(["keep"])
  })

  test("a filter with an empty hide list still means filtering, just of nothing", () => {
    write("experiment_eval_cache.json", JSON.stringify({ h1: filterEntry([], "100") }))
    expect(readHiddenModels(home!)).toEqual([])
  })
})
