import { Cause, Effect } from "effect"
import type { CatalogModel, Thinking } from "./models"

type Debug = (message: string, data?: unknown) => void

/** A model's `stale` mark only exists while Vibe's probe agrees it is gone; re-listing clears it. */
const withoutStale = (model: CatalogModel): CatalogModel => {
  if (!model.stale) return model
  const { stale: _dropped, ...rest } = model
  return rest
}

/**
 * The model list shown in OpenCode. `update` is fire-and-forget (it runs next to a chat request): a failure to
 * persist or reload is logged, never thrown, and the in-memory list is only replaced when it actually changed.
 */
export function createCatalog(
  initial: CatalogModel[],
  persist: (next: CatalogModel[]) => Effect.Effect<void, unknown>,
  debug?: Debug,
) {
  let models = initial
  const apply = (next: CatalogModel[]) => {
    models = next
    Effect.runFork(
      persist(models).pipe(
        Effect.catchCause((cause) =>
          Effect.sync(() => debug?.("catalog refresh failed", String(Cause.squash(cause)))),
        ),
      ),
    )
  }
  return {
    current: () => models,
    find: (id: string) => models.find((model) => model.id === id),
    update: (next: readonly CatalogModel[], options: { authoritative?: boolean } = {}) => {
      if (next.length === 0 || JSON.stringify(next) === JSON.stringify(models)) return
      // Safety net: a probe run against a reduced/empty home would otherwise drop models the user still has. When
      // the probe ran against the user's real home (`authoritative`), its list is trusted instead: a model it no
      // longer lists is marked `stale` — registered but hidden, recoverable when a later probe lists it again.
      const known = new Set(next.map((candidate) => candidate.id))
      const dropped = models.filter((model) => !known.has(model.id)).map((model) => model.id)
      if (dropped.length > 0 && !options.authoritative) {
        debug?.(`catalog update rejected: would drop ${dropped.join(", ")}`)
        return
      }
      // Probe results carry no context window (ACP does not expose it), so keep what `usage_update` taught
      // us about models that are still listed — otherwise every probe refresh resets them to the fallback size.
      const merged = next.map((candidate) => {
        const existing = models.find((model) => model.id === candidate.id)
        if (existing === undefined) return candidate
        const kept =
          existing.context !== undefined && candidate.context === undefined
            ? { ...candidate, context: existing.context }
            : candidate
        // A probe that lists a model again clears a stale mark from an earlier (possibly flaky) probe.
        return existing.stale ? withoutStale(kept) : kept
      })
      for (const model of models) if (!known.has(model.id)) merged.push({ ...model, stale: true })
      apply(merged)
    },
    /** Records the context window Vibe reported for a model (`usage_update.size`). */
    learn: (modelId: string, context: number) => {
      if (!Number.isFinite(context) || context <= 0) return
      const index = models.findIndex((model) => model.id === modelId)
      if (index < 0 || models[index]!.context === context) return
      const next = [...models]
      next[index] = { ...models[index]!, context }
      apply(next)
    },
  }
}

/**
 * Runs the (prompt-free) model probe once per plugin lifetime, the first time a chat conversation is created, and
 * feeds the result to `apply`. A failed probe is logged and tried again at the next chat conversation.
 */
export function discoverOnce(
  run: () => Effect.Effect<CatalogModel[] | undefined, unknown>,
  apply: (models: CatalogModel[]) => void,
  debug?: Debug,
) {
  let state: "idle" | "running" | "done" = "idle"
  return () => {
    if (state !== "idle") return
    state = "running"
    Effect.runFork(
      Effect.gen(function* () {
        const models = yield* run()
        if (models && models.length > 0) apply(models)
        state = "done"
      }).pipe(
        Effect.catchCause((cause) =>
          Effect.sync(() => {
            debug?.("model discovery failed", String(Cause.squash(cause)))
            state = "idle"
          }),
        ),
      ),
    )
  }
}

const STORAGE_VERSION = 2

/** Storage form: plain JSON, versioned so a future layout change never misreads an old entry. */
export function serializeCatalog(models: readonly CatalogModel[]) {
  return {
    v: STORAGE_VERSION,
    models: models.map((model) => ({
      id: model.id,
      name: model.name,
      ...(model.thinking ? { thinking: { levels: [...model.thinking.levels], default: model.thinking.default } } : {}),
      ...(model.context !== undefined ? { context: model.context } : {}),
      ...(model.stale ? { stale: true } : {}),
    })),
  }
}

/** Reads the stored catalog; anything that is not the current, well-formed layout counts as "nothing stored". */
export function readCatalog(value: unknown): CatalogModel[] | undefined {
  if (!value || typeof value !== "object" || (value as { v?: unknown }).v !== STORAGE_VERSION) return undefined
  const list = (value as { models?: unknown }).models
  if (!Array.isArray(list)) return undefined
  const models = list.flatMap((item): CatalogModel[] => {
    if (!item || typeof item !== "object" || typeof item.id !== "string" || typeof item.name !== "string") return []
    const thinking = readThinking(item.thinking)
    const context = (item as { context?: unknown }).context
    const stale = (item as { stale?: unknown }).stale === true
    return [
      {
        id: item.id,
        name: item.name,
        ...(thinking ? { thinking } : {}),
        ...(typeof context === "number" && Number.isFinite(context) && context > 0 ? { context } : {}),
        ...(stale ? { stale: true } : {}),
      },
    ]
  })
  return models.length > 0 ? models : undefined
}

function readThinking(value: unknown): Thinking | undefined {
  if (!value || typeof value !== "object") return undefined
  const { levels, default: fallback } = value as { levels?: unknown; default?: unknown }
  if (!Array.isArray(levels) || levels.length === 0 || !levels.every((level) => typeof level === "string")) return undefined
  return { levels, default: typeof fallback === "string" && levels.includes(fallback) ? fallback : levels[levels.length - 1]! }
}
