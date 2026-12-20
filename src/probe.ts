import { Effect } from "effect"
import type { AcpClient } from "./acp/client"
import type { ConfigOption, SessionSetup } from "./acp/types"
import { MODEL_CONFIG_ID, MODE_CONFIG_ID, THINKING_CONFIG_ID, type CatalogModel, type Thinking } from "./models"

export const findOption = (options: ConfigOption[] | undefined, id: string) =>
  options?.find(
    (option) => option.id === id || option.category === id || (id === THINKING_CONFIG_ID && option.category === "thought_level"),
  )

/**
 * Vibe can list several models under one display name (e.g. `zai-glm-5-3-flash` and `zai-glm-5-3-flash-vibe-free`
 * are both "GLM 5.3 Flash (Mistral Hosted)"), which OpenCode would show as two identical picker entries. The first
 * model keeps its name; each later duplicate gets the part of its id that differs from the first one's id appended.
 */
export function disambiguateNames(models: readonly CatalogModel[]): CatalogModel[] {
  const first = new Map<string, string>()
  return models.map((model) => {
    const baseId = first.get(model.name)
    if (baseId === undefined) {
      first.set(model.name, model.id)
      return model
    }
    let shared = 0
    while (shared < baseId.length && shared < model.id.length && baseId[shared] === model.id[shared]) shared++
    const suffix = model.id.slice(shared).replace(/^[-_.\s]+/, "")
    return { ...model, name: suffix ? `${model.name} (${suffix})` : `${model.name} (2)` }
  })
}

/** The thinking levels in a `configOptions` list, if the current model has any. */
export function thinkingOf(options: ConfigOption[] | undefined): Thinking | undefined {
  const option = findOption(options, THINKING_CONFIG_ID)
  const levels = option?.options?.map((item) => item.value).filter(Boolean) ?? []
  if (!option || levels.length === 0) return undefined
  const fallback = option.options?.map((item) => item.value).filter(Boolean).at(-1)
  const value = option.currentValue && levels.includes(option.currentValue) ? option.currentValue : fallback
  return { levels, default: value ?? levels.at(-1)! }
}

/** The session mode currently selected: `ask`, `accept-edits`, `smart-approve` or `auto-approve`. */
export function modeOf(options: ConfigOption[] | undefined): string | undefined {
  return findOption(options, MODE_CONFIG_ID)?.currentValue
}

/**
 * Asks Vibe which base models exist and which thinking levels each offers, without sending a prompt: a scratch session
 * is switched through every model (`set_config_option`) and the reported options are read back. The scratch session
 * is closed afterwards. Returns undefined when Vibe does not describe its models this way.
 */
export function probeCatalog(
  client: AcpClient,
  cwd: string,
  debug?: (message: string, data?: unknown) => void,
): Effect.Effect<CatalogModel[] | undefined, Error> {
  return Effect.gen(function* () {
    const setup = yield* client.request<SessionSetup>("session/new", { cwd, mcpServers: [] })
    return yield* Effect.gen(function* () {
      const modelOption = findOption(setup.configOptions, MODEL_CONFIG_ID)
      if (!modelOption?.options?.length) return undefined
      // Fast path (vibe-acp 3.2.2): every model option carries `_meta.thinking_levels`, so no per-model
      // `session/set_config_option` switching is needed. The active model's default level still comes from
      // the thinking option's `currentValue`; other models default to the last advertised level.
      if (modelOption.options.every((option) => option._meta?.thinking_levels?.length)) {
        const active = thinkingOf(setup.configOptions)
        return modelOption.options.map((option) => {
          const levels = option._meta!.thinking_levels!
          const isActive = option.value === modelOption.currentValue
          return {
            id: option.value,
            name: option.name || option.value,
            thinking: { levels: [...levels], default: isActive && active ? active.default : levels[levels.length - 1]! },
          }
        })
      }
      const models: CatalogModel[] = []
      for (const option of modelOption.options) {
        const base: CatalogModel = { id: option.value, name: option.name || option.value }
        // An odd model must not hide the others; list it without levels.
        const configured = yield* client
          .request<{ configOptions?: ConfigOption[] }>("session/set_config_option", {
            sessionId: setup.sessionId,
            configId: modelOption.id,
            value: option.value,
          })
          .pipe(
            Effect.catch((error: Error) => {
              debug?.("probe: model skipped levels", { model: option.value, error: String(error) })
              return Effect.succeed(undefined)
            }),
          )
        if (!configured) {
          models.push(base)
          continue
        }
        const thinking = thinkingOf(configured.configOptions)
        models.push(thinking ? { ...base, thinking } : base)
      }
      return models
    }).pipe(
      Effect.ensuring(
        client.request("session/close", { sessionId: setup.sessionId }).pipe(
          Effect.catch((_: Error) => Effect.void),
          Effect.asVoid,
        ),
      ),
    )
  })
}
