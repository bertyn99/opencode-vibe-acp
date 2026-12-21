import { mkdtempSync, rmSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import type { LanguageModelV3, LanguageModelV3Prompt } from "@ai-sdk/provider"
import type { Plugin } from "@opencode/plugin/effect"
import { Effect, Stream } from "effect"
import type { AcpClient, AcpClientOptions } from "../../src/acp/client"
import { createPlugin, runEffectPlugin, type McpServerLike, type VibeOptions } from "../../src/plugin"
import { fakeClient, fakeEnv, primaryHeaders, run, type FakeEnv } from "../helpers"

type Ctx = Parameters<Plugin.Plugin["effect"]>[0]

export interface RegisteredProvider {
  info: Record<string, unknown>
  models: Record<string, unknown>[]
}

export interface RecordedCommand {
  name: string
  description: string
  execute: (input: { sessionID: string; prompt?: string | { text: string } }) => Effect.Effect<void>
}

export interface RecordedSynthetic {
  sessionID: string
  text: string
  resume?: boolean
}

export interface RecordedForm {
  id: string
  sessionID: string
  title: string
  fields: Record<string, unknown>[]
  cancelled?: boolean
  cancelMessage?: string
}

export interface RecordedIntegrationStatus {
  integrationID: string
  connection?: unknown
  status: unknown
}

export interface HostEvent {
  type: string
  location?: { directory: string }
  data: Record<string, unknown>
}

interface Subscriber {
  types: Set<string> | undefined
  queue: HostEvent[]
  notify?: () => void
  closed: boolean
}

/**
 * Full-featured OpenCode v2.5 host simulator for plugin-level tests. Domains mirror the
 * Effect plugin API (`@opencode/plugin/effect`): every `transform`/`hook` returns an
 * `Effect` owning a `Registration`, and `event.subscribe` returns an Effect `Stream`.
 * - `provider.transform` / `provider.reload()`
 * - `mcp.transform` / `reloadMcp()`
 * - `event.subscribe` / `emitEvent()`
 * - `command.transform` / `runCommand()` + `session.synthetic`
 * - `aisdk.hook("sdk")` (with OpenCode's persistent SDK / model caches)
 * - `session.hook` (`model.request`, `retry`, `experimental.model.resolve`)
 * - `permission.assert`
 */
export class FakeOpenCode {
  private sdkHooks = new Set<(event: { sdk?: any }) => Effect.Effect<void>>()
  private sdk: { languageModel(id: string): LanguageModelV3 } | undefined
  private languages = new Map<string, LanguageModelV3>()
  private cleanups: (() => Promise<void>)[] = []
  private providerTransforms = new Set<(editor: { add: (entry: RegisteredProvider) => void }) => void>()
  private mcpTransforms = new Set<(editor: { list: () => (readonly [string, McpServerLike])[] }) => void>()
  private subscribers = new Set<Subscriber>()
  private sessionHooks = new Map<string, Set<(event: any) => Effect.Effect<void>>>()
  private ownedProbeHome: string | undefined

  readonly probeHome: string
  readonly options: VibeOptions
  readonly store: Map<string, unknown>
  readonly clients: AcpClient[] = []
  readonly clientOptions: AcpClientOptions[] = []
  readonly providers = new Map<string, RegisteredProvider>()
  readonly commands = new Map<string, RecordedCommand>()
  readonly synthetics: RecordedSynthetic[] = []
  readonly permissionCalls: Record<string, unknown>[] = []
  readonly forms = new Map<string, RecordedForm>()
  readonly integrationMethods = new Map<string, Map<string, Record<string, any>>>()
  readonly integrationStatuses: RecordedIntegrationStatus[] = []
  activeIntegration: { integrationID: string; methodID?: string; [key: string]: unknown } | undefined
  private nextFormId = 1
  mcpEntries: (readonly [string, McpServerLike])[] = []
  mcpDisposeCount = 0
  reloadCount = 0
  permissionHandler: (input: Record<string, unknown>) => Promise<void> = async () => {}

  constructor(
    readonly env: FakeEnv,
    readonly directory: string,
    options: VibeOptions = {},
    store = new Map<string, unknown>(),
  ) {
    if (options.probeHome) {
      this.probeHome = options.probeHome
      this.options = options
    } else {
      this.ownedProbeHome = mkdtempSync(join(tmpdir(), "vibe-fake-opencode-"))
      this.probeHome = this.ownedProbeHome
      this.options = { ...options, probeHome: this.probeHome }
    }
    this.store = store
  }

  /**
   * The real effect domains own registrations through the plugin scope: `transform`/`hook` return an
   * Effect that adds the registration's dispose as a scope finalizer. Mirror that so `runEffectPlugin`'s
   * scope close actually disposes (mcpDisposeCount, command removal, ...).
   */
  private scopedRegistration<R extends { dispose: Effect.Effect<void> }>(build: () => R) {
    return Effect.gen(function* () {
      const registration = yield* Effect.sync(build)
      yield* Effect.addFinalizer(() => registration.dispose)
      return registration
    })
  }

  ctx(): Ctx {
    return {
      options: this.options,
      location: { directory: this.directory },
      storage: {
        get: (key: string) => Effect.sync(() => this.store.get(key)),
        set: (key: string, value: unknown) => Effect.sync(() => void this.store.set(key, structuredClone(value))),
        remove: (key: string) => Effect.sync(() => void this.store.delete(key)),
      },
      provider: {
        transform: (callback: (editor: { add: (entry: RegisteredProvider) => void }) => void) =>
          this.scopedRegistration(() => {
            this.providerTransforms.add(callback)
            this.runProviderTransform(callback)
            return { dispose: Effect.sync(() => void this.providerTransforms.delete(callback)) }
          }),
        reload: () =>
          Effect.sync(() => {
            this.reloadCount++
            this.providers.clear()
            for (const cb of this.providerTransforms) this.runProviderTransform(cb)
          }),
      },
      mcp: {
        transform: (callback: (editor: { list: () => (readonly [string, McpServerLike])[] }) => void) =>
          this.scopedRegistration(() => {
            this.mcpTransforms.add(callback)
            callback({ list: () => this.mcpEntries })
            return {
              dispose: Effect.sync(() => {
                this.mcpDisposeCount++
                this.mcpTransforms.delete(callback)
              }),
            }
          }),
        list: () => Effect.succeed({ data: [] }),
        reload: () => Effect.sync(() => this.reloadMcp(this.mcpEntries)),
      },
      event: {
        subscribe: ({ types }: { types?: string[] } = {}) => {
          // Register the subscriber eagerly when `subscribe()` is called (the plugin calls this
          // synchronously during setup), not on the first stream pull: the forked consumer fiber may
          // not have started pulling yet, and events emitted in between must not be lost.
          const sub: Subscriber = { types: types ? new Set(types) : undefined, queue: [], closed: false }
          this.subscribers.add(sub)
          const iterable: AsyncIterable<HostEvent> = {
            [Symbol.asyncIterator]: () => ({
              next: async (): Promise<IteratorResult<HostEvent>> => {
                while (!sub.closed) {
                  const event = sub.queue.shift()
                  if (event) return { value: event, done: false }
                  await new Promise<void>((resolve) => {
                    sub.notify = resolve
                  })
                }
                return { value: undefined, done: true }
              },
              return: async (): Promise<IteratorResult<HostEvent>> => {
                sub.closed = true
                this.subscribers.delete(sub)
                return { value: undefined, done: true }
              },
            }),
          }
          return Stream.fromAsyncIterable(iterable, (error) => error)
        },
      },
      command: {
        transform: (callback: (editor: { add: (cmd: RecordedCommand) => void }) => void) =>
          this.scopedRegistration(() => {
            const added: string[] = []
            callback({
              add: (cmd) => {
                added.push(cmd.name)
                this.commands.set(cmd.name, cmd)
              },
            })
            return {
              dispose: Effect.sync(() => {
                for (const name of added) this.commands.delete(name)
              }),
            }
          }),
        list: () => Effect.succeed([...this.commands.values()]),
        reload: () => Effect.void,
      },
      aisdk: {
        hook: (_name: string, callback: (event: { sdk?: any }) => Effect.Effect<void>) =>
          this.scopedRegistration(() => {
            this.sdkHooks.add(callback)
            return { dispose: Effect.sync(() => void this.sdkHooks.delete(callback)) }
          }),
      },
      session: {
        hook: (name: string, callback: (event: any) => Effect.Effect<void>) =>
          this.scopedRegistration(() => {
            const set = this.sessionHooks.get(name) ?? new Set()
            set.add(callback)
            this.sessionHooks.set(name, set)
            return { dispose: Effect.sync(() => void set.delete(callback)) }
          }),
        synthetic: (input: RecordedSynthetic) => Effect.sync(() => void this.synthetics.push(input)),
        form: {
          create: (input: { sessionID: string; id?: string; title: string; fields: Record<string, unknown>[] }) =>
            Effect.sync(() => {
              const id = input.id ?? `form_${this.nextFormId++}`
              const form: RecordedForm = { id, sessionID: input.sessionID, title: input.title, fields: input.fields }
              this.forms.set(id, form)
              return form
            }),
          cancel: (input: { sessionID: string; formID: string; message?: string }) =>
            Effect.sync(() => {
              const form = this.forms.get(input.formID)
              if (form) {
                form.cancelled = true
                form.cancelMessage = input.message
              }
              this.emitEvent({ type: "form.cancelled", data: { id: input.formID, sessionID: input.sessionID } })
            }),
        },
      },
      integration: {
        transform: (callback: (editor: any) => void) =>
          this.scopedRegistration(() => {
          const methods = this.integrationMethods
          const refs = new Map<string, { id: string; name: string }>()
          callback({
            list: () => [...refs.values()],
            get: (id: string) => refs.get(id),
            update: (id: string, fn: (item: { id: string; name: string }) => void) => {
              const entry = refs.get(id) ?? { id, name: id }
              fn(entry)
              refs.set(id, entry)
            },
            remove: (id: string) => {
              refs.delete(id)
              methods.delete(id)
            },
            method: {
              list: (id: string) => [...(methods.get(id)?.values() ?? [])],
              update: (entry: { integrationID: string; method: Record<string, any>; [key: string]: unknown }) => {
                const map = methods.get(entry.integrationID) ?? new Map<string, Record<string, any>>()
                const key = String(entry.method.id ?? entry.method.type)
                // The effect host runs Effect-returning handlers (authorize/revoke/callback) when the
                // user invokes the method; mirror that so tests can plain-`await` them.
                const runMaybeEffect = (out: unknown) =>
                  Effect.isEffect(out) ? Effect.runPromise(out as Effect.Effect<unknown, unknown, never>) : out
                const stored: Record<string, any> = { ...entry }
                for (const k of Object.keys(stored)) {
                  const fn = stored[k]
                  if (typeof fn === "function") stored[k] = (input: unknown) => Promise.resolve(runMaybeEffect(fn(input)))
                }
                const authorize = stored.authorize
                if (typeof authorize === "function") {
                  stored.authorize = async (input: unknown) => {
                    const result = await authorize(input)
                    // In `mode: "auto"` the schema types `callback` as an Effect the host runs on
                    // completion; mirror that so tests can plain-`await auth.callback`.
                    if (result && typeof result === "object" && Effect.isEffect(result.callback)) {
                      result.callback = runMaybeEffect(result.callback)
                    }
                    return result
                  }
                }
                map.set(key, stored)
                methods.set(entry.integrationID, map)
              },
              remove: (id: string, method: Record<string, any>) => {
                methods.get(id)?.delete(String(method.id ?? method.type))
              },
            },
          })
            return { dispose: Effect.sync(() => void this.integrationMethods.clear()) }
          }),
        connection: {
          active: (integrationID: string) =>
            Effect.sync(() => (this.activeIntegration?.integrationID === integrationID ? this.activeIntegration : undefined)),
          resolve: (integrationID: string) =>
            Effect.sync(() => (this.activeIntegration?.integrationID === integrationID ? this.activeIntegration : undefined)),
          status: (input: { integrationID: string; connection?: unknown; status: unknown }) =>
            Effect.sync(() => {
              this.integrationStatuses.push({
                integrationID: input.integrationID,
                connection: input.connection,
                status: input.status,
              })
            }),
        },
      },
      permission: {
        // tryPromise, not promise: the real host types assert as Effect<void, Tool.Error> — a denial is a
        // typed error, not a defect (Effect.promise would die() on rejection and skip typed catch paths).
        assert: (input: Record<string, unknown>) =>
          Effect.tryPromise({
            try: async () => {
              this.permissionCalls.push(input)
              await this.permissionHandler(input)
            },
            catch: (error) => error as Error,
          }),
      },
    } as unknown as Ctx
  }

  private runProviderTransform(callback: (editor: { add: (entry: RegisteredProvider) => void }) => void) {
    callback({
      add: (entry) => {
        const id = String(entry.info.id)
        this.providers.set(id, entry)
      },
    })
  }

  async load(): Promise<() => Promise<void>> {
    const plugin = createPlugin({
      createClient: (options) => {
        this.clientOptions.push(options)
        const client = fakeClient(this.env, {
          cwd: options.cwd,
          permission: options.permission,
          onPermission: options.onPermission,
          clientCapabilities: options.clientCapabilities,
          onElicitation: options.onElicitation,
          onClientTool: options.onClientTool,
          onNotification: options.onNotification,
          onUpdate: options.onUpdate,
          onNotice: options.onNotice,
          env: options.env,
          debug: options.debug,
          backoffMs: 1,
        })
        this.clients.push(client)
        return client
      },
    })
    const cleanup = await runEffectPlugin(plugin, this.ctx())
    this.cleanups.push(cleanup)
    return cleanup
  }

  model(id: string): LanguageModelV3 {
    if (!this.sdk) {
      const event: { sdk?: any } = {}
      for (const hook of this.sdkHooks) Effect.runSync(hook(event))
      this.sdk = event.sdk
    }
    let language = this.languages.get(id)
    if (!language) {
      language = this.sdk!.languageModel(id)
      this.languages.set(id, language)
    }
    return language
  }

  ask(
    modelID: string,
    prompt: LanguageModelV3Prompt,
    headers: Record<string, string> = primaryHeaders("ses_1"),
    abortSignal?: AbortSignal,
    providerOptions?: Record<string, Record<string, any>>,
  ) {
    return run(this.model(modelID) as never, prompt, headers, abortSignal, providerOptions)
  }

  emitEvent(event: HostEvent) {
    for (const sub of this.subscribers) {
      if (sub.closed) continue
      if (sub.types && !sub.types.has(event.type)) continue
      sub.queue.push(event)
      sub.notify?.()
    }
  }

  reloadMcp(entries: (readonly [string, McpServerLike])[]) {
    this.mcpEntries = entries
    for (const cb of this.mcpTransforms) cb({ list: () => this.mcpEntries })
  }

  async runCommand(name: string, input: { sessionID: string; prompt?: string | { text: string } }) {
    const cmd = this.commands.get(name)
    if (!cmd) throw new Error(`command not registered: ${name}`)
    await Effect.runPromise(cmd.execute(input))
  }

  runHook<T extends Record<string, unknown>>(name: string, event: T): T {
    for (const cb of this.sessionHooks.get(name) ?? []) Effect.runSync(cb(event))
    return event
  }

  async runAsyncHook<T extends Record<string, unknown>>(name: string, event: T): Promise<T> {
    for (const cb of this.sessionHooks.get(name) ?? []) await Effect.runPromise(cb(event))
    return event
  }

  replyForm(formID: string, answer: Record<string, unknown>) {
    const form = this.forms.get(formID)
    if (!form) throw new Error(`unknown form: ${formID}`)
    this.emitEvent({ type: "form.replied", data: { id: formID, sessionID: form.sessionID, answer } })
  }

  cancelForm(formID: string) {
    const form = this.forms.get(formID)
    if (!form) throw new Error(`unknown form: ${formID}`)
    form.cancelled = true
    this.emitEvent({ type: "form.cancelled", data: { id: formID, sessionID: form.sessionID } })
  }

  async teardown() {
    for (const sub of this.subscribers) {
      sub.closed = true
      sub.notify?.()
    }
    this.subscribers.clear()
    await Promise.all(this.cleanups.splice(0).map((cleanup) => cleanup().catch(() => {})))
    await Promise.all(this.clients.map((client) => Effect.runPromise(client.dispose())))
    if (this.ownedProbeHome) rmSync(this.ownedProbeHome, { recursive: true, force: true })
  }
}

export function createHost(options: VibeOptions = {}, env = fakeEnv(), store = new Map<string, unknown>()) {
  return new FakeOpenCode(env, env.dir, options, store)
}
