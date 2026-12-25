import { spawn, type ChildProcess } from "node:child_process"
import { posix, win32 } from "node:path"
import { Cause, Deferred, Effect, Exit, Scope, Semaphore } from "effect"
import {
  AcpClientError,
  AcpRpcError,
  PLUGIN_VERSION,
  abortError,
  asError,
  type AgentCapabilities,
  type ClientCapabilities,
  type ConfigOptionUpdate,
  type ContentBlock,
  type ElicitationCreateRequest,
  type ElicitationResponse,
  type InitializeResponse,
  type JsonObject,
  type NoticeUpdate,
  type PermissionOption,
  type PermissionRequest,
  type PromptResult,
  type SessionInfoUpdate,
  type SessionListResult,
  type SessionOptionsResult,
  type SessionSetup,
  type SessionUpdate,
  type SubagentUpdate,
} from "./types"

export interface AcpClientOptions {
  /** Executable to run. Default: `vibe-acp`. */
  command?: string
  /** How to answer `session/request_permission`. Default: allow. */
  permission?: "allow" | "deny"
  /** Decides each `session/request_permission` when permission mode is `ask`. */
  onPermission?: (request: PermissionRequest) => Effect.Effect<PermissionOutcome, unknown>
  /** Capabilities advertised in `initialize`. Defaults to `{}` (no callbacks). */
  clientCapabilities?: ClientCapabilities
  /** Handles `elicitation/create` when the form capability is advertised. */
  onElicitation?: (
    request: ElicitationCreateRequest,
    signal: AbortSignal,
  ) => Effect.Effect<ElicitationResponse, unknown>
  /** Handles client-delegated tools (`fs/*` and `terminal/*`) when advertised. */
  onClientTool?: (method: string, params: unknown, signal: AbortSignal) => Effect.Effect<unknown, unknown>
  /** Receives non-`session/update` notifications from the agent. */
  onNotification?: (method: string, params: unknown) => Effect.Effect<void, unknown>
  /** Receives live `notice` session updates. */
  onNotice?: (sessionId: string, notice: NoticeUpdate) => Effect.Effect<void, unknown>
  cwd?: string
  /** Replaces the whole argument list (tests run a fake agent through this). */
  argv?: readonly string[]
  env?: NodeJS.ProcessEnv
  /** Debug sink; only called when the plugin's `debug` option is on. */
  debug?: (message: string, data?: unknown) => void
  /** Sees every routed `session/update`, synchronously and in wire order. */
  onUpdate?: UpdateTap
  /** Smallest wait before respawning after a crash. */
  backoffMs?: number
  /** How long spawn + `initialize` may take before the child is killed. Default 60000. */
  startTimeoutMs?: number
}

type Pending = {
  resolve: (value: unknown) => void
  reject: (error: Error) => void
  method: string
}
type UpdateListener = (update: SessionUpdate) => void
/** Sees every routed `session/update`, including ones for sessions nobody listens to. */
export type UpdateTap = (sessionId: string, update: SessionUpdate) => void
export type PermissionOutcome = { outcome: "selected"; optionId: string } | { outcome: "cancelled" }

const MAX_BACKOFF_MS = 10_000
const STABLE_RUN_MS = 30_000

/** Maps a spawn failure to an actionable message, including Node's synchronous ENOTDIR throw. */
function startError(command: string, error: NodeJS.ErrnoException): AcpClientError {
  return new AcpClientError(
    error.code === "ENOENT" || error.code === "ENOTDIR"
      ? `vibe executable not found (${command}). Install Mistral Vibe (\`uv tool install mistral-vibe\`) and make sure \`vibe-acp\` is on PATH.`
      : `failed to start ${command}: ${error.message}`,
    error,
  )
}

/**
 * One long-lived `vibe-acp` child process speaking newline-delimited JSON-RPC 2.0 on stdio.
 * Operations are Effects; Node's stdio callbacks are adapted at this transport boundary.
 */
export class AcpClient {
  /** Bumped on every spawn. Sessions created on an earlier generation no longer exist in the current process. */
  generation = 0
  /** Server capabilities & metadata returned by the latest `initialize` response. */
  serverInfo: InitializeResponse | undefined
  /** Agent titles reported via `session_info_update`, keyed by ACP session id. */
  readonly sessionTitles = new Map<string, string | null>()
  /** Child sessions reported via `subagent_update`, keyed by the child's ACP session id. */
  readonly subagents = new Map<string, { title?: string | null; description?: string | null }>()

  private child: ChildProcess | undefined
  private nextId = 1
  private pending = new Map<number, Pending>()
  private listeners = new Map<string, Set<UpdateListener>>()
  private inboundControllers = new Map<string, Set<AbortController>>()
  private disposed = false
  private failures = 0
  private lastExit = 0
  private startedAt = 0
  private stderrTail = ""
  private closed = true
  private readonly startLock = Semaphore.makeUnsafe(1)
  /** `modes`/`configOptions` each session started with, to answer agent `session/options` requests. */
  private optionsBySession = new Map<
    string,
    { modes?: SessionSetup["modes"]; configOptions: SessionSetup["configOptions"] | null }
  >()

  constructor(private readonly options: AcpClientOptions = {}) {}

  /** Creates a client whose disposal is owned by the surrounding plugin scope. */
  static make(options: AcpClientOptions = {}): Effect.Effect<AcpClient, never, Scope.Scope> {
    return Effect.gen(function* () {
      const client = new AcpClient(options)
      yield* Effect.addFinalizer(() => client.dispose())
      return client
    })
  }

  /** The `agentCapabilities` from the latest `initialize` response — gate optional methods on this. */
  get agentCapabilities(): AgentCapabilities | undefined {
    return this.serverInfo?.agentCapabilities
  }

  get running() {
    return this.child !== undefined && !this.closed
  }

  /** OS pid of the current vibe-acp child, when running (used for best-effort process tree inspection). */
  get childPid(): number | undefined {
    return this.child?.pid
  }

  /** Spawns and initializes the agent if it is not running. Concurrent callers are serialized. */
  start(): Effect.Effect<void, Error> {
    return this.startLock.withPermit(
      Effect.suspend(() => {
        if (this.disposed) return Effect.fail(new AcpClientError("vibe ACP client is disposed"))
        if (this.running) return Effect.void
        return this.spawnAndInitialize()
      }),
    )
  }

  request<T = unknown>(method: string, params: JsonObject, signal?: AbortSignal): Effect.Effect<T, Error> {
    return Effect.gen({ self: this }, function* () {
      yield* this.start()
      return yield* this.send<T>(method, params, signal)
    })
  }

  /** Sends a JSON-RPC notification (no id). */
  notify(method: string, params: JsonObject): Effect.Effect<void> {
    return Effect.sync(() => {
      this.notifySync(method, params)
    })
  }

  /**
   * Sends `session/prompt` and routes this session's updates to `onUpdate` until the result arrives.
   * Aborting the signal sends `session/cancel` and still waits for the agent's `cancelled` result.
   */
  prompt(
    sessionId: string,
    prompt: readonly ContentBlock[],
    onUpdate: UpdateListener,
    signal?: AbortSignal,
    onSent?: () => void,
  ): Effect.Effect<PromptResult, Error> {
    return Effect.gen({ self: this }, function* () {
      yield* this.start()
      // A cancel sent before the prompt would outrun the prompt itself and the prompt would run in full.
      if (signal?.aborted) return yield* Effect.fail(abortError())
      const release = this.listen(sessionId, onUpdate)
      const requestId = this.nextId++
      const cancel = () => {
        this.abortInbound(sessionId)
        this.notifySync("session/cancel", { sessionId })
        // Standard ACP cancel, honored since vibe-acp 3.2.1; the notification above covers older builds.
        if (this.running) this.notifySync("$/cancel_request", { requestId })
      }
      signal?.addEventListener("abort", cancel, { once: true })
      return yield* this.send<PromptResult>("session/prompt", { sessionId, prompt }, undefined, onSent, requestId).pipe(
        Effect.ensuring(
          Effect.sync(() => {
            signal?.removeEventListener("abort", cancel)
            release()
          }),
        ),
      )
    })
  }

  /** Standard ACP `session/delete` (vibe-acp 3.2.1+). */
  deleteSession(sessionId: string): Effect.Effect<void, Error> {
    return Effect.gen({ self: this }, function* () {
      this.abortInbound(sessionId)
      yield* this.request("session/delete", { sessionId })
    })
  }

  /** Standard ACP `logout` (vibe-acp 3.2.1+). */
  logout(): Effect.Effect<void, Error> {
    return this.request("logout", {})
  }

  /** Sets a session title, falling back to Vibe's older extension method on -32601. */
  setTitle(sessionId: string, title: string): Effect.Effect<void, Error> {
    return this.request("session/set_title", { sessionId, title }).pipe(
      Effect.catch((error) =>
        error instanceof AcpRpcError && error.code === -32601
          ? this.request("_session/set_title", { sessionId, title })
          : Effect.fail(error),
      ),
      Effect.asVoid,
    )
  }

  /** Switches the session's approval mode with standard ACP `session/set_mode`. */
  setSessionMode(sessionId: string, modeId: string): Effect.Effect<void, Error> {
    return this.request("session/set_mode", { sessionId, modeId }).pipe(Effect.asVoid)
  }

  /** Returns undefined without sending anything when the agent did not advertise session listing. */
  listSessions(cursor?: string): Effect.Effect<SessionListResult | undefined, Error> {
    if (!this.agentCapabilities?.sessionCapabilities?.list) return Effect.succeed(undefined)
    return this.request<SessionListResult>("session/list", cursor ? { cursor } : {})
  }

  /** Records the `modes`/`configOptions` a session started with. */
  noteSessionSetup(sessionId: string, setup: Pick<SessionSetup, "modes" | "configOptions">) {
    this.optionsBySession.set(sessionId, { modes: setup.modes, configOptions: setup.configOptions ?? null })
  }

  /** Last known `modes`/`configOptions` for a session. */
  sessionOptions(sessionId: string): SessionOptionsResult | undefined {
    return this.optionsBySession.get(sessionId)
  }

  /** Registers an ordered synchronous update listener and returns its release function. */
  listen(sessionId: string, listener: UpdateListener) {
    const set = this.listeners.get(sessionId) ?? new Set
    set.add(listener)
    this.listeners.set(sessionId, set)
    return () => {
      set.delete(listener)
      if (set.size === 0 && this.listeners.get(sessionId) === set) this.listeners.delete(sessionId)
    }
  }

  /** Closes stdin so vibe-acp exits cleanly, then kills it if it lingers. */
  dispose(): Effect.Effect<void> {
    return Effect.gen({ self: this }, function* () {
      if (this.disposed) return
      this.disposed = true
      const child = this.child
      this.rejectAll(new AcpClientError("vibe ACP client disposed"))
      if (!child || this.closed) return
      const exited = Deferred.makeUnsafe<void>()
      child.once("exit", () => {
        Deferred.doneUnsafe(exited, Effect.void)
      })
      child.stdin?.end()
      const timer = setTimeout(() => this.killProcessTree(child), 3000)
      timer.unref?.()
      yield* Deferred.await(exited).pipe(Effect.ensuring(Effect.sync(() => clearTimeout(timer))))
    })
  }

  private spawnAndInitialize(): Effect.Effect<void, Error> {
    return Effect.gen({ self: this }, function* () {
      // Back off after repeated crashes so a broken install does not spin.
      if (this.failures > 0) {
        const delay = Math.min((this.options.backoffMs ?? 500) * 2 ** (this.failures - 1), MAX_BACKOFF_MS)
        const wait = this.lastExit + delay - Date.now()
        if (wait > 0) yield* Effect.sleep(wait)
        // Dispose may have run while asleep; spawning now would orphan a process nobody will stop.
        if (this.disposed) return yield* Effect.fail(new AcpClientError("vibe ACP client is disposed"))
      }
      const command = this.options.command ?? "vibe-acp"
      // `vibe-acp` takes no arguments: it reads its settings from the cwd.
      const argv = this.options.argv ?? []
      this.options.debug?.("spawn", { command, argv })
      this.stderrTail = ""
      const child = yield* Effect.try({
        try: () =>
          spawn(command, argv, {
            cwd: this.options.cwd,
            env: { ...process.env, PYTHONUTF8: "1", PYTHONIOENCODING: "utf-8", ...(this.options.env ?? {}) },
            stdio: ["pipe", "pipe", "pipe"],
            windowsHide: true,
          }),
        catch: (error) => startError(command, error as NodeJS.ErrnoException),
      })
      this.closed = false
      this.child = child
      this.generation++
      this.startedAt = Date.now()

      const spawned = Deferred.makeUnsafe<void, Error>()
      const failed = Deferred.makeUnsafe<never, Error>()
      child.once("spawn", () => {
        Deferred.doneUnsafe(spawned, Effect.void)
      })
      child.once("error", (error: NodeJS.ErrnoException) => {
        Deferred.doneUnsafe(failed, Effect.fail(startError(command, error)))
        Deferred.doneUnsafe(spawned, Effect.fail(startError(command, error)))
      })

      let buffer = ""
      child.stdout?.setEncoding("utf8")
      child.stdout?.on("data", (chunk: string) => {
        buffer += chunk
        for (let i = buffer.indexOf("\n"); i >= 0; i = buffer.indexOf("\n")) {
          const line = buffer.slice(0, i).trim()
          buffer = buffer.slice(i + 1)
          if (line) this.handleLine(line)
        }
      })
      child.stderr?.setEncoding("utf8")
      child.stderr?.on("data", (chunk: string) => {
        this.stderrTail = (this.stderrTail + chunk).slice(-2000)
      })
      child.stdin?.on("error", () => {})
      child.once("exit", (code, signal) => {
        this.options.debug?.("exit", { code, signal })
        if (this.child !== child) return
        this.closed = true
        this.child = undefined
        this.lastExit = Date.now()
        // A run that stayed up long enough is healthy: the next start gets the base delay.
        this.failures = Date.now() - this.startedAt > STABLE_RUN_MS ? 1 : this.failures + 1
        // Only the first line, clamped: this text reaches the user's screen.
        const detail = (this.stderrTail.trim().split(/\r?\n/)[0] ?? "").slice(0, 300)
        const error = new AcpClientError(`vibe exited unexpectedly (code ${code ?? signal})${detail ? `: ${detail}` : ""}`)
        Deferred.doneUnsafe(failed, Effect.fail(error))
        Deferred.doneUnsafe(spawned, Effect.fail(error))
        this.rejectAll(error)
      })

      const timeoutMs = this.options.startTimeoutMs ?? 60_000
      const timedOut = Deferred.makeUnsafe<never, Error>()
      const timer = setTimeout(() => {
        Deferred.doneUnsafe(
          timedOut,
          Effect.fail(new AcpClientError(`vibe did not finish initializing within ${timeoutMs / 1000}s`)),
        )
      }, timeoutMs)

      yield* Effect.gen({ self: this }, function* () {
        // Writing before the OS confirmed the spawn would mask "executable not found" as "not running".
        yield* Deferred.await(spawned).pipe(
          Effect.raceFirst(Deferred.await(failed)),
          Effect.raceFirst(Deferred.await(timedOut)),
        )
        if (this.disposed) return yield* Effect.fail(new AcpClientError("vibe ACP client is disposed"))
        const init = yield* this.send<InitializeResponse>("initialize", {
          protocolVersion: 1,
          clientCapabilities: (this.options.clientCapabilities ?? {}) as JsonObject,
          clientInfo: { name: "@yggdraz/opencode-vibe-acp", version: PLUGIN_VERSION },
        }).pipe(
          Effect.raceFirst(Deferred.await(failed)),
          Effect.raceFirst(Deferred.await(timedOut)),
        )
        this.serverInfo = init
      }).pipe(
        Effect.catch((error) =>
          Effect.gen({ self: this }, function* () {
            // Detach first so the exit handler does not count this failure twice.
            if (this.child === child) this.child = undefined
            this.failures++
            this.lastExit = Date.now()
            this.rejectAll(asError(error))
            this.killProcessTree(child)
            return yield* Effect.fail(asError(error))
          }),
        ),
        Effect.ensuring(Effect.sync(() => clearTimeout(timer))),
      )
      this.failures = 0
    })
  }

  private send<T>(
    method: string,
    params: JsonObject,
    signal?: AbortSignal,
    onSent?: () => void,
    id = this.nextId++,
  ): Effect.Effect<T, Error> {
    return Effect.callback<T, Error>((resume) => {
      let settled = false
      const cleanup = () => {
        signal?.removeEventListener("abort", onAbort)
        this.pending.delete(id)
      }
      const resolve = (value: unknown) => {
        if (settled) return
        settled = true
        cleanup()
        resume(Effect.succeed(value as T))
      }
      const reject = (error: Error) => {
        if (settled) return
        settled = true
        cleanup()
        resume(Effect.fail(error))
      }
      const onAbort = () => reject(abortError())
      if (signal?.aborted) {
        reject(abortError())
        return
      }
      signal?.addEventListener("abort", onAbort, { once: true })
      this.pending.set(id, { method, resolve, reject })
      if (!this.write({ jsonrpc: "2.0", id, method, params })) {
        reject(new AcpClientError(`vibe is not running (${method})`))
        return
      }
      onSent?.()
      return Effect.sync(cleanup)
    })
  }

  private write(message: JsonObject) {
    const stdin = this.child?.stdin
    if (!stdin || stdin.destroyed || !stdin.writable) return false
    this.options.debug?.("out", message)
    stdin.write(JSON.stringify(message) + "\n")
    return true
  }

  private notifySync(method: string, params: JsonObject) {
    this.write({ jsonrpc: "2.0", method, params })
  }

  private handleLine(line: string) {
    let message: JsonObject
    try {
      message = JSON.parse(line) as JsonObject
    } catch {
      this.options.debug?.("stdout-nonjson", line.slice(0, 200))
      return
    }
    this.options.debug?.("in", message)
    const { id, method } = message as { id?: number | string; method?: string }
    if (method !== undefined && id !== undefined) return this.handleRequest(id, method, message.params)
    if (method !== undefined) {
      if (method === "session/update") {
        this.route(message.params as { sessionId?: string; update?: SessionUpdate })
      } else {
        this.options.debug?.("notify", { method, params: message.params })
        const handler = this.options.onNotification?.(method, message.params)
        if (handler) this.runHandler(handler, () => {}, (error) => this.options.debug?.("notification-error", String(error)))
      }
      return
    }
    if (typeof id !== "number") return
    const pending = this.pending.get(id)
    if (!pending) return
    this.pending.delete(id)
    const error = message.error as { code?: number; message?: string; data?: unknown } | undefined
    if (error) pending.reject(new AcpRpcError(error.code ?? -32000, error.message ?? "unknown error", error.data))
    else pending.resolve(message.result)
  }

  private route(params: { sessionId?: string; update?: SessionUpdate } | undefined) {
    if (!params?.sessionId || !params.update) return
    const update = params.update
    const type = update.sessionUpdate
    // Central bookkeeping happens first, even when no prompt listener is attached.
    switch (type) {
      case "session_info_update": {
        const info = update as SessionInfoUpdate
        this.sessionTitles.set(params.sessionId, info.title ?? null)
        break
      }
      case "subagent_update": {
        const sub = update as SubagentUpdate
        if (sub.sessionId) this.subagents.set(sub.sessionId, { title: sub.title, description: sub.description })
        break
      }
      case "config_option_update": {
        const current = this.optionsBySession.get(params.sessionId)
        if (current) current.configOptions = (update as ConfigOptionUpdate).configOptions ?? null
        break
      }
    }
    if (type === "notice") {
      const handler = this.options.onNotice?.(params.sessionId, update as NoticeUpdate)
      if (handler) this.runHandler(handler, () => {}, (error) => this.options.debug?.("notice-error", String(error)))
    }
    try {
      this.options.onUpdate?.(params.sessionId, update)
    } catch (error) {
      this.options.debug?.("listener-error", String(error))
    }
    for (const listener of this.listeners.get(params.sessionId) ?? []) {
      try {
        listener(update)
      } catch (error) {
        this.options.debug?.("listener-error", String(error))
      }
    }
  }

  private handleRequest(id: number | string, method: string, params: unknown) {
    if (method === "session/request_permission") {
      const request = params as PermissionRequest
      const fallback = this.options.permission === "deny" ? "deny" : "allow"
      // Vibe reads a nested `outcome` object; a flat `{outcome, optionId}` is ignored and the call hangs.
      const answer = (outcome: PermissionOutcome) => this.write({ jsonrpc: "2.0", id, result: { outcome } })
      const handler = this.options.onPermission?.(request)
      if (handler) {
        this.runHandler(
          handler,
          answer,
          () => answer(choosePermission(request, fallback, false, this.options.cwd)),
        )
      } else {
        answer(choosePermission(request, fallback, false, this.options.cwd))
      }
      return
    }
    if (method === "elicitation/create" && this.options.onElicitation) {
      const request = params as ElicitationCreateRequest
      this.runInbound(
        request.sessionId,
        (signal) => this.options.onElicitation!(request, signal),
        (result) => this.write({ jsonrpc: "2.0", id, result: result as JsonObject }),
        (error) => this.writeRpcError(id, error),
      )
      return
    }
    if (
      (method === "fs/read_text_file" ||
        method === "fs/write_text_file" ||
        method === "terminal/create" ||
        method === "terminal/output" ||
        method === "terminal/wait_for_exit" ||
        method === "terminal/kill" ||
        method === "terminal/release") &&
      this.options.onClientTool
    ) {
      const sessionId = (params as { sessionId?: string } | undefined)?.sessionId
      this.runInbound(
        sessionId,
        (signal) => this.options.onClientTool!(method, params, signal),
        (result) => this.write({ jsonrpc: "2.0", id, result: (result ?? {}) as JsonObject }),
        (error) => this.writeRpcError(id, error),
      )
      return
    }
    // The agent may ask for the config options a session runs with; answer from the recorded setup.
    if (method === "session/options") {
      const sessionId = (params as { sessionId?: string } | undefined)?.sessionId
      const recorded = sessionId ? this.sessionOptions(sessionId) : undefined
      this.write({ jsonrpc: "2.0", id, result: (recorded ?? {}) as JsonObject })
      return
    }
    // vibe-acp never needs client-side fs/terminal when those capabilities are not advertised.
    this.write({ jsonrpc: "2.0", id, error: { code: -32601, message: `Method not found: ${method}` } })
  }

  private writeRpcError(id: number | string, cause: unknown) {
    const error = asError(cause)
    const code = error instanceof AcpRpcError ? error.code : -32603
    this.write({ jsonrpc: "2.0", id, error: { code, message: error.message } })
  }

  /** Runs an Effect handler from a Node callback without blocking stdout parsing. */
  private runHandler<A>(
    handler: Effect.Effect<A, unknown>,
    onSuccess: (value: A) => void,
    onError: (error: unknown) => void,
  ) {
    Effect.runCallback(handler, {
      onExit: (exit) => {
        if (Exit.isSuccess(exit)) onSuccess(exit.value)
        else onError(Cause.squash(exit.cause))
      },
    })
  }

  private runInbound<A>(
    sessionId: string | undefined,
    fn: (signal: AbortSignal) => Effect.Effect<A, unknown>,
    onSuccess: (value: A) => void,
    onError: (error: unknown) => void,
  ) {
    const key = sessionId ?? "__global__"
    const controller = new AbortController()
    let set = this.inboundControllers.get(key)
    if (!set) {
      set = new Set()
      this.inboundControllers.set(key, set)
    }
    set.add(controller)
    const cleanup = () => {
      set.delete(controller)
      if (set.size === 0 && this.inboundControllers.get(key) === set) this.inboundControllers.delete(key)
    }
    const interrupt = Effect.runCallback(fn(controller.signal), {
      onExit: (exit) => {
        cleanup()
        if (Exit.isSuccess(exit)) onSuccess(exit.value)
        else onError(Cause.squash(exit.cause))
      },
    })
    controller.signal.addEventListener("abort", () => interrupt(), { once: true })
  }

  private abortInbound(sessionId?: string) {
    if (sessionId !== undefined) {
      const set = this.inboundControllers.get(sessionId)
      if (!set) return
      for (const controller of [...set]) controller.abort()
      return
    }
    for (const set of this.inboundControllers.values()) {
      for (const controller of [...set]) controller.abort()
    }
  }

  private rejectAll(error: Error) {
    this.serverInfo = undefined
    this.abortInbound()
    const pending = [...this.pending.values()]
    this.pending.clear()
    for (const item of pending) item.reject(error)
  }

  private killProcessTree(child: ChildProcess) {
    if (this.closed) return
    child.kill()
    if (process.platform === "win32" && child.pid) {
      spawn("taskkill", ["/PID", String(child.pid), "/T", "/F"], { stdio: "ignore", windowsHide: true })
    }
  }
}

function requiredPermissions(options: PermissionOption[]): Record<string, unknown>[] {
  return options.flatMap((option) => {
    const required = option._meta?.required_permissions
    if (!Array.isArray(required)) return []
    return required.filter(
      (permission): permission is Record<string, unknown> => permission !== null && typeof permission === "object",
    )
  })
}

function pathOutsideWorkspace(candidate: string, cwd: string): boolean {
  const api = win32.isAbsolute(cwd) ? win32 : posix
  const resolvedCwd = api.resolve(cwd)
  const relative = api.relative(resolvedCwd, api.resolve(resolvedCwd, candidate))
  return relative === ".." || relative.startsWith(`..${api.sep}`) || api.isAbsolute(relative)
}

function commandOutsideWorkspace(command: string, cwd: string): boolean {
  const patterns = [
    /(^|[\s"'`=<> (])(\/[^\s"'`=<>|;&)]+)/g,
    /(^|[\s"'`=<> (])([A-Za-z]:[\\/][^\s"'`=<>|;&)]+|\\\\[^\s"'`=<>|;&)]+)/g,
    /(^|[\s"'`=<> (])((?:\.{1,2}[\\/])+[^\s"'`=<>|;&)]*)/g,
  ]
  for (const pattern of patterns) {
    for (const match of command.matchAll(pattern)) {
      const candidate = match[2]
      if (candidate && pathOutsideWorkspace(candidate, cwd)) return true
    }
  }
  return false
}

/**
 * Picks the permission outcome. Exported for tests.
 * Approval is deliberately one-time: permanent grants write standing approval into the user's Vibe
 * config, which a plugin that auto-answers every request must never select. Outside-workspace grants
 * also fail closed unless the interactive `ask` path explicitly opts in after OpenCode approves the request.
 */
export function choosePermission(
  request: PermissionRequest,
  mode: "allow" | "deny",
  allowOutsideWorkspace = false,
  workspaceCwd?: string,
): PermissionOutcome {
  const options = request.options ?? []
  const find = (...kinds: string[]): PermissionOption | undefined => {
    for (const kind of kinds) {
      const match = options.find((option) => option.kind === kind)
      if (match) return match
    }
    return undefined
  }
  const findAllow = () =>
    options.find((option) => option.optionId === "allow_once") ??
    find("allow_once") ??
    options.find((option) => option.kind === "allow_always" && !option.optionId.includes("permanent"))
  const outsideOption = options.find((option) => option.optionId === "allow_once_outside_workspace")
  const required = requiredPermissions(options)
  // Vibe 3.2.9 can describe an outside path on the session/permanent options while the actual
  // one-time choice remains plain `allow_once`. The metadata describes the whole request.
  const outsideMetadata = required.some((permission) => permission.scope === "outside_directory")
  const commands = required.flatMap((permission) =>
    permission.scope === "command_pattern" && typeof permission.invocation_pattern === "string"
      ? [permission.invocation_pattern]
      : [],
  )
  const rawInput = request.toolCall?.rawInput
  if (rawInput !== null && typeof rawInput === "object") {
    const command = (rawInput as Record<string, unknown>).command
    if (typeof command === "string") commands.push(command)
  }
  // Shell writes can arrive as a command pattern before Vibe emits a separate outside_directory
  // request. Check their paths against this client's workspace instead of auto-approving the write.
  const outsideCommand =
    workspaceCwd !== undefined && commands.some((command) => commandOutsideWorkspace(command, workspaceCwd))
  if (mode === "allow" && (outsideOption || outsideMetadata || outsideCommand)) {
    if (!allowOutsideWorkspace) return { outcome: "cancelled" }
    const choice =
      outsideOption ??
      options.find((option) => option.optionId === "allow_once") ??
      options.find((option) => option.kind === "allow_once")
    return choice ? { outcome: "selected", optionId: choice.optionId } : { outcome: "cancelled" }
  }
  const choice = mode === "allow" ? findAllow() : find("reject_once")
  if (!choice) return { outcome: "cancelled" }
  return { outcome: "selected", optionId: choice.optionId }
}
