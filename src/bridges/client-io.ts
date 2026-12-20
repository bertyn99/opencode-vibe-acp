import { spawn, type ChildProcess } from "node:child_process"
import { mkdir, readFile, rename, rm, writeFile } from "node:fs/promises"
import { dirname, join } from "node:path"
import { Deferred, Effect } from "effect"
import {
  AcpRpcError,
  asError,
  type FsReadTextFileRequest,
  type FsWriteTextFileRequest,
  type TerminalCreateRequest,
  type TerminalIdRequest,
} from "../acp/types"

const DEFAULT_OUTPUT_BYTE_LIMIT = 256 * 1024

interface ManagedTerminal {
  id: string
  sessionId: string
  child: ChildProcess
  chunks: Buffer[]
  totalBytes: number
  limitBytes: number
  truncated: boolean
  exited: boolean
  exitCode: number | null
  signal: string | null
  exitDeferred: Deferred.Deferred<{ exitCode: number | null; signal: string | null }>
}

export interface ClientIoOptions {
  fs?: boolean
  terminal?: boolean
  defaultCwd: string
  debug?: (message: string, data?: unknown) => void
}

/**
 * Opt-in handler for ACP client-delegated tools (`fs/read_text_file`, `fs/write_text_file`, `terminal/*`).
 * Disabled by default so `vibe-acp` uses its built-in shell safety policy.
 */
export class ClientIoBridge {
  private terminals = new Map<string, ManagedTerminal>()

  constructor(private readonly options: ClientIoOptions) {}

  handle(method: string, params: unknown, signal: AbortSignal): Effect.Effect<unknown, Error> {
    if (method === "fs/read_text_file" && this.options.fs) {
      return this.readTextFile(params as FsReadTextFileRequest)
    }
    if (method === "fs/write_text_file" && this.options.fs) {
      return this.writeTextFile(params as FsWriteTextFileRequest)
    }
    if (this.options.terminal) {
      switch (method) {
        case "terminal/create":
          return this.createTerminal(params as TerminalCreateRequest)
        case "terminal/output":
          return this.terminalOutput(params as TerminalIdRequest)
        case "terminal/wait_for_exit":
          return this.waitForExit(params as TerminalIdRequest, signal)
        case "terminal/kill":
          return this.killTerminal(params as TerminalIdRequest)
        case "terminal/release":
          return this.releaseTerminal(params as TerminalIdRequest)
      }
    }
    return Effect.fail(new AcpRpcError(-32601, `Method not found: ${method}`))
  }

  disposeSession(sessionId: string) {
    for (const [id, term] of this.terminals) {
      if (term.sessionId === sessionId) {
        this.terminate(term)
        this.terminals.delete(id)
      }
    }
  }

  dispose() {
    for (const term of this.terminals.values()) this.terminate(term)
    this.terminals.clear()
  }

  private readTextFile(req: FsReadTextFileRequest): Effect.Effect<{ content: string }, Error> {
    return Effect.gen(function* () {
      const raw = yield* Effect.tryPromise({
        try: () => readFile(req.path, "utf8"),
        catch: asError,
      })
      if (req.line === undefined && req.limit === undefined) {
        return { content: raw }
      }
      const lines = raw.split(/\r?\n/)
      const start = Math.max(0, (req.line ?? 1) - 1)
      const end = req.limit !== undefined ? start + Math.max(0, req.limit) : lines.length
      return { content: lines.slice(start, end).join("\n") }
    })
  }

  private writeTextFile(req: FsWriteTextFileRequest): Effect.Effect<{}, Error> {
    return Effect.gen(function* () {
      const dir = dirname(req.path)
      yield* Effect.tryPromise({
        try: () => mkdir(dir, { recursive: true }),
        catch: asError,
      })
      const tmp = join(dir, `.opencode-vibe-tmp-${crypto.randomUUID()}`)
      yield* Effect.tryPromise({
        try: async () => {
          await writeFile(tmp, req.content, "utf8")
          await rename(tmp, req.path)
        },
        catch: asError,
      }).pipe(
        Effect.catch((error: Error) =>
          Effect.gen(function* () {
            yield* Effect.tryPromise({
              try: () => rm(tmp, { force: true }),
              catch: asError,
            }).pipe(Effect.catch((_: Error) => Effect.void))
            return yield* Effect.fail(error)
          }),
        ),
      )
      return {}
    })
  }

  private createTerminal(req: TerminalCreateRequest): Effect.Effect<{ terminalId: string }, Error> {
    return Effect.gen({ self: this }, function* () {
      const terminalId = crypto.randomUUID()
      const env: NodeJS.ProcessEnv = { ...process.env }
      for (const entry of req.env ?? []) env[entry.name] = entry.value

      const child = yield* Effect.try({
        try: () =>
          spawn(req.command, req.args ?? [], {
            cwd: req.cwd ?? this.options.defaultCwd,
            env,
            stdio: ["ignore", "pipe", "pipe"],
            detached: process.platform !== "win32",
            windowsHide: true,
          }),
        catch: asError,
      })

      const limitBytes = req.outputByteLimit && req.outputByteLimit > 0 ? req.outputByteLimit : DEFAULT_OUTPUT_BYTE_LIMIT
      const term: ManagedTerminal = {
        id: terminalId,
        sessionId: req.sessionId,
        child,
        chunks: [],
        totalBytes: 0,
        limitBytes,
        truncated: false,
        exited: false,
        exitCode: null,
        signal: null,
        exitDeferred: Deferred.makeUnsafe(),
      }

      const pushChunk = (data: Buffer) => {
        if (data.length === 0) return
        term.chunks.push(data)
        term.totalBytes += data.length
        while (term.totalBytes > term.limitBytes && term.chunks.length > 0) {
          term.truncated = true
          const overflow = term.totalBytes - term.limitBytes
          const head = term.chunks[0]!
          if (head.length <= overflow) {
            term.chunks.shift()
            term.totalBytes -= head.length
          } else {
            term.chunks[0] = head.subarray(overflow)
            term.totalBytes -= overflow
          }
        }
      }

      child.stdout?.on("data", (chunk: Buffer) => pushChunk(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk)))
      child.stderr?.on("data", (chunk: Buffer) => pushChunk(Buffer.isBuffer(chunk) ? chunk : Buffer.from(chunk)))

      child.once("error", (error) => {
        this.options.debug?.("delegated terminal error", { terminalId, error: String(error) })
        term.exited = true
        term.exitCode = 1
        Deferred.doneUnsafe(term.exitDeferred, Effect.succeed({ exitCode: 1, signal: null }))
      })
      child.once("exit", (code, sig) => {
        term.exited = true
        term.exitCode = code
        term.signal = sig
        Deferred.doneUnsafe(term.exitDeferred, Effect.succeed({ exitCode: code, signal: sig }))
      })

      this.terminals.set(terminalId, term)
      return { terminalId }
    })
  }

  private getTerminal(req: TerminalIdRequest): Effect.Effect<ManagedTerminal, AcpRpcError> {
    const term = this.terminals.get(req.terminalId)
    if (!term || term.sessionId !== req.sessionId) {
      return Effect.fail(new AcpRpcError(-32602, `Unknown terminal: ${req.terminalId}`))
    }
    return Effect.succeed(term)
  }

  private terminalOutput(
    req: TerminalIdRequest,
  ): Effect.Effect<
    { output: string; truncated: boolean; exitStatus?: { exitCode: number | null; signal: string | null } },
    AcpRpcError
  > {
    return Effect.gen({ self: this }, function* () {
      const term = yield* this.getTerminal(req)
      return {
        output: Buffer.concat(term.chunks).toString("utf8"),
        truncated: term.truncated,
        ...(term.exited ? { exitStatus: { exitCode: term.exitCode, signal: term.signal } } : {}),
      }
    })
  }

  private waitForExit(
    req: TerminalIdRequest,
    signal: AbortSignal,
  ): Effect.Effect<{ exitCode: number | null; signal: string | null }, Error> {
    return Effect.gen({ self: this }, function* () {
      const term = yield* this.getTerminal(req)
      if (term.exited) return { exitCode: term.exitCode, signal: term.signal }
      if (signal.aborted) return yield* Effect.fail(new AcpRpcError(-32800, "Terminal wait aborted"))
      return yield* Deferred.await(term.exitDeferred).pipe(
        Effect.raceFirst(
          Effect.callback<never, AcpRpcError>((resume) => {
            const onAbort = () => resume(Effect.fail(new AcpRpcError(-32800, "Terminal wait aborted")))
            signal.addEventListener("abort", onAbort, { once: true })
            return Effect.sync(() => signal.removeEventListener("abort", onAbort))
          }),
        ),
      )
    })
  }

  private killTerminal(req: TerminalIdRequest): Effect.Effect<{}, AcpRpcError> {
    return Effect.gen({ self: this }, function* () {
      const term = yield* this.getTerminal(req)
      this.terminate(term)
      return {}
    })
  }

  private releaseTerminal(req: TerminalIdRequest): Effect.Effect<{}, AcpRpcError> {
    return Effect.gen({ self: this }, function* () {
      const term = yield* this.getTerminal(req)
      this.terminate(term)
      this.terminals.delete(req.terminalId)
      return {}
    })
  }

  private terminate(term: ManagedTerminal) {
    if (term.exited) return
    const sendSignal = (sig: NodeJS.Signals) => {
      if (process.platform !== "win32" && term.child.pid) {
        try {
          process.kill(-term.child.pid, sig)
          return
        } catch {}
      }
      term.child.kill(sig)
    }
    try {
      sendSignal("SIGTERM")
      const timer = setTimeout(() => {
        if (!term.exited) {
          try {
            sendSignal("SIGKILL")
          } catch {}
        }
      }, 1500)
      timer.unref?.()
    } catch {}
  }
}
