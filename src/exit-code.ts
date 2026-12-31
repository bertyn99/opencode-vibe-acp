export interface ExitCodeFields {
  exitCode?: number
  exit_code?: number
  returncode?: number
}

const record = (value: unknown): Record<string, unknown> | undefined =>
  value && typeof value === "object" && !Array.isArray(value) ? (value as Record<string, unknown>) : undefined

const field = (value: unknown): number | undefined => {
  const input = record(value)
  if (!input) return undefined
  for (const key of ["exitCode", "exit_code", "returncode"] as const) {
    const candidate = input[key]
    if (typeof candidate === "number" && Number.isFinite(candidate)) return candidate
  }
  return undefined
}

/** Reads the canonical exitCode and Vibe's exit_code / returncode spellings from nested records. */
export function exitCodeFrom(...values: unknown[]): number | undefined {
  for (const value of values) {
    if (typeof value === "number" && Number.isFinite(value)) return value
    const candidate = field(value)
    if (candidate !== undefined) return candidate
  }
  return undefined
}

/** Vibe currently nests CapturedShellResult under structured_content; older and fake transports use top-level fields. */
export function rawOutputExitCode(raw: unknown): number | undefined {
  const output = record(raw)
  return exitCodeFrom(output, output?.structured_content, output?.structuredContent)
}

/** Reads the metadata OpenCode echoes on an AI SDK tool-result part. */
export function providerOptionsExitCode(options: unknown): number | undefined {
  return exitCodeFrom(record(options)?.vibe)
}

/** Reads the provider native metadata persisted on an OpenCode assistant tool part. */
export function hostPartExitCode(data: unknown): number | undefined {
  const part = record(data)
  const native = record(part?.native)
  const state = record(part?.state)
  return exitCodeFrom(native, native?.vibe, state?.metadata)
}
