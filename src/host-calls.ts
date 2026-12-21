import { Predicate } from "effect"

export const HOST_CALL_PREFIX = "vibe-host-"

export interface HostCall {
  readonly id: string
  readonly tool: string
  readonly input: unknown
}

export function hostCallId(generation: string, sequence: number): string {
  return `${HOST_CALL_PREFIX}${generation}-${sequence}`
}

export const isHostCallId = (value: unknown): value is string =>
  Predicate.isString(value) && value.startsWith(HOST_CALL_PREFIX)
