import type { Plugin } from "@opencode/plugin/effect"
import { Cause, Effect, type Scope } from "effect"
import type { AcpClient } from "../acp/client"
import { PROVIDER_ID, PROVIDER_NAME } from "../models"

type Ctx = Plugin.Context

export interface AuthIntegrationHandle {
  dispose: () => Effect.Effect<void>
  reportAuthRequired: (message?: string) => Effect.Effect<void>
  clearStatus: () => Effect.Effect<void>
}

interface DelegatedStartMeta {
  attemptId?: string
  signInUrl?: string
  expiresAt?: string
}

const METHOD_BROWSER_ID = "vibe-browser"

const noopHandle: AuthIntegrationHandle = {
  dispose: () => Effect.void,
  reportAuthRequired: () => Effect.void,
  clearStatus: () => Effect.void,
}

/**
 * Registers the `vibe` integration (browser OAuth, `vibe --setup` command, `MISTRAL_API_KEY` env) through
 * `ctx.integration.transform`. Returns an Effect so the registration is owned by the plugin scope; the
 * connection status helpers are Effects too — they run later, at request time, yielded by the caller.
 */
export function registerAuthIntegration(deps: {
  ctx: Ctx
  client: AcpClient
  onAuthenticated?: () => Effect.Effect<void, unknown>
  debug?: (message: string, data?: unknown) => void
}): Effect.Effect<AuthIntegrationHandle, unknown, Scope.Scope> {
  const { ctx, client, onAuthenticated, debug } = deps
  const integration = ctx.integration
  if (!integration?.transform) return Effect.succeed(noopHandle)

  return Effect.gen(function* () {
    const connection = integration.connection
    const activeConnection = () =>
      connection?.active?.(PROVIDER_ID).pipe(Effect.catchCause(() => Effect.succeed(undefined)))

    const clearStatus = (): Effect.Effect<void> =>
      Effect.gen(function* () {
        const activeEffect = activeConnection()
        const active = activeEffect ? yield* activeEffect : undefined
        if (!active) return
        const status = connection?.status?.({ integrationID: PROVIDER_ID, connection: active, status: undefined })
        if (status) yield* status
      }).pipe(
        Effect.catchCause((cause) =>
          Effect.sync(() => debug?.("clear integration status failed", String(Cause.squash(cause)))),
        ),
      )

    const reportAuthRequired = (
      message = "Mistral Vibe sign-in required. Re-authenticate via /connect or `vibe --setup`.",
    ): Effect.Effect<void> =>
      Effect.gen(function* () {
        const activeEffect = activeConnection()
        const active = activeEffect ? yield* activeEffect : undefined
        if (!active) return
        const status = connection?.status?.({
          integrationID: PROVIDER_ID,
          connection: active,
          status: { status: "needs_auth", message },
        })
        if (status) yield* status
      }).pipe(
        Effect.catchCause((cause) =>
          Effect.sync(() => debug?.("report integration status failed", String(Cause.squash(cause)))),
        ),
      )

    const registration = yield* integration.transform((editor) => {
      editor.update?.(PROVIDER_ID, (item) => {
        item.name = PROVIDER_NAME
      })
      editor.method.update({
        integrationID: PROVIDER_ID,
        method: {
          id: METHOD_BROWSER_ID,
          type: "oauth",
          label: "Sign in to Mistral Vibe (Browser)",
        },
        // The effect editor types `authorize`/`revoke` as returning `Effect`; the host runs that
        // Effect when the user picks the method (the fake host in test/support mirrors this by
        // running returned Effects with `Effect.runPromise`).
        authorize: () =>
          Effect.gen(function* () {
            const started = yield* client.request<{ _meta?: { "browser-auth-delegated"?: DelegatedStartMeta } }>(
              "authenticate",
              {
                methodId: "browser-auth-delegated",
                action: "start",
              },
            )
            const meta = started?._meta?.["browser-auth-delegated"]
            if (!meta?.attemptId || !meta?.signInUrl) {
              return yield* Effect.fail(
                new Error(
                  "vibe-acp did not return browser-auth-delegated metadata; upgrade vibe-acp or run `vibe --setup`",
                ),
              )
            }
            const attemptId = meta.attemptId
            const expiresAt = meta.expiresAt ? Date.parse(meta.expiresAt) : undefined
            const callback = Effect.gen(function* () {
              yield* client.request("authenticate", {
                methodId: "browser-auth-delegated",
                action: "complete",
                attemptId,
              })
              yield* clearStatus()
              if (onAuthenticated) {
                yield* onAuthenticated().pipe(
                  Effect.catchCause((cause) =>
                    Effect.sync(() => debug?.("post-auth refresh failed", String(Cause.squash(cause)))),
                  ),
                )
              }
              return {
                type: "oauth" as const,
                methodID: METHOD_BROWSER_ID as never,
                refresh: "vibe-managed",
                access: "vibe-managed",
                expires: Math.floor(Date.now() / 1000) + 365 * 24 * 3600,
              }
            })

            return {
              url: meta.signInUrl,
              instructions: "Complete Mistral Vibe sign-in in your browser.",
              ...(expiresAt && Number.isFinite(expiresAt) ? { expiresAt } : {}),
              mode: "auto" as const,
              callback,
            }
          }),
        revoke: () =>
          Effect.gen(function* () {
            yield* client.logout()
            yield* clearStatus()
          }),
      })

      editor.method.update({
        integrationID: PROVIDER_ID,
        method: {
          id: "vibe-setup",
          type: "command",
          label: "Run Mistral Vibe CLI setup",
          command: ["vibe", "--setup"],
        },
      })

      editor.method.update({
        integrationID: PROVIDER_ID,
        method: {
          type: "env",
          names: ["MISTRAL_API_KEY"],
        },
      })
    }).pipe(
      Effect.catchCause((cause) => {
        debug?.("integration transform failed; continuing without auth integration", String(Cause.squash(cause)))
        return Effect.succeed(undefined)
      }),
    )

    return {
      dispose: () => (registration ? registration.dispose : Effect.void),
      reportAuthRequired,
      clearStatus,
    } satisfies AuthIntegrationHandle
  })
}
