import type { Plugin } from "@opencode/plugin/effect"
import { Effect, type Scope } from "effect"
import type { AcpClient } from "../acp/client"
import { PROVIDER_ID, PROVIDER_NAME } from "../models"

type Ctx = Plugin.Context

export interface AuthIntegrationHandle {
  dispose: () => Promise<void>
  reportAuthRequired: (message?: string) => Promise<void>
  clearStatus: () => Promise<void>
}

interface DelegatedStartMeta {
  attemptId?: string
  signInUrl?: string
  expiresAt?: string
}

const METHOD_BROWSER_ID = "vibe-browser"

const noopHandle: AuthIntegrationHandle = {
  dispose: async () => {},
  reportAuthRequired: async () => {},
  clearStatus: async () => {},
}

/**
 * Registers the `vibe` integration (browser OAuth, `vibe --setup` command, `MISTRAL_API_KEY` env) through
 * `ctx.integration.transform`. Returns an Effect so the registration is owned by the plugin scope; the
 * connection status helpers stay plain async closures because they run later, at request time.
 */
export function registerAuthIntegration(deps: {
  ctx: Ctx
  client: AcpClient
  onAuthenticated?: () => Promise<void>
  debug?: (message: string, data?: unknown) => void
}): Effect.Effect<AuthIntegrationHandle, unknown, Scope.Scope> {
  const { ctx, client, onAuthenticated, debug } = deps
  const integration = ctx.integration
  if (!integration?.transform) return Effect.succeed(noopHandle)

  return Effect.gen(function* () {
    const connection = integration.connection
    const activeConnection = () =>
      connection?.active?.(PROVIDER_ID).pipe(Effect.catchCause(() => Effect.succeed(undefined)))

    const clearStatus = async () => {
      try {
        const activeEffect = activeConnection()
        const active = activeEffect ? await Effect.runPromise(activeEffect) : undefined
        if (!active) return
        const status = connection?.status?.({ integrationID: PROVIDER_ID, connection: active, status: undefined })
        if (status) await Effect.runPromise(status)
      } catch (error) {
        debug?.("clear integration status failed", String(error))
      }
    }

    const reportAuthRequired = async (message = "Mistral Vibe sign-in required. Re-authenticate via /connect or `vibe --setup`.") => {
      try {
        const activeEffect = activeConnection()
        const active = activeEffect ? await Effect.runPromise(activeEffect) : undefined
        if (!active) return
        const status = connection?.status?.({
          integrationID: PROVIDER_ID,
          connection: active,
          status: { status: "needs_auth", message },
        })
        if (status) await Effect.runPromise(status)
      } catch (error) {
        debug?.("report integration status failed", String(error))
      }
    }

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
          Effect.promise(async () => {
            const started = await client.request<{ _meta?: { "browser-auth-delegated"?: DelegatedStartMeta } }>("authenticate", {
              methodId: "browser-auth-delegated",
              action: "start",
            })
            const meta = started?._meta?.["browser-auth-delegated"]
            if (!meta?.attemptId || !meta?.signInUrl) {
              throw new Error("vibe-acp did not return browser-auth-delegated metadata; upgrade vibe-acp or run `vibe --setup`")
            }
            const attemptId = meta.attemptId
            const expiresAt = meta.expiresAt ? Date.parse(meta.expiresAt) : undefined
            const callback = Effect.promise(async () => {
              await client.request("authenticate", {
                methodId: "browser-auth-delegated",
                action: "complete",
                attemptId,
              })
              await clearStatus()
              await onAuthenticated?.().catch((error) => debug?.("post-auth refresh failed", String(error)))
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
          Effect.promise(async () => {
            await client.logout()
            await clearStatus()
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
      Effect.catchCause((error) => {
        debug?.("integration transform failed; continuing without auth integration", String(error))
        return Effect.succeed(undefined)
      }),
    )

    return {
      dispose: async () => {
        if (registration) await Effect.runPromise(registration.dispose)
      },
      reportAuthRequired,
      clearStatus,
    } satisfies AuthIntegrationHandle
  })
}
