import { Form } from "@opencode/schema/form"
import { Cause, Effect } from "effect"
import type { ElicitationCreateRequest, ElicitationProperty, ElicitationResponse } from "../acp/types"

export interface ElicitationHost {
  form: {
    create(input: {
      sessionID: string
      id?: Form.ID
      title: string
      metadata?: Record<string, string>
      fields: readonly [Form.Field, ...Form.Field[]]
    }): Effect.Effect<unknown, unknown>
    cancel(input: { sessionID: string; formID: Form.ID; message?: string }): Effect.Effect<void, unknown>
  }
}

interface PendingForm {
  sessionID: string
  formID: Form.ID
  schema: Record<string, ElicitationProperty>
  required: Set<string>
  resolve: (response: ElicitationResponse) => void
  settled: boolean
}

/**
 * Translates `vibe-acp` `elicitation/create` requests (`ask_user_question`) into OpenCode native
 * `ctx.session.form` prompts and resolves them when `form.replied` / `form.cancelled` events arrive.
 *
 * `metadata.kind: "question"` is the tag OpenCode puts on its own question forms; form metadata decodes
 * against the closed union `"question" | "websearch.provider"`. A client that cannot show a form cancels
 * it, and the "continue without an answer" message that keeps the agent going is only sent when the kind
 * is `"question"` — so the tag is what turns an unanswerable form into a recoverable turn instead of a
 * failed one. Field keys are free-form (replies come back keyed by field key), so the requested-schema
 * property names are used directly as keys.
 */
export class ElicitationBridge {
  private pending = new Map<string, PendingForm>()

  constructor(
    private readonly host: ElicitationHost,
    private readonly opencodeSessionFor: (acpSessionId: string) => string | undefined,
    private readonly debug?: (message: string, data?: unknown) => void,
  ) {}

  handle(request: ElicitationCreateRequest, signal: AbortSignal): Effect.Effect<ElicitationResponse, Error> {
    if (signal.aborted) return Effect.succeed({ action: "cancel" })
    if (request.mode !== "form") {
      // url elicitation is not advertised yet (acp-audit A2); decline cleanly if an agent sends it anyway.
      this.debug?.("elicitation ignored: unsupported mode", { mode: request.mode })
      return Effect.succeed({ action: "cancel" })
    }
    const sessionID = this.opencodeSessionFor(request.sessionId)
    if (!sessionID) {
      this.debug?.("elicitation ignored: unknown session", { acpSessionId: request.sessionId })
      return Effect.succeed({ action: "cancel" })
    }

    const properties = request.requestedSchema?.properties ?? {}
    const required = new Set(request.requestedSchema?.required ?? [])
    const fields = buildFormFields(properties, required)
    if (fields.length === 0) {
      this.debug?.("elicitation ignored: no renderable fields", {
        acpSessionId: request.sessionId,
        keys: Object.keys(properties),
      })
      return Effect.succeed({ action: "cancel" })
    }
    const nonEmptyFields = fields as [Form.Field, ...Form.Field[]]

    const formID = Form.ID.create()
    const title = request.requestedSchema?.description?.trim() || request.message || "Vibe question"
    this.debug?.("elicitation request", {
      acpSessionId: request.sessionId,
      sessionID,
      formID,
      fields: fields.map((field) => `${field.key}:${field.type}`),
    })

    return Effect.callback<ElicitationResponse, Error>((resume) => {
      const entry: PendingForm = {
        sessionID,
        formID,
        schema: properties,
        required,
        settled: false,
        resolve: (response) => {
          if (entry.settled) return
          entry.settled = true
          signal.removeEventListener("abort", onAbort)
          this.pending.delete(formID)
          resume(Effect.succeed(response))
        },
      }

      const onAbort = () => {
        this.debug?.("form aborted", { formID, sessionID })
        Effect.runFork(
          this.host.form.cancel({ sessionID, formID, message: "Cancelled by Vibe" }).pipe(
            Effect.catchCause(() => Effect.void),
          ),
        )
        entry.resolve({ action: "cancel" })
      }

      // Register BEFORE awaiting form.create so fast replies cannot race ahead of registration.
      this.pending.set(formID, entry)
      signal.addEventListener("abort", onAbort, { once: true })

      Effect.runFork(
        this.host.form
          .create({
            sessionID,
            id: formID,
            title,
            metadata: { kind: "question" },
            fields: nonEmptyFields,
          })
          .pipe(
            Effect.tap(() => Effect.sync(() => this.debug?.("form created", { formID, sessionID, title }))),
            Effect.catchCause((cause) =>
              Effect.sync(() => {
                this.debug?.("form.create failed", String(Cause.squash(cause)))
                entry.resolve({ action: "cancel" })
              }),
            ),
          ),
      )
    })
  }

  onFormReplied(data: { id?: string; answer?: Record<string, unknown> }) {
    if (!data.id) return
    const entry = this.pending.get(data.id)
    if (!entry) {
      this.debug?.("form.replied for unknown id", { formID: data.id, pending: [...this.pending.keys()] })
      return
    }
    const answer = data.answer ?? {}
    const content = validateAnswer(answer, entry.schema, entry.required)
    this.debug?.(content ? "form replied" : "form answer rejected", { formID: data.id, answer: Object.keys(answer) })
    entry.resolve(content ? { action: "accept", content } : { action: "cancel" })
  }

  onFormCancelled(data: { id?: string }) {
    if (!data.id) return
    const entry = this.pending.get(data.id)
    if (!entry) return
    entry.resolve({ action: "cancel" })
  }

  dispose() {
    for (const entry of [...this.pending.values()]) {
      Effect.runFork(
        this.host.form.cancel({ sessionID: entry.sessionID, formID: entry.formID, message: "Plugin disposed" }).pipe(
          Effect.catchCause(() => Effect.void),
        ),
      )
      entry.resolve({ action: "cancel" })
    }
  }
}

function buildFormFields(properties: Record<string, ElicitationProperty>, required: Set<string>): Form.Field[] {
  const fields: Form.Field[] = []
  for (const [key, prop] of Object.entries(properties)) {
    const isRequired = required.has(key)
    if (prop.type === "string") {
      fields.push({
        key,
        type: "string",
        title: prop.title ?? key,
        description: prop.description,
        required: isRequired,
        options: prop.oneOf?.map((option) => ({ value: option.const, label: option.title ?? option.const })),
        // Vibe omits JSON Schema enum validation specifically to allow free-text "Other" answers.
        custom: true,
      })
    } else if (prop.type === "array") {
      fields.push({
        key,
        type: "multiselect",
        title: prop.title ?? key,
        description: prop.description,
        required: isRequired,
        options: (prop.items?.anyOf ?? []).map((option) => ({ value: option.const, label: option.title ?? option.const })),
        minItems: isRequired ? 1 : undefined,
        custom: true,
      })
    }
  }
  return fields
}

/**
 * Decodes an OpenCode form answer (keyed by field key) back into the requested-schema shape Vibe
 * expects. Returns `undefined` when a required property is unanswered, which the caller reports as a
 * cancellation.
 */
function validateAnswer(
  answer: Record<string, unknown>,
  schema: Record<string, ElicitationProperty>,
  required: Set<string>,
): Record<string, string | string[]> | undefined {
  const content: Record<string, string | string[]> = {}
  for (const [key, prop] of Object.entries(schema)) {
    const raw = answer[key]
    if (prop.type === "string") {
      const value = typeof raw === "string" ? raw.trim() : ""
      if (!value) {
        if (required.has(key)) return undefined
        continue
      }
      content[key] = value
    } else if (prop.type === "array") {
      const list = Array.isArray(raw)
        ? raw.filter((item): item is string => typeof item === "string" && item.trim() !== "")
        : typeof raw === "string" && raw.trim() !== ""
          ? [raw.trim()]
          : []
      if (list.length === 0) {
        if (required.has(key)) return undefined
        continue
      }
      content[key] = list
    }
  }
  return content
}
