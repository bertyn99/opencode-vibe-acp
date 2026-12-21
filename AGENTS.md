# AGENTS.md

OpenCode v2 plugin that exposes Mistral Vibe models (`vibe/...`) through the official `vibe-acp` binary over ACP. Single TypeScript package (bun + vitest); no monorepo, no CI.

## Commands

Bun is the package manager and script runtime; tests run on vitest (use `bun run test`, not `bun test` — the latter invokes bun's own runner):

- `bun run test` — full suite (offline: tests use the scripted fake in `test/fake-agent.ts`, no real CLI needed)
- `bun run test test/convert.test.ts` — single file; `bun run test -t "name"` for a filter
- `bun run typecheck` — `tsrs --noEmit` (oxc-project's Rust port of the TS 7.1 checker, drop-in `tsc` replacement) over `src`, `test`, `scripts`; run alongside tests, they catch different things
- `bun run build` — tsdown (rolldown-powered, tsup successor) bundles JS, then `tsrs -p tsconfig.build.json` emits declarations. Both steps required; only `dist/` publishes (`main`/`types` point there)
- `bun run audit` — session-audit eval over the real OpenCode session DB (`scripts/session-audit.ts`, checks F1–F8; exits 1 on any failed check)
- `bun run audit:acp` — ACP v1 conformance eval over `src/` (`scripts/acp-audit.ts`, checks A1–A33; exits 1 while any check is not fully supported, `--allow-gaps` to report only). Pins live in `test/audit-findings.test.ts` / `test/acp-audit.test.ts` — flip a pin in the same change that implements a gap.

Live scripts hit the real Vibe subscription (cost tokens, need `vibe` signed in and `vibe-acp` on PATH) — not part of `bun run test`:

- `bun run smoke` — two real prompts through the model layer
- `bun run scripts/reload-live.ts` (optional `RELOAD_MODEL=...`) — plugin hot-reload behavior

## Architecture notes

- `server.ts` is the entry OpenCode resolves for a local plugin directory; keep it a bare re-export of `src/plugin.ts`.
- Model discovery probes `vibe-acp` by switching a scratch session through every model. The probe mutates `active_model` in Vibe's `config.toml`, so it must run against a temp mirror of `VIBE_HOME` (`mirrorProbeHome` in `src/plugin.ts`), never the real home.
- The hard-coded `DEFAULT_CATALOG` in `src/models.ts` mirrors what `vibe-acp` 3.1.3 ships; it is the fallback while probing runs. The discovered catalog is cached in the plugin store under the versioned key `catalog.v2` — bump the key if the shape changes.
- `src/sync/` implements session continuity: prompts are split into groups and hashed (key-order-independent canonical JSON in `sync/canonical.ts`), persisted as a `SessionRecord`, and `sync/decide.ts` picks fresh/resume/replace. A trailing `ANY_REPLY` marker means vibe took the turn but never finished it — such turns are never re-sent.
- Tests in `test/review.test.ts` are grouped by numbered constraints (C1–C3, M1–M7) from an independent review; the behavior each group pins is documented at the top of that file.

## Reference checkouts

`opencode.json` declares three OpenCode references. Their checkouts live under `~/.local/share/opencode/repos/github.com/` (layout per https://opencode.ai/docs/references/):

- `vibe` → `mistralai/mistral-vibe` at `~/.local/share/opencode/repos/github.com/mistralai/mistral-vibe` — the ACP server this plugin drives. Consult for exact Vibe-side tool schemas, the elicitation contract, and event shapes a bridge must match.
- `acp` → `agentclientprotocol/agent-client-protocol` at `~/.local/share/opencode/repos/github.com/agentclientprotocol/agent-client-protocol` — the ACP spec: JSON-RPC methods and session notifications (`session/update`, `elicitation/create`, permission requests) both sides of the bridge must speak.
- `opencode` → `sst/opencode` at `~/.local/share/opencode/repos/github.com/sst/opencode` — the host app this plugin loads into. Consult for the plugin API (`Plugin.define`, ctx hooks) and the session storage schema. Tracked on branch `dev`; the repo was renamed to `anomalyco/opencode` upstream (the `sst/opencode` remote still redirects).

Treat these checkouts as **read-only**: OpenCode refreshes them in the background (24-hour eligibility cycle) and a refresh resets local changes. Never edit files there — copy what you need into this repo or a scratchpad.

## Learning more about Effect

This repository uses the Effect TypeScript library (`effect` dependency; the plugin entry is an `@opencode/plugin/effect` `Plugin.define({ id, effect })`).

Before writing any Effect code, first read `node_modules/effect/AGENTS.md`
completely, and follow the links in the file when required.

If you need to learn more about particular Effect apis and concepts that the
guide doesn't cover, search through the source code in `node_modules/effect/src`.

Effect conventions used throughout `src/` (the whole codebase is Effect-native, not just the entry):

- Classes keep their mutable state; operations return `Effect.Effect<A, Error>`. Method bodies use
  `Effect.gen({ self: this }, function* () { ... })` (the 4.x thisArg form — `Effect.gen(this, fn)` does not exist)
  with `yield*` instead of `await`. Never `await` an Effect: it is not thenable and awaiting it silently
  yields the Effect object itself.
- Errors are `Schema.TaggedError` subclasses (`AcpRpcError`, `AcpClientError` in `src/acp/types.ts`) — real
  `Error` subclasses, so `instanceof` and `.message` keep working across boundaries. In pipe-form
  `Effect.catch((error) => ...)`, always annotate the parameter type or the error type infers as `unknown`.
  Use `Effect.catchCause` + `Cause.squash` when the old code caught everything including sync throws.
- Boundaries stay promise-based where a host contract imposes it (AI SDK `LanguageModelV3`, vitest tests,
  `runEffectPlugin`): cross with `Effect.runPromise` (tests use `runEffect`/`runExit` from `test/helpers.ts`).
  Fire-and-forget work uses `Effect.runFork`; Node stdio/child-process callbacks are adapted with
  `Effect.callback` / `Effect.runCallback`; manually-resolved promises become `Deferred`.
- `effect` and `@opencode/plugin` are provided by the OpenCode host at runtime: keep them external
  (dev/peer dependencies), never bundle them into `dist/`.

## Conventions

- tsconfig uses `noUncheckedIndexedAccess` and `verbatimModuleSyntax`: index access needs non-null assertions, and type-only imports must use `import type`.
- No linter is configured; strict typecheck plus tests are the verification bar.
- README.md's "Known limitations" are real product behavior (e.g. session mode repair after model switch), not bugs to fix.
