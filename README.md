# @yggdraz/opencode-vibe-acp

An [OpenCode](https://opencode.ai) plugin that adds **Mistral Vibe** as a model provider (`vibe/...`) by the official
**`vibe-acp`** binary over the [Agent Client Protocol](https://agentclientprotocol.com). OpenCode **v2** only.

Published on npm as [`@yggdraz/opencode-vibe-acp`](https://www.npmjs.com/package/@yggdraz/opencode-vibe-acp).

- Models and thinking levels are discovered live from `vibe-acp` — no hard-coded model list to maintain
- Context limits come from Vibe's own catalogue cache, so OpenCode shows the same numbers the Vibe CLI does
- Models your Vibe hides are hidden in OpenCode's picker too
- Vibe's plan updates appear as OpenCode's todo list
- MCP servers configured in OpenCode are forwarded to Vibe; file attachments go through as ACP resource blocks
- OpenCode sessions, renames, forks and deletions stay in sync with Vibe

## ToS

This plugin only runs the official `vibe-acp` binary that you installed and logged into yourself. It **doesn't**
emulate or call any Mistral HTTP APIs.

Other plugins emulate API calls, so they will eventually get banned. This plugin avoids that risk.

## Install

1. Install the Mistral Vibe CLI and sign in once (`vibe`). `vibe-acp` is resolved from the `command` option, then the `VIBE_ACP_BIN` env var, then `~/.local/bin/vibe-acp` (the `uv tool` location) when it exists, then `PATH`
2. Add the plugin to `opencode.json`

```json
{
  // ...
  "plugins": ["@yggdraz/opencode-vibe-acp"]
  // ...
}
```

### Options

Options go under the plugin entry in `opencode.jsonc` (`{ "package": "@yggdraz/opencode-vibe-acp", "options": { ... } }`).

| Option       | Type                            | Default | Meaning                                                                                                                             |
| ------------ | ------------------------------- | ------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `permission` | `"allow"` / `"deny"` / `"ask"`  | `allow` | How to answer Vibe's permission requests. **`allow` answers each with a one-time approval** (`allow_once`) and never writes standing approval into your Vibe config; `deny` rejects; `ask` routes each request through OpenCode's own permission prompt |
| `command`    | `string`                        | auto    | `vibe-acp` executable to spawn. Default resolution: `VIBE_ACP_BIN` env var, then `~/.local/bin/vibe-acp` if present, then `vibe-acp` on `PATH` |
| `mode`       | `string`                        | unset   | Default Vibe session mode applied on new and resumed conversations (`ask`, `accept-edits`, `smart-approve`, `auto-approve`)          |
| `titleModel` | `string`                        | unset   | Route title generation to this Vibe model id instead of the active chat model                                                        |
| `probeHome`  | `string`                        | unset   | Vibe home directory used by the model-discovery probe only. By default the real `~/.vibe` is mirrored into a temp dir (volatile entries excluded), so probing never mutates your real config |
| `debug`      | `boolean`                       | `false` | Log ACP traffic, extension notifications and internal decisions to stderr (`[@yggdraz/opencode-vibe-acp] …`)                        |
| `elicitation` | `boolean`                      | `true`  | Bridge interactive `ask_user_question` prompts to OpenCode's native `session.form`; set `false` to opt out |
| `delegateSubagents` | `boolean`                  | `true`  | Route delegation through OpenCode's native `subagent` tool, preserving real, clickable child sessions; disables Vibe's own delegation while enabled; set `false` to opt out |
| `editPresentations` | `boolean`                    | `false` | Render completed Vibe edits with OpenCode's native diff view instead of a markdown result; marked calls never write the file a second time |

`allow` never auto-approves Vibe's `allow_once_outside_workspace` option. Allowing an outside-workspace operation
requires `permission: "ask"` and explicit approval through OpenCode; automatic modes fail closed.

`vibe-acp` takes no arguments; it is started in the project directory and inherits your existing Vibe sign-in. The
plugin never calls `authenticate`, because the CLI is already logged in.

MCP servers configured in OpenCode (`"mcp"` in `opencode.json`) are passed to `vibe-acp` in ACP wire format on
`session/new` and `session/resume` (supported since vibe-acp 3.2): remote servers as `{ type: "http", url, headers }`,
local stdio servers as `{ name, command, args, env }`. Disabled and OAuth servers are skipped.

Non-image file attachments are forwarded as ACP `resource` blocks (inlined text/base64) or `resource_link` (remote
URLs), which vibe-acp 3.2.2 accepts via `prompt_capabilities.embedded_context`. Images still go as image blocks.

Slash commands: `/vibe-logout` (ACP `logout`), `/vibe-status` (`_auth/status`), `/vibe-mode [mode]`
(`session/set_config_option`), `/vibe-usage` (`_account/read`), `/vibe-whoami` (`_identity/read` + `_account/read`),
`/vibe-reload` (`/reload` + catalog refresh), `/vibe-trust [trust|untrust]` (`_trust/*`; trust grants only the
current working directory), `/vibe-mcp [args]`, `/vibe-loops [list|create <interval> <prompt>|delete <id>|clear]`
(`_loops/*`; intervals use `30s`, `10m`, `2h`, or `1d` syntax), and `/vibe-loglevel [level|clear]` (`_logLevel/*`).
Log-level changes are process-local session overrides; the command never rewrites persistent Vibe config.
OpenCode session deletions, forks, renames, agent switches (`plan` -> `ask`), and reverts (`_rewind/to` with
`restoreFiles: false`) are forwarded to Vibe automatically. Interactive `ask_user_question` prompts (`elicitation/create`)
bridge to OpenCode's native `session.form`, and OpenCode compaction (`session.hook("compaction")`) runs Vibe's
in-place `/compact` when a Vibe conversation is active.

Plugin options (`opencode.jsonc`): `permission` (`allow` | `deny` | `ask`), `mode`, `titleModel`, `command`,
`probeHome`, `debug`, `elicitation` (default `true`; set `false` to opt out), `nativeCompaction` (default `true`), `syncAgentMode`
(default `true`), `agentModeMap`, `delegateTools` (`{ fs?: boolean; terminal?: boolean }`, default `false`), and
`delegateSubagents` (default `true`; set `false` to opt out), and `editPresentations` (default `false`).

By default, Vibe exposes OpenCode's native `subagent` schema through a private, loopback-only
MCP bridge; set `delegateSubagents: false` to opt out. OpenCode executes the call itself, so the child is a real OpenCode session rather than a synthetic Vibe
session. The child runs in the background and its result arrives as a later message; Vibe's own delegation is disabled
for the main client to avoid two competing delegation paths. This requires a host and `vibe-acp` version with the
native `subagent` tool and ACP MCP server support. The bridge uses the current Node/Bun executable when it can run a
script; compiled OpenCode hosts need `node` on `PATH` for the private stdio transport.

Set `editPresentations: true` to mirror completed Vibe edits as marked, local OpenCode `edit` calls. A wrapped executor returns Vibe's diff as `metadata.files` without touching disk, which is what OpenCode's native diff view reads. Vibe's permission check has already run, so these marked calls bypass OpenCode's edit permission and file snapshot; consequently OpenCode rewind snapshots do not cover them. Batch edits, writes, helper turns, and calls made while the flag is off keep the existing markdown rendering.

### Models and thinking levels

The plugin reads the available models and their thinking levels directly from `vibe-acp` at runtime. vibe-acp 3.2.2
advertises `_meta.thinking_levels` on every model option, so no scratch-session switching is needed; older builds
fall back to switching a scratch session through each model. Until the probe finishes, a hard-coded list of the
models `vibe-acp` 3.1.3 shipped with is used. Live `config_option_update` notifications keep the active model, level
and mode in sync.

Every model becomes one OpenCode model, and each `thinking` level becomes a variant of it — so
`mistral-large-4-0` with thinking `high` is the same model at the `high` variant, not a second model.

**Context limits** are read at startup from Vibe's model catalogue cache (`~/.vibe/model_catalog_cache.json`,
mirrored for the probe) — each model gets its effective limit: the explicit `auto_compact_threshold` when Vibe sets
one, otherwise the default compaction threshold of its window. This is the same number the Vibe CLI shows context
use against, so it is correct from the first turn. Once a model has been used, live `usage_update.size` messages
keep it current.

**Hidden models** are mirrored too: Vibe's experiment filter
(`vibe_cli_model_catalog_filter` in its experiment caches) hides certain models from the CLI's own picker; the
plugin marks the same models hidden, so OpenCode's picker only offers what your Vibe offers. Models Vibe no longer
lists stay registered but disabled, and recover automatically when Vibe lists them again.

### Plans and todos

Vibe sends its plan as ACP `session_update: "plan"` updates. The plugin renders each one as a todo list in OpenCode
(synthetic provider-executed `todowrite` calls), so Vibe's current plan — entries, statuses and priorities — shows
up in OpenCode's todo UI like a native plan. Re-sends of an unchanged plan are deduplicated, and the synthetic
calls are kept out of context fingerprints and rendered history.

### Session modes

Vibe has its own session modes (`ask`, `accept-edits`, `smart-approve`, `auto-approve`). The plugin leaves the mode you
chose alone, but repairs it after a model switch, because Vibe resets it (switching to `mistral-medium-latest` drops it
back to `ask`).

## Known limitations

- **Vibe** uses its own system prompt and tools; OpenCode's tools and agents are not offered to it, except for the native `subagent` bridge (enabled by default; opt out with `delegateSubagents: false`)
- titles use the chat model through Vibe unless `titleModel` is set, so each one costs tokens
- a resumed conversation on vibe-acp older than 3.2.2 is re-configured on its first message, because those builds forget the model and thinking level on resume
