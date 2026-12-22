# Standalone operation and optional harness integration

This document is the host-side contract for mounting Taskforce Model Foundry
inside an agent runtime. The `tmf` CLI and `/api` work without any agent
harness installed. Both adapters are **in-process ES modules** — no daemon, no
socket, no shelling out to the `tmf` CLI — and use the harness-neutral action
contract in `src/operations.mjs`. A new host can use that contract directly.

Verified against the packaged artifact, not the source tree: see
`artifacts/taskforce-model-foundry/evidence/cp23-r7-pack-install.md` for the
`npm pack` → clean-directory `npm i` → in-process adapter run that produced the
numbers quoted here.

## Safe OpenClaw plugin upgrades

For an existing OpenClaw installation, use the packaged
`scripts/openclaw-safe-upgrade.sh VERSION` instead of stopping the Gateway from
the agent session requesting the update. Run `--check` first. The script refuses
to proceed while a `tmf-*.service` job is running, copies itself to a durable
state directory, and dispatches a detached user-systemd unit. The unit stops
the Gateway for the plugin update, restarts it even after an update error, then
checks that the requested plugin version is **loaded** and the Gateway RPC is
healthy. Its result and log remain under
`~/.local/state/tmf-openclaw-upgrade/upgrade-*/` (or `$XDG_STATE_HOME`).

The initiating agent session may disconnect during the Gateway restart. After
reconnecting, read the retained `result` and `upgrade.log`; do not repeat the
update just because the initiating call was interrupted. A failed result calls
for inspection of the installed plugin and Gateway before recovery. This helper
does not resume campaigns or GPU jobs.

## 1. Install

The package has **zero runtime dependencies** and needs Node.js >= 20
(`tmf doctor` enforces the floor). Nothing in an install or a mount touches the
network.

```bash
# from the npm registry
npm i taskforce-model-foundry

# from a local tarball, which is how the install path was verified
npm pack                     # -> taskforce-model-foundry-0.10.0.tgz
cd /path/to/host
npm i /path/to/taskforce-model-foundry-0.10.0.tgz
```

The install provides one bin, `tmf` (`node_modules/.bin/tmf`), and the
export specifiers below. `package.json` is a separate, deliberate `exports` entry
(see §3.1); it is not an API surface.

| Specifier | Purpose |
| --- | --- |
| `taskforce-model-foundry` | Root export; re-exports the API and legacy adapter namespaces. |
| `taskforce-model-foundry/api` | Programmatic API (`doctor`, `status`, `synthesize`, `train`, `evaluate`, `exportModel`). |
| `taskforce-model-foundry/operations` | Harness-neutral actions, typed schemas and invoke client. |
| `taskforce-model-foundry/controller` | Harness-neutral bounded campaign runner, background start/status/cancel. |
| `taskforce-model-foundry/continuation` | [Opt-in continuation](continuation.md) for bounded batches, scoped notifier attestations and durable reconciliation. |
| `taskforce-model-foundry/integrations/openclaw` | OpenClaw tool-provider adapter. |
| `taskforce-model-foundry/integrations/openclaw-plugin` | OpenClaw host plugin entry; needs the host-provided `openclaw` package. |
| `taskforce-model-foundry/integrations/openclaw-plugin/tools` | Host-free tool face (`buildTools`), importable without `openclaw`. |
| `taskforce-model-foundry/integrations/hermes` | Hermes tool-call adapter. |

The root export and the subpaths resolve to the **same module instances**
(`root.hermes.toolSpecs === hermes.toolSpecs`), so a host may mix specifiers
without ending up with two copies of the operation contract. New integrations
should import `/operations`, not either harness adapter.

Smoke-check an install before mounting it:

```bash
./node_modules/.bin/tmf doctor      # exit 0 and "tmf doctor — OK"
```

`doctor` warns (it does not fail) when no config file is present and when the
optional `hf-peft` trainer backend is unavailable; the built-in JS trainer
needs nothing extra.

## 2. Mounting on OpenClaw

An OpenClaw host passes an action name plus a params object and gets a
JSON-serializable envelope back. `invoke` never throws.

```js
import { register, manifest } from 'taskforce-model-foundry/integrations/openclaw';

// `host.registerToolProvider` is called for you when the host exposes it.
const adapter = register(host, {
  baseDir: '/srv/foundry-workspace',   // where jobs/runs/exports live
  configFile: null,                    // default config for every action
  allowCompute: true,                  // false = read-only mount, see §4
});

manifest();                            // static, side-effect free
await adapter.invoke('doctor', {});
```

Mounted as a plugin through `openclaw.plugin.json`, the same three keys
(`baseDir`, `configFile`, `allowCompute`) are the plugin's declared config, so a
host can set `allowCompute: false` there to mount the tools read-only.

Envelopes:

```js
{ ok: true,  contractVersion: 1, action, result }
{ ok: false, contractVersion: 1, action, error: { code, message } }
```

## 3. Mounting on Hermes

A Hermes gateway hands over a flat prefixed tool name and a JSON **string** of
arguments, and shows the model whatever text comes back. `callTool` therefore
always returns a non-empty `content` string, success or failure.

```js
import { register, toolSpecs } from 'taskforce-model-foundry/integrations/hermes';

const adapter = register(host, { baseDir: '/srv/foundry-workspace', allowCompute: false });

toolSpecs();                                   // OpenAI-style function specs
await adapter.callTool('tmf_status', '{"jobId":"job-1"}');
```

`register` adapts to either gateway shape: `host.registerTool({ spec, handler })`
per tool when available, otherwise `host.registerTools({ tools, handler })`.

Envelopes:

```js
{ ok: true,  contractVersion: 1, host: 'hermes', tool, action, result, content }
{ ok: false, contractVersion: 1, host: 'hermes', tool, error: { code, message }, content: 'ERROR <code>: <message>' }
```

Every tool schema is closed (`additionalProperties: false`) and every parameter
carries a description, so a model cannot invent a param that the adapter would
then have to reject.

### 3.1 As a Hermes directory plugin

`integrations/hermes-plugin/taskforce_model_foundry/` mounts the same adapter
without any gateway code: Hermes discovers a directory plugin by `plugin.yaml`
plus a `register(ctx)`, and the plugin asks the Node bridge for the adapter's
own tool specs, so an action added on the Node side appears on Hermes with no
Python change.

The plugin directory ships in the npm tarball, so the copy works from either an
installed package or a source checkout; only the source root differs. Point
`TMF_PKG` at it once and the rest of the snippet is identical:

```bash
# npm install: ask node where the package landed (works under any node_modules depth)
TMF_PKG=$(node -p "require('path').dirname(require.resolve('taskforce-model-foundry/package.json'))")
# source checkout: TMF_PKG=/path/to/taskforce-model-foundry

cp -r "$TMF_PKG"/integrations/hermes-plugin/taskforce_model_foundry ~/.hermes/plugins/
ln -s "$TMF_PKG" ~/.hermes/plugins/taskforce_model_foundry/foundry
# or: export TMF_FOUNDRY_ROOT="$TMF_PKG"
```

`require.resolve` is why `"./package.json"` is an explicit `exports` entry: a
closed `exports` map hides the manifest, and the host then has no supported way
to locate the installed plugin source.

Checkout resolution order: `TMF_FOUNDRY_ROOT`, then `<plugin dir>/foundry`,
then `~/.hermes/taskforce-model-foundry`. `node` resolution order:
`TMF_NODE`, then the gateway's PATH, then `~/.local/bin/node`,
`/usr/local/bin/node`, `/opt/homebrew/bin/node`, `/usr/bin/node`.

Three host details are easy to get wrong, and all three were observed on a
live gateway:

- **The gateway's PATH is not your shell's PATH.** A gateway started as a
  service (systemd, launchd, a supervisor) gets a cropped environment, so a
  per-user node — nvm, or `~/.local/bin/node` — is invisible to the plugin
  even though `node -v` works in your terminal. The probe then fails with
  `node-unavailable` and the mount logs `no tools registered`: the plugin is
  loaded and the toolset is simply empty, which looks like `Unknown tool:
  tmf_export` at call time rather than like an install error. The fallback
  locations above cover the common installs; for anything else set
  `TMF_NODE=/absolute/path/to/node` in the gateway's environment (not in your
  shell profile) and reload the gateway. To tell this apart from the
  hyphen/underscore mistake below, check the mount line: a PATH problem logs
  `adapter probe failed (node-unavailable: ...)`, a not-enabled plugin logs
  nothing at all.

- **Enable the plugin by its manifest `name`, not its Python package name.**
  The directory is `taskforce_model_foundry` (underscores, importable) but
  `plugins.enabled` is matched against `plugin.yaml`'s `name`, so the entry is
  `taskforce-model-foundry` with hyphens. The underscore spelling is silently
  not enabled.
- **A successful registration does not prove the tools are callable.** Hermes'
  `tools.registry.dispatch` invokes `entry.handler(args, **kwargs)` — the
  argument dict goes in *positionally* — while other hosts call
  `handler(**kwargs)`. The plugin's handlers accept both shapes: when an
  argument dict is passed it is the whole tool call and any keywords are host
  metadata (such as `task_id`) that never reach the tool's params; with no
  dict, the keywords are the arguments. A keyword-only handler registers fine and then
  raises `TypeError` on the first real tool call. Likewise `ctx.log` is not
  guaranteed to exist, and anything raised out of `register` rolls back every
  tool the plugin just registered, so the mount logs defensively and reports a
  missing checkout or a failed bridge probe as a skipped mount instead.

- **Mount read-only with `TMF_ALLOW_COMPUTE=0`.** The plugin's bridge reads
  `TMF_WORKSPACE` (the workspace every path is confined to),
  `TMF_CONFIG_FILE` (default config) and `TMF_ALLOW_COMPUTE`. Unset, `1`,
  `true`, `yes` or `on` keep compute enabled; any other value (including a
  typo) mounts the tools read-only (§4).

Both behaviours are pinned by `integrations/hermes-plugin/tests/test_register.py`,
which `npm test` runs through `test/integration-hermes-plugin.test.mjs` (skipped
when no Python interpreter is on PATH).

## 4. Action and tool table

Twelve actions, twelve tools, one table. `compute: true` means the call spends real
CPU time and writes run artifacts; those are the calls a host should gate.

| OpenClaw action | Hermes tool | Compute | Required | Accepted params |
| --- | --- | --- | --- | --- |
| `doctor` | `tmf_doctor` | no | — | `configFile`, `requireConfig` |
| `status` | `tmf_status` | no | `jobId` | `jobId`, `configFile`, `auditTail` |
| `synthesize` | `tmf_synthesize` | yes | — | `outDir`, `seed`, `count`, `profile` |
| `train` | `tmf_train` | yes | — | `configFile`, `jobId`, `resume`, `resumeCancelled`, `auditEveryStep`, `background`, `retry` |
| `train_status` | `tmf_train_status` | no | `jobId`, `requestId` | `configFile`, `jobId`, `requestId` |
| `train_cancel` | `tmf_train_cancel` | yes | `jobId`, `requestId` | `configFile`, `jobId`, `requestId` |
| `evaluate` | `tmf_evaluate` | yes | — | `configFile`, `jobId`, `gates`, `reportFile`, `maxNewTokens`, `background`, `retry` |
| `evaluate_status` | `tmf_evaluate_status` | no | `jobId`, `requestId` | `configFile`, `jobId`, `requestId` |
| `export` | `tmf_export` | yes | — | `configFile`, `jobId`, `evalReport`, `qualityReport`, `outDir`, `version`, `evaluateIfMissing` |
| `campaign_start` | `tmf_campaign_start` | yes | `planFile` | `planFile`, `resumeCancelled` |
| `campaign_status` | `tmf_campaign_status` | no | `planFile` | `planFile` |
| `campaign_cancel` | `tmf_campaign_cancel` | yes | `planFile` | `planFile` |

**Read-only mount.** `allowCompute: false` keeps the adapter useful for
inspection while making compute impossible: the five read-only actions answer
normally, and all seven compute actions are refused with
`compute-not-authorized` *before* any handler runs — nothing is written, no
partial job appears. Mount read-only wherever the host cannot itself vouch that
training was authorized.

**Workspace confinement.** Mount an explicit project workspace (`baseDir`, or
`TMF_WORKSPACE` for the Hermes plugin). A workspace that resolves to `/` is
always refused, and so is an unset one that falls back to a working directory
that is the home directory; a workspace explicitly configured as the home
directory (e.g. platforms whose app directory is `$HOME`) is allowed. Every path param is resolved against the mounted
`baseDir` (following symlinks through the nearest existing ancestor) and
refused with `path-outside-workspace` when it lands outside it. A `jobId` must
name a single directory under the run root: separators, `.` and `..` are
rejected.

**Gates are project policy.** `tmf_evaluate` accepts an ad hoc `gates` array
for exploration, but `tmf_export` only accepts a report evaluated with the
project's own `eval.gates` (or the defaults when none are declared), for the job
being exported, whose evaluated checkpoints — and, for pointer checkpoints, the
referenced weight directory — are byte-identical to what is packaged. A model
cannot loosen its own bar and ship.

## 5. Error codes

Stable codes, shared by both adapters, returned as data rather than thrown.
A host can branch on `error.code` without parsing messages.

| Code | Meaning |
| --- | --- |
| `invalid-action` | OpenClaw only: action was not a non-empty string. |
| `unknown-action` | OpenClaw only: action name is not in the table. |
| `unknown-tool` | Hermes only: tool name is unprefixed or unknown. |
| `invalid-json` | Hermes only: the argument string was not valid JSON. |
| `invalid-params` | Arguments did not decode to a plain object. |
| `unknown-params` | A param outside the action's accepted list was supplied. |
| `missing-params` | A required param was absent or null. |
| `workspace-not-configured` | The mount's workspace resolves to the filesystem root, or no workspace was configured and the working directory is the home directory (typically under a service manager). Every action is refused until an explicit project workspace is mounted. |
| `path-outside-workspace` | A path param (`configFile`, `planFile`, `outDir`, `reportFile`, `evalReport`, `qualityReport`) resolves outside the mounted `baseDir`, directly or through a symlink. Nothing is read or written. |
| `compute-not-authorized` | Compute action on an `allowCompute: false` mount. |
| `config-error` | Config file missing, unparsable or internally inconsistent. |
| `action-failed` | Fallback for any other handler failure; message carries the detail. |

Handler-specific codes pass through unchanged when the underlying API raises an
error carrying its own `code`, so this table is a floor, not a closed set — but
`ok: false` plus a string `error.code` is guaranteed in every case.

## 6. Contract versioning

`CONTRACT_VERSION` (currently `1`) appears in every envelope and both
manifests. It is bumped only on a breaking change to the action set or the
envelope shape; additive actions and additive params do not bump it. A host
should treat an unexpected major as "do not mount" rather than degrade.
