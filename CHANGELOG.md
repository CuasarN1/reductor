# Changelog

## v0.22.0 - 2026-12-31

- Save task progress, provider sessions and execution state across restarts. A single writer owns the task registry. A second process cannot overwrite it.
- Retry pending results after restart. Telegram uses stable delivery IDs and checks saved receipts before sending again. Matrix tracks the prepared and completed delivery.
- Preserve pending Telegram messages and retry times when upgrading from v0.21.0. Fix cancellation, session history validation and stream startup error handling.
- Support exclusive publication on macOS and Linux, plus a separate Windows file-lock and rename implementation.

### Upgrade notes

Stop the previous instance before starting v0.22.0. Back up the task registry and Telegram outbox together. The first writer migrates the registry to schema version 2. Keep the backup if you plan to downgrade.

Interrupted provider work requires an explicit resume and a usable checkpoint. Only pending result delivery retries automatically. A crash between a remote send and saving its receipt can still cause a duplicate. The outbox retains payloads and receipts on disk, so protect the data directory and monitor disk usage.

## v0.21.0 - 2026-12-22

### Added

- Optional per-user `auto_economy_fallback` for Telegram chats. Select a visible
  economy model from verified live Codex discovery when primary options run
  out. Restrict reserve use to `medium`, recheck at dispatch and restore the
  configured policy automatically when primary options return.
- Private Telegram alerts for the owner and policy admins on fallback changes,
  exhaustion, unverified discovery and recovery. Retry failed alerts and skip
  duplicates. Preserve conversation history when no suitable model exists.

The catalog provides descriptions without numeric prices. Economy detection
is a heuristic. See [policy configuration](docs/config.md#automatic-economy-fallback-for-telegram).

## v0.20.2 - 2026-12-21

### Fixed

- Keep the Codex model inventory available when the app server adds reasoning
  effort IDs. Ductor offers the effort choices it supports.
- When a chat's saved Codex model loses access under the local model policy,
  use the verified inventory to select a visible, allowed replacement for the
  next ordinary turn or scoped result delivery. Preserve the previous session
  binding in history and continue enforcing policy on explicit model choices.

## v0.20.1 - 2026-12-20

### Fixed

- Honor available Codex model pins. When a current, complete, authenticated
  Codex inventory confirms removal, select a compatible, policy-authorized
  replacement on Codex and recheck eligibility before dispatch.
- Preserve prior provider history and session identity when a replacement needs
  a fresh provider conversation. Carry the originating actor, transport, and
  topic through background task result delivery.
- Recover interrupted background work without automatic replay. Resuming an
  interrupted task requires an explicit continuation and a saved progress
  checkpoint. Failed or cancelled v0.20.0 tasks without interruption metadata
  require a checkpoint even when the previous provider session can be resumed.

### Model discovery

- Gemini's static model lists are picker hints. Gemini, Claude, and Antigravity
  discovery cannot confirm model retirement. Discovery, authentication, network,
  and quota failures do not establish retirement.

## v0.20.0 - 2026-12-18

### Added

- Router infrastructure model resolution from the current authenticated model registry. Ordered `router.candidates` and legacy `router.model` pins are preferred when available.
- `/context auto|max|<tokens>` stores a context choice per Telegram topic and user for Codex. Changing the context starts a fresh Codex provider session on the next turn.
- Codex discovery and cache now carry nominal, maximum, and effective context metadata where available.

### Migration

- Explicit configured and session model pins never fall through to a router-selected model. Verified removal returns a clear availability error; unavailable inventory preserves the pin.
- Context persistence now tracks effective numeric size and model identity. A changed default/maximum splits Codex provider history; legacy records without this value split safely on first resume. Task context origin is explicit rather than inferred from a process label.

- New installs and configs with no `model` use `provider-default`, resolved from the current provider inventory. Existing explicit model values remain pins, including prior generated defaults: their origin cannot be determined safely, so activation must change them separately. This deployment's model switch to automatic mode is reserved for controlled activation.
- `auto` remains Gemini's explicit CLI model alias. Use `provider-default` for automatic provider selection, including `model_policy.router.model`.
- Session model origin is now persisted. Manual `/model` choices, explicit configured pins, and legacy concrete session values remain pinned before the first turn and across restarts. A verified missing manual pin reports an availability message without erasing history; only automatic sessions may move to a new policy-approved model. `/model provider-default` explicitly restores automatic mode. Hardcoded Codex fallback entries are never used for automatic selection.
- Idle, message-limit, daily, and recovery resets now retain the persisted model origin when retaining the same selected model, even if the CLI returns no new session ID.
- Heartbeat and silent memory flush/compaction now use the active session's provider/model and skip verified missing or policy-denied targets without rewriting session state. Cooldown and other no-op checks remain read-only.
- Inter-agent named sessions now execute and retry with their saved concrete provider/model. Task execution binds its persisted or resolved target into the CLI request. Verified missing or policy-denied pins stop safely; unresolved `provider-default` selectors cannot reach a CLI invocation.
- Legacy direct tasks with no saved target now resolve through the live model-policy callback, persist the verified target, reasoning effort, and policy origin before execution, and start fresh when an old targetless session ID cannot be attributed safely. Missing or policy-denied inventory fails without invoking a CLI.
- Routed task resume now commits target, effort, context identity, origin, inheritance, and provider session ID as one durable registry transition. An old unattributed session ID is cleared in that same write; interrupted resumes retry fresh.
- Native Windows task-registry writes now fsync the temporary file and atomically replace it without attempting unsupported directory fsync. Directory-entry durability after sudden power loss is weaker than on POSIX, which retains parent-directory fsync and propagates its errors.
- `/context` warns before and after a choice that the next message starts a new Codex conversation without previous provider context. Stale choices reconcile to `auto`; old cache and session JSON remains readable.


## v0.19.3 - 2026-12-18

### Fixed

- Each agent now initializes its workspace once during startup. Phase timings
  help identify slow steps.
- Rule sync skips caches and avoids scanning downloaded files, generated
  output, and nested task artifacts. It still synchronizes rules at managed
  roots and in individual cron task directories.
- Stale provider rules are removed only from directories managed by bundled
  templates. Linked directories and rules in user projects are preserved.
- The upgrade message now identifies the release source in every supported
  language.

### Added

- Opt-in AWG strict mode (`DUCTOR_AWG_STRICT=1`) validates the local proxy
  configuration and Telegram TLS settings, pins provider and cron subprocess
  proxy variables, and routes version and changelog requests through the proxy.
- On POSIX systems, the main agent publishes readiness after Telegram startup,
  a successful proxy CONNECT check, and validation of the coordinator's
  challenge. The coordinator directory is `$DUCTOR_HOME/awg-current-user`,
  defaulting to `~/.ductor/awg-current-user`.

### Upgrade notes

Strict mode requires a local HTTP proxy at `127.0.0.1:10809` and an external
readiness coordinator. It disables Matrix, Docker execution, and built-in
package upgrades. Native programs can ignore proxy variables, so system-wide
traffic restrictions still require OS controls. Strict mode is off by default.

## v0.19.2 - 2026-07-16

### Fixed

- `/upgrade` checks the configured ReDuctor GitHub release source instead of
  PyPI by default.
- Reverted the unsafe Codex `gpt-5.6` overlay: ReDuctor now trusts local Codex
  discovery and does not show GPT-5.6 unless the Codex account actually exposes
  it.

## v0.19.1 - 2026-07-16

### Added

- Added GPT-5.6 as the newest/recommended Codex fallback model for new or
  discovery-fallback installs.
- Added `/diagnose` visibility for the installed Codex CLI version.
- Added `/diagnose` warning when local Codex model discovery does not expose
  GPT-5.6, with guidance to update Codex CLI and restart ReDuctor or wait for
  account rollout.

### Changed

- Direct `/model <codex-id>` now rejects unknown Codex model IDs when the
  local Codex model cache is loaded, instead of silently switching to a model
  the local CLI may not be able to run.
- Cron/webhook model validation now explains that an unknown Codex model was
  not returned by local Codex CLI discovery and lists available models.
- Refreshed bundled config, cron, webhook, and agent tool rules to list
  GPT-5.6 before GPT-5.5.

### Upgrade Notes

GPT-5.6 availability depends on the user's installed Codex CLI and OpenAI
account rollout. After upgrading ReDuctor, users should update Codex CLI and
restart the bot so `codex app-server` model discovery is refreshed.

## v0.19.0 - 2026-07-13

ReDuctor 0.19.0 backports the most relevant Ductor 0.19 runtime fixes while
preserving this fork's Telegram outbox, access management, model policy, proxy,
and restart behavior.

### Highlights

- Backported safer background task handling:
  - task subprocesses now receive `DUCTOR_TASK_ID`
  - task resume is rejected while the same task is still running
  - completed task results are preserved when cancel races completion
- Scoped process interruption to the active Telegram topic/session so `/new`,
  `/reset`, model switches, and recovery paths do not kill unrelated tasks or
  named sessions.
- Switched Codex prompts to stdin for one-shot and streaming execution, reducing
  long-prompt argv-limit failures.
- Re-asserted the configured Codex model on `codex exec resume`.
- Made Telegram startup notification fan-out resilient to unreachable recipients.
- Refreshed bundled Codex/Gemini fallback model lists and generated RULES files.
- Fixed `/access` false positives when replying to quoted Telegram messages:
  access-change detection now analyzes only the user's actual reply body.

### Fork Update Notifications

- Added GitHub-based update notifications for ReDuctor deployments.
- Default update source is the fork repository: `CuasarN1/reductor`.
- GitHub Releases are checked first; tags are used as a fallback.
- Prerelease-looking tags are ignored unless prereleases are explicitly enabled.
- Existing `notifications.upgrade_targets` routing is reused for update notices.
- GitHub update notifications link to the fork release notes and do not show the
  PyPI "Upgrade now" action, so users do not accidentally install upstream
  `ductor` over the fork.
- `/upgrade` still uses the existing PyPI package flow.

Relevant config keys:

```json
{
  "update_check": true,
  "notifications": {
    "update_source": "github",
    "update_github_repo": "CuasarN1/reductor",
    "update_github_releases_url": "",
    "update_include_prereleases": false,
    "upgrade_targets": []
  }
}
```

### Upgrade Notes

Install from the fork release/tag, not from PyPI:

```bash
uv tool install --force git+https://github.com/CuasarN1/reductor.git@v0.19.0
```

Existing deployments older than 0.19.0 do not yet have fork update
notifications, so they need one manual update to receive future release
notices.

### Verification

- Focused pytest suite: 649 passed.
- Follow-up version/update/access notification subset: 56 passed.
- Ruff on changed Python files: passed.
- `py_compile` on changed Python files: passed.
- `git diff --check`: passed.
