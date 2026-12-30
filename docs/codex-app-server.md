# Experimental Codex App Server support

This branch lets a Telegram user add a clarification to a running Codex turn. It
keeps the existing model selection, task checkpoints and Telegram delivery path.
The feature is off by default. The branch does not change the release version.

## Configuration

In the bot's `config/config.json`, set the top-level `codex_app_server` key.
Choose `explicit` for the first trial.

```json
{
  "codex_app_server": "explicit"
}
```

| Value | Behavior |
| --- | --- |
| `off` | Use the existing Codex CLI execution path and message queue. |
| `explicit` | Use App Server for eligible turns. Only `/steer` adds input to an active turn. Ordinary messages wait their turn. |
| `auto` | Also use ordinary text as a follow-up when the sender has an active foreground Codex turn in that chat and topic. With no match, normal queue handling applies. |

Change the setting back to `off` to disable steering. New requests use the updated
setting after configuration reload. Let any active turn finish before switching.

## Telegram

- `/steer Only update the client. Leave the server untouched.` targets the
  current foreground request.
- `/steer task:ab12cd34 Check the existing tests first.` targets one running
  background task. Use its ID from `/tasks`. Ordinary text never selects a
  background task, even when there is just one.
- `/codex_limits` shows remaining percentages and window durations from
  `account/rateLimits/read` when available. It works in private chats for the
  owner and model-policy administrators. These are account limits, shared by
  clients signed in to that account.
- `/interrupt` requests a soft interruption. Existing stop and cancellation
  commands remain available.

A receipt confirms that Codex accepted the input for the expected turn. An action
that already ran cannot be undone by clarifying the prompt. After an uncertain
acknowledgement, check the result before resending. The bot does not automatically
retry a steer or replay the original prompt via `codex exec`.

## Isolation and compatibility

The bot starts one local `codex app-server --listen stdio://` process per
eligible turn, closes it afterwards and resumes the saved thread on the next
turn. Each agent has its own table of active turns. Requests must match the
Telegram user, chat, forum topic and task label. The bot checks the model policy
again at dispatch and includes `expectedTurnId` in every steer. A second bot on
another machine needs no connection to the first one.

Only ordinary Telegram Codex conversations and authenticated Telegram background
tasks participate. Attachments, commands and named-session directives keep their
normal routes. Docker, custom Codex CLI arguments, other providers, router calls,
scheduled jobs, Matrix and the WebSocket API keep their existing execution paths.
The adapter passes through the selected sandbox mode. It rejects unsupported
server requests, including interactive approvals.

Use this experiment for a personal local installation. See the
[Codex App Server protocol and authentication guidance](https://learn.chatgpt.com/docs/app-server).
Use distinct bot tokens and data directories for independent bot instances.

## Verification

Run the protocol and Telegram tests from a development checkout.

```sh
python -m pytest -q tests/cli/test_codex_app_server.py tests/messenger/telegram/test_steering.py
```

For the optional integration test, use Python 3.14 and an installed Codex CLI.
The test gives the subprocess a temporary home and a local Responses fixture.
It verifies that a follow-up reaches the model request before completion and
that the next request resumes the same Codex thread. It uses no Telegram token
or OpenAI account credentials.

```sh
REDUCTOR_TEST_CODEX="$(command -v codex)" python -m pytest -q tests/cli/test_codex_app_server_local.py
```
