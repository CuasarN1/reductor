"""Central authority for CLI parameter and model resolution."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ductor_bot.errors import DuctorError

if TYPE_CHECKING:
    from ductor_bot.cli.codex_cache import CodexModelCache
    from ductor_bot.config import AgentConfig

from ductor_bot.config import _GEMINI_ALIASES, AUTO_MODEL_SELECTOR, CLAUDE_MODELS, get_gemini_models


def execution_parameters(provider: str, parameters: list[str]) -> list[str]:
    """Keep independent flags. Only the validated binding controls model and context."""
    kept: list[str] = []
    it = iter(parameters)
    for arg in it:
        if arg == "--":
            break
        option, equal, value = arg.partition("=")
        reserved = {"--model", "-m", "--fallback-model", "--reasoning-effort", "--effort"}
        if provider == "codex":
            reserved.update({"--profile", "-p", "--local-provider"})
            if option == "--oss":
                continue
            if option in {"-c", "--config"} or arg.startswith("-c"):
                separate = not equal and arg in {"-c", "--config"}
                setting = (
                    next(it, "")
                    if separate
                    else (value if option == "--config" else arg[2:].lstrip("="))
                )
                key = (
                    setting.partition("=")[0]
                    .partition(".")[0]
                    .strip()
                    .strip("\"'")
                    .replace("-", "_")
                )
                if (
                    not setting
                    or key == "model"
                    or key
                    in {
                        "model_provider",
                        "model_reasoning_effort",
                        "model_context_window",
                        "model_auto_compact_token_limit",
                        "model_catalog_json",
                        "model_providers",
                    }
                    or key in {"profiles", "profile", "reasoning_effort"}
                ):
                    continue
                kept.extend([arg, setting] if separate else [arg])
                continue
        if option in reserved:
            if not equal:
                next(it, None)
            continue
        if arg.startswith("-m") or (provider == "codex" and arg.startswith("-p")):
            continue
        kept.append(arg)
    return kept


_TASK_PROVIDERS: frozenset[str] = frozenset({"claude", "codex", "gemini"})


def _looks_like_gemini_model(model: str) -> bool:
    return model.startswith(("gemini-", "auto-gemini-"))


def _validate_gemini_model(model: str) -> None:
    gemini_models = get_gemini_models()
    if model in _GEMINI_ALIASES:
        return
    if gemini_models and model not in gemini_models:
        msg = f"Invalid Gemini model: {model}. Must be one of {sorted(gemini_models)}"
        raise DuctorError(msg)
    if not gemini_models and not _looks_like_gemini_model(model):
        msg = (
            f"Invalid Gemini model: {model}. Must use a Gemini model ID "
            "(e.g. gemini-2.5-pro) or Gemini alias."
        )
        raise DuctorError(msg)


def _validate_task_provider(provider: str) -> None:
    if provider in _TASK_PROVIDERS:
        return

    supported = ", ".join(sorted(_TASK_PROVIDERS))
    msg = f"Unsupported task provider: {provider}. Supported providers: {supported}"
    raise DuctorError(msg)


def _resolve_auto_model(provider: str, codex_cache: CodexModelCache | None) -> str:
    """Use a semantic provider default in one-shot execution config."""
    if provider == "claude":
        return "sonnet"
    if provider == "gemini":
        return "auto"
    if provider == "codex":
        if codex_cache is None or not codex_cache.verified or codex_cache.is_hardcoded_fallback:
            raise DuctorError("No verified Codex model inventory for automatic selection")
        eligible = [m for m in codex_cache.models if not m.hidden and m.supported_efforts]
        preferred = min((m.id for m in eligible if m.is_default), default=None)
        recommended = min((m.id for m in eligible if m.is_recommended), default=None)
        available = sorted(m.id for m in eligible)
        if not available:
            raise DuctorError("No verified Codex model inventory for automatic selection")
        return preferred or recommended or available[0]
    return AUTO_MODEL_SELECTOR


@dataclass(frozen=True)
class TaskOverrides:
    """Per-task configuration overrides from CronJob or WebhookEntry."""

    provider: str | None = None
    model: str | None = None
    reasoning_effort: str | None = None
    cli_parameters: list[str] = field(default_factory=list)
    # Runtime-only preflight, invoked after dependency waits.
    bind: Callable[[], TaskExecutionConfig] | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class TaskExecutionConfig:
    """Resolved configuration for a single CLI execution."""

    provider: str
    model: str
    reasoning_effort: str
    cli_parameters: list[str]
    permission_mode: str
    working_dir: str
    file_access: str


def resolve_cli_config(  # noqa: C901
    base_config: AgentConfig,
    codex_cache: CodexModelCache | None,
    *,
    task_overrides: TaskOverrides | None = None,
) -> TaskExecutionConfig:
    """Merge global config with task overrides, validate, return execution config.

    Logic:
    1. Resolve provider (task override → global config)
    2. Resolve model (task override → global config)
    3. Validate model against cache (Claude hardcoded, Codex from cache)
    4. Resolve reasoning effort (Codex only, validate against model's supported efforts)
    5. Merge CLI parameters (global + task-specific)
    6. Return immutable TaskExecutionConfig

    Args:
        base_config: Global agent configuration
        codex_cache: Codex model cache (optional, required for Codex validation)
        task_overrides: Task-specific overrides (optional)

    Returns:
        TaskExecutionConfig with resolved and validated settings

    Raises:
        DuctorError: If model validation fails
    """
    overrides = task_overrides or TaskOverrides()

    # 1. Resolve provider
    provider = overrides.provider or base_config.provider
    _validate_task_provider(provider)

    # 2. Resolve model
    model = overrides.model or base_config.model
    if model == AUTO_MODEL_SELECTOR:
        model = _resolve_auto_model(provider, codex_cache)

    # 3. Validate model
    if provider == "claude":
        if model not in CLAUDE_MODELS:
            msg = f"Invalid Claude model: {model}. Must be one of {sorted(CLAUDE_MODELS)}"
            raise DuctorError(msg)
    elif provider == "gemini":
        _validate_gemini_model(model)
    else:  # codex
        if codex_cache is None:
            msg = "Codex cache is required for Codex model validation"
            raise DuctorError(msg)
        if not codex_cache.validate_model(model):
            available = ", ".join(m.id for m in codex_cache.models) or "none"
            msg = (
                f"Invalid Codex model: {model}. It was not returned by local Codex CLI "
                "model discovery. Update Codex CLI and restart Ductor, or wait for "
                f"account rollout. Available Codex models: {available}"
            )
            raise DuctorError(msg)

    # 4. Resolve reasoning effort (Codex only)
    reasoning_effort = ""
    if provider == "codex":
        requested_effort = overrides.reasoning_effort or base_config.reasoning_effort

        # Check if model supports reasoning and if effort is valid
        if codex_cache and requested_effort:
            model_info = codex_cache.get_model(model)
            if (
                model_info
                and model_info.supported_efforts
                and requested_effort in model_info.supported_efforts
            ):
                reasoning_effort = requested_effort
            elif overrides.reasoning_effort is not None:
                supported_display = (
                    ", ".join(model_info.supported_efforts) if model_info else "none"
                )
                msg = (
                    f"Invalid reasoning effort '{requested_effort}' for Codex model {model}. "
                    f"Supported: {supported_display}"
                )
                raise DuctorError(msg)

    return assemble_execution_config(
        base_config, provider, model, reasoning_effort, overrides.cli_parameters
    )


def assemble_execution_config(
    base_config: AgentConfig,
    provider: str,
    model: str,
    reasoning_effort: str,
    extra_parameters: list[str],
) -> TaskExecutionConfig:
    """Merge flags for a validated target without reinterpreting a stale inventory."""
    _validate_task_provider(provider)
    # 5. Merge CLI parameters: base per-provider bucket first, task overrides second.
    #    argparse-style resolution — last flag wins at the CLI level.
    #    `base_config.cli_parameters` is a CLIParametersConfig BaseModel with
    #    per-provider fields. Mirrors the foreground pattern in orchestrator/core.py.
    #    getattr+None fallback keeps this forward-compatible if a new provider is
    #    added without a matching bucket.
    base_params = getattr(base_config.cli_parameters, provider, None) or []
    cli_parameters = [*base_params, *extra_parameters]

    # 6. Return immutable config
    return TaskExecutionConfig(
        provider=provider,
        model=model,
        reasoning_effort=reasoning_effort,
        cli_parameters=cli_parameters,
        permission_mode=base_config.permission_mode,
        working_dir=base_config.ductor_home,
        file_access=base_config.file_access,
    )
