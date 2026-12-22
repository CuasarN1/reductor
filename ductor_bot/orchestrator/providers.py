"""Provider/model resolution extracted from the Orchestrator core."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from ductor_bot.config import (
    _GEMINI_ALIASES,
    ANTIGRAVITY_MODELS,
    ANTIGRAVITY_MODELS_ORDERED,
    AUTO_MODEL_SELECTOR,
    CLAUDE_MODELS,
    CLAUDE_MODELS_ORDERED,
    ModelRegistry,
    get_antigravity_models,
    get_gemini_models,
    set_antigravity_models,
    set_gemini_models,
)

if TYPE_CHECKING:
    from ductor_bot.cli.auth import AuthResult, AuthStatus
    from ductor_bot.cli.codex_cache import CodexModelCache
    from ductor_bot.cli.codex_cache_observer import CodexCacheObserver
    from ductor_bot.cli.codex_discovery import CodexModelInfo
    from ductor_bot.cli.gemini_cache import GeminiModelCache
    from ductor_bot.cli.service import CLIService
    from ductor_bot.config import AgentConfig
    from ductor_bot.model_policy import SelectedModelTarget

logger = logging.getLogger(__name__)


def _claude_model_description(model: str) -> str:
    base = model.removesuffix("[1m]")
    descriptions = {
        "haiku": "Fast, inexpensive model for simple tasks.",
        "sonnet": "Balanced model for general coding and analysis.",
        "opus": "Strongest model for difficult, multi-step work.",
        "fable": "General-purpose model alias managed by Claude Code.",
    }
    return descriptions.get(base, "")


@dataclass(frozen=True, slots=True)
class AvailableModel:
    """A locally available model that may be offered to the request router."""

    provider: str
    model: str
    reasoning_efforts: tuple[str, ...] = ()
    description: str = ""


class ProviderManager:
    """Owns provider authentication state, model resolution, and provider metadata.

    Extracted from ``Orchestrator`` to keep the core slim.
    """

    def __init__(
        self,
        config: AgentConfig,
        *,
        codex_cache_fn: Callable[[], CodexModelCache | None] | None = None,
    ) -> None:
        self._config = config
        self._models = ModelRegistry()
        self._known_model_ids: frozenset[str] = frozenset()
        self._available_providers: frozenset[str] = frozenset()
        self._gemini_api_key_mode: bool | None = None
        self._codex_cache_fn = codex_cache_fn
        self.gemini_cache_fn: Callable[[], GeminiModelCache | None] | None = None
        self._reported: dict[tuple[str, str, str], str] = {}
        self.refresh_known_model_ids()

    # -- Public properties ----------------------------------------------------

    @property
    def models(self) -> ModelRegistry:
        """Public access to the model registry."""
        return self._models

    @property
    def available_providers(self) -> frozenset[str]:
        """The set of authenticated provider names."""
        return self._available_providers

    @property
    def gemini_api_key_mode(self) -> bool:
        """Return cached Gemini API-key mode status."""
        if self._gemini_api_key_mode is None:
            from ductor_bot.cli.auth import gemini_uses_api_key_mode

            self._gemini_api_key_mode = gemini_uses_api_key_mode()
        return self._gemini_api_key_mode

    @property
    def active_provider_name(self) -> str:
        """Human-readable name for the active CLI provider."""
        _model, provider = self.resolve_runtime_target(self._config.model)
        if provider == "claude":
            return "Claude Code"
        if provider == "gemini":
            return "Gemini"
        if provider == "antigravity":
            return "Antigravity"
        return "Codex"

    # -- Auth / init ----------------------------------------------------------

    def apply_auth_results(
        self,
        auth_results: dict[str, AuthResult],
        *,
        auth_status_enum: type[AuthStatus],
        cli_service: CLIService,
    ) -> None:
        """Log provider auth states and update the runtime provider set."""
        authenticated = auth_status_enum.AUTHENTICATED
        installed = auth_status_enum.INSTALLED

        for provider, result in auth_results.items():
            if result.status == authenticated:
                logger.info("Provider [%s]: authenticated", provider)
            elif result.status == installed:
                logger.warning("Provider [%s]: installed but NOT authenticated", provider)
            else:
                logger.info("Provider [%s]: not found", provider)

        self._available_providers = frozenset(
            name for name, res in auth_results.items() if res.is_authenticated
        )
        cli_service.update_available_providers(self._available_providers)

    def init_gemini_state(self, paths_workspace: object) -> None:
        """Cache Gemini API-key mode and trust workspace once at startup."""
        from ductor_bot.cli.auth import gemini_uses_api_key_mode

        self._gemini_api_key_mode = gemini_uses_api_key_mode()
        if "gemini" in self._available_providers:
            from ductor_bot.cli.gemini_utils import trust_workspace

            trust_workspace(paths_workspace)  # type: ignore[arg-type]

    # -- Model resolution -----------------------------------------------------

    def on_gemini_models_refresh(self, models: tuple[str, ...]) -> None:
        """Callback for GeminiCacheObserver: update model registry."""
        set_gemini_models(frozenset(models))
        self.refresh_known_model_ids()
        self._gemini_api_key_mode = None  # Invalidate to re-check on next access

    def on_antigravity_models_refresh(self, models: tuple[str, ...]) -> None:
        """Callback for AntigravityCacheObserver: update model registry."""
        set_antigravity_models(frozenset(models))
        self.refresh_known_model_ids()

    def refresh_gemini_api_key_mode(self) -> bool:
        """Re-read ``~/.gemini/settings.json`` and update the cache.

        Allows runtime auth-mode flips (e.g. user switches from API-key to
        OAuth in Gemini CLI) without a ductor restart.
        """
        from ductor_bot.cli.auth import gemini_uses_api_key_mode

        self._gemini_api_key_mode = gemini_uses_api_key_mode()
        return self._gemini_api_key_mode

    def refresh_known_model_ids(self) -> None:
        """Refresh directive-known model IDs from dynamic provider registries."""
        self._known_model_ids = (
            CLAUDE_MODELS
            | ANTIGRAVITY_MODELS
            | _GEMINI_ALIASES
            | get_gemini_models()
            | get_antigravity_models()
        )

    def resolve_runtime_target(self, requested_model: str | None = None) -> tuple[str, str]:
        """Resolve requested model to the effective ``(model, provider)`` pair."""
        model_name = requested_model or self._config.model
        if model_name == AUTO_MODEL_SELECTOR:
            provider = self._config.provider
            default = self.default_model_for_provider(provider)
            if not default:
                choices = sorted(
                    item.model for item in self.available_models() if item.provider == provider
                )
                default = choices[0] if choices else AUTO_MODEL_SELECTOR
            return default, provider
        return model_name, self._models.provider_for(model_name)

    def is_known_model(self, candidate: str) -> bool:
        """Return True if *candidate* is a recognized model ID for any provider."""
        if candidate == self._config.model and candidate != AUTO_MODEL_SELECTOR:
            return True
        if candidate in self._known_model_ids:
            return True
        codex = self._codex_cache_fn() if self._codex_cache_fn else None
        return bool(codex and codex.validate_model(candidate))

    @property
    def codex_cache(self) -> CodexModelCache | None:
        return self._codex_cache_fn() if self._codex_cache_fn else None

    def inventory_denial(  # noqa: PLR0911, PLR0913
        self,
        provider: str,
        model: str,
        effort: str = "",
        window: int | None = None,
        signature: str = "",
        pending_preference: str = "",
        automatic_model: bool = False,
    ) -> str | None:
        """Final check after asynchronous preparation, before any CLI starts."""
        from ductor_bot.i18n import t

        if not self.has_verified_inventory(provider):
            if pending_preference or (provider == "codex" and automatic_model):
                return t("model.inventory_changed")
            return None
        if pending_preference and self.is_available_model(
            provider, pending_preference, include_hidden=not automatic_model
        ):
            # A queued displacement is no longer justified. Never silently
            # change a binding or reuse an id after the last persistence step.
            return t("model.inventory_changed")
        if not self.is_available_model(
            provider, model, include_hidden=not (automatic_model or pending_preference)
        ):
            return t("model.pinned_unavailable", model=model)
        if provider == "codex":
            cache = self.codex_cache
            info = cache.get_model(model) if cache else None
            if not info or (effort and effort not in info.supported_efforts):
                return t("model.pinned_unavailable", model=model)
            maximum = info.max_context_window or info.context_window
            if window is not None and (not maximum or not 8192 <= window <= maximum):
                return t("context.unavailable")
            effective = window or info.context_window
            if signature and signature != f"{model}:{effective or 'unknown'}":
                return t("context.unavailable")
        return None

    def codex_policy_inventory(self) -> tuple[CodexModelInfo, ...] | None:
        """Return visible Codex capabilities only while discovery is authoritative."""
        cache = self.codex_cache
        if cache is None or not self.has_verified_inventory("codex"):
            return None
        return tuple(
            model
            for model in cache.models
            if not model.hidden and self.models.provider_for(model.id) == "codex"
        )

    def has_verified_inventory(self, provider: str) -> bool:
        """Whether model absence is meaningful for this provider right now."""
        if provider not in self._available_providers or self._config.docker.enabled is True:
            return False
        if provider == "codex":
            cache = self._codex_cache_fn() if self._codex_cache_fn else None
            return bool(cache and cache.verified and cache.is_hardcoded_fallback is not True)
        if provider == "gemini":
            gemini = self.gemini_cache_fn() if self.gemini_cache_fn else None
            return bool(gemini and gemini.verified)
        # Claude aliases and agy's mixed settings/static list cannot prove absence.
        return False

    def _report_replacement(self, role: str, provider: str, old: str, new: str) -> None:
        key = (role, provider, old)
        if self._reported.get(key) == new:
            return
        if len(self._reported) >= 256:
            self._reported.pop(next(iter(self._reported)))
        self._reported[key] = new
        logger.warning(
            "Model replacement role=%s provider=%s previous=%s selected=%s",
            role,
            provider,
            old,
            new,
        )

    def resolve_preference(  # noqa: C901
        self,
        target: SelectedModelTarget,
        user_id: int | None,
        *,
        context_choice: str = "auto",
    ) -> SelectedModelTarget:
        """Resolve an execution preference without changing its authorization or provider.

        Pinned calls can carry provider-specific permissions, tools, context or CLI
        flags. No pinned execution contract currently declares them portable.
        """
        from ductor_bot.i18n import t
        from ductor_bot.model_policy import (
            SelectedModelTarget,
            filter_allowed_reasoning_efforts,
            is_model_allowed,
            model_denied_text,
        )
        from ductor_bot.session.manager import PinnedModelUnavailableError

        provider = target.provider
        preferred = target.preferred_model or target.model
        if (
            self.models.provider_for(preferred) != provider
            or self.models.provider_for(target.model) != provider
        ):
            raise ValueError(t("model.pinned_unavailable", model=preferred))
        if not is_model_allowed(self._config, user_id, preferred, provider=provider):
            raise ValueError(model_denied_text(preferred))
        if not self.has_verified_inventory(provider):
            return target
        available = {
            item.model: item
            for item in self.available_models(
                include_hidden="" if target.automatic_model else preferred
            )
            if item.provider == provider and self.models.provider_for(item.model) == provider
        }
        if preferred in available:
            self._reported.pop(("execution", provider, preferred), None)
            ordered = [preferred]
        else:
            ordered = [target.model, *self.preferred_models(provider), *sorted(available)]
        for model in ordered:
            item = available.get(model)
            if not item or not is_model_allowed(self._config, user_id, model, provider=provider):
                continue
            effort = None
            if provider == "codex":
                allowed = filter_allowed_reasoning_efforts(
                    self._config, user_id, item.reasoning_efforts
                )
                if not allowed:
                    continue
                desired = target.reasoning_effort or self._config.reasoning_effort
                metadata = self.codex_cache
                info = metadata.get_model(model) if metadata else None
                if preferred != model and context_choice != "auto":
                    from ductor_bot.orchestrator.context_window import resolve_context_window

                    try:
                        resolve_context_window(context_choice, info)
                    except ValueError:
                        continue
                default = (
                    info.default_effort if info and info.default_effort in allowed else allowed[0]
                )
                effort = desired if desired in allowed else default
            if model != preferred:
                self._report_replacement(
                    "execution",
                    provider,
                    target.model if target.model not in available else preferred,
                    model,
                )
            return SelectedModelTarget(
                model,
                provider,
                effort,
                preferred if model != preferred else "",
                target.automatic_model,
            )
        raise PinnedModelUnavailableError(t("model.pinned_unavailable", model=preferred))

    def preferred_models(self, provider: str) -> list[str]:
        if provider == "codex":
            cache = self._codex_cache_fn() if self._codex_cache_fn else None
            if cache and self.has_verified_inventory(provider):
                return [
                    *sorted(m.id for m in cache.models if not m.hidden and m.is_default),
                    *sorted(m.id for m in cache.models if not m.hidden and m.is_recommended),
                ]
            return []
        if provider == "gemini":
            return ["auto"]
        return [self.default_model_for_provider(provider)]

    def is_available_model(self, provider: str, model: str, *, include_hidden: bool = True) -> bool:
        """Return whether an authenticated provider exposes *model* locally."""
        if (
            provider not in self._available_providers
            or self._models.provider_for(model) != provider
        ):
            return False
        return any(
            item.provider == provider and item.model == model
            for item in self.available_models(include_hidden=model if include_hidden else "")
        )

    def available_models(self, *, include_hidden: str = "") -> tuple[AvailableModel, ...]:
        """Return discovered models for authenticated providers in stable order."""
        result: list[AvailableModel] = []
        for provider in ("claude", "codex", "gemini", "antigravity"):
            if provider not in self._available_providers:
                continue
            if provider == "claude":
                result.extend(
                    AvailableModel(provider, model, description=_claude_model_description(model))
                    for model in CLAUDE_MODELS_ORDERED
                )
                continue
            if provider == "codex":
                codex = self._codex_cache_fn() if self._codex_cache_fn else None
                if codex is not None and self.has_verified_inventory(provider):
                    result.extend(
                        AvailableModel(
                            provider,
                            model.id,
                            tuple(model.supported_efforts),
                            model.description,
                        )
                        for model in codex.models
                        if not model.hidden or model.id == include_hidden
                    )
                continue
            if provider == "gemini":
                gemini = self.gemini_cache_fn() if self.gemini_cache_fn else None
                discovered = frozenset(gemini.models) if gemini and gemini.verified else frozenset()
                aliases = ("auto", "pro", "flash", "flash-lite")
                models = tuple(dict.fromkeys([*aliases, *sorted(discovered)]))
                result.extend(AvailableModel(provider, model) for model in models)
                continue
            discovered = get_antigravity_models()
            models = tuple(dict.fromkeys([*ANTIGRAVITY_MODELS_ORDERED, *sorted(discovered)]))
            result.extend(AvailableModel(provider, model) for model in models)
        return tuple(result)

    def default_model_for_provider(self, provider: str) -> str:
        """Return the default model ID for a provider, or empty string if unknown."""
        if provider == "claude":
            return (
                self._config.model
                if self._config.provider == "claude" and self._config.model != AUTO_MODEL_SELECTOR
                else "sonnet"
            )
        if provider == "codex":
            preferred = self.preferred_models(provider)
            return preferred[0] if preferred else ""
        if provider == "gemini":
            return ""
        if provider == "antigravity":
            return "antigravity-default"
        return ""

    def resolve_router_target(  # noqa: C901
        self, provider: str, candidates: list[str], legacy_pin: str, effort: str
    ) -> SelectedModelTarget | None:
        """Resolve a stateless infrastructure router from the current inventory."""
        from ductor_bot.model_policy import SelectedModelTarget

        if provider == "codex":
            cache = self._codex_cache_fn() if self._codex_cache_fn else None
            if cache is None or not self.has_verified_inventory(provider):
                return None
        available = [
            item
            for item in self.available_models(include_hidden=legacy_pin)
            if item.provider == provider
        ]
        if not available:
            return None
        by_id = {item.model: item for item in available}
        preferred = [*candidates]
        if legacy_pin != AUTO_MODEL_SELECTOR:
            preferred.append(legacy_pin)
        if (
            legacy_pin != AUTO_MODEL_SELECTOR
            and legacy_pin not in by_id
            and not self.has_verified_inventory(provider)
            and not any(candidate in by_id for candidate in candidates)
        ):
            return None
        preferred.extend(self.preferred_models(provider))
        preferred.extend(sorted(by_id))
        for model in preferred:
            item = by_id.get(model)
            if item is None:
                continue
            chosen_effort = None
            if provider == "codex":
                if not item.reasoning_efforts:
                    continue
                chosen_effort = (
                    effort if effort in item.reasoning_efforts else item.reasoning_efforts[0]
                )
            if legacy_pin != AUTO_MODEL_SELECTOR and legacy_pin not in by_id:
                self._report_replacement("router", provider, legacy_pin, model)
            return SelectedModelTarget(
                model, provider, chosen_effort, automatic_model=model != legacy_pin
            )
        return None

    def resolve_session_directive(self, key: str) -> tuple[str, str] | None:
        """Resolve a ``@key`` directive to ``(provider, model)`` or ``None``.

        Handles three cases:
        - provider name (``@codex``) -> (provider, default_model)
        - known model   (``@opus``)  -> (inferred_provider, model)
        - unknown                    -> None
        """
        if key in ("claude", "codex", "gemini", "antigravity"):
            return key, self.default_model_for_provider(key)
        if self.is_known_model(key):
            provider = self._models.provider_for(key)
            return provider, key
        return None

    # -- Provider metadata for API --------------------------------------------

    def build_provider_info(
        self,
        codex_cache_obs: CodexCacheObserver | None = None,
    ) -> list[dict[str, object]]:
        """Build provider metadata for the API auth_ok response.

        Only includes authenticated providers.
        """
        provider_meta: dict[str, tuple[str, str]] = {
            "claude": ("Claude Code", "#F97316"),
            "gemini": ("Gemini", "#8B5CF6"),
            "codex": ("Codex", "#10B981"),
            "antigravity": ("Antigravity", "#3B82F6"),
        }
        providers: list[dict[str, object]] = []
        for pid in sorted(self._available_providers):
            name, color = provider_meta.get(pid, (pid.title(), "#A1A1AA"))
            models: list[str]
            if pid == "claude":
                models = sorted(CLAUDE_MODELS)
            elif pid == "gemini":
                gemini = get_gemini_models()
                models = sorted(gemini) if gemini else sorted(_GEMINI_ALIASES)
            elif pid == "codex":
                cache = codex_cache_obs.get_cache() if codex_cache_obs else None
                models = [m.id for m in cache.models] if cache and cache.models else []
            elif pid == "antigravity":
                antigravity = get_antigravity_models()
                models = sorted(antigravity) if antigravity else sorted(ANTIGRAVITY_MODELS)
            else:
                models = []
            providers.append({"id": pid, "name": name, "color": color, "models": models})
        return providers
