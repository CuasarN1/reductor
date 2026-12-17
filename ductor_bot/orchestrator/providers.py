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
        if candidate in self._known_model_ids:
            return True
        codex = self._codex_cache_fn() if self._codex_cache_fn else None
        return bool(codex and codex.validate_model(candidate))

    def has_verified_inventory(self, provider: str) -> bool:
        """Whether model absence is meaningful for this provider right now."""
        if provider == "codex":
            cache = self._codex_cache_fn() if self._codex_cache_fn else None
            return (
                cache is not None and cache.is_hardcoded_fallback is not True and bool(cache.models)
            )
        return provider in self._available_providers

    def is_available_model(self, provider: str, model: str) -> bool:
        """Return whether an authenticated provider exposes *model* locally."""
        if (
            provider not in self._available_providers
            or self._models.provider_for(model) != provider
        ):
            return False
        return any(
            item.provider == provider and item.model == model for item in self.available_models()
        )

    def available_models(self) -> tuple[AvailableModel, ...]:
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
                if codex is not None and codex.is_hardcoded_fallback is not True:
                    result.extend(
                        AvailableModel(
                            provider,
                            model.id,
                            tuple(model.supported_efforts),
                            model.description,
                        )
                        for model in codex.models
                    )
                continue
            if provider == "gemini":
                discovered = get_gemini_models()
                aliases = ("auto", "pro", "flash", "flash-lite")
                models = tuple(dict.fromkeys([*aliases, *sorted(discovered)]))
                result.extend(AvailableModel(provider, model) for model in models)
                continue
            discovered = get_antigravity_models()
            models = tuple(dict.fromkeys([*ANTIGRAVITY_MODELS_ORDERED, *sorted(discovered)]))
            result.extend(AvailableModel(provider, model) for model in models)
        return tuple(result)

    def default_model_for_provider(self, provider: str) -> str:  # noqa: PLR0911
        """Return the default model ID for a provider, or empty string if unknown."""
        if provider == "claude":
            return (
                self._config.model
                if self._config.provider == "claude" and self._config.model != AUTO_MODEL_SELECTOR
                else "sonnet"
            )
        if provider == "codex":
            codex = self._codex_cache_fn() if self._codex_cache_fn else None
            if codex and codex.is_hardcoded_fallback is not True:
                for m in codex.models:
                    if m.is_default:
                        return m.id
                for m in codex.models:
                    if m.is_recommended:
                        return m.id
            return ""
        if provider == "gemini":
            return ""
        if provider == "antigravity":
            return "antigravity-default"
        return ""

    def resolve_router_target(
        self, provider: str, candidates: list[str], legacy_pin: str, effort: str
    ) -> SelectedModelTarget | None:
        """Resolve a stateless infrastructure router from the current inventory."""
        from ductor_bot.model_policy import SelectedModelTarget

        if provider == "codex":
            cache = self._codex_cache_fn() if self._codex_cache_fn else None
            if cache is None or cache.is_hardcoded_fallback is True:
                return None
        available = [item for item in self.available_models() if item.provider == provider]
        if not available:
            return None
        by_id = {item.model: item for item in available}
        preferred = [*candidates]
        if legacy_pin != AUTO_MODEL_SELECTOR:
            preferred.append(legacy_pin)
        preferred.append(self.default_model_for_provider(provider))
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
            logger.info(
                "Router target resolved provider=%s model=%s effort=%s",
                provider,
                model,
                chosen_effort,
            )
            return SelectedModelTarget(model, provider, chosen_effort)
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
