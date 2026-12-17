"""Validated per-session Codex context choices."""

from __future__ import annotations

from ductor_bot.cli.codex_discovery import CodexModelInfo


def resolve_context_window(choice: str, model: CodexModelInfo | None) -> int | None:
    """Return a safe explicit window, or None for the model default."""
    if choice == "auto":
        return None
    if model is None or model.context_window is None:
        raise ValueError("Context metadata is unavailable for this model")
    maximum = model.max_context_window or model.context_window
    if choice == "max":
        return maximum
    if not choice.isascii() or not choice.isdecimal():
        raise ValueError("Use auto, max, or a token count")
    requested = int(choice)
    if requested < 8192 or requested > maximum:
        raise ValueError(f"Context must be between 8192 and {maximum} tokens")
    return requested


def context_description(
    model: CodexModelInfo,
    *,
    default_label: str = "Default",
    maximum_label: str = "Maximum",
    effective_label: str = "effective",
) -> str:
    """Show model default, maximum, and effective usable context."""
    nominal = model.context_window
    if nominal is None:
        return "Context metadata unavailable"
    maximum = model.max_context_window or nominal
    percent = model.effective_context_window_percent
    effective = f"; {effective_label} {nominal * percent // 100:,}" if percent else ""
    max_effective = f"; {effective_label} {maximum * percent // 100:,}" if percent else ""
    return f"{default_label} {nominal:,}{effective}; {maximum_label} {maximum:,}{max_effective}"
