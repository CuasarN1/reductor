"""Named background sessions with follow-up support and JSON persistence."""

from __future__ import annotations

import asyncio
import logging
import secrets
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from ductor_bot.infra.json_store import atomic_json_save, load_json
from ductor_bot.model_policy import SelectedModelTarget

logger = logging.getLogger(__name__)

_ADJECTIVES: tuple[str, ...] = (
    "bold",
    "blue",
    "calm",
    "cool",
    "dark",
    "deep",
    "fast",
    "firm",
    "glad",
    "gold",
    "keen",
    "kind",
    "late",
    "lean",
    "live",
    "long",
    "loud",
    "mint",
    "neat",
    "next",
    "pale",
    "pure",
    "rare",
    "real",
    "red",
    "rich",
    "safe",
    "slim",
    "soft",
    "tall",
    "tidy",
    "tiny",
    "true",
    "vast",
    "warm",
    "wild",
    "wise",
    "wry",
    "zen",
    "zinc",
)

_NOUNS: tuple[str, ...] = (
    "ant",
    "ape",
    "bat",
    "bay",
    "bee",
    "cat",
    "cod",
    "cow",
    "cub",
    "doe",
    "eel",
    "elk",
    "elm",
    "emu",
    "fin",
    "fly",
    "fox",
    "gem",
    "gnu",
    "gull",
    "hare",
    "hawk",
    "ibis",
    "jay",
    "koi",
    "lark",
    "lynx",
    "mole",
    "moth",
    "newt",
    "oak",
    "orb",
    "orca",
    "owl",
    "paw",
    "pike",
    "puma",
    "ray",
    "seal",
    "star",
    "swan",
    "toad",
    "vole",
    "wasp",
    "wolf",
    "wren",
    "yak",
)

MAX_SESSIONS_PER_CHAT = 10

_MAX_NAME_ATTEMPTS = 50


def generate_name(existing: set[str]) -> str:
    """Generate a unique compact name (e.g. 'redowl') not in *existing*."""
    for _ in range(_MAX_NAME_ATTEMPTS):
        name = f"{secrets.choice(_ADJECTIVES)}{secrets.choice(_NOUNS)}"
        if name not in existing:
            return name
    # Fallback: append digit
    base = f"{secrets.choice(_ADJECTIVES)}{secrets.choice(_NOUNS)}"
    for i in range(2, 100):
        candidate = f"{base}{i}"
        if candidate not in existing:
            return candidate
    msg = "Could not generate unique session name"
    raise RuntimeError(msg)


@dataclass(slots=True)
class NamedSession:
    """State for a named background session."""

    name: str
    chat_id: int
    provider: str
    model: str
    session_id: str
    prompt_preview: str
    status: str  # "running" | "idle" | "ended"
    created_at: float
    message_count: int = 0
    last_prompt: str = ""
    transport: str = "tg"
    reasoning_effort: str = ""
    user_id: int | None = None
    context_window: int | None = None
    context_signature: str = ""
    preferred_model: str = ""
    automatic_model: bool = False
    previous_session_id: str = ""
    binding_history: tuple[dict[str, str], ...] = ()


def _session_from_dict(data: dict[str, Any]) -> NamedSession:
    """Reconstruct a NamedSession from a JSON-serialized dict."""
    return NamedSession(
        name=str(data.get("name", "")),
        chat_id=int(data.get("chat_id", 0)),
        provider=str(data.get("provider", "")),
        model=str(data.get("model", "")),
        session_id=str(data.get("session_id", "")),
        prompt_preview=str(data.get("prompt_preview", "")),
        status=str(data.get("status", "ended")),
        created_at=float(data.get("created_at", 0.0)),
        message_count=int(data.get("message_count", 0)),
        last_prompt=str(data.get("last_prompt", data.get("prompt_preview", ""))),
        transport=str(data.get("transport", "tg")),
        reasoning_effort=str(data.get("reasoning_effort", "")),
        user_id=(int(data["user_id"]) if data.get("user_id") is not None else None),
        context_window=data.get("context_window"),
        context_signature=str(data.get("context_signature", "")),
        preferred_model=str(data.get("preferred_model", "")),
        automatic_model=data.get("automatic_model", False) is not False,
        binding_history=tuple(data.get("binding_history", [])),
        previous_session_id=str(data.get("previous_session_id", "")),
    )


class NamedSessionRegistry:
    """Registry of named sessions with JSON persistence.

    Sessions survive bot restarts. On startup, sessions with status
    ``"running"`` are downgraded to ``"idle"`` (the CLI process is gone
    but the CLI session ID may still be valid for ``--resume``).
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = asyncio.Lock()
        self._sessions: dict[tuple[int, str], NamedSession] = {}
        self._recovered_running: dict[tuple[int, str], NamedSession] = {}
        self._load()

    def _load(self) -> None:
        """Load sessions from JSON on disk."""
        raw = load_json(self._path)
        if not raw:
            return
        entries: list[dict[str, Any]] = raw.get("sessions", [])
        for entry in entries:
            ns = _session_from_dict(entry)
            if ns.status == "ended" or not ns.name:
                continue
            # Downgrade stale "running" to "idle" after restart
            if ns.status == "running":
                self._recovered_running[(ns.chat_id, ns.name)] = replace(ns, status="idle")
                ns.status = "idle"
            self._sessions[(ns.chat_id, ns.name)] = ns
        logger.info("Loaded %d named sessions from %s", len(self._sessions), self._path)

    def _persist(self) -> None:
        """Write all non-ended sessions to JSON."""
        entries = [asdict(ns) for ns in self._sessions.values() if ns.status != "ended"]
        atomic_json_save(self._path, {"sessions": entries})

    def create(  # noqa: PLR0913
        self,
        chat_id: int,
        provider: str,
        model: str,
        prompt_preview: str,
        *,
        transport: str = "tg",
        reasoning_effort: str = "",
        preferred_model: str = "",
        automatic_model: bool = False,
        user_id: int | None = None,
        context_window: int | None = None,
        context_signature: str = "",
    ) -> NamedSession:
        """Create a new named session. Raises ValueError if limit exceeded."""
        active = self.active_names(chat_id)
        if len(active) >= MAX_SESSIONS_PER_CHAT:
            msg = f"Too many sessions ({MAX_SESSIONS_PER_CHAT} max)"
            raise ValueError(msg)

        name = generate_name(active)
        session = NamedSession(
            name=name,
            chat_id=chat_id,
            provider=provider,
            model=model,
            session_id="",
            prompt_preview=prompt_preview[:60],
            status="running",
            created_at=time.time(),
            transport=transport,
            reasoning_effort=reasoning_effort,
            preferred_model=preferred_model,
            automatic_model=automatic_model,
            user_id=user_id,
            context_window=context_window,
            context_signature=context_signature,
        )
        self._sessions[(chat_id, name)] = session
        self._persist()
        logger.info(
            "Named session created name=%s chat=%d provider=%s",
            name,
            chat_id,
            provider,
        )
        return session

    def bind_execution(
        self,
        session: NamedSession,
        target: SelectedModelTarget,
        window: int | None,
        signature: str,
        prompt: str,
    ) -> NamedSession:
        """Commit a complete binding before launch. Never reuse a displaced ID."""
        key = (session.chat_id, session.name)
        if self._sessions.get(key) is not session or session.status == "ended":
            raise ValueError("Named session changed during routing")
        changed = (
            (session.provider, session.model) != (target.provider, target.model)
            or session.context_window != window
            or (
                bool(signature)
                and not signature.endswith(":unknown")
                and session.context_signature != signature
            )
        )
        bound = replace(
            session,
            provider=target.provider,
            model=target.model,
            preferred_model=target.preferred_model,
            automatic_model=target.automatic_model,
            reasoning_effort=target.reasoning_effort or "",
            context_window=window,
            context_signature=(
                signature if changed or not session.context_signature else session.context_signature
            ),
            session_id="" if changed else session.session_id,
            binding_history=session.binding_history
            + (
                (
                    {
                        "model": session.model,
                        "provider": session.provider,
                        "session_id": session.session_id,
                        "context": session.context_signature,
                    },
                )
                if changed and session.session_id
                else ()
            ),
            previous_session_id=(
                session.session_id
                if changed and session.session_id
                else session.previous_session_id
            ),
            status="running",
            last_prompt=prompt[:4000],
        )
        updated = {**self._sessions, key: bound}
        data = {
            "sessions": [
                {**asdict(ns), "binding_history": list(ns.binding_history)}
                for ns in updated.values()
                if ns.status != "ended"
            ]
        }
        try:
            atomic_json_save(self._path, data, durable=True)
        except OSError:
            if load_json(self._path) == data:
                self._sessions = updated
            raise
        self._sessions = updated
        return bound

    def set_context_window(
        self, chat_id: int, name: str, window: int | None, signature: str = ""
    ) -> bool:
        """Split a named Codex session when a new context choice takes effect."""
        session = self._sessions[(chat_id, name)]
        if session.context_window == window and (
            not signature or session.context_signature == signature
        ):
            return False
        session.context_window = window
        session.context_signature = signature
        session.session_id = ""
        self._persist()
        return True

    def get(self, chat_id: int, name: str) -> NamedSession | None:
        """Look up a named session (any status)."""
        return self._sessions.get((chat_id, name))

    def list_active(self, chat_id: int) -> list[NamedSession]:
        """Return all non-ended sessions for *chat_id*, ordered by creation."""
        return sorted(
            (s for s in self._sessions.values() if s.chat_id == chat_id and s.status != "ended"),
            key=lambda s: s.created_at,
        )

    def end_session(self, chat_id: int, name: str) -> bool:
        """Mark a session as ended. Returns True if found and ended."""
        ns = self._sessions.get((chat_id, name))
        if ns is None or ns.status == "ended":
            return False
        ns.status = "ended"
        self._persist()
        logger.info("Named session ended name=%s chat=%d", name, chat_id)
        return True

    def end_all(self, chat_id: int) -> int:
        """End all active sessions for *chat_id*. Returns count ended."""
        count = 0
        for ns in self._sessions.values():
            if ns.chat_id == chat_id and ns.status != "ended":
                ns.status = "ended"
                count += 1
        if count:
            self._persist()
            logger.info("All named sessions ended chat=%d count=%d", chat_id, count)
        return count

    def release(self, session: NamedSession) -> None:
        """Release only this dispatch's running marker, including spawn failures."""
        if self.get(session.chat_id, session.name) is session and session.status == "running":
            session.status = "idle"
            self._persist()

    def update_after_response(
        self,
        chat_id: int,
        name: str,
        session_id: str,
        *,
        status: str = "idle",
    ) -> None:
        """Update session state after a CLI response."""
        ns = self._sessions.get((chat_id, name))
        if ns is None:
            return
        if session_id and ns.session_id and session_id != ns.session_id:
            ns.previous_session_id = ns.session_id
            ns.binding_history += (
                {
                    "model": ns.model,
                    "provider": ns.provider,
                    "session_id": ns.session_id,
                    "context": ns.context_signature,
                },
            )
        if session_id:
            ns.session_id = session_id
        ns.message_count += 1
        ns.status = status
        self._persist()

    def add(self, session: NamedSession) -> None:
        """Add a pre-built session to the registry and persist.

        Use this when the caller needs full control over the session name
        and fields (e.g. inter-agent sessions with deterministic names).
        """
        self._sessions[(session.chat_id, session.name)] = session
        self._persist()

    def mark_running(self, chat_id: int, name: str, prompt: str) -> None:
        """Mark a session as running and store the prompt for recovery."""
        ns = self._sessions.get((chat_id, name))
        if ns is None:
            return
        ns.status = "running"
        ns.last_prompt = prompt[:4000]
        self._persist()

    def update_reasoning_effort(self, chat_id: int, name: str, effort: str) -> None:
        """Persist the selected Codex effort for future session resumes."""
        ns = self._sessions.get((chat_id, name))
        if ns is None or ns.reasoning_effort == effort:
            return
        ns.reasoning_effort = effort
        self._persist()

    def pop_recovered_running(self, chat_id: int | None = None) -> list[NamedSession]:
        """Return sessions that were running at last shutdown, then clear them.

        If *chat_id* is given, only return sessions for that chat.
        Excludes inter-agent sessions (``ia-`` prefix).
        """
        results: list[NamedSession] = []
        to_remove: list[tuple[int, str]] = []
        for key, ns in self._recovered_running.items():
            if chat_id is not None and ns.chat_id != chat_id:
                continue
            if ns.name.startswith("ia-"):
                continue
            results.append(ns)
            to_remove.append(key)
        if to_remove:
            # Persist the idle state so later restarts do not notify again.
            self._persist()
        for key in to_remove:
            del self._recovered_running[key]
        return sorted(results, key=lambda s: s.created_at)

    def active_names(self, chat_id: int) -> set[str]:
        """Return the set of active session names for collision checks."""
        return {
            s.name for s in self._sessions.values() if s.chat_id == chat_id and s.status != "ended"
        }
