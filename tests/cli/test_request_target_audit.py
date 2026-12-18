"""Keep every runtime CLI request explicit about its target and origin."""

from __future__ import annotations

import ast
from pathlib import Path


def test_runtime_request_constructors_bind_target_and_origin() -> None:
    root = Path(__file__).resolve().parents[2] / "ductor_bot"
    omissions: list[str] = []
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            if not isinstance(node.func, ast.Name) or node.func.id != "AgentRequest":
                continue
            passed = {keyword.arg for keyword in node.keywords}
            required = {"provider_override", "model_override", "model_selection_origin"}
            missing = required - passed
            if missing:
                omissions.append(f"{path.relative_to(root)}:{node.lineno}: {sorted(missing)}")
    assert not omissions, "Runtime requests must bind target and origin: " + "; ".join(omissions)
