"""Hard boundary test: learners, LLM, and API must NEVER import engine.world.truth."""

from __future__ import annotations

import ast
from pathlib import Path

ENGINE_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_DIRS = ("twin", "causal", "decide", "llm", "api", "agent")
FORBIDDEN_TARGET = "engine.world.truth"
FORBIDDEN_ATTRS = ("benchmark_truth_record", "_truth")


def _scan_file(py_file: Path) -> list[str]:
    source = py_file.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(py_file))
    violations: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == FORBIDDEN_TARGET or alias.name.startswith(f"{FORBIDDEN_TARGET}."):
                    violations.append(f"{py_file}:{node.lineno} imports {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == FORBIDDEN_TARGET or mod.startswith(f"{FORBIDDEN_TARGET}."):
                violations.append(f"{py_file}:{node.lineno} imports from {mod}")
            if mod == "engine.world" and any(a.name == "truth" for a in node.names):
                violations.append(f"{py_file}:{node.lineno} imports truth from engine.world")
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
            violations.append(f"{py_file}:{node.lineno} accesses restricted attribute {node.attr}")
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and FORBIDDEN_TARGET in node.value
        ):
            violations.append(f"{py_file}:{node.lineno} references {FORBIDDEN_TARGET!r}")
    return violations


def test_learners_cannot_import_world_truth() -> None:
    violations: list[str] = []
    for subdir in FORBIDDEN_DIRS:
        folder = ENGINE_ROOT / subdir
        if not folder.exists():
            continue
        for py_file in sorted(folder.rglob("*.py")):
            violations.extend(_scan_file(py_file))
    assert not violations, "Truth leakage detected:\n" + "\n".join(violations)


def test_world_public_init_does_not_expose_truth() -> None:
    import engine.world as world_pkg

    assert not hasattr(world_pkg, "truth")
    assert not hasattr(world_pkg, "HiddenLatents")
    assert not hasattr(world_pkg, "TrueTransformerRecord")
