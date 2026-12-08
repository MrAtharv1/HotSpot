"""Phase 13 bounded dispatch agent with validated tools and zero causal authority."""

from __future__ import annotations

from engine.agent.tools import (
    TOOL_SPECS,
    AgentToolError,
    AgentToolSpec,
    ToolDispatcher,
    wrap_untrusted_note,
)

__all__ = [
    "AGENT_CONTRACT_VERSION",
    "AgentToolError",
    "AgentToolSpec",
    "TOOL_SPECS",
    "ToolDispatcher",
    "run_dispatch_agent",
    "wrap_untrusted_note",
]

AGENT_CONTRACT_VERSION = "1.1.0"


def run_dispatch_agent(*args: object, **kwargs: object) -> dict[str, object]:
    """Lazy wrapper delegating to `engine.agent.runner.run_dispatch_agent`."""
    from engine.agent.runner import run_dispatch_agent as _run

    return _run(*args, **kwargs)  # type: ignore[arg-type, return-value]
