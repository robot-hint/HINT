"""Rendering and stage options shared by online and offline workflows."""

from __future__ import annotations

from typing import Any

SEMANTIC_INTENT_HIGHLIGHTING = "highlighting"
SEMANTIC_INTENT_ATTENTION = "attention"
SEMANTIC_INTENT_BOTH = "both"
SEMANTIC_INTENT_NONE = "none"
SEMANTIC_INTENT_INJECTION_MODES = {
    SEMANTIC_INTENT_HIGHLIGHTING,
    SEMANTIC_INTENT_ATTENTION,
    SEMANTIC_INTENT_BOTH,
    SEMANTIC_INTENT_NONE,
}


def semantic_intent_injection(config: dict[str, Any]) -> str:
    """Use both steering paths unless an inference or export preset overrides them."""
    interface = config.get("visual_steering_interface") or {}
    raw = interface.get("mode", config.get("task", {}).get("semantic_intent_injection"))
    mode = str(raw or SEMANTIC_INTENT_BOTH).strip().lower()
    if mode not in SEMANTIC_INTENT_INJECTION_MODES:
        known = ", ".join(sorted(SEMANTIC_INTENT_INJECTION_MODES))
        raise ValueError(f"unknown visual steering mode {mode!r}; expected one of: {known}")
    return mode


def injects_highlighting(mode: str) -> bool:
    """Whether the selected mode renders visual overlays."""
    return mode in (SEMANTIC_INTENT_HIGHLIGHTING, SEMANTIC_INTENT_BOTH)


def injects_attention(mode: str) -> bool:
    """Whether the selected mode exports attention guidance."""
    return mode in (SEMANTIC_INTENT_ATTENTION, SEMANTIC_INTENT_BOTH)


def skipped_stages(config: dict[str, Any]) -> set[str]:
    """Read the stages excluded from rendering and attention guidance."""
    return {
        str(stage).strip()
        for stage in config.get("stage_aware", {}).get("skip_stages", [])
    }


def joint_intent_enabled(config: dict) -> bool:
    """Allow a local model to use the same joint planner as hosted models."""
    slow = config.get("agents", {}).get("slow", {})
    return slow.get("joint_intent") is True or slow.get("model", {}).get("backend") == "online_vlm"
