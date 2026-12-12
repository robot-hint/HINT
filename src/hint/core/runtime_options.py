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
    """Read how visual steering is passed to the policy.

    ``visual_steering_interface.mode`` is the inference setting. Older configs
    that still put ``semantic_intent_injection`` under ``task`` keep working.
    ``none`` keeps image resize and returns an all-zero attention matrix instead
    of a highlight or a real attention map.
    """
    section = config.get("visual_steering_interface") or {}
    if "mode" in section:
        raw = section.get("mode")
    else:
        raw = config.get("task", {}).get(
            "semantic_intent_injection", SEMANTIC_INTENT_HIGHLIGHTING
        )
    mode = str(raw or SEMANTIC_INTENT_HIGHLIGHTING).strip().lower()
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
    slow = config.get("agents", {}).get("slow", {})
    return slow.get("model", {}).get("backend") == "online_vlm"
