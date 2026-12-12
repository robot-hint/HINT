"""Locate an already committed target without changing the task plan."""
from __future__ import annotations

import json

from hint.agents.slow.semantic_grounder.selection import GroundingSelection, select_normalized_box

_GROUND = """Tightly box the indicated target in this camera view. For object_to_pick exclude its
holder. For destination box only the placement area, slot or matching hole. Compare candidates
by color and outline. A rectangle has four straight sides and no notch, unlike a circle or L shape.
Return only [x1,y1,x2,y2] normalized 0–1000 over the whole image, or null if uncertain.
Input: """


def ground_target(image, context, *, ask, max_area, localized) -> GroundingSelection | None:
    def locate(prompt):
        return select_normalized_box(ask(image, prompt), image.size, max_area=max_area, source="joint_intent")

    if localized:
        short = (f"Tightly box {json.dumps(context['target'])} in this image, excluding its holder and other objects. "
                 "Return only [x1,y1,x2,y2] normalized 0–1000, or null if uncertain.")
        try:
            selection = locate(short)
            if selection:
                return selection
        except ValueError:
            pass  # Retry with the locked instruction and role.
    return locate(_GROUND + json.dumps(context, ensure_ascii=False))
