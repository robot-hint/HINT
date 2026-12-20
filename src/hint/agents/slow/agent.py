"""Semantic task decisions and event-scoped target grounding prompts."""
from __future__ import annotations

from typing import Any
from dataclasses import asdict
import json

from hint.agents.slow.online_vlm_joint import OnlineVLMJoint
from hint.core.runtime_options import joint_intent_enabled
from hint.core.contracts import Event, IntentProposal
from hint.tools.vlm.backend import get_vlm_backend, use_vlm_backend


class SlowAgent:
    def __init__(self, config: dict[str, Any], *, model=None):
        self.config = config
        self.model = model
        if config.get("closed_loop", {}).get("enabled") and not joint_intent_enabled(config):
            raise ValueError("closed_loop requires an online_vlm slow agent")
        self.reset()

    def reset(self) -> None:
        self.joint = OnlineVLMJoint(self.config, self.model) if joint_intent_enabled(self.config) else None
        self._phrases: dict[tuple, str] = {}

    def initialize(self, *, image, dino_client, recognition_padding: int = 4, task_context=None):
        self.reset()
        if self.joint:
            return self.joint.plan(image, task_context)
        from hint.tasks import get_task_handler
        model = self.model or get_vlm_backend(self.config)
        with use_vlm_backend(model):
            return get_task_handler(config=self.config).build_initial_state(
                image=image, dino_client=dino_client, config=self.config,
                recognition_padding=recognition_padding, task_context=task_context,
            )

    def target_phrase(self, *, decision, images, task_state, task_instruction=None,
                      event: Event = Event.CONTINUE) -> str:
        if self.joint:
            return self.joint.prepare(task_state, decision, event)
        from hint.agents.slow.task_manager.manager import resolve_target_phrase
        # Rule-only defaults retain the existing output without loading a model.
        generate = self.config.get("vlm", {}).get("generate_prompt", False)
        if not generate:
            return resolve_target_phrase(decision=decision, images=images, task_state=task_state,
                                         task_instruction=task_instruction, config=self.config)
        key = (task_state.progress_idx, task_state.target_block_id,
               task_state.target_placement_id, decision.confirmed_stage, task_instruction)
        if event in {Event.INITIALIZE, Event.SUBTASK_COMPLETED, Event.EXECUTION_FAILED}:
            self._phrases.clear()
        if key not in self._phrases:
            with use_vlm_backend(self.model or get_vlm_backend(self.config)):
                self._phrases[key] = resolve_target_phrase(
                    decision=decision, images=images, task_state=task_state,
                    task_instruction=task_instruction, config=self.config,
                )
        return self._phrases[key]

    def revise(self, *, images, task_state, event: Event) -> IntentProposal:
        """Reassess a subtask after explicit completion/failure evidence.

        Proposals are restricted to the known scene and plan. The runtime owns
        validation and state mutation; this method does not advance the cursor.
        """
        prompt = (
            f"Reassess robot intent after event {event.value}.\n"
            f"Camera order: {list(images)}\nExecution context: {json.dumps(asdict(task_state))}\n"
            "Choose a subtask_index from target_labels and target_id/placement_id from the scene. "
            "After failure, retry or revise based on the images. After completion, choose the next "
            "unfinished subtask. For a finished task use subtask_index equal to the number of "
            "target_labels, null IDs, and empty instruction/target. Return only JSON with fields "
            '"subtask_index", "target_id", "placement_id", "instruction", "target". '
            "The instruction describes the operation; target is a short visual grounding phrase."
        )
        text = (self.model or get_vlm_backend(self.config)).generate(
            list(images.values()), prompt,
            max_new_tokens=int(self.config.get("agents", {}).get("slow", {}).get("max_new_tokens", 512)),
        )
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0]
        return IntentProposal(**json.loads(text))
