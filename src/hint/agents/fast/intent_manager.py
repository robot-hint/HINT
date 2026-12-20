"""Maintain a committed target across routed camera views."""
from hint.agents.fast.tracking.manager import TrackingManager
from hint.core.contracts import GroundingSnapshot


class IntentManager:
    def __init__(self, config):
        self.tracking = TrackingManager(config)

    def reset(self):
        self.tracking.reset()

    def update(self, *, images, active_cameras, **grounding):
        self.tracking.update_existing(images, active_cameras=active_cameras)
        self.tracking.apply_stage_decision(images=images, **grounding)

    def snapshot(self, *, episode_id, intent_version, frame_id, cameras):
        states = self.tracking.states
        return GroundingSnapshot(
            episode_id, intent_version, frame_id,
            {camera: states[camera].mask.copy() for camera in cameras
             if states[camera].valid and states[camera].mask is not None},
            {camera: states[camera].score for camera in cameras},
        )
