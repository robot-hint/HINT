"""Compatibility imports for callers using the original predictor path."""
from hint.agents.fast.monitor.router_monitor import RouterMonitor as OnlineStagePredictor, build_stage_predictor
from hint.agents.fast.monitor.types import StagePrediction, StagePredictor

__all__ = ["OnlineStagePredictor", "StagePrediction", "StagePredictor", "build_stage_predictor"]
