"""Visual token priors; geometry defaults preserve existing OpenPI datasets."""
from __future__ import annotations
from collections.abc import Sequence
from typing import Any
import numpy as np

from hint.interface.geometry import (
    DEFAULT_MODEL_INPUT_RESOLUTION, VIT_PATCH_SIZE, normalize_model_input_resolution,
    resolve_model_input_resolution, resolve_output_resolution, patch_grid_shape,
    bbox_to_model_space, resize_policy_image,
)


def bbox_to_patch_attention_map(
    bbox_xyxy: Sequence[float] | None,
    *,
    source_size: tuple[int, int],
    model_input_resolution: tuple[int, int] = DEFAULT_MODEL_INPUT_RESOLUTION,
) -> tuple[np.ndarray, tuple[float, float, float, float] | None]:
    """Return per-patch bbox coverage weights and its model-space bbox."""
    target_height, target_width = normalize_model_input_resolution(model_input_resolution)
    grid_height, grid_width = patch_grid_shape((target_height, target_width))
    empty = np.zeros((grid_height, grid_width), dtype=np.float32)
    if bbox_xyxy is None:
        return empty, None

    model_bbox = bbox_to_model_space(
        bbox_xyxy,
        source_size=source_size,
        model_input_resolution=(target_height, target_width),
    )
    if model_bbox is None:
        return empty, None

    x1, y1, x2, y2 = model_bbox
    patch_left = np.arange(grid_width, dtype=np.float32) * VIT_PATCH_SIZE
    patch_top = np.arange(grid_height, dtype=np.float32) * VIT_PATCH_SIZE
    overlap_x = np.maximum(
        0.0,
        np.minimum(patch_left + VIT_PATCH_SIZE, x2) - np.maximum(patch_left, x1),
    )
    overlap_y = np.maximum(
        0.0,
        np.minimum(patch_top + VIT_PATCH_SIZE, y2) - np.maximum(patch_top, y1),
    )
    weights = np.outer(overlap_y, overlap_x) / float(VIT_PATCH_SIZE**2)
    return np.clip(weights, 0.0, 1.0).astype(np.float32), model_bbox


def zero_attention_payload(
    model_input_resolution: tuple[int, int] = DEFAULT_MODEL_INPUT_RESOLUTION,
) -> dict[str, Any]:
    """All-zero ViT attention matrix used when visual steering is off."""
    resolution = normalize_model_input_resolution(model_input_resolution)
    grid_height, grid_width = patch_grid_shape(resolution)
    attention_map = np.zeros((grid_height, grid_width), dtype=np.float32)
    return {
        "spatial_encoding": "vit_patch_attention",
        "attention_map": attention_map.tolist(),
        "grid_size": [grid_height, grid_width],
        "model_input_resolution": list(resolution),
        "patch_size": [VIT_PATCH_SIZE, VIT_PATCH_SIZE],
        "model_bbox_xyxy": None,
        "valid": False,
        "source_size": list(resolution),
        "grounding_method": "none",
        "temporal_age": 0,
    }


def patch_attention_payload(
    bbox_xyxy: Sequence[float] | None,
    *,
    source_size: tuple[int, int],
    model_input_resolution: tuple[int, int],
    grounding_method: str,
    temporal_age: int = 0,
) -> dict[str, Any]:
    """Build the online JSON representation consumed directly by policies."""
    resolution = normalize_model_input_resolution(model_input_resolution)
    attention_map, model_bbox = bbox_to_patch_attention_map(
        bbox_xyxy,
        source_size=source_size,
        model_input_resolution=resolution,
    )
    return {
        "spatial_encoding": "vit_patch_attention",
        "attention_map": attention_map.tolist(),
        "grid_size": list(attention_map.shape),
        "model_input_resolution": list(resolution),
        "patch_size": [VIT_PATCH_SIZE, VIT_PATCH_SIZE],
        "model_bbox_xyxy": list(model_bbox) if model_bbox is not None else None,
        "valid": model_bbox is not None,
        "source_size": list(source_size),
        "grounding_method": str(grounding_method),
        "temporal_age": int(temporal_age),
    }
