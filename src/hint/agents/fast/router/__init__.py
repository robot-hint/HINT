"""Manipulation-pattern prediction, training, annotation, evaluation, and runtime.

The package is intentionally split by responsibility:

``runtime``
    Stage sources, stabilization and routing. Online prediction lives in
    ``hint.agents.fast.monitor``.
``models`` and ``data``
    Shared model and LeRobot dataset implementations.
``train``, ``annotation``, and ``evaluation``
    Command-line workflows. Train with ``python -m hint.agents.fast.router.train``; annotate and
    evaluate with ``python -m hint.agents.fast.router.<area>.<command>``.
"""

from __future__ import annotations
