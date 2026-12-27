# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Gym-free GPU Model Predictive Control (MPC) planners for EmbodiChain.

Provides receding- and shrinking-horizon planners operating over shared
trajectory parameterizations (such as
:class:`~embodichain.compute.trajectory.BSplineTrajectoryParam`) and
:class:`~embodichain.lab.sim.diff.DifferentiableDynamicsSession`:

- :class:`GradientMPCPlanner`: Zero-CPU-sync first-order analytic adjoint MPC
  with persistent warm-start state, momentum decay, and per-environment
  :class:`~embodichain.lab.sim.diff.BatchedOptGuardCfg` isolation.
- :class:`SamplingMPCPlanner`: Zero-order GPU-parallel sampling MPC supporting
  **MPPI**, **DIAL-MPC** (diffusion-inspired dual-level annealing), and
  **Predictive Sampling / Elite** selection under ``torch.no_grad()``.
"""

from __future__ import annotations

from .gradient import (
    GradientMPCCfg,
    GradientMPCPlanner,
)
from .sampling import (
    SamplingMPCCfg,
    SamplingMPCPlanner,
)
from .types import (
    MPCPlannerProtocol,
    MPCProblem,
    MPCStepResult,
    broadcast_functional_state,
    state_from_mujoco_repeated,
)

__all__ = [
    "GradientMPCCfg",
    "GradientMPCPlanner",
    "MPCPlannerProtocol",
    "MPCProblem",
    "MPCStepResult",
    "SamplingMPCCfg",
    "SamplingMPCPlanner",
    "broadcast_functional_state",
    "state_from_mujoco_repeated",
]
