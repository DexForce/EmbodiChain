embodichain.lab.sim.mpc
=======================

.. automodule:: embodichain.lab.sim.mpc

Overview
--------

Gym-free GPU Model Predictive Control (MPC) planners operating over shared
spline trajectory parameterizations and
:class:`~embodichain.lab.sim.diff.DifferentiableDynamicsSession`:

- :class:`~embodichain.lab.sim.mpc.gradient.GradientMPCPlanner`: Zero-CPU-sync
  first-order receding- and shrinking-horizon MPC with warm-start shifting,
  momentum decay, and per-environment
  :class:`~embodichain.lab.sim.diff.BatchedOptGuardCfg` isolation.
- :class:`~embodichain.lab.sim.mpc.sampling.SamplingMPCPlanner`: GPU-parallel
  zero-order sampling MPC supporting **MPPI**, **DIAL-MPC** (diffusion-inspired
  dual-level annealing), and **Predictive Sampling / Elite** selection under
  ``torch.no_grad()``.

.. currentmodule:: embodichain.lab.sim.mpc

.. autosummary::
   :nosignatures:

   MPCProblem
   MPCStepResult
   MPCPlannerProtocol
   GradientMPCCfg
   GradientMPCPlanner
   SamplingMPCCfg
   SamplingMPCPlanner
   broadcast_functional_state
   state_from_mujoco_repeated

embodichain.lab.sim.mpc.types
-----------------------------

Shared problem contracts, step outputs, planner protocol, and batched
multi-arena state broadcasting utilities.

.. currentmodule:: embodichain.lab.sim.mpc.types

.. autosummary::
   :nosignatures:

   MPCProblem
   MPCStepResult
   MPCPlannerProtocol
   broadcast_functional_state
   state_from_mujoco_repeated

.. autoclass:: MPCProblem
   :members:
   :no-autosummary:

.. autoclass:: MPCStepResult
   :members:
   :no-autosummary:

.. autoclass:: MPCPlannerProtocol
   :members:
   :no-autosummary:

.. autofunction:: broadcast_functional_state

.. autofunction:: state_from_mujoco_repeated

embodichain.lab.sim.mpc.gradient
--------------------------------

Zero-CPU-sync first-order receding- and shrinking-horizon gradient MPC planner.

.. currentmodule:: embodichain.lab.sim.mpc.gradient

.. autosummary::
   :nosignatures:

   GradientMPCCfg
   GradientMPCPlanner

.. autoclass:: GradientMPCCfg
   :members:
   :no-autosummary:

.. autoclass:: GradientMPCPlanner
   :members:
   :no-autosummary:

embodichain.lab.sim.mpc.sampling
--------------------------------

GPU-parallel zero-order sampling MPC planner supporting MPPI, DIAL-MPC, and
Predictive Sampling / Elite selection under ``torch.no_grad()``.

.. currentmodule:: embodichain.lab.sim.mpc.sampling

.. autosummary::
   :nosignatures:

   SamplingMPCCfg
   SamplingMPCPlanner

.. autoclass:: SamplingMPCCfg
   :members:
   :no-autosummary:

.. autoclass:: SamplingMPCPlanner
   :members:
   :no-autosummary:
