embodichain.lab.sim.motion.planners
==========================================

.. automodule:: embodichain.lab.sim.motion.planners

  .. rubric:: Classes

  .. autosummary::
    BasePlannerCfg
    BasePlanner
    ToppraPlannerCfg
    ToppraPlanner
    TrapezoidalPlanOptions
    TrapezoidalPlannerCfg
    TrapezoidalPlanner
    TrajectorySampleMethod
    MovePart
    MoveType
    PlanResult
    RejectedMotionCandidate
    MotionRecoveryTrace
    PlanState

.. currentmodule:: embodichain.lab.sim.motion.planners

Base Planner
------------

.. autoclass:: BasePlannerCfg
    :members:
    :exclude-members: __init__, copy, replace, to_dict, validate

.. autoclass:: BasePlanner
    :members:
    :inherited-members:
    :show-inheritance:

Toppra Planner
--------------

.. autoclass:: ToppraPlannerCfg
    :members:
    :exclude-members: __init__, copy, replace, to_dict, validate

.. autoclass:: ToppraPlanner
    :members:
    :inherited-members:
    :show-inheritance:

Trapezoidal Planner
-------------------

The trapezoidal planner applies either acceleration-limited trapezoidal timing
or jerk-limited Double-S timing to batched, piecewise-linear joint paths. Use
``TrapezoidalPlanOptions.minimum_duration`` to slow a trajectory without
changing its path or violating derivative limits.
For densely interpolated straight paths, set ``stop_at_waypoints=False`` to
remove redundant same-direction interior points while preserving real corners.
``backend="auto"`` selects Warp profile construction and sampling for CUDA
float32 inputs and retains the Torch reference implementation for CPU or
float64. The Warp path builds trapezoidal or Double-S phases in parallel per
batch segment, then evaluates scalar samples and composes all joints.
Both backends avoid a dense sample-by-segment lookup tensor: Torch uses batched
``searchsorted``, while Warp performs one binary lookup per batch sample before
parallel joint composition.
Torch also gathers profile coefficients directly by selected phase, avoiding
full sample-by-phase copies of position, velocity, acceleration, and jerk data.
All-stationary batches use a hold fast path and skip constraint projection,
profile construction, segment lookup, and backend dispatch.
Through ``MotionGenerator``, the planner consumes ``start_qpos`` plus sparse
joint goals without generic pre-interpolation. Its native sample grid,
velocities, accelerations, timing, and constraint report are preserved.

.. autoclass:: TrapezoidalPlanOptions
    :members:
    :exclude-members: __init__, copy, replace, to_dict, validate

.. autoclass:: TrapezoidalPlannerCfg
    :members:
    :exclude-members: __init__, copy, replace, to_dict, validate

.. autoclass:: TrapezoidalPlanner
    :members:
    :inherited-members:
    :show-inheritance:

Example
~~~~~~~

Select the Double-S profile when jerk continuity is required while retaining
the same ``MotionGenerator`` entry point::

    generator = MotionGenerator(
        MotionGenCfg(
            planner_cfg=TrapezoidalPlannerCfg(robot_uid=robot.uid),
        )
    )
    result = generator.generate(
        [PlanState.from_qpos(goal)],
        MotionGenOptions(
            start_qpos=start,
            plan_opts=TrapezoidalPlanOptions(
                profile="double_s",
                constraints={
                    "velocity": 0.5,
                    "acceleration": 1.0,
                    "jerk": 3.0,
                },
                sample_interval=200,
                stop_at_waypoints=False,
                backend="auto",
            )
        ),
    )

The complete batched simulation example is
``embodichain run-example sim/motion/planners/trapezoidal_planner``.
Pass ``--backend torch`` or ``--backend warp`` to compare implementations.
For repeatable timing and memory measurements, run
``scripts/benchmark/motion_generation/trapezoidal_planner.py``.

Utilities
---------

.. autoclass:: TrajectorySampleMethod
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: MovePart
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: MoveType
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: PlanResult
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: RejectedMotionCandidate
    :members:

.. autoclass:: MotionRecoveryTrace
    :members:

``PlanResult.recovery`` is an optional immutable receipt for one linear motion
request. It records actual sample-count attempts and whether continuous IK
supplied the result. The default is ``None``; complete-action retry counters and
physical success remain separate. The result type, timing and failure holds stay
under the existing ``PlanResult`` contract.

Fixed-grid rejection retains the original candidate in
``PlanResult.rejected_candidate`` while failed executable rows hold the start.
Use the candidate's positions, arrival intervals and row mask when deciding
whether a bounded retry is needed; the replacement hold is not an accepted plan.

.. autoclass:: PlanState
    :members:
    :undoc-members:
    :show-inheritance:

Joint path retiming
------------------

TOPPRA uses a single Warp calculation chain on CPU and CUDA. Its configuration
accepts ``grid_size`` and the shared robot/manager fields; the removed
``backend``, ``max_workers`` and ``mp_context`` fields are no longer accepted.
CPU inference uses shared threads without creating planner-owned processes.

Re-parameterize existing joint paths with the same differentiable timing
solve. The helper preserves float32/float64 input precision, supports valid
per-row waypoint prefixes, and returns explicit timing with isolated failures.

.. autosummary::
   :nosignatures:

   embodichain.lab.sim.motion.planners.toppra_planner.retime_joint_paths

.. autofunction:: embodichain.lab.sim.motion.planners.toppra_planner.retime_joint_paths
