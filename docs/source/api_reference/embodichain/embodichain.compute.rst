embodichain.compute
===================

.. py:module:: embodichain.compute

.. _shared-array-and-tensor-computations:

Overview
--------

Shared numerical operations on arrays, tensors, and kinematic parameters
for simulation, planning, and tools. The public trajectory, kinematics,
and geometry APIs can be used independently of the simulation runtime.

Trajectory API
--------------

Interpolation and resampling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``interpolate_with_distance`` retains every required keyframe.
``resample_with_distance`` samples uniformly along cumulative path distance
and may omit interior input samples. For dtype-preserving Torch resampling,
pass ``backend="torch"``. The default ``"auto"`` backend uses the float32
Warp implementation when available and falls back to Torch. Both support
batched paths, including stationary paths and repeated endpoints.

.. _fixed-count-speed-allocation:

``interpolate_velocity_grid`` distributes a fixed number of control intervals
across a single path according to each segment's slowest joint. It preserves
all keyframes and raises an error if the grid cannot satisfy the speed limits.
``resample_floating_trajectory`` resamples a root-and-joint clip at a fixed
frequency, using shortest-arc SLERP for root orientation and linear
interpolation for translation and joints.

.. code-block:: python

   import torch
   from embodichain.compute.trajectory import interpolate_with_distance

   keyframes = torch.tensor([[[0.0], [1.0], [3.0]]])
   result = interpolate_with_distance(keyframes, interp_num=5, device="cpu")
   # result: [[[0.0], [0.5], [1.0], [2.0], [3.0]]]

.. currentmodule:: embodichain.compute.trajectory

.. autosummary::
   :nosignatures:

   interpolate_with_distance
   interpolate_minimum_jerk
   interpolate_with_nums
   ~interpolation.interpolate_velocity_grid
   resample_with_distance
   resample_floating_trajectory
   limit_joint_increments

.. autofunction:: interpolate_minimum_jerk

.. autofunction:: interpolate_with_distance

.. autofunction:: interpolate_with_nums

.. autofunction:: embodichain.compute.trajectory.interpolation.interpolate_velocity_grid

.. autofunction:: resample_with_distance

.. autofunction:: resample_floating_trajectory

.. autofunction:: limit_joint_increments

Timing and velocity
~~~~~~~~~~~~~~~~~~~

Timed trajectories use ``dt`` arrival intervals. ``differentiate_positions``
uses nonuniform central differences and one-sided velocity endpoints. ``order=2``
uses three-point quadratic curvature, including the nearest three samples at
each valid endpoint. ``path_lengths`` excludes arbitrary tail padding; derivatives
there are zero. Fewer than three samples or a degenerate time stencil yields
zero acceleration. Valid repeated timestamps require unchanged positions. Units
are rad/s and rad/s² for radian inputs. This does not impose rest boundaries
or motion limits. ``resample_in_time`` preserves endpoints and total duration
while sampling the original time profile; callers must recompute derivatives
after changing samples or timing.

``retime_joint_paths`` fits and times a path with shared velocity and
acceleration limits. Its outputs include the timed trajectory, validity,
and lengths. Duration is the sum of the arrival intervals.

``retime_joint_paths_at_arrivals`` adds a seventh output containing mapped event
indices. Only the explicitly declared source arrival indices become rest
boundaries; intermediate source knots retain PCHIP geometry and remain sampled
without extra stops. Distinct visits to the same configuration keep separate
positive-time command slots. An unsuccessful phase fails its entire row, with
length zero and event indices -1. ``sample_dt`` is an upper bound on solved
spacing, not an exact controller period; acceleration at a shared boundary is
the incoming phase's one-sided value and can jump in the outgoing phase.

``retime_synchronized_joint_paths`` accepts named parts with different joint
counts and limits on one shared source sample grid and arrival table. It solves
their concatenated joint path once, then restores each part's columns. Returned
parts share read-only clock, success, length and event-index tensors. Callers
own event correspondence, any preexisting waiting holds and physical acceptance.

.. currentmodule:: embodichain.compute.trajectory

.. autosummary::
   :nosignatures:

   differentiate_positions
   resample_in_time
   retime_to_control_grid
   retime_joint_paths
   retime_joint_paths_at_arrivals
   retime_synchronized_joint_paths

.. autofunction:: differentiate_positions

.. autofunction:: resample_in_time

.. autofunction:: retime_to_control_grid

.. autofunction:: retime_joint_paths

Warping and pose refinement
~~~~~~~~~~~~~~~~~~~~~~~~~~~

``warp_trajectory_qpos`` applies interpolated offsets at supplied keyframes.
For pose fitting with hard anchors, see :doc:`../trajectory_refinement`.

.. currentmodule:: embodichain.compute.trajectory

.. autosummary::
   :nosignatures:

   sort_and_padding_key_frame
   warp_trajectory_qpos
   PoseRefinementResult
   refine_pose_trajectory

.. autofunction:: sort_and_padding_key_frame

.. autofunction:: warp_trajectory_qpos

.. autoclass:: PoseRefinementResult
   :members:
   :no-autosummary:

.. autofunction:: refine_pose_trajectory

Sampled coordinate windows
~~~~~~~~~~~~~~~~~~~~~~~~~~

``PositionRangeMonitor`` tracks a coordinate range over consecutive qualifying
samples. The caller supplies the coordinates and a pointwise target mask.
Initial samples and duplicate step counters contribute no elapsed intervals.
Range drift resets the candidate window, and missing intervals invalidate it.

.. currentmodule:: embodichain.compute.trajectory

.. autosummary::
   :nosignatures:

   PositionRangeMonitor

.. autoclass:: PositionRangeMonitor
   :members:
   :no-autosummary:

Differentiable spline parameterization
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Pure-PyTorch batched trajectory parameterizations and regularization penalties
for contact-implicit trajectory optimization and differentiable control.
``BSplineTrajectoryParam`` caches row-normalized uniform cubic B-spline basis
matrices with optional leading/trailing endpoint repeats (``end_repeat=2``
clamps terminal position and velocity) and optional knot-0 DOF pinning
(``pin_start_indices``). ``DirectTrajectoryParam`` provides the same interface
for raw per-step control sequences.

.. currentmodule:: embodichain.compute.trajectory

.. autosummary::
   :nosignatures:

   TrajectoryParamProtocol
   BSplineTrajectorySpec
   BSplineTrajectoryParam
   DirectTrajectoryParam
   cubic_bspline_basis
   eval_cubic_bspline
   bspline_knot_shift_matrix
   shift_bspline_knots
   knot_smoothness_penalty
   knot_hold_penalty
   trajectory_velocity_penalty

.. autoclass:: TrajectoryParamProtocol
   :members:
   :no-autosummary:

.. autoclass:: BSplineTrajectorySpec
   :members:
   :no-autosummary:

.. autoclass:: BSplineTrajectoryParam
   :members:
   :no-autosummary:

.. autoclass:: DirectTrajectoryParam
   :members:
   :no-autosummary:

.. autofunction:: cubic_bspline_basis

.. autofunction:: eval_cubic_bspline

.. autofunction:: bspline_knot_shift_matrix

.. autofunction:: shift_bspline_knots

.. autofunction:: knot_smoothness_penalty

.. autofunction:: knot_hold_penalty

.. autofunction:: trajectory_velocity_penalty

Kinematics API
--------------

.. toctree::
   :maxdepth: 1

   ../kinematics_matrix

Jacobian metrics
~~~~~~~~~~~~~~~~

``yoshikawa_manipulability`` returns ``sqrt(det(J @ J^T))`` per batched
Jacobian. ``condition_number`` returns the ratio of largest to smallest
singular value. ``select_jacobian_rows`` extracts task-specific rows before
scoring. All three operate on Torch tensors of shape ``(N, R, DOF)`` and
preserve input dtype and device.

.. code-block:: python

   import torch
   from embodichain.compute.kinematics import (
       select_jacobian_rows,
       yoshikawa_manipulability,
   )

   jacobians = torch.randn(8, 6, 7)
   scores = yoshikawa_manipulability(jacobians)
   translational = yoshikawa_manipulability(
       select_jacobian_rows(jacobians, "translational")
   )

.. currentmodule:: embodichain.compute.kinematics

.. autosummary::
   :nosignatures:

   condition_number
   select_jacobian_rows
   yoshikawa_manipulability

.. autofunction:: condition_number

.. autofunction:: select_jacobian_rows

.. autofunction:: yoshikawa_manipulability

Whole-turn joint equivalents
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A revolute joint whose limits span more than one turn reaches the same pose at
several angles. ``nearest_periodic_equivalents`` selects the angle within the
joint limits closest to a reference posture, such as the IK seed or the
previous waypoint. Prismatic joint positions pass through unchanged.

.. currentmodule:: embodichain.compute.kinematics

.. autosummary::
   :nosignatures:

   nearest_periodic_equivalents

.. autofunction:: nearest_periodic_equivalents

Differentiable kinematics
~~~~~~~~~~~~~~~~~~~~~~~~~

The fixed-step DLS implementation preserves target and seed gradients through
forward kinematics and the geometric Jacobian. ``SerialChainKinematics``
adapts a copied PK chain. Its ``forward_kinematics`` method computes TCP
poses, while ``evaluate`` constructs differentiable Jacobians in the same FK
pass. Failed solves retain their last iterate.

.. currentmodule:: embodichain.compute.kinematics

.. autosummary::
   :nosignatures:

   damped_least_squares_step
   solve_dls_ik
   pose_error
   SerialChainKinematics
   DifferentiableIKCfg
   DifferentiableIKResult

.. autofunction:: damped_least_squares_step

.. autofunction:: solve_dls_ik

.. autofunction:: pose_error

.. autoclass:: SerialChainKinematics
   :members:
   :no-autosummary:

.. autoclass:: DifferentiableIKCfg
   :members:
   :no-autosummary:

.. autoclass:: DifferentiableIKResult
   :members:
   :no-autosummary:

Floating-root motion computation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The following records describe geometry, floor-relative human landmarks,
moving foot contacts and fitted trajectories. A solver can use them without
loading a dataset, task deployment or conversion pipeline.

.. automodule:: embodichain.compute.motion
   :members:
   :no-autosummary:

``TreeKinematics`` evaluates a URDF tree from an explicit joint order and world
root-origin state. It supports fixed, revolute, continuous and prismatic
joints, batches arbitrary leading tensor axes, and preserves input derivatives.
The outputs include link-origin velocities. Callers handle any simulator
center-of-mass velocity conversion.

``heading_kinematic_features`` combines root height and orientation, local
velocities, joint state, and link-origin positions and velocities using an
explicit heading convention.

.. currentmodule:: embodichain.compute.kinematics

.. autosummary::
   :nosignatures:

   TreeKinematics
   LinkKinematics
   heading_rotation
   heading_kinematic_features

.. autoclass:: TreeKinematics
   :members:
   :no-autosummary:

.. autoclass:: LinkKinematics
   :members:
   :no-autosummary:

.. autofunction:: heading_rotation

.. autofunction:: heading_kinematic_features

Geometry tensor kernels
-----------------------

.. toctree::
   :maxdepth: 1

   embodichain.compute.scene_geometry

Planar floor and silhouette geometry
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

These CPU routines preserve floor triangles and payload silhouettes, including
holes. They use explicit numerical geometry. Landing selection applies ordered
clearance margins, and callers set the support thresholds for measurements.

.. currentmodule:: embodichain.compute.geometry.landing

.. autosummary::
   :nosignatures:

   planar_floor_region
   select_container_landing
   planar_placement_metrics
   validate_planar_pose

.. autofunction:: planar_floor_region

.. autofunction:: select_container_landing

.. autofunction:: planar_placement_metrics

.. autofunction:: validate_planar_pose

.. _implementation-modules:

Submodule reference
-------------------

.. dropdown:: Trajectory submodules

   .. automodule:: embodichain.compute.trajectory.interpolation
      :members: interpolate_minimum_jerk, interpolate_with_distance, interpolate_with_nums
      :no-autosummary:

   .. automodule:: embodichain.compute.trajectory.resampling
      :members:
      :no-autosummary:

   .. automodule:: embodichain.compute.trajectory.floating
      :members:
      :no-autosummary:

   .. automodule:: embodichain.compute.trajectory.timing
      :members:
      :no-autosummary:

   .. automodule:: embodichain.compute.trajectory.toppra
      :members:
      :no-autosummary:

   .. automodule:: embodichain.compute.trajectory.warping
      :members:
      :no-autosummary:

   .. automodule:: embodichain.compute.trajectory.stability
      :members:
      :no-autosummary:

   .. automodule:: embodichain.compute.trajectory.splines
      :members:
      :no-autosummary:

.. dropdown:: Kinematics submodules

   .. automodule:: embodichain.compute.kinematics.manipulability
      :members:
      :no-autosummary:

   .. automodule:: embodichain.compute.kinematics.periodic
      :members:
      :no-autosummary:

   .. automodule:: embodichain.compute.kinematics.dls
      :members:
      :no-autosummary:

   .. autofunction:: embodichain.compute.kinematics.pose_error.pose_error

   .. automodule:: embodichain.compute.kinematics.serial_chain
      :members:
      :no-autosummary:

   .. automodule:: embodichain.compute.kinematics.types
      :members:
      :no-autosummary:

   .. automodule:: embodichain.compute.kinematics.tree
      :members:
      :no-autosummary:

   .. automodule:: embodichain.compute.kinematics.features
      :members:
      :no-autosummary:

Migration
---------

:doc:`embodichain.utils.warp` provides compatibility imports for relocated
Warp kernels and structs. Its contact-scattering alias loads the simulation
sensor package on demand.

Pure trajectory functions formerly defined in
``embodichain.lab.sim.utility.action_utils`` are available from
``embodichain.compute.trajectory`` and remain importable from the original
module. ``get_trajectory_object_offset_qpos`` uses a stateful solver's
forward and inverse kinematics from the simulation utility module.
