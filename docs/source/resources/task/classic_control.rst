Classic Control Tasks
=====================

Classic-control tasks provide compact environments for validating learning
algorithms and backend behavior. Their configurations live under
``embodichain/extensions/tasks/configs/tasks/classic_control``.

.. list-table::
   :header-rows: 1
   :widths: 18 22 38 22

   * - Task
     - Environment ID
     - Configuration or learning entry
     - Capability
   * - Cart Pole
     - ``CartPoleRL``
     - ``cart_pole/env.json`` and ``cart_pole/env.yaml``
     - RL
   * - Differentiable Hover
     - ``DifferentiableHover-v0``, ``DifferentiableHoverFK-v0``
     - ``differentiable_hover/env.yaml``, ``env.fk.yaml``,
       ``agents/apg.yaml``, ``agents/apg.fk.yaml``
     - Differentiable RL (APG)
   * - Humanoid Run
     - ``HumanoidRun-v1``
     - ``humanoid/env.yaml`` (default) and ``humanoid/env.newton.yaml``
       (Newton)
     - RL
   * - Point Mass
     - ``PointMassRL``
     - ``point_mass/agents/apg.yaml`` and ``point_mass/agents/ppo.yaml``;
       registered as a lightweight learning environment
     - RL

For configuration-backed tasks, pass the selected environment file to
``run-task``. Point Mass is selected by its trainer configuration instead of a
Gym configuration file.

.. code-block:: bash

   embodichain run-task \
       --gym_config embodichain/extensions/tasks/configs/tasks/classic_control/cart_pole/env.yaml

Humanoid Run
------------

``HumanoidRun-v1`` has 17 actions and 63 features for each of the actor and
critic. The task clips efforts to ``[-0.4, 0.4]`` before applying per-joint
motor gears. The benchmark's progress potential divides distance by the
physics timestep. Episodes run for up to 900 control steps at 60 Hz.
The asset includes tiny positive inertias on auxiliary links.

Use ``humanoid/agents/ppo.yaml`` for the default implementation and
``humanoid/agents/ppo.newton.yaml`` for Newton. See :doc:`/tutorial/rl`
for launching and restoring an agent recipe.

Differentiable Hover
--------------------

``DifferentiableHover-v0`` and ``DifferentiableHoverFK-v0`` track a randomized
3D target with a unit-mass free body using identical 6D observations (position
error and linear velocity) and reward on headless ``NoRender`` Newton scenes:

* ``differentiable_hover/env.fk.yaml`` + ``agents/apg.fk.yaml``
  (``DifferentiableHoverFK-v0``) uses ``env.differentiation.mode: kinematics``
  with owned Newton FK velocity commands (no dynamics stepping).
* ``differentiable_hover/env.yaml`` + ``agents/apg.yaml``
  (``DifferentiableHover-v0``) uses ``env.differentiation.mode: dynamics`` on
  CUDA with DexUni's native MuJoCo analytic adjoint, residual force controls,
  and Grad-AdvDR over bounded ``body_mass``.

Both recipes support ``checkpointed_bptt`` (``_supports_replay = True``) and
headless ``embodichain eval-policy <run>`` inheriting ``no-render``. See
:doc:`/overview/rl/model_based` and :doc:`/tutorial/rl` for launch and
differentiable rollout options.
