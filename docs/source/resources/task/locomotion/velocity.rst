Velocity-Tracking Tasks
=======================

Locomotion environments share the task registry, configuration loader,
Action Manager, and PPO entry point. The task directories below are relative
to ``embodichain/extensions/tasks/configs/tasks/locomotion/velocity/``.

.. list-table::
   :header-rows: 1
   :widths: 23 31 26 20

   * - Task
     - Environment ID
     - Actions / actor / critic
     - Backends
   * - ``anymal_c_flat``
     - ``ANYmalCFlatRL-v1``
     - 12 / 48 / 48
     - Default, Newton
   * - ``g1_flat``
     - ``UnitreeG1FlatRL-v1``
     - 29 / 98 / 113
     - Default, Newton
   * - ``g1_rough``
     - ``UnitreeG1RoughRL-v1``
     - 37 / 310 / 310
     - Newton
   * - ``go1_flat``
     - ``UnitreeGo1FlatRL-v1``
     - 12 / 48 / 72
     - Default, Newton
   * - ``go2_flat``
     - ``UnitreeGo2FlatRL-v1``
     - 12 / 47 / 74
     - Default, Newton
   * - ``h1_2_flat``
     - ``UnitreeH1_2FlatRL-v1``
     - 27 / 92 / 107
     - Default, Newton
   * - ``microduck_flat``
     - ``MicroDuckFlatRL-v1``
     - 14 / 53 / 68
     - Default, Newton

Flat-terrain tasks ship ``env.yaml`` and ``agents/ppo.yaml`` for the default
backend, with ``env.newton.yaml`` and ``agents/ppo.newton.yaml`` for Newton.
G1 Rough uses Newton in its ``env.yaml`` and ``agents/ppo.yaml``.

.. _ppo-configuration:

To preview the Go2 Newton deployment and train PPO on it, use its matching files:

.. code-block:: bash

   GO2_TASK=embodichain/extensions/tasks/configs/tasks/locomotion/velocity/go2_flat
   embodichain run-task --gym_config "$GO2_TASK/env.newton.yaml"
   embodichain train-rl --config "$GO2_TASK/agents/ppo.newton.yaml"

See :doc:`/tutorial/rl` for checkpoint recovery and :doc:`/guides/policy_evaluation`
for evaluating a saved locomotion policy. For effort-controlled Humanoid Run,
see :doc:`../classic_control`.

Task smoke checks cover environment construction, stepping, finite tensors,
selective reset, and policy forward execution.

Assets and Cache
----------------

Locomotion asset archives come from the ``robot_assets/`` directory of
`DexForceAI/embodichain_data <https://huggingface.co/datasets/DexForceAI/embodichain_data>`_.
They download on first use and are cached outside the wheel.

.. code-block:: bash

   embodichain data list --category robot
   embodichain data download --name UnitreeGo2Locomotion

.. code-block:: python

   from embodichain.data import get_data_path

   robot_path = get_data_path("UnitreeGo2Locomotion/go2.usda")

``EMBODICHAIN_DATA_ROOT`` selects the asset root. A matching local file takes
precedence over the registered cache. Preserve the archive's USD payload
layers, meshes, textures, and license notices. H1-2 uses its own asset package.
The MicroDuck 3D model uses the upstream Creative Commons BY-SA-NC license.

Controls and Observations
-------------------------

Velocity tasks convert normalized joint actions to offsets around the task's
default pose. The ``joint_position.default_offset@1`` contract defines the
mapping for the flat-terrain tasks. The loader maps older pretrained bundles
that use ``DefaultJointPositionTerm`` to this contract. Joint order, gains,
command ranges, rewards, and episode limits are owned by each task. Contact
observations account for contacts after each physics substep. Actor and
privileged critic observations are separate.

G1 Rough draws observation noise from a dedicated generator. With the same
seed and simulation state, collecting full or policy-only observations yields
the same resampled commands and velocity pushes.

G1 Rough Terrain with DexUni
----------------------------

The G1 Rough deployment uses ``physics: newton`` and ``solver_type: dexuni``
with dynamic joints, automatic contact mode, ``use_mujoco_cpu: false``, and
``use_mujoco_contacts: false``. Its explicit heightfield contacts use
``broad_phase: explicit``, ``reduce_contacts: true``, and
``max_triangle_pairs: 2500000``. The ``UnitreeG1Rough`` and ``G1RoughTerrains``
packages supply the 37-joint model and terrain inputs.

The G1 Rough training preset enables ``omit_unused_terrain_visual``. When
DexUni runs without rendering and the scene has no render consumers, training
skips the native terrain render mesh. Terrain collisions and the policy height
scan use the Newton heightfield. Cameras, native rendering, trajectory recording,
and resource export retain the terrain visual.

The G1 Rough checkpoint stores terrain levels and types per rank. Resume
requires the same terrain map and environment count per rank. The first reset
uses the restored assignments before advancing the curriculum. Physical state
and partial episodes restart. Older checkpoints that lack environment state
produce a warning. The deployment disables per-row provenance dictionaries via
``env.episode_context_in_info: false``. Episode state, curriculum restoration,
and recording metadata stay available. A consumer can enable the flag when it
needs the context snapshot in step or reset information.

The recorded single-process run used an NVIDIA RTX PRO 5000 Blackwell (72 GB)
with 4,096 environments. Across 150 updates and 10 resumed updates
(15,728,640 transitions), it recorded 67,576 steady steps/s and a resumed peak
of 84,131 steps/s. Average training episode length rose from 24.0 to 39.09.
Evaluation over 64 episodes recorded average length 45.25, average reward
-3.40, linear velocity error 0.649, and root height 0.789 m.

Batched Simulation Updates
--------------------------

By default, the environment returns structured episode outcomes. An external
learner that consumes terminal observation tensors and manages its own rollout
buffer can set ``env.record_episode_outcomes: false`` to skip generating these
reports. Terminal observations, masks, and environment IDs remain available.
Keep the default for the native PPO collector, which attaches a shared rollout
buffer, and for dataset, trajectory, camera, and Task Program recording.

RL rollouts allocate demonstration action histories when recording starts.
Demonstration metadata requests still produce an owned episode snapshot.
For spawn-bound Newton articulations, ``set_mass``, ``set_inertia``, and
``set_com_pose`` use selected-row writes when row and link selections are unique
and the paired DexSim version supports them. Repeated selections use ordered
per-entity writes. Inertias are principal moments in the applied COM frame.
COM poses use XYZ followed by XYZW.

Before scene preparation,
``SimulationManager.configure_ground_plane_collision()`` can replace the global
ground geometry and collision descriptor. ``preserve_mesh_transform`` keeps an
authored Newton collision mesh pose and scale. See the
:doc:`task API reference </api_reference/locomotion_tasks>` for configuration
and MDP types.
