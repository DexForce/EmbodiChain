Reference Motion Tracking
=========================

Use ``embodichain show-task motion_tracking`` to list deployments of
``MotionTrackingRL-v1``. Each robot defaults to Newton with MuJoCo Warp.
Select a deployment ending in ``_dexuni`` for Newton with DexUni. The same Gym task handles observation
history, physical stepping, reset and transition recording for both solvers.

.. list-table:: Physical deployments
   :header-rows: 1

   * - Robot
     - Newton + MuJoCo Warp
     - Newton + DexUni
   * - Unitree G1
     - ``env.g1.mujoco_warp.yaml``
     - ``env.g1.dexuni.yaml``
   * - DexForce H1
     - ``env.h1.mujoco_warp.yaml``
     - ``env.h1.dexuni.yaml``
   * - RoboParty RP1
     - ``env.rp1.mujoco_warp.yaml``
     - ``env.rp1.dexuni.yaml``

Prepare the G1 archive under ``EMBODICHAIN_DATA_ROOT``. Run
``retarget_h1.py`` or ``retarget_rp1.py`` from the example directory to
prepare the matching H1 or RP1 archive. From the repository root, run a
short training and evaluation check on one CUDA device.

.. code-block:: bash

   task=extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking
   ex=examples/learning/motion_tracking
   out=outputs/g1-check
   python "$ex/train.py" --env "$task/env.g1.mujoco_warp.yaml" --agent xmimic_v2 --num-envs 64 --iterations 10 --no-evaluate-final --output "$out"
   python "$ex/evaluate.py" "$out/last.pt" --max-steps 32 --output "$out/evaluation.json" --trajectories "$out/trajectory.npz"

Use ``--agent supermimic``, ``--agent blinkmimic`` or ``--agent xmimic_v2``
with any deployment. The full presets use 60,000 physical collections.
For the packaged templates, pair ``train-rl --config`` with ``--gym-config``.
The PPO smoke test uses ``agents/ppo.yaml``.

Adding a robot
--------------

Provide a floating-base embodiment component and a robot-owned
``robots/<vendor>/<model>/tracking.yaml``. The profile describes calibration,
controlled joints, reference data, tracked links and optional reflection data. Select that
profile and embodiment in a deployment, reference ``env.mujoco_warp.yaml`` for MuJoCo
Warp or ``env.dexuni.yaml`` for DexUni, and list it in ``catalog.yaml``.
Use a motion archive with the same joint order and control period.
All three methods use normalized task reward for scoring and time to threshold.
Contact diagnostics need local foot sphere centers and head geometry.
Mirrored sampling and tied actors require explicit joint pairs and signs.

See :ref:`the control and scoring settings <tracking-control-score>`,
:doc:`/guides/cli` and :doc:`/overview/rl/model_based`. The
`motion tracking examples <https://github.com/DexForce/EmbodiChain/tree/main/examples/learning/motion_tracking>`_
cover installation, data preparation, scoring and replay.
