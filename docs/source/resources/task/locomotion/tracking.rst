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

.. _tracking-ablations:

Change one learning component
-----------------------------

Start with a preset and override only the component under ``workflow.method``.
For example, the packaged ``ablations/supermimic_ema.yaml`` enables an
averaged actor and preserves SuperMimic's world model and learning rates.

.. code-block:: yaml

   trainer:
     gym_config: null
   workflow:
     preset: supermimic
     method:
       ema: {enabled: true, decay: 0.995, use_buffers: true}

Run from the checkout root after preparing G1. The other examples disable
actor tying in XMimic v2 and restrict BlinkMimic's Muon to the actor.

.. code-block:: bash

   task=extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking
   for name in supermimic_ema xmimic_v2_untied blinkmimic_actor_muon; do
     embodichain train-rl --config "$task/ablations/$name.yaml" \
       --gym-config "$task/env.g1.mujoco_warp.yaml" --output "outputs/$name" \
       --num-envs 32 --updates 2 --eval-cap 16
   done

Compare ``configs/train.json`` with a run of the original agent under the
same launch settings. To isolate a change in model type or window sampling,
set ``workflow.paired_ablation: true`` in both recipes and use the same seed.
This keeps the initial policy independent of model construction and gives
the policy its own start and exploration draws. The saved configuration
records the resolved ``workflow.method`` and ``workflow.execution`` before
the first online update. In this file, ``workflow.source_preset`` only
identifies the starting preset. Reuse the file to resume with the same
settings. Use ``workflow.preset`` in a new recipe to apply defaults. See
:ref:`the component settings <motion-recipe-components>` for the individual
options and checkpoint requirements.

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
