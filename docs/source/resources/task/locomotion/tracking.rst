Reference Motion Tracking
=========================

Use ``motion_tracking`` to discover all deployments of ``MotionTrackingRL-v1``.
Each physical configuration selects a robot profile and a state layout.
The algorithm is selected separately.

.. code-block:: bash

   embodichain show-task motion_tracking

.. list-table:: Physical deployments
   :header-rows: 1
   :widths: 25 35 40

   * - Robot
     - Deployment
     - State layout
   * - Unitree G1
     - ``env.g1.newton.yaml``
     - ``scene`` with the MuJoCo Warp solver
   * - Unitree G1
     - ``env.g1.dexuni.yaml``
     - ``scene`` with the DexUni solver
   * - DexForce H1
     - ``env.h1.dexuni.yaml``
     - ``packed`` with forward-only DexUni simulation

Prepare the G1 motion archive under ``EMBODICHAIN_DATA_ROOT``. For H1,
follow the :ref:`retargeting instructions <robot-dexforce-h1>`.
From the repository root, check training, recovery and evaluation on one GPU.

.. code-block:: bash

   task=extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking
   ex=examples/learning/motion_tracking
   out=outputs/tracking-check
   python "$ex/train.py" --env "$task/env.g1.newton.yaml" --agent xmimic_v2 --iterations 100 --output "$out"
   python "$ex/train.py" --config "$out/configs/train.json" --resume "$out/latest.pt" --iterations 200 --output "$out"
   python "$ex/evaluate_online.py" "$out/last.pt" --max-steps 150 --output "$out/eval.json" --trajectories "$out/trajectory.npz"

Use ``--agent blinkmimic`` for BlinkMimic or ``--env "$task/env.h1.dexuni.yaml"``
for H1. Choose a new output directory for each run. Omitting ``--iterations``
uses the full 60,000-collection budget for these two methods. Omitting
``--max-steps`` evaluates every clip until failure or completion.
The G1 SuperMimic recipe is ``agents/model_based_full.g1.yaml``.
The G1 PPO smoke test uses ``agents/ppo.g1.yaml`` with ``embodichain train-rl``.

Use a schema 4 checkpoint with its saved deployment and scoring protocol.
Both simulation layouts check the ordered joints, drive settings, action
scales and reference weights before replaying a local policy. See :ref:`the control and scoring settings <tracking-control-score>`.
Older checkpoints must be opened with their producing revision. A new
robot with an existing layout needs a robot profile, a physical YAML and
a catalog entry. Add agent selectors under ``agents/`` to list runnable
combinations in ``show-task``.

See :doc:`/guides/cli` for command options, :doc:`/overview/rl/model_based`
for budget and metric definitions, and the
`motion tracking examples <https://github.com/DexForce/EmbodiChain/tree/main/examples/learning/motion_tracking>`_
for installation, data preparation and scoring.
