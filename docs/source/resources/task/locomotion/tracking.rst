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

Train, resume and evaluate
--------------------------

Run from the checkout root on one CUDA device. Set ``EMBODICHAIN_DATA_ROOT``
to a writable directory. Prepare G1 once, then use a fresh output directory
for each run. The example continues BlinkMimic from seven to eight online
collections and checks the resulting policy and world model.

.. code-block:: bash

   task=extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking
   ex=examples/learning/motion_tracking
   embodichain data download --name UnitreeG1Motion
   embodichain run-example data_pipeline/motion/prepare_lafan1.py
   out=outputs/g1-check
   python "$ex/train.py" --env "$task/env.g1.mujoco_warp.yaml" --agent blinkmimic \
     --num-envs 64 --iterations 7 --no-evaluate-final --output "$out"
   python "$ex/train.py" --config "$out/configs/train.json" --resume "$out/latest.pt" \
     --iterations 8 --output "$out"
   python "$ex/evaluate.py" "$out/last.pt" --max-steps 32 \
     --output "$out/evaluation.json" --trajectories "$out/trajectory.npz"
   python "$ex/evaluate_world_model.py" "$out/latest.pt" --control reference \
     --num-envs 40 --collect-steps 128 --batch-size 32 --horizons 1 8 \
     --output "$out/prediction"

Inspect ``counters`` in ``result.json``. BlinkMimic earns 0.4 policy updates
per collection. After seven collections, two updates are complete and 0.8
credit remains. The eighth collection triggers five model updates followed
by one policy update, bringing the totals to 15 and 3 with 0.2 credit left.
Remove ``--max-steps`` to score full clips.

The three presets ``supermimic``, ``blinkmimic`` and ``xmimic_v2`` work
with any prepared deployment. Each defaults to 60,000 online collections.
Use ``train.py --iterations`` for a collection target or
``embodichain train-rl --updates`` for a policy update target. Both count
from the beginning of the run. Pair a packaged
``--config`` template with ``--gym-config``. Use the saved, bound
``configs/train.json`` on resume. The separate PPO example uses
``agents/ppo.yaml``.

For Python callers, ``embodichain.extensions.tasks.locomotion.tracking.workflow.train``
creates a ``TrackingSession`` to connect the physical collector, motion
sampling, robot symmetry and evaluation. The reusable SDK in
``embodichain.learning.dynamics`` provides replay and schedules the updates.
The Robot World Model (RWM) extension fits dynamics to measured windows.
The supervised learner and RL trainer each manage their own optimizer
and recovery state.

Checkpoint and model choices
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* Resume with the full schema 8 ``latest.pt``. Before restoring state, tracking
  checks the recipe, deployment, corpus, ordered optimizer groups and update
  counts. It restores the sampler, random streams, fractional credit and
  optional actor average. The simulator resets and refills replay without
  earning update credit. Fresh data can change the subsequent trajectory.
  All three presets preserve the original schedule fields, optimizer type
  identifiers and resolved motion paths. To resume a corpus run with an
  earlier corpus-aware schema 8 reader, keep the same recipe, deployment
  and corpus location.
* Early schema 8 checkpoints from PR #1468 support evaluation and resume
  with the original motion archive. The reader recovers the archive path
  from the saved task and disables clustering and failure sampling for
  those files. For G1, prepare the ``UnitreeG1Motion`` asset. The reader
  recognizes the former URDF path and checks the physical declarations
  and joint order. Default evaluation checks motion content and clip order.
* Score the policy with ``latest.pt`` or an evaluation snapshot
  (``last.pt``, ``best.pt`` or ``policy-*.pt``). Both paths select the same
  configured actor and normalization buffers at a given step. Only a valid
  improvement updates ``best.pt``. Use the producing revision for schema 7.
* Test frozen predictions with ``evaluate_world_model.py`` and ``latest.pt``.
  It collects fresh physical windows without updating weights or statistics.
  To train a new actor with fixed dynamics, pair ``agents/model_based_fixed_wm.yaml``
  with ``--wm-checkpoint`` and a matching deployment. For later resumes,
  supply only the full training checkpoint, omitting ``--wm-checkpoint``.

.. _tracking-mixed-corpus:

Select a dataset and evaluate unseen motions
--------------------------------------------

Choose a dataset independently of the robot, learning preset and physics
backend. The default deployment uses LAFAN1. Use the following build options
in ``examples/data_pipeline/motion/prepare_mixture.py``.

.. list-table::
   :header-rows: 1
   :widths: 29 37 34

   * - Build option
     - Training references
     - Evaluation
   * - ``--preset lafan1``
     - 40 clips, 441,140 frames
     - Original LAFAN1 protocol and 0.82 threshold
   * - ``--preset mixed``
     - 10,745 clips from five sources
     - 228 MotionDecode and 308 Extreme held-out clips
   * - ``--preset bones_seed``
     - 129,514 clips from BONES-SEED v004, including mirrors
     - Coverage of the training library
   * - ``--config my.yaml``
     - Named training sources with optional diversity limits
     - Optional independent held-out split

The pinned source revisions and import commands are in
``examples/data_pipeline/motion/README.md``. Prepare separate
50 Hz XYZW archives for each robot in the deployment's joint order.
The standard recipes verify clip counts, frame totals and name digests.
The custom example combines LAFAN1 and selected kneeling motions and
reserves all crawls for testing. Its source directories are ``lafan``,
``kneel`` and ``crawl``, each containing ``motion.npz``. The Party importer also writes
``groups.json`` for the kneeling and crawling sources.

Select clips once, then use ``retarget.py`` between any two of
``unitree/g1``, ``dexforce/h1`` and ``roboparty/rp1``. The output preserves
recording IDs, splits and clip boundaries. Each robot's ``retargeting.yaml``
maps semantic links, signed joints and IK parameters. The converter uses
batched Newton IK and checks swept contacts at 200 Hz. A failed clip
prevents publication. The robot profile selects each URDF. Override the
geometry with ``--source-urdf`` or ``--target-urdf`` when needed.
The G1 asset ``UnitreeG1Motion`` is independent of the motion archive.

Use a new output directory for each build. A shared ``--cache`` reuses
source checks across targets and completed conversions on repeated runs.
Each ``--workers`` process uses the same GPU. Inspect ``quality.json`` and
``corrections.npz`` in each split for contact checks and per-frame changes.
For paired comparisons run
``python -m scripts.benchmark.robotics.motion_retargeting --help``.
The scorer processes whole clips in batches and uses ``TMPDIR`` for unpacked
archives and frame errors to compute global percentiles. Chest angles use
each robot's zero pose as the reference.

.. code-block:: bash

   task=extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking
   ex=examples/learning/motion_tracking
   prep=examples/data_pipeline/motion
   root=outputs/mixed-data
   python "$prep/prepare_mixture.py" --profile unitree/g1 --config "$prep/datasets/custom.yaml" --root "$root/sources/g1" --output "$root/g1"
   python "$prep/retarget.py" --source-profile unitree/g1 --target-profile dexforce/h1 --source "$root/g1" --output "$root/h1" --cache "$root/cache"
   python "$prep/retarget.py" --source-profile unitree/g1 --target-profile roboparty/rp1 --source "$root/g1" --output "$root/rp1" --cache "$root/cache"

For a BVH file or directory, use ``--bvh-map`` in place of
``--source-profile``. Customize the example map for the recording's axes,
scale and joint names. Conversion fixes the mapping at startup and verifies
the decoded input bytes. All landmarks, IK corrections and stance scores use
one floor per clip, estimated from the second percentile of minimum ankle and
toe height. Add the resulting raw motion archive to a custom recipe.

.. code-block:: bash

   python "$prep/retarget.py" --bvh-map "$prep/datasets/lafan_bvh.yaml" --source recordings --target-profile unitree/g1 --output "$root/sources/g1/human"

For each 50 Hz NPZ, supply ``names``, ``lengths``, ``fps``, ``qpos``
(world XYZ, XYZW, joints) and ``qvel`` (world linear, world angular, joints).
Training and retargeting share one reader. Optional ``starts``, ``joint_names``
and ``quaternion_order`` must agree with the clip boundaries and profile.
Only the split overlap check ignores quaternion sign. A checkpoint always
verifies exact state identity. Read target metadata from
``retargeting.json`` or the corpus manifest.

For inputs named ``motion.npz``, building and retargeting preserve available
source records as ``SOURCES.md``, ``sources/preparation.json`` and
``sources/retargeting/``. These paths are relative to the corpus root for one
training source without a held-out split. Otherwise each source has its own
directory under ``sources/<split>/<source>/``, such as ``sources/train/lafan/``.

Define additional named sources under ``train`` and ``heldout`` in a copy
of ``datasets/custom.yaml``. The optional ``groups`` file maps clip names to original
recording IDs shared by related cuts, mirrors and views. Supply it whenever
file stems do not identify the original take. Without a mapping the stem is
used verbatim. The ``mixed`` preset reads ``bones_10k/groups.json`` to group a
BONES-SEED recording with its ``_M`` mirror. A group can contain multiple clips
in one split. The builder rejects groups shared across splits before applying
the training-only ``limit`` and ``clusters`` options for diversity selection.

.. code-block:: bash

   python "$ex/train.py" --env "$task/env.g1.mujoco_warp.yaml" --agent blinkmimic \
     --corpus "$root/g1" --output outputs/g1-mixed --no-evaluate-final
   python "$ex/evaluate.py" outputs/g1-mixed/last.pt --generalization "$root/g1" \
     --num-envs 24 --output outputs/g1-mixed/heldout.json

Resolve ``workflow.corpus`` relative to the training YAML file and
``--corpus`` relative to the working directory. Rebuild any earlier draft
manifest from the prepared archives. Regenerate missing recording sidecars
with the corresponding importer. Use a new training run to bind the complete
corpus identity. ``MotionCorpus`` reads the split
identities and defaults from the manifest. In the dataset YAML, set
``sampling: {}`` and ``evaluation: deployment`` to preserve the LAFAN1
reset distribution and scoring anchors. The default for custom data is
``evaluation: full_clip`` and ``sampling: {clusters: 24, failure_fraction: 0.3}``.
This balances exploration across clusters and directs 30% of resets to
the bin before a recent physical failure in the same clip. Set ``clusters`` or ``failure_fraction`` under
``workflow.task_options.sampler`` to zero to disable either mechanism.
``workflow.method.sampling`` separately controls world-model replay.

Omit ``heldout`` for a training-only library. In that case, omit
``--generalization`` to score the training clips. Evaluation batches
the full set with up to 512 parallel environments by default.

If the corpus moves, pass its new root to ``train.py --corpus`` on resume.
The checkpoint binds the candidate pool, recording groups and split
identities. Changing only the held-out split also requires a new run.
Default policy and frozen prediction evaluations check the training
state digest and clip order. An explicit ``--motion-path`` selects a
diagnostic archive.

Keep the held-out split out of checkpoint selection. Use
``evaluate.py --generalization`` with the complete paired corpus. Before
simulation it validates both ``train/motion.npz`` and ``heldout/motion.npz``
against their recorded 50 Hz layout, clip order and states. Set ``TMPDIR``
to a writable location with room for the larger split's uncompressed
``qpos`` and ``qvel`` arrays.

Imported world models carry their fitting sources through checkpoints
and policy exports. Training only the policy with a frozen model adds no
new source. If a recorded source digest matches the held-out archive,
scoring stops. Check ``generalization.wm_source_digests`` in the report.
When ``generalization.wm_provenance_complete`` is false, some sources are
unknown and independence needs separate verification. Older tracking
checkpoints without source digests retain an unknown source on resume.
A fresh online run records an empty source list when it imports no model.

Scoring uses the common full-clip protocol without LAFAN1 contact anchors.
Inspect ``generalization.by_source`` for completion and coverage alongside
root and body position RMSE in metres. Errors for early failures use only
measured frames. A short prefix can have low error despite failing the clip.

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

Put geometry, floating root, ordered joints, resting positions, speed limits
and optional foot pads in ``robots/<vendor>/<model>/motion.yaml``.
Offline conversion also needs ``retargeting.yaml`` with semantic frames,
seeds and constraints. For training, add a floating-base embodiment and
``tracking.yaml`` with drives, tracked links and optional reflection. Select that
profile, embodiment and default ``motion_path`` in a deployment. Use ``env.mujoco_warp.yaml`` for MuJoCo
Warp or ``env.dexuni.yaml`` for DexUni, and list it in ``catalog.yaml``.
Use a motion archive with the same joint order and control period.
All three methods use normalized task reward for scoring and time to threshold.
Contact diagnostics need local foot sphere centers and head geometry.
Mirrored sampling and tied actors require explicit joint pairs and signs.

See :ref:`the control and scoring settings <tracking-control-score>`,
:doc:`/guides/cli` and :doc:`/overview/rl/model_based`. The
`motion tracking examples <https://github.com/DexForce/EmbodiChain/tree/main/examples/learning/motion_tracking>`_
cover installation, data preparation, scoring and replay.
