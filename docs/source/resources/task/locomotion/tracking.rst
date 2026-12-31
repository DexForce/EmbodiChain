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

The ``blinkmimic`` selector trains BlinkMimic 2 on G1, H1 or RP1. It defaults
to 16,250 online collections. The ``supermimic`` and ``xmimic_v2`` presets
each default to 60,000. Use a saved expanded recipe when resuming an older
BlinkMimic run. Its source label does not reselect today's defaults.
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

* Resume the three fixed presets with schema 8 ``latest.pt``. Tracking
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
* The active components determine the format. :ref:`tracking-curricula`
  covers schema 9, which retains curriculum evidence, archived windows,
  pending frozen actor state and timed phases. Existing schema 9 checkpoints
  can resume with their original recipe. A fixed preset without curriculum
  extensions writes schema 8 at the next save. Keep the bound recipe with
  the full checkpoint and use a separate directory for rollback tests.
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

.. _tracking-curricula:

Train and audit a motion curriculum
-----------------------------------

Choose ``--agent xmimic_v6`` or ``--agent blinkmimic`` on any of the
three deployments. Both presets enable self-collision and a 1 cm initial
leg gap target. Use the same physics and pose rule for each comparison.
BlinkMimic 2 keeps FP32 training references. XMimic v6 uses compact training
references with FP32 root positions and other columns in FP16.
Physical evaluation and offline screening use FP32.

From the checkout root, set ``bank`` to the prepared G1 corpus directory.

.. code-block:: bash

   ex=examples/learning/motion_tracking
   task=extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking
   bank=outputs/mixed/g1
   out=outputs/g1-blinkmimic
   python "$ex/train.py" --env "$task/env.g1.mujoco_warp.yaml" --agent blinkmimic --corpus "$bank" --seed 0 --output "$out"
   python "$ex/evaluate.py" "$out/latest.pt" --output "$out/physical.json"
   python "$ex/screen.py" "$out/latest.pt" --physical "$out/physical.json" --fraction 0.15 --output "$out/screen.json"

For XMimic v6 on LAFAN1, use the short recipe. Set its
``trainer.gym_config`` to switch robots. The three-frame shortcut reuses
preview data. Body errors come from local forward kinematics of joint
measurements and IMU history. Only the critic receives measured root error.
The world model uses body-frame increments and contact features.

.. code-block:: bash

   out=outputs/g1-xmimic-v6
   python "$ex/train.py" --config "$ex/xmimic_v6_lafan1.yaml" --output "$out"
   python "$ex/evaluate.py" "$out/last.pt" --start-gap 0 --output "$out/physical.json"

The short recipe totals 600 policy updates and changes from 32 to 64
imagined steps after 200 updates. The large-corpus agent totals 1,150
updates and switches after 650. Risk events and rare postures use the
training split. Delayed physical rechecks start after 850 updates.
Report completion alongside the root and body errors. Use the same
clip order, seed, contact and initial clearance settings across methods.
Under ``workflow.method``, ``adjoint_clip_mode`` selects the median or RMS
of the batch's recurrent gradient norms. Use ``rms`` with ``adjoint_clip: 2.0``
to avoid a zero threshold when only a minority of rows remain active.
``action_adjoint_rms_clip: 3.0`` separately caps each action gradient at
three times the batch RMS. Disable the absolute action limit when using it.

For v2 weights, select their saved recipe. The v6 architecture requires a
fresh training run.

For a timed run add ``--max-wall-seconds 900`` to the training command.
The wall limit is checked between collections. Check ``wall_seconds_to_export``
and ``budget_overrun_seconds`` before comparing runs. Screening, construction,
refill and intermediate saves count toward this time. The clock stops at
the committed policy in ``last.pt``. Full resume state and final evaluation
can finish later. Periodic evaluation filenames count physical collections.

For XMimic v6 on BONES-SEED, prepare the same training frames, clip
boundaries and ordering in both implementations. The example below times
a fresh run, evaluates its exported policy and then starts an independent
profile from the saved settings. Use a fresh output directory for each run.

.. code-block:: bash

   bank=outputs/bones_seed/g1
   out=outputs/g1-xmimic-v6-timed
   python "$ex/train.py" --env "$task/env.g1.mujoco_warp.yaml" --agent xmimic_v6 \
     --corpus "$bank" --seed 0 --max-wall-seconds 900 --no-evaluate-final --output "$out"
   python "$ex/evaluate.py" "$out/last.pt" --num-envs 4096 --output "$out/physical.json"
   python -m scripts.benchmark.learning.motion_tracking --config "$out/configs/train.json" \
     --corpus "$bank" --warmup 70 --repeats 100 --output "$out-profile"

Use the full training checkpoint ``latest.pt`` with ``--actor live`` or
``--actor ema`` to compare actors without retraining. The exported
``last.pt`` already binds one choice. Compare the mean of per-clip
``root_xy_rmse_m`` alongside completion and coverage on the same motions.

The profile measures 100 actor updates after 70 warmup updates at the
32-step horizon. Use ``--warmup 700`` and a new output directory to measure
the 64-step horizon after the graph rebuild. Compare synchronized wall
time and actual execution paths in ``profile.json``. Policy time includes
the optimizer and critic stages. Report startup, graph capture and final
evaluation separately from steady-state throughput.

The XMimic v6 preset enables ``masked_reset``. On CUDA, the environment
captures the transition and common refresh sizes before sampling. A sparse
actor refresh uses the actual number of changed worlds. Uncaptured sizes
fall back to eager execution. For leg separation, the tree stops at the
deepest required endpoint while retaining every sibling on the path.
This keeps both finite-difference probes at their original matrix sizes.
The solver substeps, collision geometry and contact capacities are unchanged.

For an equal-work comparison, omit the wall limit. The large-corpus
configuration runs 3,796 online collections, 1,150 actor updates and 4,600
model fits. Check the counters, invalid transitions and skipped updates in
``result.json``. Each collection advances 4,096 worlds. Count the 32 prefill
steps separately from online collections.

To score a policy at a reference training time as well as at the final
update, add ``--updates 1150 --snapshot-seconds 102.4 --seed 0`` to the
profiler command. Substitute the measured reference seconds. The snapshot
clock starts before prefill, includes online logs and excludes setup.
The profiler writes ``timed.pt`` at the first policy update reaching that
duration and continues to ``last.pt``. Check ``timed_policy`` in
``profile.json`` for the actual elapsed time and step counts. It is null
if the run ended early. Evaluate both files with the same settings.
Keep the snapshot outside the profile window so its write time does not
affect the throughput measurement. Physics and reset events are nested in
collection, and leg projection is nested in reset.

Screening and physical evaluation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Use ``--segment 0`` for uninterrupted predictions. A paired comparison
requires the same complete training checkpoint, initial gap and training
motions. Each scorer binds the digest to the open checkpoint. Preserve a
copy for cross-command comparisons during training. Nonzero gap comparisons
also require matching capsule geometry. Set ``--start-gap 0`` on both commands to evaluate raw starts.
The report distinguishes motion-level and recording-level recall, false
alarms, localization errors and the best attainable recall at the budget.
Peak risk ranks clips. Practice uses the first predicted failure across all
windows, or the peak frame if no failure was predicted. Both frame indices
are relative to the start of each clip. Localization errors use only selected
clips that failed in physics.
Use ``--generalization`` only for a separate physical holdout evaluation.

XMimic v6 uses measured failures and near misses for review. Its
differentiable clearance cost affects the actor objective. BlinkMimic 2
uses 6,500 policy updates and 32,500 world-model fits. The actor sees
setpoint history and a future heading preview. Root position error is
available to the critic only. Training adds a per-foot contact reward in
imagination. The physical score stays unchanged. Both presets bound the
bootstrap and critic targets by the maximum imagined step reward divided
by ``1 - gamma``. The default is 11 for BlinkMimic 2's scalar critic
and 10 for XMimic v6's 32-bin critic.

* At 2,000 policy updates, full-clip exams use the EMA actor under the
  same physical randomization and noise as practice. The first switch
  refills 1,000 replay rows. This counts toward physical interactions
  without advancing the online budget. Later switches cut only affected
  histories. Exam worlds supply 90% of measured start draws in expectation.
* Every 500 updates from that boundary, the EMA actor screens up to 300
  steps per selected clip. The first pass covers the training split.
  Later passes include at-risk clips and a rotating eighth of the rest.
  Physical results and predicted failures guide the next exam selection.
* From 3,000 updates, a separate clean EMA stream of 8,192 model worlds
  advances twice per policy update after 300 warmup rounds. It supplies
  up to a quarter of policy starts. Short tails fall back to replay.
  Only physical transitions enter world-model fitting.

The default
BlinkMimic 2 export averages the five most recent EMA snapshots, taken
500 policy updates apart, and retains the newest normalization statistics.
Schema 9 checkpoints save nominal deployment rows, their sampling stream,
and the curriculum state. Resume restores the original fallback update. The collector publishes queued rows
before saving. A checkpoint inside a frozen group retains the actor and its
normalization until the remaining online rows have been collected. Refilling
replay uses the live actor and leaves that remainder intact. Earlier schema 9
files without a frozen group resume with live collection. Generalization
scores cannot select the best checkpoint or feed the training screen.
Both presets are
EmbodiChain adaptations. See the
`configuration and ablation examples <https://github.com/DexForce/EmbodiChain/blob/main/examples/learning/motion_tracking/curricula.md>`_
for the independent sampling shares and export rules.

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
