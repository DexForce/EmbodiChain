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

Prepare the G1 archive under ``EMBODICHAIN_DATA_ROOT``. Use
``retarget.py`` for the other robots as shown below. From the repository
root, run a short training and evaluation check on one CUDA device.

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

.. _tracking-mixed-corpus:

Select a dataset and evaluate unseen motions
--------------------------------------------

Choose a dataset independently of the robot, learning preset and physics
backend. The default deployment uses LAFAN1. Use the following build options
in ``examples/learning/motion_tracking/prepare_mixture.py``.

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
``examples/learning/motion_tracking/datasets/README.md``. Prepare separate
50 Hz XYZW archives for each robot in the deployment's joint order.
The standard recipes verify clip counts, frame totals and name digests.
The custom example combines LAFAN1 and selected kneeling motions and
reserves all crawls for testing. Its source directories are ``lafan``,
``kneel`` and ``crawl``, each containing ``motion.npz``.

Use one source for selection. The offline converter accepts any ordered
pair of ``unitree/g1``, ``dexforce/h1`` and ``roboparty/rp1``. It preserves
recording IDs, splits and clip boundaries. A robot's ``retargeting.yaml``
maps semantic links and signed seed coordinates. The tracking profile owns
the joint order and assets. The target sets position and rotation pairs in
``ik_weights`` and blends support-foot and hip alignment with
``hip_anchor_weight`` after contact repair. A positive ``support_radius`` in
meters bounds the additional horizontal stance correction. The supplied
profiles use an 8 mm radius about the measured hip anchor.
To propose lateral separation for colliding legs,
provide signed hip roll seeds, ``foot_gap`` in meters and
``max_abduction`` in radians. Clear crossed stances remain eligible.

A first parallel Newton IK fit estimates hip height and sole positions.
The target's ``leg_adjustment`` caps stance-leg shortening in meters.
A second parallel fit adjusts ankle goals using independent floor gaps
and horizontal material-point velocities. A batched point-Jacobian step
then uses only the URDF joints unique to each leg. Vertical travel releases
ground support during a step. Fast tangential motion releases sticking
friction independently, allowing a planted foot to slide.

The CPU contact solver uses MuJoCo Jacobians for ground and self contacts
with 200 Hz checks. Only unresolved contact windows are retried after
the main sweep. Each window includes both endpoints of a failed subframe
and 40 frames of context on each side. Interior seams stay fixed during
the final speed and collision checks. In ``quality.json``,
``residual_windows`` counts merged windows and ``residual_frames``
counts the frames processed across all such attempts, including padding.
The solver retries difficult shoulder escapes locally and can tilt the
root by up to five degrees about the hips during non-foot floor contact.
If projection lifts a source-supported pose more than 20 mm, the converter
batches the affected windows on the IK device. It adjusts hip-centered
tilt and both legs, penalizing excess sole height and tangential motion
while updating the expected ground lift and self-contact corrections.
A new 200 Hz sweep checks each proposed window with fixed interior seams.
Failed proposals retain the previous feasible motion. Compare
``support_accepted`` with ``support_windows`` in ``quality.json`` and use
``support_frames`` to check the padded workload.

A clip-local banded solve reduces horizontal motion at supporting heel
and forefoot points. Removing the slow component of this correction
preserves hip travel. The extra root shift starts at zero in each clip
and stays within ``support_radius``.
Inspect ``quality.json`` for 50 Hz source penetration, local repair and
support statistics. BVH sources only provide foot-plane diagnostics.
Use ``corrections.npz`` for per-frame root lift and peak joint change.
Compare paired outputs with
``python -m scripts.benchmark.robotics.motion_retargeting --help``.
Use ``--per-clip`` to locate peak hip height errors in each recovery.
Read ankle and sole speed together with near-ground coverage. The benchmark uses
a fixed source mask independent of the solver's stance weights.
A failed clip prevents publication. Set ``--workers`` above one to give
each spawned process its own solver on the same device. Reduce the count
if GPU memory is limited. The output retains source order. Use the same
``--cache`` for both commands to reuse source geometry checks across
targets. An identical request skips IK for completed clips. Use a fresh
destination for each build. Compare ``solves``, ``source_hits`` and
``clip_hits`` in the ``cache`` section of each split's ``quality.json``.

.. code-block:: bash

   task=extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking
   ex=examples/learning/motion_tracking
   root=outputs/mixed-data
   python "$ex/prepare_mixture.py" --profile unitree/g1 --config "$ex/datasets/custom.yaml" --root "$root/sources/g1" --output "$root/g1"
   python "$ex/retarget.py" --source-profile unitree/g1 --target-profile dexforce/h1 --source "$root/g1" --output "$root/h1" --cache "$root/cache"
   python "$ex/retarget.py" --source-profile unitree/g1 --target-profile roboparty/rp1 --source "$root/g1" --output "$root/rp1" --cache "$root/cache"

For a BVH file or directory, use ``--bvh-map`` in place of
``--source-profile``. Customize the example map for the recording's axes,
scale and joint names. Add the resulting raw motion archive to a custom recipe.

.. code-block:: bash

   python "$ex/retarget.py" --bvh-map "$ex/datasets/lafan_bvh.yaml" --source recordings --target-profile unitree/g1 --output "$root/sources/g1/human"

Define additional named sources under ``train`` and ``heldout`` in a copy
of ``datasets/custom.yaml``. The optional ``groups`` file maps clip names to original
recording IDs shared by related cuts, mirrors and views. Supply it whenever
file stems do not identify the original take. Only training sources accept
``limit`` and ``clusters`` for offline motion diversity selection.

.. code-block:: bash

   python "$ex/train.py" --env "$task/env.g1.mujoco_warp.yaml" --agent blinkmimic \
     --corpus "$root/g1" --output outputs/g1-mixed --no-evaluate-final
   python "$ex/evaluate.py" outputs/g1-mixed/last.pt --generalization "$root/g1" \
     --num-envs 24 --output outputs/g1-mixed/heldout.json

The training YAML equivalent is ``workflow.corpus``. This setting owns the
archive and clip list. The LAFAN1 preset keeps the original reset and
scoring settings. Other datasets use a cluster-balanced exploration
share and recent failures direct 30% of resets to the preceding time bin
within the same clip. Set ``clusters`` or ``failure_fraction`` under
``workflow.task_options.sampler`` to zero to disable either mechanism.
``workflow.method.sampling`` separately controls world-model replay.

Omit ``heldout`` for a training-only library. In that case, omit
``--generalization`` to score the training clips. Evaluation batches
the full set with up to 512 parallel environments by default.

Keep the held-out split out of checkpoint selection. The evaluator checks
the saved training digest and held-out archive against the manifest.
It uses the common full-clip protocol without LAFAN1 contact anchors.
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
