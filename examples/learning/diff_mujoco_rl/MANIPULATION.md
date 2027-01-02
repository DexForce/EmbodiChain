# Table lifts and free-pin insertion

For the current 15 rigid tasks use the [Gym manipulation suite](../../../extensions/src/embodichain/extensions/benchmarks/model_based_rl/README.md#rigid-manipulation).
It runs APG, SHAC and PPO through the standard trainer. The examples below
retain the older research protocols for archived runs and Isaac Lab comparisons.
Their solver overlays and checkpoints are specific to those protocols.

Run these experiments from the repository root with the CUDA environment
described in the [manipulation README](README.md). The simulator requires the DexSim
build that includes `_pure_mujoco_forest_gpu`. Model preparation uses MuJoCo,
NumPy and SciPy. Training uses the same Torch, TensorDict, Newton and Warp
stack as the other differentiable tasks.

## Time-aligned pin insertion and FORGE nut threading

Use the prepared assets and ordered contact setup described below. Run both
methods with the same scene and sample budget. Choose a fresh output directory.

```bash
set -e
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for task in pin forge_nut; do
    envs=512
    if [[ "$task" == forge_nut ]]; then envs=256; fi
    for method in apg ppo; do
        python -m examples.learning.diff_mujoco_rl.run_gradient_study \
            --variant coordinated_assembly --task "$task" --method "$method" \
            --seed 11 --num-envs "$envs" --eval-envs 256 --intervals 8 \
            --steps 4194304 --out results/coordinated
    done
done
```

Both policies run at 15 Hz. The local free pin takes 134 physics steps at
2010 Hz per decision, the CAD nut takes 67 at 1005 Hz. The controllers and
contact models remain local approximations. The 80 ms disturbance preserves
the impulse of the earlier controller. The nominal horizons are 150 and 450
decisions. Isaac Lab v3.0.0 DirectRLEnv increments its counter before Factory
tests the nominal horizon minus one. Report `isaac_timeout` at 149 or 449,
and separately `reference_final` for the pin or `reference_450` for the nut.
A post-deadline nut rollout to step 600 measures retention independently.
The timed evaluator reports `endpoint_changes` and `both_endpoints_safe`.
The latter combines both readings with the original local safety and hold tests.

Nut training uses differences in a potential up to the deadline, bonuses at
449 and 450 and a bounded extension gated by seating at 450. Safety costs
remain active throughout. Pin training measures motion of the shaft in the
moving gripper, margin above the rim, and collisions over all substeps.
Its first-half reset curriculum is absent from evaluation.

APG differentiates all dynamics within 16-decision segments. The nut update
accumulates four such segments with frozen normalization. PPO collects 64
decisions per update and tapers the adaptive learning-rate ceiling in the
second half. Before a new batch, a drop exceeding two percentage points on
timeout or joint success, or renewed pad collision after a clean validation,
can restore the validation anchor with its optimizer and normalization.
Recovery never rewinds the interaction budget. Compare raw final policies
and validation-selected policies separately. Selection uses safe success at
both readings, then timeout success and fewer pad contacts. Only nominal
validation data enter selection and recovery.

The coordinated run uses held-out stream 2400122. The previous
`timed_assembly` protocol retains its own held-out stream 2300122.
Both methods share the following changes to training and execution.

- The nut score tracks measured spindle progress even before thread entry,
  effective nut rotation after entry and the two-sided seating margin. Feed
  ahead of the pitch or near excessive depth is slowed. Reverse requests
  near the lower spindle stop are slowed, with a cost on both unclamped
  command limits. The policy must still rotate and feed the nut.
- The pin uses a smooth lateral travel limit and reduces the lateral filter
  gain from 0.20 to 0.04 with commanded feed. Alignment at both ends of
  the pin and in-hand slip contribute to the training cost near the bore.
  The pin remains free and the actuator receives joint targets.

After a clean nominal pin validation with at least 90% safe success at
both readings, PPO uses its best qualified actor as a reference. After
each batch it restores the reference input normalization and measures
changes in the two lateral means on raw training observations. It scales
the actor parameter displacement back toward the reference until the
per-axis 95th percentiles are at most 0.05 and both maxima at most 0.12.
The critic and exploration variance are excluded from this projection.
Inspect `updates.jsonl` for the reference index, drift and retained factor.
Evaluation runs the resulting policy directly.

### Optional diagnostics for late regression

The commands above leave all the following interventions disabled. Keep
their replays and any future training runs in separate output directories.

* For coordinated FORGE nut runs, set `--nut-brake rates` for both policies.
  From step 301 this caps reverse rotation at 0.002 rad per unit action and
  slows withdrawal near full rotation and seating. `--nut-brake stop`
  additionally restricts feed below −0.272 mm, blocking it at −0.312 mm.
  Neither option initiates motion. `--nut-brake relief` can command
  withdrawal below −0.312 mm, capped at 0.7 action units for the added
  correction. The `damped` mode includes relief and, from step 301,
  filters the commanded XY offset toward `u / sqrt(1 + 4 ||u||²)` with
  a per-step gain of 0.2. The filtered state starts at the previous XY
  command. It is reset per episode and included in rollout checkpoints.
  Both relief modes are active controller assistance. Report them separately.
  All use the same unmodified pose, load, deadline and hold checks.
* With coordinated pin PPO, `--pin-drift-recovery` also enables the
  projection when an observed regression triggers a rollback to a
  collision-free policy with nonzero safe validation success. This covers
  the case where the validation peak fell below 90%. The reference is
  updated at the next clean best and discarded if that best is unsafe.
  No test observations or test scores enter this rule.

## Paired rigid assembly training

Use the model preparation and ordered contact setup below. Set `LIFT_ASSETS`
to the prepared asset tree. The two AutoMate builders require the 100 numbered
contact packs and their source meshes. Generate the supplements once.

```bash
python -m examples.learning.diff_mujoco_rl.prepare_p0_automate "$LIFT_ASSETS"
python -m examples.learning.diff_mujoco_rl.prepare_p1_surface "$LIFT_ASSETS"
```

The formal comparison trains full APG and PPO on the same budget. Each of
the five tasks has two runs. Pick a fresh output root for each experiment.

```bash
set -e
export CUBLAS_WORKSPACE_CONFIG=:4096:8
for task in nut forge_nut pin automate disassemble; do
    envs=512
    if [[ "$task" == nut || "$task" == forge_nut ]]; then envs=256; fi
    for method in apg ppo; do
        python -m examples.learning.diff_mujoco_rl.run_gradient_study \
            --variant refined_assembly --task "$task" --method "$method" \
            --seed 11 --num-envs "$envs" --eval-envs 256 --intervals 8 \
            --steps 4194304 --out results/rigid
    done
done
```

Keep the final policy and the nominal validation selection separate. For
threaded assembly, report the 450-step result and the extra 150-step hold
separately. For insertion, evaluate nominal and changed friction separately.
Keep the Factory reference criterion alongside the stricter local criterion.
Comparing the two optimizers measures overall performance. Isolate individual
gradient paths with frozen-state replay and matched finite differences.

### Guarded pin and FORGE nut comparison

For a second comparison, use the loop above with only `pin forge_nut`,
`--variant guarded_assembly` and a new output root. Keep both optimizers on
the same transition budget. The tasks retain the Factory geometry checks.
They use the local contact models and controllers described in this example.

- For the pin, both methods start inside the entrance chamfer by 40 µm and
  return to the ordinary reset distribution halfway through training.
  Evaluation always uses the ordinary reset. The controller allows 26.6 mm
  travel. PPO uses 64-step rollouts with a decaying minimum exploration scale.
  Report Factory at step 150, the local insertion test, finger contact with
  the pin during the last eight steps and any pad-wall overlap separately.
- For the nut, report Factory at step 450. The extra hold runs to step 600
  with a live policy. Record continuous local seating over steps 443–600
  and check the entire load history against the per-scene limit.
- Save the final model and the earliest trained checkpoint maximizing
  `joint_hits` on nominal validation. Never use disturbance or test results
  for checkpoint selection.

## Prepare the models

The builders read two robot descriptions. They keep the arm kinematics and
inertias, replace collision geometry with primitives and generate IK tables
locally. The models omit most arm collisions. The actuator limits, pad geometry
and gains in this example are simulation settings.

```bash
export LIFT_ASSETS="$HOME/.cache/embodichain/lift"
mkdir -p "$LIFT_ASSETS"
curl -fsSL https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/c78175e250ba36b0c131b8886bdce64eb77bb22a/franka_emika_panda/panda.xml -o "$LIFT_ASSETS/panda.xml"
curl -fsSL https://raw.githubusercontent.com/enactic/openarm_description/1717c4fa8948cb8156fb1eea48307f5634a269e2/assets/robot/openarm_v1.0/urdf/example/v1.urdf -o "$LIFT_ASSETS/v1.urdf"
(cd "$LIFT_ASSETS" && sha256sum -c - <<'SHA256'
c047a49f3c770ff2393e2a74f7e0fbd9d99080a305407254f8ff53ac053cde3b  panda.xml
b70f04e189cf97ca635657bb972cad3afaef5d04aa93074a21cffb019799ba69  v1.urdf
SHA256
)
```

See the upstream [Panda](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a/franka_emika_panda)
and [OpenArm](https://github.com/enactic/openarm_description/tree/1717c4fa8948cb8156fb1eea48307f5634a269e2)
repositories for model licenses.

## Reproduce a run

Contact row allocation can vary between worlds. With feedback control,
small numerical differences can change the entire trajectory. The optional
overlay sorts dense rigid contact blocks before Jacobian assembly and enables
deterministic constraint and atomic operations. It copies the installed
MuJoCo Warp 3.17.0 package into a fresh directory after checking the source
digest. It leaves the installed package untouched. Use a separate shell for
this experiment. The support is limited to the dense rigid models here and
assumes the contact and constraint buffers have sufficient capacity.
Ordering alone cannot guarantee bitwise reproducibility across devices.

```bash
python scripts/benchmark/assembly/prepare_contact_order.py outputs/order
export PYTHONPATH="$PWD/outputs/order:$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -m examples.learning.diff_mujoco_rl.run_manipulation \
  --task panda --method apg --seed 11 --ordered-contacts --out outputs/runs
python -m examples.learning.diff_mujoco_rl.run_manipulation \
  --task panda --method apg --ordered-contacts \
  --replay outputs/runs/panda_apg_11/final.pt --out outputs/replay/panda_apg_11
```

Choose one task and one method per process. Methods are `apg`, `ppo`,
`shac` and `supermimic`. Each run needs a fresh task/method/seed directory.
Omit the overlay steps and `--ordered-contacts` together for stock contact
ordering. For a short CLI check add `--steps 1024 --intervals 1 --num-envs 64
--eval-envs 16` to the training command and use `--eval-envs 16` for replay.

| Task | Registered environment | Control | Horizon | YAML directory |
| --- | --- | --- | --- | --- |
| `panda` | `DiffMuJoCoPandaLift-v1` | 30 Hz | 360 | `configs/panda_lift` |
| `openarm` | `DiffMuJoCoOpenArmLift-v1` | 50 Hz | 250 | `configs/openarm_lift` |
| `pin` | `DiffMuJoCoPandaPin-v1` | 14 ms | 150 | `configs/panda_pin` |

Each directory also provides short `shac.yaml` and `ppo.yaml` examples for
the suite's `train-config` command. These use ordinary resets and the
standard trainer. Use `run_manipulation` for the full protocol below.

## Lift rewards and replay compatibility

Panda and OpenArm default to `--lift-reward precision`. To compare against the
previous contact configuration, use `--lift-reward contact`. The contact
variant adapts the idea of [contact-gated progress and success in Isaac Lab
Franka](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/core/lift/mdp/rewards.py).
The formulas and weights here are specific to this experiment.

- During approach, a smooth distance-dependent target moves the pad spacing
  from 82 mm toward 57 mm as the midpoint approaches the cube. This provides
  a signal before any contact exists.
- On the final physics substep, the task assigns contacts to each side using
  the contact position relative to the cube and pads, the closing axis and
  the contact normal. It excludes points within 2 mm of the table plane.
  These are geometric estimates because the adjoint output has no geometry IDs.
  Summing the normal force in channel 16 per pad avoids relying on slot order.
- For each side with normal load `F` in newtons, the signal is `F / (F + 2)`.
  The product of the two signals weights grasp, height, distance to the goal,
  progress and a low-speed holding bonus. No transport or holding credit is
  earned with an unloaded pad. The 2 N scale and shaping weights are initial
  choices for the 0.2 kg cube.
- APG and SHAC differentiate through active normal forces via the solver VJP.
  Contact assignment is discrete. No derivative through the onset of contact
  is assumed. PPO observes the same scalar reward. SuperMimic models two extra
  bounded load signals alongside the physical state and uses the same reward
  on imagined states. The actor observation stays at 49 elements.

Both `precision` and `precision_geometry` use version 2 of the precision
reward. They sort the per-pad contributions before summing, then smoothly
saturate each pad's load response at 8 N. Transport and low-speed holding
bonuses use 3-D error, including horizontal drift and overshoot. Neither
mode rewards matching an arm or gripper command. The action term penalizes
only changes from the last command. The environment clips commands before
simulation, reward and action history, leaving the raw Gaussian sample intact
for likelihood calculation. The IK table still defines reset postures and
the scaling and origin of the action space.

Use `--lift-reward precision` for the removal-only control. To compare
physical grasp geometry at the same settings, repeat the command with
`--lift-reward precision_geometry` in another output directory. This adds a bonus for holding the
cube near both pad centers. Multiply the two measured proximity scores
`sigmoid((0.044 - distance_m) / 0.006)` by each other and by twice the
bilateral load response. A missing load on either side yields zero bonus.
The distance signal remains active when both loads saturate. The hard
44 mm test remains unchanged.

During training with the reset curriculum, the bonus stays off for the first
quarter of interactions and ramps linearly to full strength by halfway.
It uses the global training budget, independent of the phase within a lift.
Evaluation and runs without a curriculum always use the full bonus.

Both variants share the same training settings and exact reward function
between physical rollouts and SuperMimic predictions. Omit `--posture-loss`
in both runs. Snapshots record `lift_reward_version`. Replaying an older
precision actor preserves the success criteria but computes returns with
the current reward. Use the original revision for historical reward traces.

In `run_manipulation`, precision training enables deterministic Torch operations,
cosine schedules for APG and SHAC, SHAC actor LR 0.001, initial standard
deviation 0.14 and deterministic actions in the last quarter. PPO starts with
standard deviation 0.32 and zero entropy coefficient. SuperMimic fits 16-step
windows to match imagination, predicts absolute loads with unclamped residuals
for fitting, and weights cube coordinates and loads by 4 and 6 respectively.
Its critic also fits TD(lambda) targets on the latest physical rollout.

### Optional supervised posture loss

The following recipe includes **additional training supervision**. Keep this
flag visible when comparing results to runs trained with reward alone.

```bash
CUBLAS_WORKSPACE_CONFIG=:4096:8 python -m examples.learning.diff_mujoco_rl.run_manipulation \
  --task panda --method shac --seed 11 --ordered-contacts \
  --lift-reward precision --posture-loss --out outputs/supervised
```

The auxiliary objective fits the mean action to labels computed from real
training observations and measured loads. For the low IK pose the jaw target
stays open until the midpoint lies within 17 mm vertically and 26 mm laterally.
With both normalized loads above 0.62 and aperture below 55 mm the arm target
leads the cube by 45 mm along the two endpoint commands, up to the goal.
The last 512 control steps from up to 128 worlds form a GPU ring. Six batches
of 1,024 samples per policy update use a separate Adam optimizer at 0.001 and
weight first-second states fivefold. There are no extra physics rollouts.
Evaluation and replay execute only the learned actor on the original 49 inputs.
The flag is training-only. Omit it for an ablation.

For the original distance and height baseline, train with `--lift-reward legacy`
and a separate output directory. Checkpoints record the reward variant. Replay
uses the stored variant and treats older lift checkpoints as legacy. The
strict success test below is identical across variants. The insertion task
has its own reward and rejects `--lift-reward`.

With both descriptions installed and the CUDA adjoint available, run
`python -m pytest --run-gpu tests/examples/test_diff_mujoco_manipulation.py`
to compare the reward gradient with a centered difference of the gripper
command in a stable scripted grasp and check measured world-model targets.

## What counts as a success

**Lift.** The policy commands seven joint targets and a shared gripper opening.
A free 50 mm cube starts on the table with independent ±12 mm offsets.
Training resets start with an open hand close to the cube with probabilities
75%, 50% and 25% over the first three fifths of the interaction budget.
The last 40% and all evaluations use the normal high start. Only the arm
posture changes. At the horizon the cube center must have stayed above
55 mm and within 50 mm of the goal for the last half second. Both closed
fingers must also register nearby loaded contacts throughout that window.
Scoring reads the last physics substep of each control step. A momentary lift
or a throw earns no success.

For compatibility, `hits` keeps that exact test. Its proximity check can count
a shared point or pressure on top of the cube. Report `opposed_hits` alongside
it. Each step of the same window must also contain two distinct, laterally
oriented contacts above 0.05 N, one on each side of the cube. These are still
geometric estimates. Both precision modes expose this stricter result as
`info["success"]`. `opposed` and `carried` count episodes with at least one
such grasp and one such grasp above the lift threshold respectively.

**Pin.** The Panda starts with a free, chamfered pin between the pads.
This measures insertion from an initial grasp. An IK lookup converts the
policy's axial command, lateral corrections and grip into position targets.
The 32-wall socket has 57 µm nominal radial clearance. Initial X and Y
offsets are limited to ±0.30 mm and ±0.20 mm. The hand follows the Y offset.
For the last eight control steps, depth must be 24–25.1 mm, lateral error
below 2.5 mm, tilt below about 1° and loaded contacts present on both sides.
An estimated wall penetration over 57 µm at any 0.5 ms substep invalidates
the episode. Contact position and force thresholds approximate pad and wall
contacts. The lateral scoring tolerance is separate from geometric clearance.

## Inspect results

The default budget is 4,194,304 interactions in 512 worlds. Each validation
uses the same 256 scenes (seed 610034) at step zero and eight equal intervals.
The final actor runs once on 256 held-out scenes (seed 710035). For lifts, report
`complete.json` → `test.opposed_hits / test.n`. The corresponding historical
metric is `test.hits / test.n`, which also applies to insertion. Validation peaks are diagnostic.
A single training seed gives no estimate of variation across training seeds.

Each `val*.pt` and `final.pt` stores the actor and its normalization state
for evaluation. The NPZ files hold the initial states and a
`[step, world, channel]` trace. Channels in order are contact, lift/alignment,
goal/seating, terminal success, height/depth (m), finite state, reward, peak
wall penetration (µm) and lateral error (mm). The last two channels are zero
for lifts. Check the initial-state digest and compare `trace[-1, :, 3]` for
per-scene replay agreement. Lift files also have a `grasp` array with left
load present, right load present, opposed contact, aperture, vertical and
horizontal midpoint offsets, 3-D error (distances in m), and fraction of raw
actions outside bounds.

Precision runs record the first highest `opposed_hits` validation policy as
`best.pt`. Only `final.pt` runs on the held-out scenes. For SHAC and PPO,
`sample*.npz` separates stochastic validation from deterministic evaluation.
SuperMimic logs mean 3-D prediction error and load MAE at 1, 6 and 16 steps on
the physical validation commands. Pair each `valN.pt` with `trainN.pt` for
optimizer, scheduler, RNG, environment and optional auxiliary replay state.
SuperMimic also stores the world model, critic and physical replay buffer.
These files support diagnosis. They do not implement a resume command or
guarantee bitwise reproducibility of external simulation kernels.

## Compare physical gradients at fixed data and compute budgets

Use the ordered-contact overlay above for **every** method. Install matching
DexSim Python and native adjoint builds with per-world inverse weights,
unaligned constraints and cylinder support. Set `STUDY_ENGINE` and
`STUDY_SOURCE` to stable build identifiers for the output metadata. Use one
GPU per task at a time. The following commands assume the model assets and
the overlay have already been prepared.

```bash
set -e
study=examples.learning.diff_mujoco_rl.run_gradient_study
for task in panda openarm pin; do
  for method in state force; do
    python -m "$study" --task "$task" --method "$method" --seed 11 --out outputs/study
  done
  python -m "$study" --task "$task" --method ppo --match --seed 11 --out outputs/study
  python -m "$study" --task "$task" --method apg --seed 11 --out outputs/study
done
```

Use a fresh output directory for a different build or schedule. All four
methods use the same forward reward. For lifts the finger pads approach
opposite faces of the block. Bilateral load gates transport and settling
rewards. The policy receives no action targets. Pin insertion retains the
IK controller and adds a smooth reward for support and a wall load penalty
at the last physics substep. Penetration is still checked at every substep.

* `ppo` trains with sampled returns. `apg` differentiates 16-step segments.
* `state` and `force` run PPO with an extra actor update every fourth batch
  when the next eight steps fit before the reset. Both propagate gradients
  through the physical transition, including contact. Only `force` also
  differentiates the reward with respect to measured contact loads.
* The correction uses the deterministic actor on a saved training batch.
  Only worlds with bilateral contact during the segment, finite return and
  valid substeps contribute. Replay the normalized step of length 0.002
  from the same states. Keep it if the masked discounted return improves,
  the mean policy KL stays below 0.001 and at least 98% of eligible worlds
  retain some bilateral contact. Restore the training states and counters
  after each probe. `updates.jsonl` includes skipped and rejected proposals.

Compare `test.strict` in each `complete.json` on the same new held-out scenes
(seed 810036). For lifts, use the conjunction of opposed contact,
lift and reach throughout the final half-second to reconstruct individual
successes. The old trace channel 3 alone is insufficient. For insertion use
the final success flag and inspect both alignment and peak penetration.

Run plain PPO last among the PPO variants for `--match`. This continues
one PPO trajectory beyond the fixed checkpoint. The four `matched` entries
use the first whole batch at or above each target. The `*_forward` targets
include probes and candidate replays, with one forward step per world per
control tick. The `*_time` targets use synchronized training time including
optimizer and correction work but excluding scheduled evaluations and
their checkpoint writes. Compare actual steps and seconds as well as the
targets. Hardware load and evaluation-scene uncertainty affect these
comparisons. A single training seed cannot quantify training variability.

## Additional paired tasks

Use the ordered-contact environment above. The extended study accepts only
`--method apg` and `--method ppo`. Both use 16-step updates. Neither receives
a posture label, grip-width label or teacher trajectory as an action target.
Keep the training seed, scenario order, number of environments and sample
budget fixed across each pair.

| Task keys | Starting condition | Endpoint |
| --- | --- | --- |
| `sheet` | Open Panda over a 68 × 42 × 6 mm plate | Opposite loaded pads at the goal for 15 steps |
| `soft`, `cloth`, `cable` | Elastic 2 × 2 × 2, 4 × 2 or 7 × 1 node networks | Same hold, with **every** particle at least 30 mm clear of the table |
| `soft_volume` | Six tetrahedra add volume elasticity to the soft network | Same as soft |
| `soft_camera`, `cloth_camera`, `cable_camera` | Orthographic 20 × 20 RGB crop of particles and finger proxies, joint state, goal, time and action history | Same as the corresponding physical task |
| `forge_pin` | Free pin with a randomized 5–10 N load limit | Original pin test plus a separate no-overload count |
| `gear`, `forge_gear` | Medium gear over its shaft, two fixed neighboring gears | Axial error below 0.8 mm and angle error below 0.05 rad |
| `nut`, `forge_nut` | M16 at the tip of a threaded bolt | Within 0.35 mm of one pitch and 0.9–1.1 actual turns near the thread |
| `automate`, `disassemble` | One policy per direction, 100 numbered AutoMate pairs | Seat or withdraw by the individual disassembly distance |
| `nist` | One policy for round pegs, square pegs and threaded nuts, each in 4, 8, 12 and 16 mm sizes | Per-part insertion or thread criteria |
| `ur10e_140`, `ur10e_85`, `rizon4s` | UR10e or Rizon 4s with a reduced parallel gripper | Same gear criteria |

The extra assembly tasks start with a grasp. CAD tasks require opposed grip,
lateral error below 0.65 mm and tilt below 0.045 rad for the last eight
steps. Reject trials with sampled penetration of 0.8 mm or more at any
substep. The controller commands motion of the arm, finger closure and
rotation. The tool spindle on rotary tasks can turn continuously. The
workpiece moves as an independent free body via finger contact.

### Additional assets

Use separately licensed upstream models. No USD, mesh or trajectory is
bundled. Keep the Panda file even for other arms, as it supplies scene defaults.

* From [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/c78175e250ba36b0c131b8886bdce64eb77bb22a)
  put `universal_robots_ur10e/ur10e.xml` and `flexiv_rizon4s/flexiv_rizon4s.xml`
  in `$LIFT_ASSETS`.
* From the Isaac Sim 6.3 `Isaac/IsaacLab/Factory/NIST` directory, place the
  USD files under `$LIFT_ASSETS/nist`. The builder uses `round_{peg,hole}_*mm`,
  `rectangular_{peg,hole}_*mm`, `{nut,bolt}_m*`, and `gear_{small,medium,large,base}`.
* From the Isaac Sim 6.0 `Isaac/IsaacLab/AutoMate` directory, preserve the
  numbered folders under `$LIFT_ASSETS/automate`. Supply `disassembly_dist.json`
  at the root and `plug.obj`, `socket.obj` and `disassemble_traj.json` per part.
  The builder uses the first recorded disassembly, expressed relative to
  the initial plug and resampled to 32 positions.

Prepare the CAD packs once, on CPU. The preprocessing environment used
`usd-core==26.11`, `open3d==0.20.0`, `trimesh==4.12.2` and SciPy.
For one source family use `--family nist` or `--family automate`. The builder
skips existing packs. Use a fresh output directory for changed assets.

```bash
python -m examples.learning.diff_mujoco_rl.prepare_assembly "$LIFT_ASSETS"
for method in apg ppo; do
    python -m examples.learning.diff_mujoco_rl.run_gradient_study \
        --task gear --method "$method" --seed 11 --num-envs 512 \
        --steps 4194304 --intervals 8 --eval-envs 256 --out results
done
```

### Fidelity and interpretation

The rigid adjoint supports free bodies and external wrenches. Elastic bonds
and tetrahedral pressure act through those wrenches. The coarse networks
cannot resolve fabric folds or continuum stress. The RGB experiment renders
particle and pad proxies with a local ray model. No raw object pose is
passed to the RGB policy.

Each CAD model uses a common 60 g carrier with a 16 mm grip interface.
The 80 sampled surface points interact with a 72³ signed distance field
through compliant contact and smoothed friction. APG differentiates this
contact model and the solver step. Individual open meshes, thin features and
partial surface sampling limit signed-distance accuracy. Some meshes have
small overlaps even at their nominal pose. NIST uses interchangeable isolated
fixtures. The rotary trial covers one turn at the bolt tip. The UR10e and
Rizon studies approximate gripper geometry, payload, gains and stroke.
They do not establish real-hardware, ROS or full Isaac Lab parity.

The force-aware trials sense a scalar sum of contact normal loads, with
peak monitoring at physics substeps. The reward penalizes the detached peak
and the differentiable last sample. Compare `test.strict`, `test.safe_hits`,
`test.overloaded` and `test.peak_load_p95_n`. For mixed-part tasks inspect
`test.per_part` and the `part` array in `test.npz`. There are only two or
three held-out scenes per AutoMate ID. These are held-out initial poses
of training parts. Generalization to unseen CAD is outside this test.

### Gear symmetry and score sensitivity

For `gear`, `forge_gear` and the UR10e and Rizon gear tasks, report both
`test.strict` (a specified angular index) and `test.gear_phase_hits` (any
equivalent tooth position). The medium gear has 40 teeth. An orientation
of −8.02° misses the specified index but is only 0.98° from its neighbor.
Both scores retain the original 0.05 rad angular tolerance, axial and
lateral alignment, tilt, grip, eight-step hold and episode penetration cap.
For load feedback, `test.gear_phase_safe_hits` also requires the original
load limit at every step. This diagnostic changes neither the training
reward nor the contact approximation. In particular, the finite set of
surface samples can behave differently at two equivalent tooth positions.

For an existing run, reconstruct the per-scene mask with
`_gear_phase_hold(data["trace"], data["turn_axial"])` from
`run_manipulation.py` using its saved gear `test.npz`. Use the original
index for keyed parts. Do not apply tooth symmetry to threaded parts.

### Edge grips and score sensitivity

For a thin or deformable object report both `test.strict` and
`test.loaded_hold_hits`. The original score includes a 44 mm finger pad
to object center limit and a 55 mm aperture limit inherited from the
cube. An edge grip can exceed that radius despite two loaded pads.
The second score keeps the original left and right force masks, table
clearance and target position at every step in the final half second.
It removes the extra center and aperture checks. Neither score requires
a level object. Report any tilt requirement separately.

The same counts can be reconstructed from an existing `test.npz` without
retraining or using the validation set to choose a policy.

```python
import numpy as np

with np.load("results/sheet_ppo_11/test.npz") as data:
    trace, grasp = data["trace"][-15:], data["grasp"][-15:]
    at_goal = trace[:, :, 1:3].all(axis=(0, 2))
    strict = at_goal & grasp[:, :, 2].all(axis=0)
    loaded = at_goal & grasp[:, :, :2].all(axis=(0, 2))
    print(strict.sum(), loaded.sum(), (loaded & ~strict).sum())
```

### Contact-gradient study on the eight difficult tasks

Use the same prepared assets, ordered contact build and deterministic settings
as the extended tasks. Keep each variant in its own output directory.

```bash
for task in automate disassemble nut forge_nut cable cable_camera soft_camera cloth_camera
do
    for method in apg ppo no_wrench no_force short
    do
        python -m examples.learning.diff_mujoco_rl.run_gradient_study \
            --task "$task" --method "$method" --variant revised --seed 11 \
            --num-envs 512 --eval-envs 256 --steps 4194304 --intervals 8 \
            --out runs/revised
    done
done
```

| Method | Update |
| --- | --- |
| apg | Deterministic APG with 16-step reverse mode |
| ppo | Stochastic PPO with a critic and 16-step rollouts |
| no_wrench | APG with the applied CAD wrench or particle internal forces detached at each substep |
| no_force | APG with the load inputs to the reward detached, including the fixture peak on forge_nut |
| short | APG with four 4-step BPTT segments per optimizer step. The collector also refreshes observation statistics at segment boundaries. |

The two derivative ablations keep the forward dynamics and reward values.
Both still differentiate the native solver and the motion of the robot and
workpiece. Their paired differences estimate the contribution of the selected
paths within APG. The APG versus PPO comparison also includes differences in
exploration, value estimation and optimization. Check the initial actor, initial
state, evaluation hashes, 512 optimizer batches and source metadata before
computing paired success differences. Use `gradients.jsonl` to audit action
adjoint clipping, nonfinite rows and skipped APG updates.

AutoMate uses bounded axial travel, lower speed near the end of the stroke
and filtered yaw control. The revised objective scores physical displacement,
penetration across substeps and stability. M16 tasks retain independent axial
and angular control and score progress against the thread pitch. Material
tasks score clearance of the lowest particle and slip relative to the pads.
The camera policy uses 32 × 32 RGB block averages and color moments over two
frames, proprioception, the goal, previous action and clock. It receives no
object pose. All tasks keep the original strict terminal tests.

Use `--screen` for a validation-only run to the first quarter of the budget
with the same learning-rate and curriculum clocks. Compare `--variant baseline`,
`control`, `reward` and `revised` on AutoMate with a common optimizer schedule.
For RGB tasks, compare `single` (20 × 20, one frame), `history` (20 × 20,
two frames) and `revised` (32 × 32, two frames) using the same feature extractor.
The default `original` keeps the earlier training setup. Compare final
`test.strict` counts out of 256 and report the last three validation counts
separately. The shared evaluation cases measure regression on known conditions
and do not establish generalization to new seeds or parts.

### Paired material and thread experiments

Use the ordered contact overlay above and a DexSim build with native substep
validity diagnostics. The recorded runs used DexVerse revision `69b5f3b4`.
Set `STUDY_ENGINE` to the installed engine revision. Keep a clean checkout
when using the Git commit as the source identifier.

```bash
export STUDY_SOURCE="$(git rev-parse HEAD)"
export STUDY_BANKS="$PWD/runs/banks"
python -m examples.learning.diff_mujoco_rl.study_states freeze \
    --out "$STUDY_BANKS" --num-envs 512 --seed 11
for task in nut forge_nut soft_camera cable cable_camera cloth_camera
do
    for method in apg ppo no_force short state_short
    do
        python -m examples.learning.diff_mujoco_rl.run_gradient_study \
            --variant r9 --task "$task" --method "$method" --seed 11 \
            --steps 4194304 --num-envs 512 --eval-envs 256 --intervals 8 \
            --out runs/paired
    done
done
```

The freeze command generates grasp states using 39 simulation steps per world
and checks their reload. The two cable observation modes share one file.
Only the reset states enter training. The last 40% of training and all
evaluation episodes start from the normal distribution of table poses.
Keep the files with their hashes. If `STUDY_BANKS` is unset, each process
generates a new bank and small contact differences can change initialization.

The `r9` APG variants update observation statistics once every 16 steps.
`short` and `state_short` truncate the graph every four steps. The latter
also detaches the same reward loads as `no_force`. Inspect `gradients.jsonl`
and the first four abnormal `replay_*.pt` windows. Native forward validity,
finite backward intermediates and successful optimizer steps are distinct
checks. With the shared trainer from #1415, pre-clip norms are in per-world
return units. Earlier snapshot logs used reduced loss units. For these APG
runs multiply their recorded pre-clip norms by the number of worlds before
comparing magnitudes. The clipped fraction already uses equivalent limits.
Action clipping limits the signal at the policy boundary and cannot
repair a state derivative that overflowed inside a simulation segment.

For cross-device comparisons, preserve the native evaluation and rerun the
final checkpoint with the exact initial array from a reference task. The
replay command rejects changes outside the first seven arm positions and
arm differences of one microradian or more.

```bash
python -m examples.learning.diff_mujoco_rl.study_states replay \
    --run runs/paired/cable_apg_11 \
    --reference runs/revised/cable_apg_11/test.npz
```

Compare the SHA-256 of `initial` and `strict` in `paired.json` alongside
the native scores. Identical starts do not guarantee identical trajectories
across GPU architectures. Keep the same test batch size and engine build.

## Paired cable and threaded-contact study

The opt-in `r10` study requires a matched DexSim GPU adjoint and MuJoCo Warp
overlay. Build the paired box-feature patch against DexVerse 16ac4a5b and
apply its MuJoCo Warp 3.17.0 patch to the isolated contact-order directory
above. Rebuild the binding together with the CUDA sources. A stock engine
does not supply the recorded box features or the packed contact IDs used here.
Existing studies keep their original command lines.

The two nut scenes use the primitive box manifold. The forward pass records
the winning face or edge axes in the slot used to save each contact. The
adjoint consumes that feature when differentiating the contact geometry.
This changes forward physics relative to the earlier convex route. Use the
same build and collision mode for every algorithm within a comparison.

For `cable` and `cable_camera`, the first three action components request
world-frame pad translations of up to 8, 8 and 14 mm per control step.
Four additional components bias the redundant joint motion, and the last
controls the finger opening. The controller recomputes the gravity-supported
reference from the current pose, then solves a bounded damped least-squares
problem for all seven joints. Contact forces on the table and the grasped
segment have different roles in the reward. Final acceptance still requires
15 consecutive frames of opposed grasp, whole-cable clearance and goal
proximity. The frozen reset bank contains states only.

Use the same bank and evaluation reference as the preceding study. Save the
control-only comparison in its own output directory to avoid checkpoint name
collisions.

```bash
export STUDY_BANKS="$PWD/runs/banks"
for task in cable cable_camera nut forge_nut; do
    for method in apg ppo no_force; do
        python -m examples.learning.diff_mujoco_rl.run_gradient_study \
            --variant r10 --task "$task" --method "$method" --seed 11 \
            --steps 4194304 --num-envs 512 --intervals 8 --eval-envs 256 \
            --out runs/r10
        python -m examples.learning.diff_mujoco_rl.study_states replay \
            --run "runs/r10/${task}_${method}_11" \
            --reference "runs/paired/${task}_apg_11/test.npz"
    done
done
for method in apg ppo; do
    python -m examples.learning.diff_mujoco_rl.run_gradient_study \
        --variant r10_control --task cable --method "$method" --seed 11 \
        --steps 4194304 --num-envs 512 --intervals 8 --eval-envs 256 \
        --out runs/r10_control
    python -m examples.learning.diff_mujoco_rl.study_states replay \
        --run "runs/r10_control/cable_${method}_11" \
        --reference runs/paired/cable_apg_11/test.npz
done
```

Compare APG with PPO on the same final test scenes. The historical
`no_transfer` runs masked the object-state derivative with respect to
robot state and actuator targets. Their logs remain useful for diagnosis.
The `no_force` comparison detaches explicit load signals and keeps the
state transition derivative. The control-only variant retains
the preceding cable reward. A single training seed measures paired outcomes
on these scenes without estimating variance across training seeds.

## Threaded assembly and persistence

The opt-in `r11` study uses the paired SAT runtime above for both methods.
The CAD contact field uses an interpolating quadratic B-spline so the normal
is continuous across grid cells. Sample damping and the effective contact
count ramp together over the first 15 micrometers of penetration. This
changes the contact law in the forward pass as well as its derivative.
Compare gradients with finite differences of the same contact law.

The additional reward uses the measured translation and unwrapped angle,
a 32-step drift estimate, and the axial servo tracking gap. It applies no
action target, automatic locking, or terminal reset. Both tasks retain the
original 450-step evaluation and the eight consecutive valid steps at the end.

Use 256 parallel worlds and a 64-step update for APG and PPO. The short
control accumulates four 16-step segments per update with the same frozen
normalization window. Each run consumes 4,194,304 transitions in 256 batches.
The preceding study used a different number of worlds and optimizer updates.
Attribute path effects only within the matched study.

```bash
for task in nut forge_nut; do
    for method in apg ppo no_force short; do
        if [ "$task" = forge_nut ] && [ "$method" = short ]; then continue; fi
        python -m examples.learning.diff_mujoco_rl.run_gradient_study \
            --variant r11 --task "$task" --method "$method" --seed 11 \
            --steps 4194304 --num-envs 256 --intervals 8 --eval-envs 256 \
            --out runs/r11
        python -m examples.learning.diff_mujoco_rl.study_states replay \
            --run "runs/r11/${task}_${method}_11" \
            --reference "runs/paired/${task}_apg_11/test.npz"
    done
done
```

Compare deterministic final actors on the same test states. Keep continuation
stress tests separate from the official result. To measure uninterrupted
holding, retain the terminal physical state and action history, freeze the
policy clock at 449/450, and require every extra step to remain valid.

## Measured braking and retention

The opt-in `r12` threaded study uses the R11 contact field and the same
success test. The axial and rotary command increments slow down with
measured height and unwrapped engagement. Both directions remain available.
The retention term uses current and projected margins, axial tracking strain,
and outward increments requested before saturation. Its weight increases
toward the end of the episode. All three runs use the same controller and
reward, including PPO. The gain schedule is a control prior.

For the external adjoint build, keep the runtime local orientations, SAT
contact features and nearly parallel edge guard. In the forward kinematics
reconstruction in `adjoint_vjp.cu`, normalize each composed non-free body
quaternion before storing its world pose and passing it to descendants.
This follows the normalization in the forward simulator.

```diff
+            Q = quat_normalize(Q);
         }
         store_quat_soa(body_buf, worlds, w, bo + kBQ, Q);
```

Use the same build throughout the comparison. Record the binary hash in
the run metadata. Verify that the intended library is mapped before the
study. The external binary is built separately from EmbodiChain.

```bash
for task in nut forge_nut; do
    for method in short apg ppo; do
        python -m examples.learning.diff_mujoco_rl.run_gradient_study \
            --variant r12 --task "$task" --method "$method" --seed 11 \
            --steps 4194304 --num-envs 256 --intervals 8 --eval-envs 256 \
            --out runs/r12
        python -m examples.learning.diff_mujoco_rl.study_states replay \
            --run "runs/r12/${task}_${method}_11" \
            --reference "runs/paired/${task}_apg_11/test.npz"
    done
done
```

APG uses four 16-step segments (`short`) or a single 64-step segment
(`apg`) per update. PPO uses one 64-step rollout without dynamics
backpropagation. Report the official result, uninterrupted holding and
the final eight-step pass rate at step 600 separately. A recovered episode
can pass the last check after failing the uninterrupted one.

## R13 controlled trials

The threaded experiment keeps the R12 simulator settings and scoring. Use the
paired DexSim box-feature overlay and the rebuilt native module on every lane.
The runtime must expose packed SAT features, contact geometry diagnostics,
the state mask and per-body quaternion normalization. Use an ordered private
MuJoCo Warp copy as in R12. Use seed 11 for every policy. Use one
directory per trial. For each of nut and forge_nut, run apg first.

```bash
for task in nut forge_nut; do
    for method in apg direct ppo; do
        extra=()
        if [ "$method" = ppo ]; then extra+=(--match); fi
        python -m examples.learning.diff_mujoco_rl.run_gradient_study \
            --task "$task" --variant r13 --method "$method" \
            --seed 11 --num-envs 256 --eval-envs 256 --steps 4194304 \
            --intervals 8 --out results/r13 "${extra[@]}"
    done
done
```

Use the same GPU and source manifest per task. Every batch spans 64 control
steps. Mixed training uses half unchanged resets, with entry, axial and
torsional perturbations assigned to the other half by an independent stream.
The clock and physical episode length remain 450 steps. The entry offset is
0.2 or 0.5 mm with lateral offsets up to 0.45 mm per axis. Axial pulses of
either sign have magnitude 1.5 or 3 N. Reverse torque is 0.018 or 0.036 N m.
Pulses last eight control steps and start at steps 120–200 or 300–390.
The schedule depends only on split and episode, with synchronous timeouts.

The direct arm detaches every physical state and contact output. CAD loads,
penetration and measured controller feedback then depend only on detached
states. Action costs and command integration still carry gradients. Record
the APG optimizer, normalizer, reset generator, physics and controller state
before updates 1, 32, 64, 96, 128, 192 and 240 for separate replay.
The PPO extension keeps its optimizer and adaptive schedule, retaining the
last checkpoint within the reference net training time as equal_time.pt.
The first over-budget batch is discarded from the comparison. final.pt
always denotes the fixed sampling budget. Validation uses nominal scenes.

In the separate repair studies use r13, 512 training worlds and APG or PPO
without --match for cable, pin, forge_gear and nist. The cable curriculum
uses the same seed-11 state bank. Its observation includes node translations
and centroid velocity instead of the raw node rotations and spins. Pin
training interleaves sliding friction scales 1, 0.8, 0.9 and 1.1. Evaluation
uses nominal friction and separate matched 0.8 and 1.2 replays. Gear safety
requires no overload. NIST reports each of the twelve parts separately.
These trials change controls or rewards, so only compare algorithms within
the same task version when interpreting gradient benefits.

## R14 controller and load study

Begin with the three FORGE gear runs. Keep the ordered contact overlay, the
SAT engine, the training source checksum and the GPU model fixed. Run the
full APG before starting PPO. The two APG branches can run concurrently.

```bash
export CUBLAS_WORKSPACE_CONFIG=:4096:8
for method in apg no_load ppo; do
    flags=()
    if [[ "$method" == ppo ]]; then flags+=(--match); fi
    python -m examples.learning.diff_mujoco_rl.run_gradient_study \
        --variant r14 --controller c0 --task forge_gear --method "$method" \
        --num-envs 512 --eval-envs 256 --intervals 8 --steps 4194304 \
        --seed 11 --out results/c0 "${flags[@]}"
done
```

C0 holds the initial lateral offset at zero lateral input. It maps unit
actions to 0.20 mm axial and 0.002 rad angular increments. C1 uses the R13
speed profile. Both use the same additional peak-load penalty of
`0.65 * log1p(peak_N ** 2)`. The `no_load` experiment stops differentiation
through both explicit load penalties. It preserves the CAD wrench,
penetration and gripper support paths. The trial varies the three linear CAD
coefficients independently within 20% during training.

Compare `safe_hits` at the original 150-step deadline. Keep the absolute
angle test. Report any overload and assess the additional 100-step hold
on the same initial states separately. The equal-sample policies are
`final.pt`. PPO keeps its optimizer and stores the last complete in-budget
policy in `equal_time.pt`. Evaluate that policy separately. The held-out
scene stream is 1400119. Keep individual validation and training times
alongside the outcome since other GPU jobs can affect wall-clock matching.

The other configurations are gated on pilot review. Use separate C0 and C1
output directories. Use APG and PPO for `pin` and `forge_nut`. Pin uses 512 worlds and 16-step updates. Evaluate each of
`nominal`, `pads`, `fixture`, `all08` and `all12` in a freshly constructed
`PrecisionPin`. The nut uses 256 worlds and 64-step updates. Prepare its
initialization with a development-only, time-averaged control tape.

```bash
export STUDY_BANKS="$PWD/recovery_banks"
python -m examples.learning.diff_mujoco_rl.prepare_recovery_bank \
    --tape "$DEV_TAPE" --out "$STUDY_BANKS"
```

The tape initializes the physical system before learning and supplies no
supervision targets. The generator rejects any unsafe or unsettled initial
state. Training mixes one quarter full insertions with seated trials.
The built-in nut evaluation measures full insertions. Recovery comparisons
require separate paired replays using the common release states. Calibrate
the pulse scales exclusively on the development bank before those runs.

### Gear braking and free seating

For the follow-up gear comparison add `--gear-brake` to all three R14 gear
runs and use a new output directory. Test scene stream 1400120 is shared
across methods. Training seed and budget are unchanged. The reward penalizes
predicted impact from the measured closing speed over a 70 ms lookahead,
continued positive demand near the seat and excessive commanded preload.
C0 tapers the forward increment inside the last 2 mm or 0.02 rad of actuator
travel. The opposite direction remains available. At a true hard stop the
outward physical derivative is zero. The request penalty remains active.
C1 retains its original motion profile. Neither controller receives a stop
time from the evaluation.

Run the following on each final checkpoint and the matched PPO checkpoint.

```bash
python -m examples.learning.diff_mujoco_rl.evaluate_gear_release \
  results/brake/forge_gear_apg_11/final.pt --out checks/brake_apg
```

The evaluation retains the 150-step deadline and continuous 143–250 hold.
After step 250 the arm keeps the last seven joint targets. Each finger opens
to 16 mm over 100 ms and stays open for 900 ms. The final count also requires
the full release to respect load and penetration limits. During the last
320 ms all 1 ms samples must satisfy the original pose tolerances, more than
1 mm of separation and less than 0.01 N of non-CAD contact on the handle.
Mean upward CAD support must match weight within 10%. Linear and angular
RMS speeds must be at most 2 mm/s and 0.2 rad/s, with at most 0.1 mm net
translation. Report both 250- and 350-step load percentiles across all
scenes to expose any peak during release. These are simulation criteria
for the free carrier and sampled contact field.

### R14 held contact and impulse

For the impulse study, add both `--gear-brake --gear-impulse` to **all three**
gear runs above and choose an empty output directory. Use seed 11 and the
same interaction budget. Training extends through step 250, with the
observation clock capped at the original step 150. In-training validation
and the held-out test retain their 150-step deadline. Use the independent
release evaluator above for the continuous hold and opening. The fresh
paired scene stream is 1400121.

Each physics substep contributes the normal load F in N multiplied by dt
in seconds to the impulse. The added cost sums `dt * (50*F + 4*F/(0.1+F))`
over the substeps. The second term approximates the duration of light
contact. The no_load run detaches both terms along with the original peak
cost. The measured positive axial gap incurs a separate bounded cost
during steps 151–250, so a hovering part remains costly even at zero load.
Its gradient remains active in both APG runs. The limiter and the opening
trajectory remain unchanged.

Report the actual integral of normal loads, including static support, and
the full peak and penetration percentiles. Keep both the 250-step and
350-step results. Soft occupancy is a training signal only. Keep the original
acceptance thresholds and count all trials, including failures.

### R14 gear braking and credit assignment

Use `--gear-credit --gear-impulse --gear-brake --num-envs 256` for each of
`apg`, `no_load` and `ppo`, with the previous C0 action map, 4,194,304
interactions and seed 11. Use separate output paths from earlier studies.
Include `--match` on PPO after APG completes. Both APG variants differentiate
through 32 control steps and use Adam with beta1 0.50. PPO collects 32 steps
per batch. Each batch still contains 8,192 transitions. Use the same
256-scene holdout stream (1400122) for all checkpoints and keep the original
150-step deadline, continuous hold through step 250 and independent release
through step 350.

The additional reward charges predicted excess travel if positive axial
demand persists for 20 ms. This prediction only affects scoring. The gap
cost allows up to 80 micrometres of clearance at the beginning of the hold
and returns to its original form over the last 40 steps. Both algorithms
receive identical rewards. Only the explicit load loss is detached in
`no_load`. Comparisons across study versions combine changes to the window,
optimizer and reward. Use the within-study ablation for gradient attribution.

The same option saturates the reward multiplier for secure bilateral
grip. The original per-pad factor is retained through 2 N. It approaches
7/8 smoothly at 5 N and stays constant above that load. The measured
finger forces, the original bilateral contact test and the independent
free-carrier release test remain in force.

### Gear hold clock and impact training

Add `--gear-release` to the gear credit run for all three arms. Use a new
output folder. The held-out scene stream is 1400123. The observation clock
continues past 150 to 250 using the same units as before. During the hold,
a measured drift and outward demand cost replaces the approach and preload
costs. The command limits and physical control law stay fixed.

Before reset, the last held reward includes a differentiable 100 ms rollout
of the actual opening motion at 1 ms resolution. Its largest term measures
positive fall height and downward kinetic energy through 30 ms. Separate
terms measure peak normal load, impulse above twice the carrier weight,
support in the final three 10 ms blocks and residual height and velocity.
The full unadjusted impulse remains the evaluation metric. `no_load`
detaches the explicit normal load and vertical support terms while retaining
the applied CAD wrench and gradients through motion. The 100 physics ticks
per completed episode are additional simulation work with no new actions.

Run the independent evaluation for all 350 steps, including a full second
of free seating. The checkpoint selects the clock so older runs retain
their original timing. Only the existing release and continuous hold tests
determine acceptance.

### Gear support transfer

Add `--gear-transfer` to all three release runs in a fresh directory.
Stream 1400124 is reserved for paired evaluation. Use the same 250 policy
steps, 100 training release ticks and 1000 evaluation ticks as above.

The hold loss discourages early compression within 25 micrometres of the
seat. This term fades between steps 220 and 240. Normal impulse is charged
throughout. Over the final 80 ms the low-force duration and peak terms
gradually give way to a cost on pulse amplitude and partial support around
one quarter of the carrier weight. This target applies to measured support,
without prescribed actions or a change to the controller.

The opening cost uses three 10 ms vertical support averages before finger
separation, incoming energy, the largest 5 ms moving mean of normal force,
excess impulse above 1.5 times weight and three late support checks.
Residual velocity uses block means and a separate vibration penalty.
The moving mean reduces sensitivity to the timing of a single contact tick.
It cannot establish convergence of the simulator. Repeat the release from
the same states at a smaller time step to assess sensitivity. Keep the
original 1 ms peak, full impulse and independent seating test for admission.

For a paired step-size check, append `--refine-release` to the
`evaluate_gear_release` command. This runs another solver at 0.25 ms from
the same 250-step state and finger commands. Each command still lasts
10 ms and the final rest interval spans 320 ms in both solvers. The
separate `refinement.npz` contains release-only impulses and peaks in
N·s and N. The nested JSON reports the fine-step full-episode peak and
the 95th percentile of absolute paired release peak differences.
Admission always uses the top-level 1 ms results.

### Load feedback and local release refinement

Add `--gear-stable` to the three `--gear-transfer` runs in a new directory.
Use paired evaluation stream 1400125. The next policy input retains the
gradient of the sensed peak load until reset or the truncation boundary.
This path is live in both APG variants. The no_load variant still cuts
only direct load terms in the reward. Logging retains detached values.

The training rollout advances the 25–50 ms interval of the 100 ms release
with a separate 62.5 µs solver. Each step recomputes the CAD contact and
applies its wrench before advancing the state. The other 75 ms keep 1 ms
steps. The 475 samples use elapsed-time weights for dose, landing energy
and support. Raw training peaks include every sample. The controller still
updates at 10 ms. The independent test still evaluates all 1000 original
1 ms ticks and applies the original admission criteria.

### Gear feed and hold transition

Add `--gear-seat` to all three `--gear-stable` runs, each with a fresh
output folder. Evaluation stream 1400126 keeps the original 1 ms tests.
Both actors and the critic see a near-seat transform of one redundant height
channel, while the raw position stays in the observation. The C0 action
mapping is unchanged. From steps 130 to 160 a smooth blend replaces the
abrupt change in the feed and hold costs. A bounded ten-step forecast
penalizes clearance before the final preload interval. The actual measured
height remains in the loss. At steps 242–246 a per-substep support term
ramps in, with a reference of 0.08 N. Impulse and peak costs stay active.
The no_load comparison removes only explicit reward derivatives of load.

### Handover feedback and action adjoints

Add `--gear-feedback` to the three `--gear-seat` runs in fresh directories.
Use seed 11 and paired holdout stream 1400127. The control mapping, reward,
raw force history and admission tests are unchanged. Over steps 220 to 234
a smooth ramp reduces the actor and critic load observation gain to 0.25
at or below 0.10 N. Gain returns smoothly to 1 at 0.30 N. The full derivative
of the observation is retained inside the update window.

Both APG variants use a per-environment action-adjoint guard of 128 in
unscaled return units. Clipping at 10 changed the sign of a held-policy
16-step projection before aggregation. The new guard is above the largest
ordinary action norm on the frozen 8, 16 and 32 step probes. Nonfinite
filtering and global actor norm clipping at 1 remain active. Inspect clipped
rows and compare the actual training threshold to the unclipped gradient
on each new policy. This guard still changes gradients of extreme events.
