# Table lifts and free-pin insertion

Run these experiments from the repository root with the CUDA environment
described in the [suite README](README.md). The simulator requires the DexSim
build that includes `_pure_mujoco_forest_gpu`. Model preparation uses MuJoCo,
NumPy and SciPy. Training uses the same Torch, TensorDict, Newton and Warp
stack as the other differentiable tasks.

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
