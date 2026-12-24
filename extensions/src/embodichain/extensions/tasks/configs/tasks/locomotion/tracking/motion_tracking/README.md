# Motion tracking

`MotionTrackingRL-v1` tracks a 50 Hz reference library. Each deployment selects
one robot profile and state layout. The scene backend uses Gym managers.
The packed backend stores the forward simulator state in contiguous tensors.

| Deployment | Robot | State layout | Solver | Recipes in `agents/` |
| --- | --- | --- | --- | --- |
| `env.g1.newton.yaml` | Unitree G1 | scene | MuJoCo Warp | BlinkMimic, XMimic v2, SuperMimic and PPO |
| `env.g1.dexuni.yaml` | Unitree G1 | scene | DexUni | Alternative physical scene for custom recipes |
| `env.h1.dexuni.yaml` | DexForce H1 | packed | DexUni | BlinkMimic, XMimic v2 and the H1 RWM baseline |
| `env.rp1.newton.yaml` | RoboParty RP1 (28 joints) | scene | MuJoCo Warp | BlinkMimic, XMimic v2 and SuperMimic |

## Train and evaluate

Install the motion runtime and prepare the reference library using the
[example guide](https://github.com/DexForce/EmbodiChain/blob/main/examples/learning/motion_tracking/README.md).
Use `prepare_lafan1.py` for G1, then `retarget_h1.py` for H1 or `retarget_rp1.py` for RP1. Keep the same
`EMBODICHAIN_DATA_ROOT` for training and evaluation. The full dataset has
40 clips. From the repository root, run a short check on one GPU.

```bash
embodichain show-task motion_tracking
task=extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking
ex=examples/learning/motion_tracking
run=outputs/g1-xmimic
python "$ex/train.py" --env "$task/env.g1.newton.yaml" --agent xmimic_v2 --iterations 100 --output "$run"
python "$ex/train.py" --config "$run/configs/train.json" --iterations 200 --output "$run" --resume "$run/latest.pt"
python "$ex/evaluate.py" "$run/last.pt" --output "$run/eval.json" --max-steps 150 --trajectories "$run/replay.npz"
```

For H1 use `env.h1.dexuni.yaml` and a fresh directory. For RP1 use
`env.rp1.newton.yaml`. Switch algorithms with `--agent blinkmimic`.
The equivalent workflow command uses
`embodichain train-rl --config "$task/agents/xmimic_v2.yaml" --gym-config "$task/env.g1.newton.yaml" --output outputs/check`. Omit `--iterations` for 60,000
collections after 64 prefill steps. Omit `--max-steps` to evaluate complete clips.
The CLI accepts a physical collection target. `embodichain train-rl --updates`
accepts an absolute policy update count. For 100 collections the presets
perform 30 XMimic v2 or 40 BlinkMimic policy updates.

The resolved `configs/train.json` records the effective `workflow.learning_batch`.
Packed runs cap this value at `trainer.num_envs`. Both layouts pass
`workflow.action_adjoint_max_norm` to APG. Use zero to disable action gradient
clipping or a positive bound per environment.

Use `workflow.seed` to change the random seed. The only top-level recipe
keys are `trainer`, `workflow`, `algorithm` and `policy`. Omit policy input
and output dimensions to infer them from joint order, history and preview.
For example, setting `future_offsets: [1, 2, 3, 4, 5]` under
`env.extensions.motion_tracking` gives the 31-joint H1 a 385-value preview.

Schema 5 snapshots bind a run ID to the training method and store the resolved physical deployment and evaluation protocol.
Both layouts reject a changed control calibration on resume and evaluation. Use `latest.pt` for recovery.
Evaluation uses the same EMA actor in full and numbered compact checkpoints.
The scene backend refills measured replay. Packed recovery restores the
replay ring and physical cursors. Earlier checkpoint schemas require their
producing revision.

## Baselines

Use `model_based_full.g1.yaml` or `model_based_full.rp1.yaml` for SuperMimic and `model_based_full.h1.yaml`
for the H1 RWM baseline. The G1 recipe uses a 128-dimensional latent,
ten model updates per actor update and 4,096 imagined starts. G1 compact
presets add relative reference orientation to the history, use residuals on
all joints and randomize the torso center of mass once per world. The G1
baseline retains its original 930 history channels and 730 preview channels.
The default actor receives no measured horizontal root position.

For the G1 PPO smoke test and standalone dynamics fitting, use the following commands.

```bash
embodichain train-rl --config "$task/agents/ppo.g1.yaml"
python "$ex/evaluate_ppo.py" "$(ls -dt outputs/motion_tracking_g1_ppo_* | head -n 1)"
python "$ex/fit_world_model.py" --config "$task/env.g1.newton.yaml" --output outputs/g1-world
```

## Add a deployment

Provide `robots/<vendor>/<model>/tracking.yaml` with joint order, drives,
reference data, links and symmetry. Add an environment YAML with
`env.extensions.motion_tracking.profile` and `state_layout` under this
directory and list it in `catalog.yaml`. G1 and RP1 share the physical
`env.yaml` component. Each deployment supplies the complete `env` block and
its own robot settings, including self-collision, friction and spawn height.
The shared agent templates appear for every deployment. `MotionTrackingEnv`
owns both state layouts. Packed state requires per-joint stiffness, damping and
armature. Contact scoring also requires spherical foot pads. The saved deployment
includes the actual challenge frames used to rank checkpoints.

List rest-relative joints in `absolute_joints` in the robot profile. The other
joints track the next reference angle. Use `full_reference_residual: true`
in the deployment to track reference angles on all joints. The optional
`env.extensions.motion_evaluation` block belongs to the dataset. Omit it for
the task return, or see `env.h1.dexuni.yaml` for a packed contact protocol
with explicit thresholds and challenge frames. Relative anchor paths resolve
from the deployment file. For a clip of N frames, every anchor must be an
integer in the inclusive range 95 through N − 101.
