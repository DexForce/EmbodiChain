# Reference motion tracking

All deployments register `MotionTrackingRL-v1`. Select the Newton solver with the
deployment file and select the learning method separately. Every combination
runs at 50 Hz with four 5 ms physics steps per control interval.

| Robot | Newton + MuJoCo Warp (default) | Newton + DexUni | Reference archive |
| --- | --- | --- | --- |
| Unitree G1 | `env.g1.mujoco_warp.yaml` | `env.g1.dexuni.yaml` | `LAFAN1G1/motion.npz` |
| DexForce H1 | `env.h1.mujoco_warp.yaml` | `env.h1.dexuni.yaml` | `LAFAN1H1/motion.npz` |
| RoboParty RP1 | `env.rp1.mujoco_warp.yaml` | `env.rp1.dexuni.yaml` | `LAFAN1RP1/motion.npz` |

Prepare the matching robot asset and retargeted archive using the
[example guide](https://github.com/DexForce/EmbodiChain/blob/main/examples/learning/motion_tracking/README.md).
Run these commands from the source checkout with a CUDA device available.

```bash
task=extensions/src/embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking
ex=examples/learning/motion_tracking
embodichain show-task motion_tracking
embodichain train-rl --config "$task/agents/blinkmimic.yaml" --gym-config "$task/env.h1.mujoco_warp.yaml" --num-envs 64 --updates 2 --output outputs/h1-check
python "$ex/evaluate.py" outputs/h1-check/last.pt --max-steps 32 --output outputs/h1-check/eval.json
```

SuperMimic and XMimic v2 default to 60,000 online collections.
`agents/blinkmimic.yaml` selects [BlinkMimic 2](https://github.com/DexForce/EmbodiChain/blob/main/examples/learning/motion_tracking/curricula.md#run-blinkmimic-2).
It schedules 16,250 online collections, 6,500 policy updates and 32,500
dynamics fits. Count 64 prefill steps and 1,000 extra collections at the
first physical exams. The smoke test above stops before exams at 2,000
policy updates and the deployment stream at 3,000. Use the original
expanded `configs/train.json` and `latest.pt` for historical resumes.
A deployment owns its physical settings.
Each unbound template declares `trainer.gym_config: null`. For a standalone
recipe, set that path and override only the required fields in `workflow`,
`policy` or `algorithm`. Explicit deployment options take precedence over
`workflow.task_options`. Use a separate output directory per run.

For new XMimic runs choose `agents/xmimic_v6.yaml` with a robot-matched corpus
for a 1,150-update run. For 600 updates on LAFAN1 use
`python "$ex/train.py" --config "$ex/xmimic_v6_lafan1.yaml" --output outputs/g1-v6`.
For another robot, copy the short recipe and change `trainer.gym_config`.
The same actor, world model, optimizer and curriculum settings apply across
robot profiles. Keep `xmimic_v2.yaml` for regression and v2 checkpoint recovery.

To change a single component, bind a recipe under `ablations/` the same way
as an agent template. The [ablation guide](https://github.com/DexForce/EmbodiChain/blob/main/examples/learning/motion_tracking/README.md#ablate-one-learning-component)
shows three examples. `blinkmimic_actor_muon.yaml` keeps the BlinkMimic 2
actor on Muon and switches all world-model weights to Adam. Check
`configs/train.json` for the resolved
`workflow.method` and `workflow.execution` blocks. A new recipe selects defaults
with `workflow.preset`. In a saved recipe, `workflow.source_preset` records
the origin and has no effect on training or evaluation.

`model_based.yaml` and `model_based_development.yaml` select smaller
SuperMimic workloads. `model_based_fixed_wm.yaml` needs a matching
`--wm-checkpoint`. The standard Gym PPO smoke test uses `ppo.yaml` and
`--gym-config` without workflow flags.

## Add a deployment

1. Prepare a floating-base URDF and a 50 Hz reference library with matching
   ordered joints. Describe the physical robot, spawn pose and sensors once
   in `configs/components/embodiments/`.
2. Put geometry, joint order and rest positions in `robots/<vendor>/<model>/motion.yaml`.
   Supply `tracking.yaml` with action scales, drive tables and tracked links. Supply
   `mirror_pairs` and `negated_joints` for augmentation or a tied actor.
   SuperMimic and PPO can use asymmetric profiles without these fields. See `roboparty/rp1` for explicit tables. List rest-relative joints
   in `absolute_joints`. Enabling `full_reference_residual` uses the next
   reference angle for every joint. An optional `floor` block specifies
   the calibrated surface material and collision properties for both solvers.
   The embodiment supplies the joint limit gains. Omit them to retain the
   source model's limit response. For BlinkMimic 2, declare distinct
   `feet` links or provide distal endpoints for both leg capsule groups
   in `clearance`. Calibrate `task.imagined_contact_height` at the link
   origins. Disable the training bonus with `task.imagined_contact_weight: 0.0`.
3. Add a deployment selecting the embodiment, its `profile`, the default
   `motion_path` under `env.extensions.motion_tracking` and either
   `env.mujoco_warp.yaml` or `env.dexuni.yaml`. Register its name in `catalog.yaml`.
   Use the unsuffixed robot key for MuJoCo Warp and a `_dexuni` suffix for
   DexUni. Each component owns physics, timing and launch defaults. The
   deployment selects the embodiment, profile and optional evaluation file.
   Resolve components relative to the deployment file. No new environment,
   algorithm or evaluator class is required.
4. All robots use normalized task return for scoring. The optional contact
   protocol needs head geometry, feet with configured spherical pads, and
   dataset thresholds. A path such as `evaluation.h1.yaml` resolves beside the deployment.
   Anchor paths resolve beside their protocol file. For a
   clip of N frames, the anchor range is 95 through N − 101 inclusive.
