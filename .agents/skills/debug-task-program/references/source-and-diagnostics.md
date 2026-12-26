# Source Map, Conventions, and Diagnostic Probes

Load this reference when tracing an unfamiliar Task Program error to `/src`, checking frame/unit conventions, or writing a compact `/job/scratch/probe.py`.

## Codebase ownership map (`/src/embodichain/`)

| Concern | Primary source under `/src/embodichain/` |
|---|---|
| Program schema, shorthand, loader, compiler | `lab/task_program/language/{schema,authoring,decoder,loader}.py`, `compiler/{program,lowering}.py` |
| Closed YAML decoder for `integration.yaml` & `execution_policy.yaml` | `lab/task_program/integrations/configured.py`, `_configured_composition.py`, `_configured_services.py` |
| Live providers: grasp, handover, slide, pour, transport, targets, monitors | `lab/task_program/integrations/simulation/` |
| Atomic skill primitives (`PickUp`, `Place`, `HandOver`, `Slide`, `Pour`, `MoveHeldObject`, `MoveEndEffector`) | `lab/sim/atomic_skills/primitives/` |
| Motion planning, IK solvers, Cartesian retiming | `lab/sim/motion/{motion_generator.py,solvers/,planners/}` |
| Gym bridge, validators, final acceptance replay | `lab/gym/envs/task_program/{bridge.py,_final_acceptance.py}`, `lab/gym/envs/demo.py` |
| Stock launcher CLI | `lab/scripts/run_task.py` |
| Official tasks, robots, embodiments & components | `/src/extensions/src/embodichain/extensions/{tasks,robots}/` |

## Frame, unit, and parameter invariants

- **Units and quaternions**: metres, radians, and **`quaternion_xyzw`** (identity `[0, 0, 0, 1]`). Legacy `wxyz` keys are rejected. Flat poses are 16-element row-major 4x4 homogeneous matrices; rotation matrices must be proper orthonormal (`det = +1`).
- **`fixed_object_to_eef`**: rigid transform from the **object local frame** to the **commanded TCP frame**, never world coordinates. For a fixed grasp, `pre_grasp_distance` backs off opposite TCP `+Z`, and `lift_height` lifts along world `+Z`.
- **Placement and validator frames**:
  - Placement affordance `object_target_pose` composes in the parent's full frame by default; `object_target_frame: world_axes` follows parent position with world-aligned axes.
  - `object_relative_position` validators default to `reference_frame: world_axes` unless `reference_frame: parent` is declared.
- **Sampled grasp labels**: loading `N` cached labels does not mean `N` labels satisfy the live approach cone. `grasp_pose_generator_overrides.<part>.validation_approach_directions` defines sampling directions in the offline validator world, not installed link coordinates.
- **IK seeding and retiming**:
  - `execution_policy.motion.ik_seed_mode: sequential` (requires `strategy: ik_interp`) seeds each waypoint from the preceding valid posture to avoid branch flips.
  - `Cartesian timing exhausted its 10000-control-interval budget` can indicate a large single-step joint jump or singularity. Inspect the first failing subpath and compare alternative routes under the original motion caps.
- **Effect assurance**:
  - `verified` advances symbolic state only when measured monitors pass; `projected` projects expected effects after commands finish (never proof of physical success).
  - For `builtin.composite_effect` release checks, both loss of grip and physical separation must hold; a failure like `49.8 mm < 50 mm` typically points to `place.lift_height` or release retreat, not the grasp itself.

## High-signal diagnostic signatures

| Symptom | First measurements to capture |
|---|---|
| `planning_failed` with no robot motion | `plan_attempts[*].planner_diagnostics` and IK validity per phase/waypoint (pre-grasp, grasp, lift, transfer, retreat). |
| Pick fails after an earlier Slide/Place segment | Compare target object pose at reset vs. immediately before the failing Pick—an earlier approach may have knocked or shifted it. |
| Command completes, lift/hold/validator fails | Measure object pose and gripper `qpos` at segment entry and exit; check whether the pad envelope reaches the object without colliding with its support. |
| Multi-step handover or insertion fails intermittently | Inspect object-to-TCP relative pose drift after lift/transfer, joint proximity to limits, and corner containment margins. |
| `evaluation` final rule fails after segments complete | Inspect the saved `traj_env0_*.pt` metadata (`demo_episodes[0]`) and check which named rule in `evaluation.yaml` failed and by what margin. |
| Passes primary dev seed but fails another dev seed (`--verify-dev-seeds`) | Compare sampled grasp pose / object initial pose between passing and failing seeds; tighten grasp `approach_direction` / `approach_alignment_max_angle`, add lift/retreat/park clearance, and center placement targets for margin across seeds. |

## Compact probe template (`/job/scratch/probe.py`)

Use when the stock log is insufficient. Keep probes small, read-only on `/src`, and always release simulation resources:

```python
import argparse, json
import gymnasium as gym
from embodichain.lab.gym.envs.demo import execute_demo_episode
from embodichain.lab.gym.utils.gym_utils import add_env_launcher_args_to_parser, build_env_cfg_from_args
from embodichain.lab.gym.utils.registration import discover_task_packages, execute_init_hooks

discover_task_packages()
execute_init_hooks()
parser = argparse.ArgumentParser()
add_env_launcher_args_to_parser(parser, require_gym_config=True)
args = parser.parse_args([
    "--gym-config", "/job/task.yaml", "--seed", "0", "--device", "cpu",  # Match brief seed and backend.
    "--headless", "--renderer", "no-render", "--disable-sensor", "--filter-dataset-saving",  # Match brief renderer!
])
cfg, merged, kwargs = build_env_cfg_from_args(args)
env = gym.make(merged["id"], cfg=cfg, **kwargs)
try:
    env.reset(seed=cfg.seed, options={"save_data": False})
    snapshots = []
    def on_seg(seg=None):
        sim = env.unwrapped.sim
        poses = {uid: sim.get_rigid_object(uid).get_local_pose()[0].cpu().tolist()
                 for uid in sim.get_rigid_object_uid_list()}
        snapshots.append(poses)
    on_seg()
    res = execute_demo_episode(env, on_segment_completed=on_seg)
    meta = env.unwrapped.get_demo_episode_metadata(0)
    print(json.dumps({
        "completed": res.completed, "all_success": res.all_success,
        "terminal_reason": res.terminal_reason,
        "segments": [{"name": s.get("name"), "success": s.get("success"),
                      "outcome": s.get("outcome_kind")} for s in meta.get("segments", [])],
        "snapshots": snapshots,
    }, indent=2))
finally:
    env.close()
```
