# Isaac Lab task ports

Eighteen Isaac Lab tasks rebuilt on the differentiable MuJoCo backend of this
example, each with configs for five methods: PPO, APG, SHAC, CG-SHAC
(`cuda_graph_shac`) and SuperMimic. Success is counted over 256 held-out worlds
(evaluation seed 777).

Every command below runs from a fresh, empty output directory with the
repository root on `PYTHONPATH` (or with `out=<directory>` set). A config copied
to `examples/learning/diff_mujoco_rl/configs/...` under that directory takes
precedence over the one in the tree. Creating the files `STOP` or `EVAL` in the
output directory stops a run or forces an evaluation where the script supports it.

| # | Task | Config directory | Train (`python -m examples.learning.diff_mujoco_rl.<…>`) | SuperMimic |
|---|---|---|---|---|
| 1 | Cartpole | `lab_cartpole` | `train_lab cartpole <method>` | `train_lab_supermimic cartpole 0` |
| 2 | Inverted pendulum | `lab_pendulum` | `train_lab pendulum <method>` | `train_lab_supermimic pendulum 0` |
| 3 | Ant | `lab_ant` | `train_lab ant <method>` | `train_lab_supermimic ant 0` |
| 4 | Humanoid | `lab_humanoid` | `train_lab humanoid <method>` | `train_lab_supermimic humanoid 0` |
| 5 | ARL drone hover | `lab_arl` | `train_lab arl <method>` | `train_lab_supermimic arl 0` |
| 6 | Cartpole from camera | `lab_cartpole_camera` | `train_lab cartpole_camera <method>` | `train_lab_supermimic cartpole_camera 0` |
| 7 | ARL drone navigation | `lab_arl_nav` | `train_lab arl_nav <method>` | `train_lab_supermimic arl_nav 0` |
| 8 | Cartpole showcase | `lab_cartpole_showcase` | `train_lab cartpole_showcase <method>` | `train_lab_supermimic cartpole_showcase 0` |
| 9 | Franka drawer | `lab_franka` | `train_lab franka <method>` | `train_lab_supermimic franka 0` |
| 10 | OpenArm drawer | `lab_openarm` | `train_lab openarm <method>` | `train_lab_supermimic openarm 0` |
| 11 | SO-101 keyboard | `lab_keyboard_approx` | `train_port_keys4 keyboard_approx <method>` | `train_port_keys4 keyboard_approx supermimic` |
| 12 | Allegro cube reorientation | `lab_allegro_approx` | `train_allegro allegro_approx <ppo_official\|apg\|shac\|cg_shac>` | `train_allegro_supermimic` |
| 13 | Shadow hand reorientation | `lab_shadow_approx` | `train_port shadow_approx <method>` | `train_port shadow_approx supermimic` |
| 14 | Shadow hand from camera | `lab_shadow_camera_approx` | `train_port shadow_camera_approx <method>` | `train_port shadow_camera_approx supermimic` |
| 15 | Shadow hand handover | `lab_handover_approx` | `train_port handover_approx <method>` | `train_port handover_approx supermimic` |
| 16 | Kuka-Allegro lift | `lab_kuka_lift_approx` | `train_kuka kuka_lift_approx <method>` | `train_kuka_supermimic kuka_lift_approx` |
| 17 | Kuka-Allegro reorientation | `lab_kuka_reorient_approx` | `train_kuka kuka_reorient_approx <method>` | `train_kuka_supermimic kuka_reorient_approx` |
| 18 | Kuka-Allegro from camera | `lab_kuka_lift_camera`, `lab_kuka_reorient_camera` | `train_kuka_camera kuka_<lift\|reorient>_approx <method>` | `train_kuka_camera_supermimic kuka_<lift\|reorient>_approx` |

`<method>` is `ppo`, `apg`, `shac` or `cg_shac`.

## Evaluating a checkpoint

| Tasks | Command |
|---|---|
| 1–10 | `python -m examples.learning.diff_mujoco_rl.evaluate_lab <config> <checkpoint> <output dir>` |
| 12, 16–18 | `python -m examples.learning.diff_mujoco_rl.evaluate_dex <config> <checkpoint> <output dir>` |
| 13–15 | `python -m examples.learning.diff_mujoco_rl.port_eval <task> <method> <checkpoint> <output dir>` |
| 11 | `python -m examples.learning.diff_mujoco_rl.port_eval_keys3 keyboard_approx <method> <checkpoint> <output dir>` |

The training scripts evaluate every checkpoint they write with the same evaluators.

## Environment switches

| Variable | Default | Meaning |
|---|---|---|
| `LAB_ORIGINAL_REWARD` | `0` | `0` trains on the smoothed reward, `1` on the reward as written in Isaac Lab. |
| `LAB_DRAWER_REWARD` | `hold` | Drawer reward version. The current drawer configs were trained with `clamp`. |
| `LAB_DRAWER_EFFORT`, `LAB_DRAWER_MARGIN`, `LAB_DRAWER_BETWEEN`, `LAB_DRAWER_BINARY`, `LAB_DRAWER_LIMITS`, `LAB_DRAWER_RANGE`, `LAB_DRAWER_POSTURE`, `LAB_DRAWER_FUNNEL`, `LAB_DRAWER_SEAT_BOTH` | off | Optional drawer reward and action terms, used by the OpenArm drawer. |
| `LAB_OPENARM_MODEL` | `lab_openarm.xml` | OpenArm model file. `lab_openarm_hard_friction.xml` stiffens frictional contact. |
| `LAB_ALLEGRO_ADJOINT_SLOTS` | `0` | Gradient contact slots per world for Allegro CG-SHAC (64 in the recorded run). |
| `LAB_SHADOW_ASSET` | unset | Path of a local `shadow_pen.xml`; otherwise the `ShadowHandPen` asset is resolved through `embodichain.data`. |
| `LAB_DEX_RANDOMIZED`, `LAB_DEX_CONTACT`, `LAB_DEX_GRAVCOMP` | off | Optional settings of the dexterous-hand tasks (Isaac Lab's randomized preset, upstream contact settings, gravity compensation of the robot links). |
| `SM_ENVS` | config value | Training worlds of `train_lab_supermimic`. The recorded cartpole run used 256. |
| `RESUME` | unset | Checkpoint for `train_lab` to continue from. |

The OpenArm drawer run that opens the drawer with both finger pads on the handle (pure APG, `seed: 1` in `configs/lab_openarm/apg.yaml`) was trained and evaluated with `LAB_OPENARM_MODEL=lab_openarm_hard_friction.xml LAB_DRAWER_REWARD=clamp LAB_DRAWER_EFFORT=0.5 LAB_DRAWER_MARGIN=0.8 LAB_DRAWER_BETWEEN=2 LAB_DRAWER_FUNNEL=1 LAB_DRAWER_SEAT_BOTH=1`. `LAB_DRAWER_FUNNEL` moves the point the reach term aims at out in front of the handle in proportion to the height error, so the hand lines up with the bar before it goes in. `LAB_DRAWER_SEAT_BOTH` pays the seat term only once the bar is between the two finger faces.

## Files

- `tasks/lab_*.py` and the private modules next to them hold the tasks; `tasks/models/` holds the models.
- Tasks 11 and 13–15 register their environments in `port_eval.register`; task 18 in `tasks/_kuka_camera_policy.install`; the others in `_registry.py`.
- `tasks/_lab_dex_grad.py` is the gradient environment of the Shadow, keyboard and Kuka tasks; `tasks/_lab_allegro_dex_grad.py` is the Allegro one, which adds a contact-slot limit and graph replay.

## Isaac Lab sources

Paths are relative to `source/isaaclab_tasks/isaaclab_tasks/` at Isaac Lab v3.0.0.

| # | Task | Isaac Lab source |
|---|---|---|
| 1 | Cartpole | [`core/cartpole`](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/core/cartpole) |
| 2 | Inverted pendulum | [`core/pendulum`](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/core/pendulum) |
| 3 | Ant | [`core/locomotion/ant`](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/core/locomotion/ant) |
| 4 | Humanoid | [`core/locomotion/humanoid`](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/core/locomotion/humanoid) |
| 5 | ARL drone hover | [`contrib/drone_arl/track_position_state_based`](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/contrib/drone_arl/track_position_state_based) |
| 6 | Cartpole from camera | [`core/cartpole/cartpole_direct_camera_env.py`](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/core/cartpole/cartpole_direct_camera_env.py) |
| 7 | ARL drone navigation | [`contrib/drone_arl/navigation`](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/contrib/drone_arl/navigation) |
| 8 | Cartpole showcase | [`contrib/cartpole_showcase/cartpole`](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/contrib/cartpole_showcase/cartpole) |
| 9 | Franka drawer | [`core/cabinet/config/franka`](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/core/cabinet/config/franka) |
| 10 | OpenArm drawer | [`contrib/cabinet/config/openarm`](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/contrib/cabinet/config/openarm) |
| 11 | SO-101 keyboard | [`contrib/keyboard`](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/contrib/keyboard) |
| 12 | Allegro cube reorientation | [`core/reorient/config/allegro_hand`](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/core/reorient/config/allegro_hand) |
| 13 | Shadow hand reorientation | [`core/reorient/config/shadow_hand`](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/core/reorient/config/shadow_hand) |
| 14 | Shadow hand from camera | [`core/reorient/config/shadow_hand/shadow_hand_direct_camera_env.py`](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/core/reorient/config/shadow_hand/shadow_hand_direct_camera_env.py) |
| 15 | Shadow hand handover | [`core/handover`](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/core/handover) |
| 16 | Kuka-Allegro lift | [`core/lift/config/kuka_allegro`](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/core/lift/config/kuka_allegro) |
| 17 | Kuka-Allegro reorientation | [`core/lift/config/kuka_allegro`](https://github.com/isaac-sim/IsaacLab/tree/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/core/lift/config/kuka_allegro) |
| 18 | Kuka-Allegro from camera | [`core/lift/config/kuka_allegro/kuka_allegro_camera_env_cfg.py`](https://github.com/isaac-sim/IsaacLab/blob/v3.0.0/source/isaaclab_tasks/isaaclab_tasks/core/lift/config/kuka_allegro/kuka_allegro_camera_env_cfg.py) |

Tasks 11–18 use approximations of the Isaac Lab physics (primitive or convex collision shapes, no joint dry friction); their environment ids and config directories carry `approx` for that reason. Tasks 1–5 and the OpenArm drawer also exist as standard `DifferentiableEnv` tasks under `extensions/src/embodichain/extensions/tasks/`.

## Engine build

This directory sets up the solver through `dexsim.engine.newton_physics` directly, as the rest of this example does, instead of through `DifferentiableEnv`. It was developed and checked against one DexSim 0.7.0 development build. On that build, with the `embodichain` package of this branch, saved checkpoints reproduce their recorded evaluation (for example cartpole PPO 256/256) and each training entry point runs.

On the newer DexSim build that the standard `DifferentiableEnv` tasks were trained on, this setup is not valid for 255 or more parallel worlds: the batched model the solver steps with ends up with wrong joint ranges, and the same cartpole checkpoint scores 77/256. With 128 worlds the two builds agree. The standard tasks are not affected. Until these tasks are moved onto `DifferentiableEnv`, results from this directory are only meaningful on the build they were recorded with.

## Models and licenses

| File | Derived from | License file |
|---|---|---|
| `lab_cartpole.xml`, `lab_pendulum.xml`, `lab_ant.xml`, `lab_humanoid.xml` | IsaacGymEnvs assets, with dimensions of the Isaac Lab double pendulum for `lab_pendulum.xml` | `IsaacGymEnvs_LICENSE`, `IsaacLab_LICENSE` |
| `lab_arl.xml` | inertial data of the NTNU ARL Robot 1 | `ARL_LICENSE` |
| `lab_franka.xml` | MuJoCo Menagerie Panda and the IsaacGymEnvs Sektion cabinet | `Panda_LICENSE`, `IsaacGymEnvs_LICENSE` |
| `lab_openarm.xml`, `lab_openarm_hard_friction.xml` | OpenArm unimanual model and the Sektion cabinet, with primitive collision shapes | `OpenArm_LICENSE`, `IsaacGymEnvs_LICENSE` |
| `lab_so101.xml`, `lab_keyboard.npz` | SO-101 model parameters and the key layout of the Isaac Lab keyboard task | `SO101_LICENSE`, `IsaacLab_v3_LICENSE` |
| `dexterity/allegro.xml` | the Allegro hand model used by Isaac Lab, with convex collision meshes | `AllegroHand_LICENSE` |
| `dexterity/kuka_*_approx.xml`, `dexterity/objects.csv` | the KUKA iiwa and Allegro hand models used by Isaac Lab, one file per object shape of the lift task | `KukaIiwa_LICENSE`, `AllegroHand_LICENSE` |

The Shadow hand model is not stored here; tasks 13–15 build it from the `ShadowHandPen` asset of `embodichain.data` or from `LAB_SHADOW_ASSET`.
