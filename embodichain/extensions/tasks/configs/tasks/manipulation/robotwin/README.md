# RoboTwin tasks on GenSim scenes

46 tabletop manipulation tasks from the [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin)
benchmark, rebuilt as configuration-defined Task Programs. GenSim generated each scene from renders of the
benchmark scene and of its objects: meshes and their collision shapes come from Scene Engine, the articulated
objects (laptop, cabinet, switch) and the QR code board from Articraft, and some blocks are primitive cubes. No
benchmark model file is used; poses and sizes follow the benchmark scene. The robot is two ARX5 arms at the
benchmark's bench with a head camera and two wrist cameras.

Each task has one fixed scene (the first episode of the benchmark task) and one deployment:

```text
<task>/envs/default.yaml                 # physical scene; meshes resolve from the GenSimRoboTwinAssets dataset
<task>/task.dual_arx5.yaml               # runnable deployment
<task>/task_program/program.yaml         # task flow and validators
<task>/task_program/integration.yaml     # scene binding, affordances, skill options
<task>/task_program/evaluation.yaml      # optional measured rules (press tasks)
../../../components/embodiments/dual_arx5_robotwin.yaml
../../../components/execution_policies/dual_arx5_robotwin_*.yaml
```

Programs call atomic skills only (`pick`, `place`, `hand_over` and the registered `simulation.*` calls); motion is
planned at run time with TOPP-RA and has no collision model of the scene. Arms of two-arm tasks act one after
the other.

## Run

```bash
embodichain list-task --category manipulation/robotwin
task=embodichain/extensions/tasks/configs/tasks/manipulation/robotwin/place_shoe/task.dual_arx5.yaml

# Download the assets and use the grasp labels validated for these scenes.
labels=$(python -c "from embodichain.data import get_data_path; print(get_data_path('GenSimRoboTwinAssets/grasp_labels'))")

python -m embodichain.lab.scripts.run_task --gym_config "$task" --grasp-labels "$labels" \
  --headless --max_episodes 1 --filter_dataset_saving
```

`GenSimRoboTwinAssets` (about 160 MB) holds the generated meshes, the room, the lighting and one grasp-label
file per sampled object and hand. The labels were produced with `embodichain affordance label-grasps`; label
files generated on another machine differ slightly, so the table below holds for the shipped ones.

## Tasks

Control steps are at 25 Hz. "Runs" counts first-attempt successes of the commands above in consecutive runs on
EmbodiChain `510941bb0` with DexSim 0.6.1rc1 and the shipped labels on one machine; success is the program's own
segment validators. One more run of every task on a second machine with the same labels gave the same step
counts within a few steps and passed on the first attempt for 45 tasks; `put_object_cabinet` failed its first
attempt once there and passed its four other runs.

| Task | Goal | Calls | Control steps | Runs |
|---|---|---|---|---|
| `adjust_bottle` | Pick up a bottle lying on its side and hold it upright. | pick → move_held_object | 160 | 3/3 |
| `beat_block_hammer` | Grasp a hammer by its handle and bring its head down onto a cube. | pick → move_held_object | 143–145 | 3/3 |
| `blocks_ranking_rgb` | Arrange a red, a green and a blue cube in a row in that order. | pick → place → park → pick → place → park → pick → place → park | 551 | 3/3 |
| `blocks_ranking_size` | Arrange three cubes in a row from the largest to the smallest. | pick → place → park → pick → place → park → pick → place → park | 558 | 3/3 |
| `click_alarmclock` | Press the button on top of an alarm clock. | move_end_effector | 87 | 3/3 |
| `click_bell` | Press the top of a service bell. | move_end_effector | 74 | 3/3 |
| `dump_bin_bigbin` | Lift a small bin and tip its contents into a large bin beside the table. | pick → move_held_object → pour | 301 | 3/3 |
| `handover_block` | Hand a block from one arm to the other and place it on a pad. | pick → move_held_object → hand_over → place | 425–426 | 3/3 |
| `handover_mic` | Hand a microphone from one arm to the other. | pick → move_held_object → hand_over → move_held_object | 304 | 3/3 |
| `hanging_mug` | Move a mug to the middle of the table, then hang it on a rack with the other arm. | pick → place → park → pick → move_held_object → place_relative → move_end_effector | 507 | 3/3 |
| `move_can_pot` | Place a can on the table beside a pot. | pick → place | 192 | 3/3 |
| `move_pillbottle_pad` | Place a pill bottle upright on a pad. | pick → place | 166 | 3/3 |
| `move_playingcard_away` | Move a box of playing cards away from the middle of the table. | pick → place | 153 | 3/3 |
| `move_stapler_pad` | Place a stapler on a pad. | pick → place | 209 | 3/3 |
| `open_laptop` | Open a laptop lid by its front edge. | move_end_effector | 272 | 3/3 |
| `pick_diverse_bottles` | Pick up two different bottles, one with each arm, and bring them toward the robot. | pick → move_held_object → pick → move_held_object | 243–244 | 3/3 |
| `pick_dual_bottles` | Pick up two bottles, one with each arm, and bring them toward the robot. | pick → move_held_object → move_held_object → pick → move_held_object → move_held_object | 290–291 | 3/3 |
| `place_a2b_left` | Place an object on the table to the left of another object. | pick → place | 214 | 3/3 |
| `place_a2b_right` | Place an object on the table to the right of another object. | pick → place | 175–176 | 3/3 |
| `place_bread_basket` | Put bread into a basket. | pick → place → park → pick → place | 459 | 3/3 |
| `place_bread_skillet` | Hold a skillet with one arm and place a piece of bread in it with the other. | pick → move_held_object → pick → place | 302 | 3/3 |
| `place_burger_fries` | Place a hamburger and a box of fries on a tray, one with each arm. | pick → place → park → axis_align → place | 469 | 3/3 |
| `place_cans_plasticbox` | Place two cans into a plastic box, one with each arm. | pick → place → park → pick → place → park | 366 | 3/3 |
| `place_container_plate` | Place a cup upright on a plate. | pick → place | 189 | 3/3 |
| `place_dual_shoes` | Put two shoes into a shoe box, one with each arm. | pick → place → park → pick → place | 627–630 | 3/3 |
| `place_empty_cup` | Place a cup upright on a coaster. | pick → place | 180 | 3/3 |
| `place_fan` | Place a small fan on a mat. | pick → place | 169 | 3/3 |
| `place_mouse_pad` | Place a computer mouse on a mat. | pick → place | 189 | 3/3 |
| `place_object_basket` | Put a toy into a basket with one arm, then lift the basket by its handle with the other. | axis_align → place → park → pick → move_held_object | 355 | 3/3 |
| `place_object_scale` | Place an object on the pan of a scale. | pick → place | 186 | 3/3 |
| `place_object_stand` | Place an object on top of a stand. | pick → place | 182 | 3/3 |
| `place_phone_stand` | Lean a phone on a phone stand. | pick → place | 202 | 3/3 |
| `place_shoe` | Place a shoe on a mat. | pick → place | 241 | 3/3 |
| `press_stapler` | Press down the top of a stapler. | move_end_effector | 86 | 3/3 |
| `put_bottles_dustbin` | Drop three bottles into a dustbin beside the table. | pick → place → park → pick → place → park → pick → move_held_object → hand_over → place | 953–961 | 3/3 |
| `put_object_cabinet` | Pull a cabinet drawer open with one arm and put an object into it with the other. | move_end_effector → park → pick → move_held_object → place → park | 467–470 | 3/3 |
| `rotate_qrcode` | Pick up a QR code board and set it down near the robot, facing it. | pick → place | 238 | 3/3 |
| `scan_object` | Hold a box with one arm and bring a scanner up to it with the other. | pick → move_held_object → pick → move_held_object | 197 | 3/3 |
| `shake_bottle` | Pick up a bottle and shake it up and down. | pick → move_held_object | 223 | 3/3 |
| `shake_bottle_horizontally` | Pick up a bottle, hold it horizontal and shake it from side to side. | pick → move_held_object | 219 | 3/3 |
| `stack_blocks_three` | Stack three cubes in the middle of the table. | pick → place → park → pick → place → park → pick → place → park | 562 | 3/3 |
| `stack_blocks_two` | Stack one cube on another in the middle of the table. | pick → place → park → pick → place → park | 480 | 3/3 |
| `stack_bowls_three` | Stack three bowls in the middle of the table. | pick → place → park → pick → place → park → pick → place → park | 650–651 | 3/3 |
| `stack_bowls_two` | Stack one bowl inside another in the middle of the table. | pick → place → pick → place | 363 | 3/3 |
| `stamp_seal` | Press a stamp onto a mat and leave it standing there. | pick → place | 186–187 | 3/3 |
| `turn_switch` | Press a rocker switch to flip it. | move_end_effector | 107 | 3/3 |

## Notes

- Every scene is fixed: object poses are not randomized.
- The press tasks (`click_alarmclock`, `click_bell`, `press_stapler`, `turn_switch`) press with one fingertip of
  the open hand along a `simulation.move_end_effector` route. The bell, alarm clock and stapler are single rigid
  bodies, so their validator measures the fingertip on the pressed part; the switch validates its joint.
- `open_laptop` raises the lid with the open hand under its front edge, and `put_object_cabinet` pulls the drawer
  with a fingertip behind the handle bar. Neither closes the hand on the part: a configured integration cannot
  yet declare a door or handle grasp.
- `place_burger_fries` and `place_object_basket` pick one of their two objects with `simulation.axis_align`,
  because one `pick` option set serves every pick of a program and the other object needs a fixed grasp.
- Each scene sets an emission light and an environment map. The environment currently loads the map after the
  emission light, which resets the emission to its default strength, so rendered images are darker than
  configured.
- Success is decided by each program's validators. They are not the RoboTwin benchmark's success checks; for
  example the benchmark requires a closed gripper for the bell and the alarm clock.
- Not included yet: `open_microwave` (no grasp of its thin pull bar can be declared), `grab_roller` and
  `lift_pot` (no registered call keeps a two-arm hold at the end of a program) and `place_can_basket` (needs
  different pick options for two objects of one program).
