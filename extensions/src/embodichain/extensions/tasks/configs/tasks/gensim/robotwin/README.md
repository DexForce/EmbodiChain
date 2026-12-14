# RoboTwin tasks on GenSim scenes

50 tabletop manipulation tasks from the [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin)
benchmark, rebuilt as configuration-defined Task Programs. GenSim generated each scene from renders of the
benchmark scene and of its objects: meshes and their collision shapes come from Scene Engine, the articulated
objects (laptop, microwave, cabinet, switch) and the QR code board from Articraft, and some blocks are primitive cubes. No
benchmark model file is used; poses and sizes follow the benchmark scene. The robot is two ARX5 arms at the
benchmark's bench with a head camera and two wrist cameras.

Each task has one fixed scene (the first episode of the benchmark task) and one deployment:

```text
<task>/envs/default.yaml                 # physical scene; meshes resolve from the GenSimRoboTwinAssets dataset
<task>/task.dual_arx5.yaml               # runnable deployment
<task>/task_program/program.yaml         # task flow and validators
<task>/task_program/integration.yaml     # scene binding, affordances, skill options
<task>/task_program/evaluation.yaml      # optional measured rules
../../../components/embodiments/dual_arx5_robotwin.yaml
../../../components/execution_policies/dual_arx5_robotwin_*.yaml
```

Programs call atomic skills only (`pick`, `place`, `hand_over` and the registered `simulation.*` calls); motion is
planned at run time with TOPP-RA and has no collision model of the scene. Arms of two-arm tasks act one after
the other.

## Run

```bash
embodichain list-task --category gensim/robotwin
task=embodichain/extensions/tasks/configs/tasks/gensim/robotwin/place_shoe/task.dual_arx5.yaml

# Download the assets first, so that the next line prints only the folder of the grasp labels validated for
# these scenes (a first download writes its progress to standard output).
embodichain data download --name GenSimRoboTwinAssets
labels=$(python -c "from embodichain.data import get_data_path; print(get_data_path('GenSimRoboTwinAssets/grasp_labels'))")

python -m embodichain.lab.scripts.run_task --gym_config "$task" --grasp-labels "$labels" \
  --headless --max_episodes 1 --filter_dataset_saving
```

`GenSimRoboTwinAssets` (about 160 MB) holds the generated meshes, the room, the lighting and one grasp-label
file per sampled object and hand. The labels were produced with `embodichain affordance label-grasps`; label
files generated on another machine differ slightly, so the table below holds for the shipped ones. The command
that `embodichain show-task robotwin_<task>` prints has no `--grasp-labels` argument: add it as above for the
tasks whose catalog entry says that they sample grasps.

## Tasks

Control steps are at 25 Hz, from one run of the commands above on EmbodiChain `4542b867e` with DexSim 0.6.1rc1 and
the shipped labels. Every task passed on its first attempt, judged by the program's own segment validators. In
earlier repeated runs `put_object_cabinet` and `place_phone_stand` each failed a first attempt once, and
`handover_mic` once in three runs.

| Task | Goal | Calls | Control steps |
|---|---|---|---|
| `adjust_bottle` | Pick up a bottle lying on its side and hold it upright. | pick → move_held_object | 160 |
| `beat_block_hammer` | Grasp a hammer by its handle and bring its head down onto a cube. | pick → move_held_object | 142 |
| `blocks_ranking_rgb` | Arrange a red, a green and a blue cube in a row in that order. | pick → place → park → pick → place → park → pick → place → park | 551 |
| `blocks_ranking_size` | Arrange three cubes in a row from the largest to the smallest. | pick → place → park → pick → place → park → pick → place → park | 558 |
| `click_alarmclock` | Press the button on top of an alarm clock. | move_end_effector | 87 |
| `click_bell` | Press the top of a service bell. | move_end_effector | 73 |
| `dump_bin_bigbin` | Lift a small bin and tip its contents into a large bin beside the table. | pick → move_held_object → pour | 371 |
| `grab_roller` | Grasp a rolling pin with both arms, lift it, carry it a little farther away and set it down. | coordinated_transport | 102 |
| `handover_block` | Hand a block from one arm to the other and place it on a pad. | hand_over → park → park | 466 |
| `handover_mic` | Hand a microphone from one arm to the other. | pick → move_held_object → hand_over → move_held_object | 287 |
| `hanging_mug` | Move a mug to the middle of the table, then hang it on a rack with the other arm. | pick → place → park → pick → move_held_object → place_relative → move_end_effector | 507 |
| `lift_pot` | Lift a pot by its two handles with both arms, carry it a little farther away and set it down. | coordinated_transport → move_end_effector → move_end_effector | 148 |
| `move_can_pot` | Place a can on the table beside a pot. | pick → place | 192 |
| `move_pillbottle_pad` | Place a pill bottle upright on a pad. | pick → place | 166 |
| `move_playingcard_away` | Move a box of playing cards away from the middle of the table. | pick → place | 153 |
| `move_stapler_pad` | Place a stapler on a pad. | pick → place | 209 |
| `open_laptop` | Open a laptop lid by its front edge. | move_end_effector → move_end_effector → move_end_effector | 340 |
| `open_microwave` | Swing an ajar microwave door open with a finger behind its free edge. | move_end_effector | 311 |
| `pick_diverse_bottles` | Pick up two different bottles, one with each arm, and bring them toward the robot. | pick → move_held_object → pick → move_held_object | 243 |
| `pick_dual_bottles` | Pick up two bottles, one with each arm, and bring them toward the robot. | pick → move_held_object → move_held_object → pick → move_held_object → move_held_object | 291 |
| `place_a2b_left` | Place an object on the table to the left of another object. | pick → place | 214 |
| `place_a2b_right` | Place an object on the table to the right of another object. | pick → place | 176 |
| `place_bread_basket` | Put bread into a basket. | pick → place → park → pick → place | 459 |
| `place_bread_skillet` | Hold a skillet with one arm and place a piece of bread in it with the other. | pick → move_held_object → axis_align → place | 291 |
| `place_burger_fries` | Place a hamburger and a box of fries on a tray, one with each arm. | pick → place → park → axis_align → place | 469 |
| `place_can_basket` | Put a soda can into a basket. | pick → place → park | 352 |
| `place_cans_plasticbox` | Place two cans into a plastic box, one with each arm. | pick → place → park → pick → place → park | 366 |
| `place_container_plate` | Place a cup upright on a plate. | pick → place | 189 |
| `place_dual_shoes` | Put two shoes into a shoe box, one with each arm. | pick → place → park → pick → place | 628 |
| `place_empty_cup` | Place a cup upright on a coaster. | pick → place | 180 |
| `place_fan` | Place a small fan on a mat. | pick → place | 169 |
| `place_mouse_pad` | Place a computer mouse on a mat. | pick → place | 189 |
| `place_object_basket` | Put a toy into a basket with one arm, then lift the basket by its handle with the other. | axis_align → place → park → pick → move_held_object | 355 |
| `place_object_scale` | Place an object on the pan of a scale. | pick → place | 186 |
| `place_object_stand` | Place an object on top of a stand. | pick → place | 182 |
| `place_phone_stand` | Lean a phone on a phone stand. | pick → place | 202 |
| `place_shoe` | Place a shoe on a mat. | pick → place | 241 |
| `press_stapler` | Press down the top of a stapler. | move_end_effector | 89 |
| `put_bottles_dustbin` | Drop three bottles into a dustbin beside the table. | pick → place → park → pick → place → park → pick → move_held_object → hand_over → place | 988 |
| `put_object_cabinet` | Pull a cabinet drawer open with one arm and put an object into it with the other. | move_end_effector → park → pick → move_held_object → place → park | 467 |
| `rotate_qrcode` | Pick up a QR code board and set it down near the robot, facing it. | pick → place | 252 |
| `scan_object` | Hold a box with one arm and bring a scanner up to it with the other. | pick → move_held_object → pick → move_held_object | 197 |
| `shake_bottle` | Pick up a bottle and shake it up and down. | pick → move_held_object | 223 |
| `shake_bottle_horizontally` | Pick up a bottle, hold it horizontal and shake it from side to side. | pick → move_held_object | 219 |
| `stack_blocks_three` | Stack three cubes in the middle of the table. | pick → place → park → pick → place → park → pick → place → park | 562 |
| `stack_blocks_two` | Stack one cube on another in the middle of the table. | pick → place → park → pick → place → park | 480 |
| `stack_bowls_three` | Stack three bowls in the middle of the table. | pick → place → park → pick → place → park → pick → place → park | 650 |
| `stack_bowls_two` | Stack one bowl inside another in the middle of the table. | pick → place → pick → place | 363 |
| `stamp_seal` | Press a stamp onto a mat and leave it standing there. | pick → place | 186 |
| `turn_switch` | Press a rocker switch to flip it. | move_end_effector | 109 |

## Notes

- Every scene is fixed: object poses are not randomized.
- No call closes an empty hand, so tasks that work with a free hand set its finger opening in the deployment's
  embodiment `init_qpos` override. The press tasks (`click_alarmclock`, `click_bell`, `press_stapler`,
  `turn_switch`) press with the closed fingertips along a `simulation.move_end_effector` route. The bell, alarm
  clock and stapler are single rigid bodies and the evaluation layer measures distances, not contact, so their
  validator is a proximity check: both fingertips over the press point and at most 1.5 mm above their height at
  first contact. The switch validates its joint.
- `open_laptop` lifts the lid with its front edge between the nearly closed fingers, `open_microwave` swings the
  door with a finger behind its free edge, and `put_object_cabinet` pulls the drawer with a fingertip behind the
  handle bar. None closes the hand on the part: a configured integration cannot yet declare a door or handle grasp.
- `place_burger_fries`, `place_object_basket` and `place_bread_skillet` pick one of their two objects with
  `simulation.axis_align`, because one `pick` option set serves every pick of a program and the other object
  needs a fixed grasp.
- Four tasks differ from the benchmark task where main cannot express it:
  - `open_microwave` starts with the door ajar, because no grasp of its thin pull bar can be declared; the
    generated microwave body was a solid box, so a cooking cavity was cut into it procedurally;
  - `grab_roller` and `lift_pot` set the object down again and release it, because the registered two-arm call
    always releases;
  - `place_can_basket` puts the can into the basket and does not lift the basket afterwards.
- `object_upright` measures an object's local Z axis. Where the checked axis is another one, the final segment
  measures a fixed scene object in the manipulated object's own frame instead (`reference_frame: parent`):
  the table from the bottle in `adjust_bottle`, the stand from the phone in `place_phone_stand`, the table from
  the board in `rotate_qrcode`. With the position check beside it this bounds the tilt to about 7 degrees for the
  bottle, 8 for the phone and 15 for the board.
- `dump_bin_bigbin` and `put_bottles_dustbin` end with every ball or bottle resting on the bottom of the big bin.
- `handover_block` hands the block over in the air with one `hand_over` call that picks it up, exchanges it and
  places it, so the source hand keeps squeezing until the receiver holds the block. Its deployment starts both
  arms raised beside the block (embodiment `init_qpos` override): `hand_over` chooses each grasp from the direction
  of that hand's start position, and from the shared rest posture it chooses side grasps that close 12 to 15
  degrees off the block's faces and tilt the block.
- `handover_mic` is the least robust task: during `hand_over` the source hand stops squeezing, and the receiving
  grasp next to the microphone's head holds by friction only; one of three runs lost the microphone after the
  exchange.
- Each scene sets an emission light and an environment map. The environment currently loads the map after the
  emission light, which resets the emission to its default strength, so rendered images are darker than
  configured.
- Success is decided by each program's validators. They are not the RoboTwin benchmark's success checks.
