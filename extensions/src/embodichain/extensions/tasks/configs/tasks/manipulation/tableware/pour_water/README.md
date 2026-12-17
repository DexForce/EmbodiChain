# Pour Water

The default deployment is Franka cup-to-bowl (`franka_fluid`). The former
`pour_cup` catalog key selects that deployment. CobotMagic uses a bottle
and a tapered cup. Both fluid deployments require at least 50 mL in the
receiver at the final physical observation. The four rigid bottle
deployments retain their rigid-motion criteria and original Gym IDs.

`task.cobotmagic.yaml` runs the existing right-arm pick, tilt and return Task
Program. The scene uses a RoboCasa open-neck bottle and red cup, a wood tabletop
with a Poly Haven material, and fixed area lights. Materials survive resets and
illumination stays constant throughout an episode.

The program has an overall task instruction and four annotated segments:
pick the bottle, move it above the cup, pour, and return it to the table.

The program commands `right_arm` and `right_eef`, while the environment retains
its full dual-arm action layout. The bridge preserves issued joint-position
targets for uncommanded joints on active rows, so the idle left arm does not
repeatedly accept gravity deflection as a new target. Explicit safe stops and
inactive rows still hold their measured positions.

## Measured CobotMagic fluid qualification

Use `task.cobotmagic.fluid.yaml` (Gym ID `PourWater-CobotMagic-Fluid-v1`) for Newton fluid simulation. The original `task.cobotmagic.yaml` (`PourWater-v1`) uses Default physics for bottle motion and return, with no liquid.

The current CobotMagic scene fills the bottle using its inner profile and
advances the fluid every 0.833 ms. DFSPH starts each step without cached
pressure multipliers to prevent the upright fill from jetting through the neck.
A single-arena seed-0 run on DexSim 0.6.1rc1 and an RTX 5090 with NoRender
measured zero particles outside the bottle envelope at one second and
64.93 mL in the cup after the bottle returned. Moving the liquid out of the
receiver changed final success to false. The
[containment report](validation/cobotmagic.fluid.json) records the measurement
and the earlier warm-start comparisons.

The historical trials below used DexSim 0.6.0 on the same GPU, 100 Hz
controls, 1.5 mm particles, the earlier fill and a 2.5 ms fluid step.
Each completed all four motion segments.

| Aim relative to nominal | Tilt dwell | Final received volume | Episode accepted |
| --- | --- | --- | --- |
| Nominal | 8 s | 58.67 mL | Yes |
| Nominal | 4 s | 48.92 mL | No |
| X offset −120 mm | 4 s | 0.00 mL | No |

To reproduce those historical trials, use the scene from commit `e296c3a01`
and set the pour option `dwell_duration`
to 4. For the miss, subtract 0.12 m from the X component of the
`cup_pour_pose` lowerer's receiver-relative position. Keep the final volume
rule, cup, and bottle return targets fixed. The paired runs isolate the aim
change. These are individual trials.

## Run locally

The first command launches the original CobotMagic rigid-body demonstration
on Default physics. The second launches the Newton fluid deployment and
checks the volume received by the cup.

```bash
python -m embodichain run-task \
  --gym_config embodichain/extensions/tasks/configs/tasks/manipulation/tableware/pour_water/task.cobotmagic.yaml \
  --physics default

python -m embodichain run-task \
  --gym_config embodichain/extensions/tasks/configs/tasks/manipulation/tableware/pour_water/task.cobotmagic.fluid.yaml \
  --physics newton
```

The registered `PourWaterAssets` bundle downloads and extracts automatically
when the task first resolves its models. To fetch it ahead of time:

```bash
python -m embodichain data download --name PourWaterAssets
```

To rebuild the adapted assets from their pinned upstream sources instead:

```bash
python scripts/tools/prepare_pour_water_assets.py \
  --archive outputs/pour_water/PourWaterAssets.zip
```

The preparation script needs the existing `numpy`, `open3d`, `trimesh` and Pillow
dependencies. It selectively downloads two objects from a pinned RoboCasa
archive, verifies ZIP CRCs and texture checksums, simplifies dense solid-colour
bottle parts, removes the bottle's removable flip-cap assembly for pouring, and
embeds materials into GLB files. It writes
`${EMBODICHAIN_DATA_ROOT:-~/.cache/embodichain_data}/PourWaterAssets/` so the
ordinary asset resolver finds the task's `PourWaterAssets/*.glb` paths.
`--output-dir` can build elsewhere; copy the resulting `PourWaterAssets`
directory into the chosen data root before launching.

The bottle retains the previous local Z bounds and grasp frame. The cup retains
its height with a 62 mm outer diameter. Both start just above the table's 875 mm
support height, avoiding deep initial interpenetration.
Both CobotMagic deployments use Z-axis cylinders for the table and axial
cylinder sections for rigid bottle and cup contacts. This keeps the support
surface and grasp geometry consistent with or without rendering the GLB
visuals. The cup has a mass of 30 g. Reset waits for both objects to settle.

Only the fluid deployment uses separate watertight shells for water contacts.
The bottle shell and cup shell use closed outer and inner surfaces joined at the lip and base, with an open cavity. Profiles are in metres in the container frame. The bottle includes a narrow neck. The CobotMagic shell inertias are calculated about their centres of mass. The cup observation uses a conservative axial profile inside the wall and excludes the space above its rim.

## Sources and redistribution

- Bottle and cup: [RoboCasa assets](https://huggingface.co/datasets/robocasa/robocasa-assets),
  revision `1b92c3d02ca4354984fec961357db0bff7b32166`, objects
  `water_bottle/water_bottle_6` and `cup/cup_4`, CC BY 4.0.
- Table texture: [Wood Table 001](https://polyhaven.com/a/wood_table_001),
  Dimitrios Savva and Rico Cilliers, CC0 1.0. Table geometry: DexForce, Apache-2.0.

The ZIP contains the GLBs, original selected sources, license texts,
`ATTRIBUTION.md` and a SHA-256 manifest. Explicit directory entries support
Open3D extraction of nested source files. `PourWaterAssets` is registered in
`embodichain/data/assets/obj_assets.py`, targeting
`obj_assets/PourWaterAssets.zip` in `DexForceAI/embodichain_data`, with MD5
`7267053763ed8e1b84f3da3e49d39f01`. The configured hosting prefix is tried first,
with the official Hugging Face Hub as a fallback while mirrors synchronize.
The [published archive](https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/main/obj_assets/PourWaterAssets.zip)
was uploaded in revision `48317bd8733182f36d306cc2a7a60ae5e47ed2c9`. A fresh
cache downloaded that revision through the production resolver and Open3D
extractor, verified the complete archive SHA-256 and all 20 manifest files,
and confirmed that the three GLBs match the locally qualified models.
The default mirror-based registry path passed the same empty-cache download,
extraction and checksum checks.
The preparation script itself does not publish anything.

The CobotMagic program declares four segment contracts. A measured lift
supports the pick; the held relation remains symbolic. Transport acceptance
and the incoming pour condition use the same cup-relative target as the
planner. The pour segment reports motion completion. Final acceptance counts simulated water particles in the cup-local inner profile after the bottle returns. Water above the rim or outside the wall contributes zero. The return contract retains the bottle and
cup position validators and both settling policies. Physical attachment and
release evidence are also reported as unavailable by this deployment.

From the repository root, inspect the fluid deployment's strict segment contracts.

```bash
PYTHONPATH=. python .agents/skills/add-task-program/scripts/inspect_deployment.py --strict-contracts \
  embodichain/extensions/tasks/configs/tasks/manipulation/tableware/pour_water/task.cobotmagic.fluid.yaml
```

The final `water_received` rule is defined in
[evaluation.fluid.yaml](task_program/evaluation.fluid.yaml).

Segment reports and dataset fragments retain the episode and stage instructions,
resolved evidence and acceptance.

## Tianji Marvin deployment

`task.tianji_marvin.yaml` selects `env.tianji_marvin.yaml` and
`task_program/program.tianji_marvin.yaml`. This 750 mm tabletop variant lowers
the table, bottle, cup and all absolute task targets by 125 mm from the
CobotMagic scene, giving the compact ready pose elbow clearance. Marvin retains its rigid bottle-motion program at 100 Hz with a 60-degree tilt. CobotMagic uses its separate 875 mm tabletop and fluid trajectory.
Both arms inherit the shared compact ready pose. The right arm carries the
bottle while the left arm retains its initial target. The deployment selects
the reusable Marvin embodiment, a calibrated
object-to-TCP grasp, and the dual-arm variant of the slow projected policy
with a 160-sample lower bound. Native velocity/acceleration timing is retained,
and the environment allows 3200 steps (32 s) for the complete program. The robot's base placement adapts it to the existing scene.

```bash
python -m embodichain run-task \
  --gym-config embodichain/extensions/tasks/configs/tasks/manipulation/tableware/pour_water/task.tianji_marvin.yaml \
  --headless --viser --renderer hybrid --seed 0 --max_episodes 1 --filter-dataset-saving
```

Use `--no-headless` without `--viser` for the native window. Sensor-enabled
runs expose the robot preset's `cam_left_wrist` and `cam_right_wrist`, each
providing 640×360 RGB and aligned ideal depth. Their D405-equivalent nominal
optics and mesh-estimated mounts are simulation defaults, not hardware
calibration. Use `--disable-sensor` to skip acquisition; the command above
disables dataset saving independently. Acceptance retains the existing
10 mm pre-pour bottle checkpoint, 50 mm bottle return tolerance and 2 mm cup
position tolerance. Independent qualification also measures lift, tilt,
grasp drift, upright return, idle-arm movement and bottle/cup clearance;
projected program completion alone does not establish those physical results.

The CobotMagic drive/load measurements below qualify that deployment only.

## Grasp and pouring clearance

The deployment selects the standard `cobotmagic` embodiment. Both grippers use
the calibrated 40 N coupled drive budget from `CobotMagicCfg`; this task does
not duplicate the robot/sensor component or override its force settings.
Gripper stiffness/damping stay at `2000`/`70`. Position targets now update
at 100 Hz, matching the physics cadence instead of holding each target for four
substeps. The policy uses 480 samples to retain a 4.8 s arm-motion duration;
closing, opening and settling counts scale with that cadence. This reduces
acceleration impulses while preserving the 14-dimensional position-action schema
and leaving robot mass, inertia and gravity unchanged.

Force references must be kept separate. The [manufacturer's Cobot Magic page](https://www.agilex.ai/page/690aef2d5e78cfa260412cb5?mi=2&rn=COBOT+MAGIC)
describes two product generations and a custom gripper. AgileX's
[PiPER quick-start manual, page 12](https://static.generation-robots.com/media/agilex-piper-user-manual.pdf#page=12)
specifies 40 N rated and 50 N maximum clamping force for the optional 70 mm
gripper. The [official simulation URDF](https://github.com/agilexrobotics/mobile_aloha_sim/blob/f799ae0192c0c2bbd502ec4d9bbec8c2633acd1a/aloha_new_description/urdf/aloha_new.urdf#L648-L654)
authors `effort="10"` for the prismatic gripper joints, as does the local V100
asset, whose total opening is 100 mm. These are different specifications;
neither a product force rating nor a firmware command value directly identifies
the correct coupled-drive cap for this model. The 40 N default is a simulation
calibration with reserve below the earlier 50 N trial cap. The 10 N configuration
passed 8/9 load/seed trials, with 13 mm slip in one 250 g case. A 20 N candidate
passed the batched trials but slipped in a camera-enabled single-environment
run; both modes must pass qualification. This is not a real-device rating.

For the CobotMagic fluid deployment, the calibrated pre-pour bottle origin is
40 mm forward in X, 85 mm back in Y and 80 mm above the cup origin. The
105-degree commanded tilt and 8-second dwell allow the narrow neck to discharge.
The horizontal offset accounts for travel between the outlet and cup opening.

The program first picks and positions the bottle, then checks its actual pose
within 10 mm of the pre-pour target before executing the pour segment.
A missed grasp stops the episode at that checkpoint. Final validators require
the bottle to return and the cup to remain within 2 mm of its rest target.
The placement release target is 7 mm above the final rest target, leaving
clearance while the hand opens; the bottle then settles naturally onto the table.
These checkpoints supplement projected effects; they are not continuous grasp
verification during every call.

## Historical rigid-motion validation

The CobotMagic segment contracts ran on DexSim 0.6.0rc1 Default physics
with CPU Hybrid and sensors disabled. Seed 0 accepted all four stages in
2937 control steps. The bottle reached 59.89 degrees of tilt and the saved
trajectory retained the four contract reports. The liquid-transfer outcome
was unavailable. In a separate controlled run, shifting the bottle 150 mm
after the transport segment triggered the measured pour prerequisite and
rejected the episode before any pour command.

The corrected deployment was qualified locally on an RTX 5090 using the Default
physics backend, seeds 0, 1 and 2, and bottle masses 10 g, 100 g and 250 g.
All nine combinations completed four calls in two combined segments in 2108
control steps (21.08 s). Those runs preceded the four-segment dataset annotations;
the call order, placement targets and validation checkpoints are retained.
Focused tests include asset conversion, packaged resources,
grasp/collision metrics, calibrated mouth alignment and component isolation:

```bash
python -m pytest -q tests/scripts/tools/test_prepare_pour_water_assets.py \
  tests/test_task_program_package_data.py \
  tests/benchmark/test_cobotmagic_drives.py \
  tests/gym/envs/task_program/test_configured_integration.py

python .agents/skills/add-task-program/scripts/inspect_deployment.py \
  embodichain/extensions/tasks/configs/tasks/manipulation/tableware/pour_water/task.cobotmagic.yaml
```

The idle-arm regression is covered by
`test_pour_water_commands_preserve_idle_left_arm_targets` in
`tests/gym/envs/task_program/test_configured_integration.py`, using the production
config and the full 14-joint controller layout. Left-arm TCP displacement stayed
below 0.22 mm over all nine trajectories with the per-axis PD defaults.

## Drive and load verification

CobotMagic retains the asset URDF's `100 Nm` arm effort cap. Arm speed uses
the lower of the asset limit and the
[standard PiPER manual reference](https://static.generation-robots.com/media/agilex-piper-user-manual.pdf#page=11); this reference
does not establish the V100 variant's hardware rating. Per-axis force-drive PD
gains decrease toward the wrist:

| Joint | Stiffness (Nm/rad) | Damping (Nm s/rad) | Speed cap (rad/s) |
| --- | --- | --- | --- |
| J1 | 30000 | 600 | 3.141593 |
| J2 | 30000 | 600 | 3.403392 |
| J3 | 20000 | 400 | 3.141593 |
| J4 | 12000 | 240 | 3.926991 |
| J5 | 8000 | 160 | 3.926991 |
| J6 | 4000 | 80 | 3.000000 |

Both arms use these defaults. The coupled gripper retains its calibrated
`40 N` budget and `2000`/`70` gains, with speed capped at `0.25 m/s`.
PD gains and gripper speed are qualified simulation settings, not measured
device parameters. These defaults belong to `CobotMagicCfg`, so the deployment
does not need a separate robot component.

```bash
python -m scripts.benchmark.robotics.cobotmagic_drives \
  --output-dir outputs/benchmarks/cobotmagic_drives

python -m scripts.benchmark.robotics.cobotmagic_drives \
  --task-config embodichain/extensions/tasks/configs/tasks/manipulation/tableware/pour_water/task.cobotmagic.yaml \
  --bottle-masses 0.01 0.1 0.25 --seeds 0 1 2 \
  --renderer hybrid \
  --output-dir outputs/benchmarks/pour_water_per_joint_pd
```

The joint protocol compares configured defaults with pinned legacy and
experimental gains, using gravity holds, six per-joint steps and sinusoidal
tracking at 100 Hz physics and 25 Hz commands. It writes raw traces, an inertia
audit and one report with three benchmark tables.

Task qualification pins Hybrid to match camera-enabled runs, rather than
letting a camera-disabled launch select a different renderer automatically.
The task protocol uses the deployment's 100 Hz control cadence, scales bottle
mass and inertia together, and samples every physics substep. Alongside
projected program acceptance it requires measured
lift of at least 80 mm, tilt of at least 45 degrees, return error below 50 mm,
final tilt below 10 degrees, idle-arm movement below 1 mm and actuator speeds
within 5% of their limits. From lift until release it also requires bottle pose
drift relative to the gripper below 3 mm / 3 degrees, conservative bottle/cup
clearance above 10 mm, zero cup contacts against the robot or bottle, cup motion
below 2 mm and zero dropped contact records. Collision geometry is enclosed by
a bottle capsule and cup sphere; their separation is a conservative lower bound.
`physical_checks.json` contains the independent checks; `resolved_drives.json`
records effective native properties. Speed checks read those native caps in
the final independent-actuator order, including configuration overrides, rather
than assuming the earlier `5`/`3`/`1` limits. The protocol does not measure transferred
water or actual actuator torque.

The raw traces and report retain per-trial drift, tilt, return error and
conservative bottle/cup clearance; a camera-enabled 250 g recording is checked
using the same criteria as the batched load/seed trials.
The speed-only change with uniform `70000`/`1000` arm gains passed all nine
trials. The final per-axis PD defaults also passed all nine trials: grasp drift
stayed below 1.65 mm / 1.29 degrees, conservative bottle/cup clearance stayed
above 26.05 mm, return error stayed below 7.32 mm, and cup contacts were zero.
Idle-arm displacement increased from 0.097 mm to 0.217 mm, within the 1 mm
qualification threshold. The two stages are recorded separately under
`outputs/benchmarks/pour_water_velocity_caps` and
`outputs/benchmarks/pour_water_per_joint_pd`.
An isolated-branch recheck after batching the bridge's retained targets passed
all nine combinations again, with 1.63 mm / 1.29 degrees maximum grasp drift,
26.05 mm minimum conservative clearance and zero cup contacts. Its evidence is
under `outputs/pr/pour_water/live_task`.

Independent gravity-hold, per-joint step and sinusoidal tests passed 9/9 with
both gain sets. With the final defaults, extended-arm TCP error was 0.522 mm
and sinusoidal worst-axis RMSE was 0.183 degrees (previously 0.315 mm and
0.130 degrees); both remain within the protocol's thresholds. The estimated
peak PD demand during sinusoidal tracking fell from 74.74 to 22.93 Nm; this
diagnostic is not measured actuator torque. Raw results are under
`outputs/benchmarks/cobotmagic_velocity_uniform_pd` and
`outputs/benchmarks/cobotmagic_per_joint_pd`.
The separate camera-enabled 250 g run also passed, with grasp drift below
0.42 mm / 0.35 degrees, conservative bottle/cup clearance above 26.06 mm,
zero cup contacts and 0.217 mm idle-arm displacement. Its full 21.12 s video
and measured checks are saved under `outputs/pour_water/per_joint_pd_video`.

Fault injection with a 1 N right-gripper budget stops with
`segment_validation_failed` before `simulation.pour`; the cup is untouched.
The force budget is calibrated for these simulated checks and is not a measured
real-device payload rating.

The legacy rigid environments select the Hybrid renderer. The CobotMagic fluid environment selects FastRT. The GLB files
use the glTF Y-up root frame, which the native loader converts to simulation
Z-up. In the current DexSim runtime, the NoRender mesh path does not apply that
conversion. Disabling sensor acquisition therefore retains Hybrid; explicitly
forcing NoRender was outside that earlier rigid-body validation. The current
CobotMagic rigid deployment has a separate NoRender regression. It uses an
80 mm pre-grasp distance to leave time for returning the bottle within the
3,200-step episode.

## Grasp retention and UR5 deployment

Held-object transport and pouring retain the binding's configured `grasp`
command through rotation, dwell and return. A contact-blocked measured finger
position is not a substitute for the closing target: it can remove the force
needed to hold the bottle as gravity changes direction. The bottle is released
only in the Place action.

`task.dual_ur5_dh_pgi_140_80.yaml` uses the same low table and program, with
the deployment integration overrides owning its PGI-specific bottle grasp.
It shares `integration.dual_arm.yaml`; the explicit grasp matrix and
integration identity remain selected by `task.dual_ur5_dh_pgi_140_80.yaml`. The deeper
grip places the bottle between the pads instead of at their tips. This is a
simulation calibration, not a factory grasp specification.

The physical regression in `tests/gym/envs/task_program/test_pour_water_sim.py`
checks the measured bottle path during pouring: at least 45 degrees of actual
tilt, no more than 20 mm displacement from the pour center, and all four
program segments including the existing bottle/cup return validators.
