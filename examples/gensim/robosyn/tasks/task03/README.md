# Task03: Water pouring

The robot lifts and holds the cup, picks up the filled bottle, pours into
the cup, puts both vessels back down and returns both arms. The original
generated meshes, particle boundary assets, fluid sampling calibration and
8.6605824 mL minimum received volume are retained. The bottle uses the
archived open-mouth visual mesh; the visual choice does not alter its
particle boundary.

## Prepare and run

Use the [suite preparation instructions](../../README.md) with `task=3`
and `name=water_pouring`. Task03 uses the pinned SDK's Newton CUDA backend
with DFSPH and requires compatible MuJoCo packages. The verified versions
are `newton==1.8.0`, `mujoco==3.17.0` and `mujoco-warp==3.17.0`. Use the
installed project's other dependencies unchanged. On CPython 3.12 with
Linux x86_64, this adds only the two compatible wheels to an isolated path:

```bash
overlay="$state/mujoco-overlay"
python -m pip --isolated install --target "$overlay" --no-deps --require-hashes \
  -r "$suite/tasks/task03/requirements-cp312-linux-x86_64.txt"
export PYTHONPATH="$overlay${PYTHONPATH:+:$PYTHONPATH}"
python -m embodichain run-task --gym-config "$cfg" --device cuda:0 --seed 0 \
  --headless --renderer no-render --disable-sensor --max_episodes 1 \
  --filter-dataset-saving --record_trajectory --record-fluid-state \
  --trajectory_save_dir "$state/trajectory"
```

For a separate live recording run, use `fast-rt` or `rt`. In the camera
environment copy, also set `render_cfg.renderer` to the same renderer and
set the fluid's `render.mode` to `particles`. Do not change the physical
particle spacing or the cup volume predicate. Match the exact `cuda:0`
device spelling in both runs so that the qualification tensor device agrees
with the CUDA backend.

## Franka calibration

The stock Pick uses robot-specific geometric grasp transforms, including a
task-local virtual left TCP to preserve distinct cup and bottle grasps. The
physical cup grasp was screened on the pinned Newton backend; the bottle
grasp was screened with the archived bottle mesh before being validated in
the full scene. No grasp label file is loaded by the runnable YAML. The
bottle starts 25 mm farther toward the right hand for forearm clearance.
The cup-holding wrist turns away from the bottle path; the pose sequence
retains the calibrated pour direction. The Newton collision pipeline
provides rigid contacts to MuJoCo without changing the fluid-boundary assets.

The bottle returns upright through a reachable setdown heading. Both
release positions remain in the original calibrated table regions. A
longer episode horizon accommodates the small stock transport steps and
the bilateral return. The optional digest-pinned bottle collision cache
used in validation is retained locally, not in the PR.

## Tianji calibration

Tianji keeps the archived hand geometry and installation pose. Cup grasp
geometry balances contact onset across the two pads. The right grasp
comes from a dry Newton screen of the archived bottle and was exercised
with the original collision mesh and particles in the full scene. Both
stock grasps share object-centred virtual TCPs; the physical contact poses
stay distinct and the close commands remain native to each hand.

The left hand holds the cup where it lifted it, without a lateral carry
before the pour. The bottle tilts along the archived cup-relative course
with a world-aligned heading, small stock pose steps, and extra clearance
for the Tianji wrist near the highest tilt and the start of the return.
The course follows the live cup position without rotating with small cup
yaw changes. After the bottle is returned, the left hand lowers the cup
through short vertical steps, releases just above the original table region
and waits for it to settle. The separate episode horizon covers both arm
returns. Neither recorded motion nor grasp labels are loaded by the deployment.

## Measured stock-CLI results

| Embodiment | Segments | Simulation seconds | Cup volume after both returns (mL) | Peak bottle tilt (deg) |
| --- | ---: | ---: | ---: | ---: |
| Franka native / live recording | 9/9 | 67.92 / 68.12 | 60.88 / 60.46 | 102.19 / 103.13 |
| Tianji native / live recording | 9/9 | 96.28 / 95.40 | 60.56 / 60.33 | 102.58 / 102.52 |

All four runs passed all six final YAML conditions. Independently counted
particles confirm that the cup was initially empty and that the retained
water came from the initially filled bottle. The 1704-frame Franka and
2386-frame Tianji live recordings (68.16 s and 95.44 s at 25 Hz) were
decoded and visually checked through the stream, release and return. The
camera used eye `[1.19, 0.41, 1.59]`, target `[0.62, 0.015, 1.03]`, up
`[0, 0, 1]` and intrinsics `[885, 885, 480, 360]`. Neither result is
spill-free. Particle and rigid states were measured on the stock control
grid, not against the original full native-substep qualification.
