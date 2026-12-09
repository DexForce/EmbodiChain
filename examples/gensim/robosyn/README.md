# RoboSyn Task06 stock-CLI sample

This opt-in example migrates the generated-asset Franka drawer task. The intended
outcome is **open drawer, tomato inside, both arms home**. The drawer stays
open; closing it is not part of the original task.

## Frozen inputs

The public source archive and the SDK revision are pinned in `sources.yaml`.
The archived environment, tomato grasp, retained-object route, placement pose,
joint-drive parameters, robot meshes, articulated drawer and archived convex
decomposition cache are staged. The 0.7.0rc1 SDK uses a different tomato cache
key; the regenerated mesh that both successful runs used is pinned separately
in `sources.yaml`. The example does not install the archived wheel, execute
its runners, or consume its recorded motion.

The previous runner supplied a drawer-handle-specific grasp generator and a
return-path override. The example expresses the archived handle-relative TCP,
rail displacement, and clearance as standard Cartesian and joint goals; only
the main library plans and executes them. The return route uses the archived
authored joint waypoints, not a recorded joint stream.

The segmented close uses a 0.12 rad tracking tolerance because contact stops
the gripper before its free-space target. The original 195--201 mm rail gate,
60 mm lift gate, tray bounds and 0.035 rad return check are unchanged. The final
pull target is 205 mm rather than 198 mm to compensate for measured tracking
shortfall; the joint's physical limit is still 200 mm.

## Prepare and run

From an installed checkout of the pinned EmbodiChain revision with the matching
DexSim runtime, download the immutable archive named in `sources.yaml` and
stage it into an isolated state root. The preparation script verifies the
archive and every selected member; it does not run any code from the archive.

```bash
suite=examples/gensim/robosyn
state="$(mktemp -d /tmp/robosyn06.XXXXXX)"
archive="$state/drawer_open_place.zip"
revision=3f148904900af603206639ba398d81c572f22587
curl --fail --location --output "$archive" \
  "https://huggingface.co/datasets/DexForceAI/embodichain_data/resolve/$revision/gen_sim_assets/robosyn/franka/drawer_open_place.zip"
python "$suite/prepare_task06.py" "$archive" --state-root "$state"
export HOME="$state/home"
export EMBODICHAIN_DATA_ROOT="$state/data"

cfg="$suite/tasks/task06/task.franka.stock-cli.yaml"
python .agents/skills/add-task-program/scripts/inspect_deployment.py "$cfg" --strict-contracts
python -m embodichain run-task --gym_config "$cfg" --seed 0 --device cpu \
  --headless --renderer no-render --disable-sensor --max_episodes 1 \
  --filter-dataset-saving --record_trajectory --trajectory_save_dir "$state/trajectory"
```

For an exact-input reproduction, append
`--collision-cache /path/to/22e0efd587d5bb005804883f02ad70d0_visacd_8_64.obj`
to the preparation command. The separately verified derived collision file is
currently retained locally; it is not included in the source archive or this
configuration change. The unseeded command can regenerate it, but cold-cache
byte equivalence and native success have not been qualified yet. No archived
grasp labels are needed for this deployment.

To record, copy the environment component beside the original and add the
following stock event under `env.events`. Select that component in a separate
task selector, leaving the physical and Task Program fields unchanged. Run
from reset with `--renderer hybrid` instead of `no-render` (prefix with
`xvfb-run -a` on a server). This records at the 25 Hz control cadence.

```yaml
record_main_camera:
  func: record_camera_data
  mode: interval
  interval_step: 1
  is_global: true
  params:
    name: main
    resolution: [960, 720]
    intrinsics: [820, 820, 480, 360]
    eye: [0.14, -0.10, 2.35]
    target: [0.57, 0.0, 0.87]
    up: [1, 0, 0]
    max_env_num: 1
    fps: null
    save_path: outputs/robosyn-task06/video
```

## Validation and scope

The required rail window is 195--201 mm, the tomato must lift by at least 60 mm
and fit inside the moving tray, and both arms must return within the authored
joint tolerance. The final evaluation uses conservative corners of the pinned
tomato mesh. These checks do not replace the original full native-substep
contact, support and cross-arm-clearance qualification. Report the measured and
unavailable evidence separately.

Two independent seed-0 stock-CLI runs on the pinned main commit passed all 15
segments and all four final evaluation conditions. The recording was captured
during the second native run. Both had 935 control steps at 25 Hz (37.40 s), a
199.90 mm final rail position, 124.51 mm tomato lift, and zero measured tomato
drift during return. The recorded rail, tray, tomato and robot joint states
matched exactly across the two runs. This is a reproduced demonstration, not
the full original qualification: the returns used 157 steps rather than the
original limit of 120, and the original native-substep witnesses were not
acquired by this example.
