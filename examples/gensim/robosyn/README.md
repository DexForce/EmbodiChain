# RoboSyn stock-CLI demonstrations

These opt-in examples reproduce the generated-asset RoboSyn tasks using the
standard Task Program loader and CLI, outside the official task catalog. Each
listed deployment was executed from reset and visually checked using the stock
camera recorder.

| Task | Franka | Tianji | Measured demonstration notes |
| --- | --- | --- | --- |
| 01: Click bell | [YAML](tasks/task01/task.franka.stock-cli.yaml) | [YAML](tasks/task01/task.tianji.stock-cli.yaml) | [Task01](tasks/task01/README.md) |
| 02: Handle basket | [YAML](tasks/task02/task.franka.stock-cli.yaml) | [YAML](tasks/task02/task.tianji.stock-cli.yaml) | [Task02](tasks/task02/README.md) |
| 03: Water pouring | [YAML](tasks/task03/task.franka.stock-cli.yaml) | [YAML](tasks/task03/task.tianji.stock-cli.yaml) | [Task03](tasks/task03/README.md) |
| 04: Table rearrangement | [YAML](tasks/task04/task.franka.stock-cli.yaml) | [YAML](tasks/task04/task.tianji.stock-cli.yaml) | [Task04](tasks/task04/README.md) |
| 05: Items handover | [YAML](tasks/task05/task.franka.stock-cli.yaml) | [YAML](tasks/task05/task.tianji.stock-cli.yaml) | [Task05](tasks/task05/README.md) |
| 06: Drawer open and tomato placement | [YAML](tasks/task06/task.franka.stock-cli.yaml) | [YAML](tasks/task06/task.tianji.stock-cli.yaml) | [Task06](tasks/task06/README.md) |
| 07: Mixer operating | [YAML](tasks/task07/task.franka.stock-cli.yaml) | [YAML](tasks/task07/task.tianji.stock-cli.yaml) | [Task07](tasks/task07/README.md) |
| 08: Item assembly | [YAML](tasks/task08/task.franka.stock-cli.yaml) | [YAML](tasks/task08/task.tianji.stock-cli.yaml) | [Task08](tasks/task08/README.md) |
| 09: Dry articulated-tool manipulation | [YAML](tasks/task09/task.franka.stock-cli.yaml) | [YAML](tasks/task09/task.tianji.stock-cli.yaml) | [Task09](tasks/task09/README.md) |
| 10: Inert model and rack loading | [YAML](tasks/task10/task.franka.stock-cli.yaml) | [YAML](tasks/task10/task.tianji.stock-cli.yaml) | [Task10](tasks/task10/README.md) |

## Frozen inputs

The public archive revision, SHA-256, runtime commit and DexSim version are
pinned in `sources.yaml`. The preparation tool verifies selected scene and
robot files without installing an archived wheel, executing archived runners
or loading their recorded motion. Identical physical environments are shared
across the two robots. Robot-specific semantic and motion calibration remains
explicit in the deployment YAML.

## Prepare and run

From an installed checkout of the pinned EmbodiChain revision with the matching
DexSim runtime, download the immutable archive named in `sources.yaml` and
stage it into an isolated state root. The preparation script verifies the
archive and every selected member; it does not run any code from the archive.

```bash
suite=examples/gensim/robosyn
state="$(mktemp -d /tmp/robosyn.XXXXXX)"
task=6
name=drawer_open_place  # select the corresponding archive in sources.yaml
robot=franka  # or tianji
archive="$state/$name.zip"
revision=3f148904900af603206639ba398d81c572f22587
curl --fail --location --output "$archive" \
  "https://huggingface.co/datasets/DexForceAI/embodichain_data/resolve/$revision/gen_sim_assets/robosyn/$robot/$name.zip"
python "$suite/prepare_assets.py" "$archive" --state-root "$state" --task "$task" --robot "$robot"
export HOME="$state/home"
export EMBODICHAIN_DATA_ROOT="$state/data"

cfg="$suite/tasks/$(printf 'task%02d' "$task")/task.$robot.stock-cli.yaml"
python .agents/skills/add-task-program/scripts/inspect_deployment.py "$cfg" --strict-contracts
python -m embodichain run-task --gym_config "$cfg" --seed 0 --device cpu \
  --headless --renderer no-render --disable-sensor --max_episodes 1 \
  --filter-dataset-saving --record_trajectory --trajectory_save_dir "$state/trajectory"
```

Task03 uses Newton CUDA; follow its task-specific dependency, device and
fluid-recording instructions instead of the CPU command above.

For tasks with separately pinned derived collision meshes, append
`--collision-cache /path/to/verified-mesh.obj` for each declared mesh to
prepare the exact recorded inputs. Supply all declared meshes together when
using this optional argument. Task notes identify when those files are
retained locally rather than in the original public archive. Cold-cache
equivalence is a separate validation step. Generated grasp labels, if required,
must match the pinned runtime.

When a deployment declares an archived collision remap, the preparation tool
automatically verifies and stages that original archived mesh at the pinned
SDK's declared cache key; no separate file is required.

For a deployment that samples a grasp or receiving grasp, prepare its current
physical labels before execution rather than loading an archived label file:

```bash
python -m embodichain affordance precompute-grasp-cache --gym-config "$cfg"
```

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
    save_path: outputs/robosyn/video
```

## Validation and scope

Only the deployments listed above have passed this demonstration workflow.
Use the task-specific measured results and validation notes; a completed
program, visually successful recording, or partial measured acceptance is not
equivalent to full original RoboSyn native-substep qualification.
