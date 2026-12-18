# RoboSyn generated-asset demonstrations

The ten RoboSyn tasks have Franka and Tianji deployments under this directory.
The task catalog lists them as non-featured showcases with the `robosyn_`
prefix. For example, `embodichain show-task robosyn_click_bell` lists both
deployments. Prepare the source assets before using `run-task --gym-config`.

| Task | Franka | Tianji | Notes |
| --- | --- | --- | --- |
| 01: Click bell | [YAML](task01/task.franka.yaml) | [YAML](task01/task.tianji.yaml) | [Task01](task01/README.md) |
| 02: Handle basket | [YAML](task02/task.franka.yaml) | [YAML](task02/task.tianji.yaml) | [Task02](task02/README.md) |
| 03: Dry pouring motion | [YAML](task03/task.franka.yaml) | [YAML](task03/task.tianji.yaml) | [Task03](task03/README.md) |
| 04: Table rearrangement | [YAML](task04/task.franka.yaml) | [YAML](task04/task.tianji.yaml) | [Task04](task04/README.md) |
| 05: Items handover | [YAML](task05/task.franka.yaml) | [YAML](task05/task.tianji.yaml) | [Task05](task05/README.md) |
| 06: Open drawer and place tomato | [YAML](task06/task.franka.yaml) | [YAML](task06/task.tianji.yaml) | [Task06](task06/README.md) |
| 07: Operate mixer | [YAML](task07/task.franka.yaml) | [YAML](task07/task.tianji.yaml) | [Task07](task07/README.md) |
| 08: Assemble items | [YAML](task08/task.franka.yaml) | [YAML](task08/task.tianji.yaml) | [Task08](task08/README.md) |
| 09: Dry articulated-tool manipulation | [YAML](task09/task.franka.yaml) | [YAML](task09/task.tianji.yaml) | [Task09](task09/README.md) |
| 10: Load inert model into rack | [YAML](task10/task.franka.yaml) | [YAML](task10/task.tianji.yaml) | [Task10](task10/README.md) |

## Prepare the source assets

Use the Python 3.12 dependency profile of the checkout being tested. Install
both `embodichain` and the matching `embodichain-extensions` package. From a
checkout, use `python -m pip install -e . -e ./extensions`.
[sources.yaml](sources.yaml) pins the [shared scene index](https://huggingface.co/datasets/DexForceAI/embodichain_data/tree/main/gen_sim_assets/robosyn/scene_assets)
by revision and SHA-256. Preparation selects one scene ZIP and the required
official robot ZIPs (FrankaV4 and Robotiq_V2, or TianjiMarvin). Both robots
use the same scene bytes. The tool verifies archives and individual files,
then records their provenance in `asset-inputs.json`. Use a fresh state
directory for each deployment. The Hub download cache can be shared.

Example from the checkout root (Task10 Franka):

```bash
repo="$(pwd -P)"
suite="$repo/extensions/src/embodichain/extensions/tasks/configs/tasks/gensim/robosyn"
state="$(mktemp -d /tmp/rs.XXXXXX)"
task=10
robot=franka
cfg="$suite/$(printf 'task%02d' "$task")/task.$robot.yaml"
python -m embodichain run-example gensim/robosyn/prepare_assets \
  --state-root "$state" --task "$task" --robot "$robot"
```

For a wheel install outside the checkout, set `suite` to the installed
configuration directory before setting `cfg`:

```bash
suite="$(python -c 'from embodichain.utils import resolve_config_path; print(resolve_config_path("embodichain/extensions/tasks/configs/tasks/gensim/robosyn", base_dir=".").resolve())')"
```

For offline preparation, pass `--dataset-root /path/to/embodichain_data`.
Preserve the dataset-relative paths of `gen_sim_assets/robosyn/scene_assets/manifest.json`,
the selected scene ZIP, and the robot ZIPs under `robot_assets/` and
`eef_assets/`. This mode makes no Hub requests. To use a legacy Task Program
bundle instead, pass its ZIP as a positional argument, not `--dataset-root`.
Only its selected source files are used, never the old wheels, scripts,
trajectories, home seeds or grasp and collision caches.

An already unpacked source-asset export can be used without this tool. Put
its task tree at `$state/data/RoboSynAssets/task10/` and its matching robot
asset roots under `$state/data/`, as recorded in the preparation receipt.
Keep relative references inside mesh and URDF assets intact. On the first
render, the installed runtime may download its normal `SimResources` package
(prestage matching official resources for an offline run). Those are not
RoboSyn assets or historical caches.

## Run and record

Task03, Task05 Franka and Task10 include a main camera in their environment
components. From the state directory, use the installed runtime to record
from reset:

```bash
(
  export HOME="$state/home"
  export XDG_CACHE_HOME="$state/cache"
  export EMBODICHAIN_DATA_ROOT="$state/data"
  mkdir -p "$HOME"
  cd "$state"
  if [ "$task" = 5 ] && [ "$robot" = franka ]; then
    python -m embodichain affordance precompute-grasp-cache --gym-config "$cfg"
  fi
  xvfb-run -a python -m embodichain run-task --gym-config "$cfg" \
    --seed 0 --device cpu --headless --renderer rt --disable-sensor \
    --max_episodes 1 --filter-dataset-saving --record-trajectory \
    --trajectory-save-dir "$state/trajectory"
)
```

Recordings go to `$state/video`. Keep the state directory path short on older
DexSim versions. For tasks without a camera event, use `--renderer no-render`
or add the existing `record_camera_data` event to a copy of that environment
with the camera geometry from its task notes. For a common comparison view,
use the `record_main_camera` event in [Task05 Franka](task05/envs/default.yaml)
on a copy of each deployment, without changing simulation or evaluation.

## Validation boundary

With the repaired selectors on main `c7a128a9`, all ten tasks on both
embodiments completed seed-0 demonstrations in two independent installs:
a local Conda environment and an offline Docker runtime. Both used the
Python 3.12 locks (DexSim `0.7.0rc1`, Newton `1.8.0`, MuJoCo and
MuJoCo-Warp `3.17.0`). Each install passed 248 segments and 92 configured
final checks across 20 episodes. Each run used a fresh state directory,
the pinned source assets, and the common recording view described above.
Task05 Franka generated its receiver labels separately in each environment.
This reports a passing demonstration per configuration, not a success rate
across seeds or the original benchmark certification.

In a read-only container, keep `XDG_CACHE_HOME` private and writable on a
filesystem that permits loading shared libraries. DexSim restores its PhysX
GPU library there. A `noexec` temporary directory alone does not suffice.

The historical measurements in the task notes used main `059f59f` and
DexSim `0.7.0rc1`; some used verified historical collision inputs. The
separate compatibility check used runtime `d3e6b5ac`, DexSim `0.6.0rc2`,
Newton `1.7.0` and the MuJoCo pair `3.15.0`. All 20 deployments in
`ec9d422d7` passed that Docker demonstration check with fresh caches.
These are not measurements of the default installation. The demonstration
criteria do not establish liquid transfer or full RoboSyn native-substep
qualification. Task03 is dry; Task10 Franka uses a 5.1-degree post-release
demo gate, not the original 5-degree gate.
