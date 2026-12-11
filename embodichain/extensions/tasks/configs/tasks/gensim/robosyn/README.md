# RoboSyn generated-asset demonstrations

The ten RoboSyn tasks have Franka and Tianji deployments under this directory.
Use the standard Task Program loader via `run-task --gym-config`. These draft
deployments are not advertised in the task catalog.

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

Use a normal EmbodiChain install; no archived wheel, alternate SDK, or runtime
patch is needed by the configuration. [sources.yaml](sources.yaml) pins each
public archive revision and SHA-256. The preparation tool verifies each selected
scene and robot file and records its hash in `asset-inputs.json`. It does not
extract home seeds, recorded trajectories, helper code, or historical grasp and
collision caches. Use a fresh state directory for each embodiment.

Example from the checkout root (Task10 Franka):

```bash
repo="$(pwd -P)"
suite="$repo/embodichain/extensions/tasks/configs/tasks/gensim/robosyn"
state="$(mktemp -d /tmp/rs.XXXXXX)"
task=10
robot=franka
name=sample_loading
revision=3f148904900af603206639ba398d81c572f22587
archive="$state/$name.zip"
cfg="$suite/$(printf 'task%02d' "$task")/task.$robot.yaml"
curl --fail --location --output "$archive" \
  "https://huggingface.co/datasets/DexForceAI/embodichain_data/resolve/$revision/gen_sim_assets/robosyn/$robot/$name.zip"
python "$repo/examples/gensim/robosyn/prepare_assets.py" "$archive" \
  --state-root "$state" --task "$task" --robot "$robot"
```

An already unpacked source-asset export can be used without this tool. Put
its task tree at `$state/data/RoboSynAssets/task10/` and its matching robot
asset roots under `$state/data/`, as recorded in the preparation receipt.
Keep relative references inside mesh and URDF assets intact. On the first
render, the installed runtime may download its normal `SimResources` package
(prestage matching official resources for an offline run). Those are not
RoboSyn assets or historical caches.

## Run and record

Task03 and Task10 include a main camera in their environment components.
From the state directory, use the installed runtime to record from reset:

```bash
(
  export HOME="$state/home"
  export XDG_CACHE_HOME="$state/cache"
  export EMBODICHAIN_DATA_ROOT="$state/data"
  mkdir -p "$HOME"
  cd "$state"
  xvfb-run -a python -m embodichain run-task --gym-config "$cfg" \
    --seed 0 --device cpu --headless --renderer rt --disable-sensor \
    --max_episodes 1 --filter-dataset-saving --record-trajectory \
    --trajectory-save-dir "$state/trajectory"
)
```

Recordings go to `$state/video`. Keep the state directory path short on older
DexSim versions. For tasks without a camera event, use `--renderer no-render`
or add the existing `record_camera_data` event to a copy of that environment
with the camera geometry from its task notes. For Task05 Franka, precompute the
receiver's grasp labels with `embodichain affordance precompute-grasp-cache
--gym-config "$cfg"` before running, using the same fresh state.

## Validation boundary

Numbers in task notes refer to the original pinned demos unless explicitly
identified as a new cold run. The pinned demos used main `059f59f` and DexSim
`0.7.0rc1`; some used verified historical collision inputs. The shared-runtime
cold tests use the installed MuJoCo and MuJoCo-Warp `3.15.0` pair and DexSim
`0.6.0rc2`, without installing an overlay. Asset staging and dry validation are
not evidence for liquid transfer or for the full RoboSyn native-substep
benchmark. See each task note for the measured outcome and its scope.
