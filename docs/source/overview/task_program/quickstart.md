(task-program-quickstart)=

# Customize your first expert trajectory

Run an existing Franka task, edit one YAML file, measure the result, and save
one episode. This tutorial assumes you have completed {doc}`/quick_start/install`
and have access to the robot assets described in {doc}`/resources/assets`.

Use **Newton with DexUni**, seed **7**, one environment and one episode.
First, have the robot lift the cube and return it to its starting XY position.
Then move the cube 10 cm along the Y axis. You will check both placements
against the same 3 cm position tolerance.

## 1. Find the task and inspect its deployment

Run these commands from your own working directory:

```bash
mkdir -p task-program-quickstart
cd task-program-quickstart
embodichain list-task --category manipulation
embodichain show-task embodichain.extensions.tasks:repeated_pick_place
```

Find `franka: TaskProgramRepeatedPickPlace-Franka-v1` in the detailed output.
The deployment pairs an FR3 arm and Panda hand with
`task_program/program.yaml`. Pass `--physics newton` to select
`envs/newton.yaml`, which explicitly configures DexUni. To reproduce the
older backend selection, use `--physics default` consistently for label
preparation, execution and recording. See {doc}`deployment` for other tasks.

The following commands use the **installed package reference**, so you do not
need the source checkout or the absolute install path printed by `show-task`.
The Franka deployment has no expansion declaration. Check the
{doc}`/guides/task_catalog` before switching robots or environment variants.

| Choice | Behavior |
|---|---|
| `--preview` | Inspect the scene; it does not run the expert program. Recording is disabled. |
| No preview/replay switch | Execute the expert actions. |
| `--filter_dataset_saving` | Execute without saving a dataset. |
| Remove that flag and supply `--dataset-dir` | Use the deployment's configured recorder. |
| `--headless` | Run without a native window. Visualization is separate from execution mode. |

See {doc}`/guides/run_task` for display and replay options.

## 2. Choose a short transfer

The installed {download}`original program <../../../../extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task_program/program.yaml>`
repeats Pick and Place three times over a longer path. The
{doc}`archived Default run <validation>` shows that sequence. On Newton, the
longer program can hit the 1,200-step episode limit and the cube can slip
during transport. Use the short exercise below for this walkthrough.

Download {download}`short_transfer.yaml <examples/short_transfer.yaml>` and
save it as **`program.yaml`** in your working directory. Keep
`program_id: repeated_cube_pick_place` so the task integration can bind the
program. The integration supplies the semantic entity `cube`.

::::{dropdown} Complete program
```{literalinclude} examples/short_transfer.yaml
:language: yaml
```
::::

Each of the two repetitions runs `pick_cube` and `place_cube`.
The robot releases the cube above **B** on the first pass and above **A**
on the second. Each target appears in two lists with matching XY coordinates.

| Target | Release centre `drop_pose` (m) | Settled centre `rest_pose` (m) |
| --- | --- | --- |
| B | `[-0.42, -0.08, 0.05]` | `[-0.42, -0.08, 0.025]` |
| A | `[-0.42, -0.18, 0.05]` | `[-0.42, -0.18, 0.025]` |

The cube is 5 cm tall. On a floor at Z = 0 its centre rests at 0.025 m.
Releasing it at 0.05 m lets it fall the last 2.5 cm.

## 3. Run without saving data

Prepare the physical grasp labels for the selected robot, object and backend.
Use the same environment and asset cache for execution. Initial preparation
can take several minutes.

```bash
TASK=embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.franka.yaml
embodichain affordance precompute-grasp-cache --gym-config "$TASK" --physics newton
embodichain run-task --gym_config "$TASK" --physics newton \
  --num_envs 1 --max_episodes 1 --seed 7 --headless \
  --filter_dataset_saving --task-program program.yaml
```

Expect **four** completed segments. The execution policy uses
`effect_assurance: projected`. The program adds independent checks after
each Place. If a check fails, the runner discards the episode and may retry
it. Use `--debug-mode` to inspect the first failure.

## 4. Measure the result and change the target

```{literalinclude} examples/short_transfer.yaml
:language: yaml
:start-at:     post:
```

`wait_stable` waits for the cube to settle. The validator compares its measured
centre with the matching `rest_pose` using **3D Euclidean distance**. It checks
position only. In one recorded Newton run the two checks gave these results.

| Place | Measured centre (m), rounded | Position error | Stable |
| --- | --- | --- | --- |
| B | `[-0.4161, -0.0898, 0.0250]` | 10.5 mm | Yes |
| A | `[-0.4174, -0.1768, 0.0250]` | 4.1 mm | Yes |

Try moving along X instead. Change the **second** position in both lists.
Set `drop_pose` to `[-0.50, -0.08, 0.05]` and `rest_pose` to
`[-0.50, -0.08, 0.025]`. Keep the orientations, stability check and tolerance
unchanged. Run step 3 again. This moves the destination 8 cm along negative
X from B. In a second run the measured errors were 12.5 mm at B and 2.8 mm
at A. Your values can vary. Inspect the physical outcome before saving data.

## 5. Save and read one trajectory

Keep the checked program as `program.yaml`. Remove `--filter_dataset_saving`
and choose an explicit output directory.

```bash
embodichain run-task \
  --gym_config embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.franka.yaml \
  --physics newton --num_envs 1 --max_episodes 1 --seed 7 \
  --headless --task-program program.yaml --dataset-dir "$PWD/datasets"
```

The recorder creates a numbered dataset subdirectory. The Y-axis example
produced 669 frames at 25 Hz. The X-axis exercise produced 658 frames.
Use the actual frame count from your run.

The resulting tree includes:

```text
datasets/robot_tabletop_repeated_pick_place_combined_000/
├── data/chunk-000/file-000.parquet
├── videos/observation.images.cam_high/chunk-000/file-000.mp4
└── meta/
    ├── info.json
    ├── stats.json
    ├── tasks.parquet
    ├── subtasks.parquet
    ├── episodes/chunk-000/file-000.parquet
    ├── embodichain_episodes.jsonl
    └── embodichain_commits/
```

Frame Parquet stores states/actions and language indices; `tasks.parquet` and
`subtasks.parquet` store task/segment language. `embodichain_episodes.jsonl`
stores completion and per-segment results, including
`segments[].metadata.validation` and post-policy diagnostics. The commit
records track dataset persistence. The directory suffix can change on later runs.

Use the existing reader to select the latest dataset in your output directory:

```bash
embodichain preview_lerobot_data "$PWD/datasets" \
  --latest --episode 0 --expect-segments 4
```

For example, the Y-axis run produced the following output.

```text
  Dataset : 1 episode(s), 669 total frame(s)
  Episode : 0 | 669 frame(s) | 26.76s
  Task    : Move the cube to target B, then to target A.
  Sidecar : success=True
  [PASS] Dataset structure and segment metadata are consistent.
```

To print the measured checks from the most recently written dataset (episode 0):

```bash
python - <<'PYTHON'
import json
from pathlib import Path

sidecar = max(
    Path('datasets').glob('*/meta/embodichain_episodes.jsonl'),
    key=lambda path: path.stat().st_mtime,
)
episode = json.loads(sidecar.read_text().splitlines()[0])
print('completed:', episode['completed'], 'success:', episode['success'])
for segment in episode['segments']:
    validation = segment['metadata']['validation']
    for validator in validation['validators']:
        result = validator['result']
        print(segment['name'], 'stable:', validation['post_policy_success_mask'],
              'error (m):', result['position_error'],
              'accepted:', result['accepted_mask'])
PYTHON
```

Expect `completed: True success: True`, two `stable: [True]` values, position
errors at most `0.03`, and two `accepted: [True]` values. Reading the sidecar
does not step the simulator or repeat the measurement.

Confirm the four segment ranges and their instructions too. A successful data
inspection checks file/annotation consistency; read the validation results to
understand physical acceptance. Continue with {doc}`/guides/expert_task_language`
for language consumption and {doc}`/guides/offline_expert_datasets` for dataset
validation and training splits. Batch expansion is a separate follow-up in
{doc}`/guides/run_task`.

## 6. Recognize two errors before simulation starts

Make each mistake separately in `program.yaml`, run the same no-save command
from step 3, and restore the original field before trying the next one.

**Unknown object:** change the first Pick's `object: cube` to
`object: missing_cube`. The actual error is:

```text
TaskProgramValidationError: $.program.repeat.body[0].steps.pick.object: program.body.items[0].steps.call.object: Unknown scene entity 'missing_cube'. [reference_validation_failed]
```

`items[0]` is the first segment. Restore `cube`; objects must come from the
integration's semantic scene binding.

**Unsupported field:** add `speed: 0.5` beside `count` under the root `program`
repeat node. The decoder rejects the unknown field and includes a hint naming
the owning configuration file:

```text
TaskProgramDecodeError: $.program.repeat.speed: Unknown field 'speed'; allowed fields are ['body', 'count', 'kind']. Motion speed/timing belongs in execution_policy.yaml (motion.velocity_limit / motion.sample_count), not in program.yaml. [unknown_field]
```

Remove `speed`. Motion settings belong to the selected execution policy;
see [the timing recipe](recipes.md#change-motion-timing).

Both failures were reproduced during configuration loading, before environment
construction or physical stepping, with exit status 1. Restoring the checked
program restores the validated configuration. For other symptoms, continue to
{doc}`troubleshooting`.
