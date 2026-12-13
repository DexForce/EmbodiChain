# GenSim Task20 stock-CLI demonstrations

This suite provides Task1171 through Task1190 deployments on Franka, UR10,
and Tianji using the standard Task Program loader outside the official task
catalog. The task notes distinguish the reviewed videos from later runs of
the updated configurations.

| Task | Demonstration and reproduction notes |
| --- | --- |
| 1171 | Stand the can, fill the tray, and set the cup on the coaster. [Franka](tasks/task1171/README.md), [UR10 / Tianji](tasks/task1171/STOCK-CLI-DEMOS.md). |
| [1172](tasks/task1172/STOCK-CLI-DEMOS.md) | Open the fruit drawer, put the apple and orange on the plate, and close the drawer. |
| [1173](tasks/task1173/STOCK-CLI-DEMOS.md) | Set the cup, tilt and return the pot upright, and ring the bell. |
| [1174](tasks/task1174/STOCK-CLI-DEMOS.md) | Move the cup to the machine, press brew once, and move the same cup to the tray. |
| [1175](tasks/task1175/STOCK-CLI-DEMOS.md) | Put the can and upright bottle in the same drawer and close it. |
| [1176](tasks/task1176/STOCK-CLI-DEMOS.md) | Put the block and cube in the drawer, close it, and press confirmation once. |
| [1177](tasks/task1177/STOCK-CLI-DEMOS.md) | Turn the knob, move the bowl to the heat pad, and return the empty oven tray. |
| [1178](tasks/task1178/STOCK-CLI-DEMOS.md) | Move the cup and bottle, then carry the empty tray with both arms. |
| [1179](tasks/task1179/STOCK-CLI-DEMOS.md) | Set the bowl and cup in the tray, tilt the kettle toward the bowl, and return it upright. |
| [1180](tasks/task1180/STOCK-CLI-DEMOS.md) | Clear the cup, put the spoon in the cutlery drawer, and close the drawer. |
| [1181](tasks/task1181/STOCK-CLI-DEMOS.md) | Set the cup, then hand over the bottle and the spoon onto their individual pads. |
| [1182](tasks/task1182/STOCK-CLI-DEMOS.md) | Tilt and return the measuring cup, place the bowl, then move the cup onto the pad. |
| [1183](tasks/task1183/STOCK-CLI-DEMOS.md) | Place the bowl and spoon, turn the timer knob, then press start. |
| [1184](tasks/task1184/STOCK-CLI-DEMOS.md) | Press stop, turn the speed knob, and store the bottle and cup. |
| [1185](tasks/task1185/STOCK-CLI-DEMOS.md) | Pull out the oven rack, relocate the bowl and cup, and return the empty rack. |
| [1186](tasks/task1186/STOCK-CLI-DEMOS.md) | Transfer both fruits to the plate at the table, then carry the loaded plate with both arms. |
| [1187](tasks/task1187/STOCK-CLI-DEMOS.md) | Set the cup on the coaster, tilt and return the kettle, and move the cup to the tray. |
| [1188](tasks/task1188/STOCK-CLI-DEMOS.md) | Prepare the cup, tilt and return the bottle, and hand the cup to the right arm for placement. |
| [1189](tasks/task1189/STOCK-CLI-DEMOS.md) | Stand the cup, set it on the separate pad, press start once, and move the cup to the tray. |
| [1190](tasks/task1190/STOCK-CLI-DEMOS.md) | Put the block in the tray, open the right drawer, hand over and store the bottle, and close the drawer. |

## Validation boundary

These are reproduction deployments, not full native qualifications.
Where the original full-task or shared-support outcome remains unavailable,
the existing acceptance declarations still fail closed. Projected command
completion, separate support windows, and a recorded video are not proof of
the original measured outcome. The pour tasks demonstrate motion, not liquid
transfer.

## Paired reset checks

All 60 deployments passed strict static inspection and met the demonstration
criteria in both Conda and offline Docker. The runtime was EmbodiChain main
`c7a128a92ae537359501c94ae0d6e873864b0ac0`.
Use that revision with this Task20 directory to reproduce the tested pairing.
The environments used separately built wheels with Python 3.12, DexSim
0.7.0rc1, Newton 1.8.0 and Torch 2.11.0+cu128. The runs used the default
physics backend, seed 0 and 25 Hz.

The starting configurations came from `c22193d78`. Both columns on the
right require the same configuration to pass in both environments.

| Robot | Initial Conda | Initial Docker | Both before fixes | Both after fixes |
| --- | ---: | ---: | ---: | ---: |
| Franka | 9/20 | 9/20 | 9/20 | 20/20 |
| UR10 | 15/20 | 15/20 | 15/20 | 20/20 |
| Tianji | 10/20 | 9/20 | 8/20 | 20/20 |
| **Total** | **34/60** | **33/60** | **32/60** | **60/60** |

We kept the 32 matching pairs and retested the other 28 deployments after changing
grasp selection, motion targets or timing. The 31 YAML changes affect 27
integrations and four programs. Only target positions and orientations changed
in the programs. Action order, execution policies and acceptance checks did
not change. The result is cumulative, not a single full-suite run. Each pair
used identical configuration and input hashes.
All 120 trajectories have distinct episode IDs and SHA-256 digests.

Each run started from reset with isolated data and compiler caches. It used
pinned scene and robot assets and frozen collision meshes and grasp labels
where required. These inputs are not bundled here. The results do not cover
newly sampled inputs or simulations on other runtime revisions.

A separate `--strict-contracts` check on main `14c9324357` passed for all
60 selectors. The six YAML files resolved for each selector matched the
hashes from both runs. This was static inspection only.

We compared the segment sequence, required effects and individual support
durations against the reference, allowing no new failures. In **each**
environment, 31/60 episodes reported `success=true`; 57/60 had at least one
unavailable historical criterion, including some successful episodes.
[Task1181/Tianji](tasks/task1181/STOCK-CLI-DEMOS.md) also passed independent
per-finger contact checks for both handovers. [Task1186/Franka](tasks/task1186/STOCK-CLI-DEMOS.md)
passed B01 arm clearance and separate support checks, not the 64 s limit.

The earlier Docker campaign used runtime `635e987582` and reached 60/60
after six Tianji fixes. The task notes retain those historical results and
original video timings. The paired checks recorded new trajectories, not
replacement videos.

## Stage assets and inspect a deployment

Start at the repository root with the [tested runtime](#paired-reset-checks)
and this version of the Task20 directory. Select the task's entry under `archives` in [`sources.yaml`](sources.yaml).
Verify the archive digest and extract it into `examples/gensim/task20/assets/<archive-key>/`.
The key is the task name except for Task1190, which has one pinned bundle per
robot (`task1190-franka`, `task1190-ur10`, `task1190-tianji`).
Do not install cached SDKs or run launchers from the bundle.

For example, download and extract the pinned Task1180 archive:

```bash
(
  set -eu
  suite="examples/gensim/task20"
  revision="e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7"
  hf_root="https://huggingface.co/datasets/DexForceAI/embodichain_data/resolve/$revision/gen_sim_assets/task20"
  archive_path="franka/task1180-reproduction-f3b68e10b.tar.zst"
  sha256="2b24f8c1d7edda079785a4e7c939d51b1f683f5089c513d43e7515582de8377f"
  dest="$suite/assets/task1180"

  mkdir -p "$suite/assets"
  mkdir "$dest"
  curl --fail --location --output "$dest/input.tar.zst" "$hf_root/$archive_path"
  printf '%s  %s\n' "$sha256" "$dest/input.tar.zst" | sha256sum --check -
  tar --zstd --no-same-owner --no-same-permissions \
    --exclude='*.whl' --exclude='*.py' --exclude='*.pyc' --exclude='*.mp4' \
    -xf "$dest/input.tar.zst" -C "$dest"
)
```

Follow the short-path and preparation steps below, then the task-specific run
notes in the table. When a deployment requires sampled labels, use the stock
label generator or already validated files for that exact cache key. Archived
grasp priors and recorded motion are not launcher inputs.

## Stage short Tianji paths

The opt-in Tianji configs for Tasks1172 through 1180 resolve to shortened asset
paths to avoid a DexSim path-length assertion. First verify and extract that
task's archive from `sources.yaml` as above. From the repository root, stage
the same input bytes and keep the robot dependencies' relative paths:

```bash
(
  set -eu
  suite="examples/gensim/task20"
  task="${TASK20_TASK:-1172}"  # Set TASK20_TASK to the task number being staged.
  short="$(mktemp -d /tmp/t20.XXXXXX)"
  python - "$suite/assets/task$task" \
    "$suite/tasks/task$task/stock_cli/tianji/short-assets.yaml" "$short" <<'PY'
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfile
import sys

import yaml

assets, spec, short = map(Path, sys.argv[1:])
assets = assets.resolve(strict=True)
spec = yaml.safe_load(spec.read_bytes())
integrity = json.loads((assets / "integrity.json").read_bytes())

def copy_verified(source, destination):
    origin = (assets / source).resolve(strict=True)
    target = (short / destination).resolve()
    if not (origin.is_relative_to(assets) and target.is_relative_to(short)):
        raise ValueError(f"Asset escapes the staging roots: {source}")
    with origin.open("rb") as stream:
        actual = file_digest(stream, "sha256").hexdigest()
    if actual != integrity[source]:
        raise ValueError(f"Archive member checksum differs: {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    copyfile(origin, target)

for destination, source in spec["scene_files"].items():
    copy_verified(source, destination)

robot = Path(spec["robot_directory"])
members = [source for source in integrity if Path(source).is_relative_to(robot)]
if not members:
    raise ValueError(f"No robot dependencies in the archive manifest: {robot}")
for source in members:
    copy_verified(source, Path("r") / Path(source).relative_to(robot))
PY
  mkdir -p "$suite/assets/stock_cli_inputs"
  ln -sT "$short" "$suite/assets/stock_cli_inputs/task$task-tianji"
)
```

This only prepares assets. No motion is generated or replayed by the staging
step. The link is under the ignored `assets/` directory and is not a PR file.

## Prepare the opt-in stock-CLI inputs

For Tasks1171 through 1190, keep the verified `input.tar.zst` alongside its
extracted archive members. Where a Tianji short-path map exists, complete the
applicable staging step (above or in the task's notes). Then run the
preparation command for the task number:

```bash
suite="examples/gensim/task20"
python "$suite/prepare_stock_cli.py" 1180
python .agents/skills/add-task-program/scripts/inspect_deployment.py \
  "$suite/tasks/task1180/"task.*.stock-cli.yaml --strict-contracts
```

Use `--archive PATH` if the pinned archive already exists elsewhere, or
`--robot ROBOT` to prepare one of the available embodiments. For Task1190,
use both options to prepare one external archive, or stage all three
archives under their own keys and omit `--archive`. The
preparation command checks its digest against `sources.yaml`, verifies the
referenced bundle members, and applies only the recorded differences in
`stock_cli/<robot>/inputs.yaml`. The assembled environment and embodiment
YAML live under the ignored `assets/stock_cli_prepared/` directory; exactly
identical robot declarations share one generated component. The task program,
integration, and execution policy remain ordinary source YAML and the
standard CLI reads the prepared files without a custom runtime loader.

## Reproduce a Task1186-1190 deployment

Use the task-specific notes for any staging exceptions. The reference runs
use seed 0, 25 Hz, the compatible EmbodiChain runtime tree, DexSim 0.7.0rc1
and no rendering during the native episode. Run label generation and
simulation only after resource admission, in isolated data/log directories.
Prefer the exact retained collision-cache and validated label files when
reproducing a specific recorded episode.

```bash
(
  set -eu
  task=1186
  robot=franka  # or ur10 / tianji
  suite="examples/gensim/task20"
  task_dir="$suite/tasks/task$task"
  config="$task_dir/task.$robot.stock-cli.yaml"
  root="$(mktemp -d /tmp/t20.XXXXXX)"
  export EMBODICHAIN_DATA_ROOT="$root/data"
  python "$suite/prepare_stock_cli.py" "$task" --robot "$robot"
  python .agents/skills/add-task-program/scripts/inspect_deployment.py "$config" --strict-contracts
  python -m embodichain affordance label-grasps --gym-config "$config" --output-dir "$root/raw"

  python - "$robot" "$task_dir/stock_cli/label-subsets.yaml" "$root/raw" "$root/labels" <<'PY'
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
import sys

import torch
import yaml

robot, recipe, raw, labels = sys.argv[1:]
raw, labels = Path(raw), Path(labels)
labels.mkdir()
entries = yaml.safe_load(Path(recipe).read_bytes())[robot]
for name, entry in entries.items():
    poses = torch.load(raw / name, map_location="cpu", weights_only=True)["grasp_pose"]
    if len(poses) != entry["source_pose_count"]:
        raise ValueError(f"Unexpected grasp count: {name}")
    selected = poses[entry["indices"]].contiguous() if "indices" in entry else poses
    actual = sha256(selected.contiguous().numpy().astype("<f4", copy=False).tobytes()).hexdigest()
    if actual != entry["selected_float32_sha256"]:
        raise ValueError(f"Unexpected grasp samples: {name}")
    if "indices" in entry:
        with (labels / name).open("xb") as out:
            torch.save({"grasp_pose": selected}, out)
    else:
        copyfile(raw / name, labels / name)
PY
  python -m embodichain.lab.scripts.run_task \
    --gym_config "$config" --grasp-labels "$root/labels" --seed 0 \
    --device cpu --headless --renderer no-render --disable_sensor \
    --max_episodes 1 --record_trajectory --trajectory_save_dir "$root/native" \
    --debug-mode --filter-dataset-saving
)
```

If newly sampled labels do not match, do not apply the recorded subset indices
to different poses. Verify the inputs or separately qualify a new label set.
Render only the newly recorded native states and review the complete original-
speed video. Do not alter the historical strict acceptance results.
