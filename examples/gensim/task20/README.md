# GenSim Task20 stock-CLI demonstrations

This suite retains the 30 reproduced deployments for Task1171 through
Task1180 on Franka, UR10, and Tianji. They use the standard Task Program
loader outside the official task catalog. Task1181 through Task1190 are
directory placeholders with no runnable deployment in this suite.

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

## Validation boundary

These are video-demonstration deployments, not full native qualifications.
Where the original full-task or shared-support outcome remains unavailable,
the existing acceptance declarations still fail closed. Projected command
completion, separate support windows, and a recorded video are not proof of
the original measured outcome. The pour tasks demonstrate motion, not liquid
transfer.

The compact inputs preserve the effective configurations of the reviewed
deployments. All 30 pass strict static inspection. Task1180 was rerun from
reset for all three robots with the previously verified collision inputs;
the other equivalent deployments were not rerun merely to change how their
YAML is stored.

## Stage assets and inspect a deployment

Start from the repository root with this checkout installed and a compatible
DexSim runtime. Select the task's entry under `archives` in [`sources.yaml`](sources.yaml).
Verify the archive digest and extract it into `examples/gensim/task20/assets/<task>/`.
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

For Tasks1171 through 1180, keep the verified `input.tar.zst` alongside its
extracted archive members. Where a Tianji short-path map exists, complete the
staging step above first. Then run the preparation command for the task number:

```bash
suite="examples/gensim/task20"
python "$suite/prepare_stock_cli.py" 1180
python .agents/skills/add-task-program/scripts/inspect_deployment.py \
  "$suite/tasks/task1180/"task.*.stock-cli.yaml --strict-contracts
```

Use `--archive PATH` if the pinned archive already exists elsewhere. The
preparation command checks its digest against `sources.yaml`, verifies the
referenced bundle members, and applies only the recorded differences in
`stock_cli/<robot>/inputs.yaml`. The assembled environment and embodiment
YAML live under the ignored `assets/stock_cli_prepared/` directory; exactly
identical robot declarations share one generated component. The task program,
integration, and execution policy remain ordinary source YAML and the
standard CLI reads the prepared files without a custom runtime loader.
