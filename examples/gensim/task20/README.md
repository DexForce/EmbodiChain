# GenSim Task20 YAML migration candidates

The opt-in stock-CLI deployments for [Task1171 / Franka](tasks/task1171/README.md),
[Task1171 / UR10 and Tianji](tasks/task1171/STOCK-CLI-DEMOS.md),
[Task1172](tasks/task1172/STOCK-CLI-DEMOS.md),
[Task1173](tasks/task1173/STOCK-CLI-DEMOS.md),
[Task1174](tasks/task1174/STOCK-CLI-DEMOS.md),
[Task1175](tasks/task1175/STOCK-CLI-DEMOS.md),
[Task1176](tasks/task1176/STOCK-CLI-DEMOS.md),
[Task1177](tasks/task1177/STOCK-CLI-DEMOS.md),
[Task1178](tasks/task1178/STOCK-CLI-DEMOS.md),
[Task1179](tasks/task1179/STOCK-CLI-DEMOS.md), and
[Task1180](tasks/task1180/STOCK-CLI-DEMOS.md) have separate reproduction
instructions. These demonstrations were reviewed against their videos; they
do not replace the original acceptance guards on the 60 migration candidates
below.

This review suite covers tasks 1171 through 1190 on Franka, UR10, and Tianji.
The deployments use the ordinary `embodichain run-task` configuration loader.
They are intentionally outside the official task catalog. They do not use
the archived `reproduce.py`, archived SDK wheels, monkeypatches, or recorded
motion as input. `sources.yaml` selects the same public scene and robot inputs
without moving meshes or SDKs into Git.

Each task directory contains three `task.<robot>.yaml` selectors and their
`task_program/{program,integration}.<robot>.yaml` pairs. The programs open
with the task goal, name the individual segment instructions, bind explicit
grasp affordances when unambiguous, and declare the evidence each segment
uses. Physical environment and embodiment components are read from the
pinned public bundles. Task1186 includes local component YAML only to
replace the bundle's private path tokens with ordinary relative paths.

## Validation boundary

All 60 candidates pass the standard inspector with `--strict-contracts`
using unmodified EmbodiChain `32eaf155aa91ce9e87359db6e0f0314d740e688e`,
DexSim `0.7.0rc1`, and the referenced physical assets. This is **static
validation, not physical qualification**. The archived native results apply
to their own runners and are not reused as passes here.

On the earlier unmodified base `4542b867e1b229d955824d08d707c14edfaf450c`
with DexSim `0.6.1rc1`, a standard-CLI smoke attempt on Task1181 / Franka
reached the first Pick after reset. The available archived cache files did
not match the requested grasp key. It stopped during grasp preparation with
zero control steps. This was evidence for the original Task1181 / Franka
selector only, not the opt-in demonstrations above.

Every original migration candidate has a required `original_full_task_native_acceptance`
outcome marked `unsupported`. This makes the draft fail closed until the
original native acceptance is expressed and verified. A `call_effect` with
`assurance: projected` records command completion, not measured contact. When
several `wait_stable` policies are sequential, the draft also requires the
still-unsupported `shared_native_support_window` rather than counting their
individual waits as one common physical window. Keep the original duration,
contact, load-bearing support, release, and final-pose criteria when replacing
these guards.

The original `press` and `twist` calls in seven tasks require native affordance
bindings supplied by the archived runner but not present in the declarative
input. Those entries are reviewable and statically valid, but not ready for a
stock native attempt. They keep the original control action rather than
substituting an unchecked end-effector motion. The other entries still need
compatible grasp labels, candidate tuning as necessary, and original-gate
native validation. No deployment is advertised as qualified or featured.

| Task | Original behavior and main review boundary |
| --- | --- |
| [1171](tasks/task1171/) | Stand the can, fill the tray and set the cup on the coaster. Port per-occurrence grasp/withdrawal and common terminal support. |
| [1172](tasks/task1172/) | Open the fruit drawer, place the apple and orange on the plate, and close the drawer. Recheck actual drawer endpoints and fruit support. |
| [1173](tasks/task1173/) | Set the cup, execute the pouring motion, return the pot upright, and ring the bell. Native press affordance is unbound. |
| [1174](tasks/task1174/) | Place the cup at the machine, press brew once, then move the same cup to the tray. Native press affordance is unbound. |
| [1175](tasks/task1175/) | Store the can and upright bottle and close the same drawer. Recheck native containment, release, and closure. |
| [1176](tasks/task1176/) | Store the block and cube, close the drawer, and press confirmation once. Native press affordance is unbound. |
| [1177](tasks/task1177/) | Turn the oven knob, remove the bowl from the sliding tray, and return the empty tray. Native twist affordance is unbound. |
| [1178](tasks/task1178/) | Move the cup and bottle first, then carry the empty tray with both arms. Recheck paired contact and the supported landing. |
| [1179](tasks/task1179/) | Set the bowl and cup into the tray, tilt the kettle toward the bowl, and return it upright. Recheck the target-directed pour motion and release. |
| [1180](tasks/task1180/) | Clear the cup, place the spoon into the cutlery drawer, and close it. Recheck held-to-released timing, support, and closure. |
| [1181](tasks/task1181/) | Set the cup, then transfer and place the same bottle and spoon on their mats. Require the current runtime's matching source and receiver labels. |
| [1182](tasks/task1182/) | Tilt and return the measuring cup, move the bowl, then regrasp and move the measuring cup. Recheck the calibrated pour and regrasp boundaries. |
| [1183](tasks/task1183/) | Set the bowl and spoon, turn the timer knob, and press start. Native twist and press affordances are unbound. |
| [1184](tasks/task1184/) | Press stop, turn the speed knob, then store the bottle and cup. Native press and twist affordances are unbound. |
| [1185](tasks/task1185/) | Move the bowl and cup out of the oven work area and return the empty tray. Recheck the same tray and measured closed endpoint. |
| [1186](tasks/task1186/) | Author two direct airborne handovers followed by a loaded-plate carry. The source bundle documents a tabletop-relay review variant; none of its outcomes qualifies this rewrite. |
| [1187](tasks/task1187/) | Set the cup, tilt and return the kettle, then put the same cup in the serving tray. Recheck the park-before-entry and native support criteria. |
| [1188](tasks/task1188/) | Tilt and return the bottle, hand over the same cup, and place it on the serving mat. Recheck physical handover and support. |
| [1189](tasks/task1189/) | Stand the cup on the separate pad, press start, and put the cup in the tray. Native press affordance is unbound. |
| [1190](tasks/task1190/) | Store the wooden block, hand over the bottle into the right drawer, and close it. Recheck native handle contact, closed-drawer support and containment. |

The pour tasks specify a pouring motion, not a liquid-transfer result.

## Stage assets and inspect a candidate

Start at the repository root with the target EmbodiChain checkout installed
and a compatible DexSim runtime. In `sources.yaml`, look up the task and robot,
then its `archive` key under `archives`. The destination is
`examples/gensim/task20/assets/<archive-key>/`. The three Task1190 keys are
distinct because those packages differ by robot. Do not rename, substitute,
or install cached SDK content from an archive.

For example, stage the inputs for Franka Task1181. The archive's Python and
wheel files are excluded; none of its launchers are used.

```bash
(
  set -eu
  suite="examples/gensim/task20"
  revision="e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7"
  hf_root="https://huggingface.co/datasets/DexForceAI/embodichain_data/resolve/$revision/gen_sim_assets/task20"
  archive_path="franka/task1181-reproduction-f3b68e10b.tar.zst"
  sha256="00d972f2d31ea38f563e181dd41e97eee592bdb8b5f0cb69874ffbe28a8e3dcd"
  dest="$suite/assets/task1181"

  mkdir -p "$suite/assets"
  mkdir "$dest"
  curl --fail --location --output "$dest/input.tar.zst" "$hf_root/$archive_path"
  printf '%s  %s\n' "$sha256" "$dest/input.tar.zst" | sha256sum --check -
  tar --zstd --no-same-owner --no-same-permissions \
    --exclude='*.whl' --exclude='*.py' --exclude='*.pyc' --exclude='*.mp4' \
    -xf "$dest/input.tar.zst" -C "$dest"
  python .agents/skills/add-task-program/scripts/inspect_deployment.py \
    "$suite/tasks/task1181/task.franka.yaml" --strict-contracts
)
```

Use the target installation's `affordance label-grasps` command to generate
missing labels for a supported candidate, or use published labels only when
their original filenames match the cache keys requested by that deployment.
The archived per-occurrence grasp priors are not validated label files for
the stock launcher. A missing label is an input/preparation failure, not a
physical rollout result. With compatible assets and labels, a diagnostic
attempt uses the standard command:

```bash
suite="examples/gensim/task20"
task="$suite/tasks/task1181/task.franka.yaml"
labels="$suite/runs/task1181-franka/labels"
python -m embodichain affordance label-grasps --gym-config "$task" --output-dir "$labels" &&
  python -m embodichain.lab.scripts.run_task \
    --gym_config "$task" --grasp-labels "$labels" \
    --headless --max_episodes 1 --filter-dataset-saving --debug-mode
```

For a sealed bundle that includes the `task20-light-20261126/task1171/main-native/local_data`
subtree, that subtree can serve as `EMBODICHAIN_DATA_ROOT` if an isolated cache
is needed. Otherwise use the target installation's data root. Do not disable
physical checks because a resource or observation is unavailable.

The last command requests one attempt through the YAML collection policy. It
can report an unavailable outcome by design; use the diagnostic trace to
find the binding, motion, or evidence that is still missing. Do not remove an
unsupported-outcome guard without replacing it with the required evidence.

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
