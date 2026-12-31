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

## Stage assets and inspect a deployment

Each deployment selects six repository YAML files: the entry point, environment,
embodiment, program, integration and execution policy. No archive supplies
executable code or configuration templates. Each task has **one** scene ZIP.
The manifest maps shared and variant models to the correct deployments, including
the smaller Tianji block and support in Task1190. Robot meshes come from pinned
official packages. The separate robot variant ZIP contains only three derived
URDFs. The frozen input ZIP contains 900 collision meshes and 78 physically
validated grasp-label files, not recorded trajectories. The revision 12 labels
pair poses with tested gripper commands: 64 files use width-aware closing and
14 use fixed closing. Keep the per-deployment selections separate; two robots
can use the same label filename with different contents.

Start at the repository root with a writable copy of the suite, Python 3.12
and EmbodiChain's pinned py312 dependencies. The preparation tool downloads
missing Task20 files from the [Hugging Face release](https://huggingface.co/datasets/DexForceAI/embodichain_data/tree/05fda6771cd2b6c207839b87dd4db04099aa1977/gen_sim_assets/task20)
at the revision pinned in [sources.yaml](sources.yaml). Official robot and
simulator packages have their own pinned revisions. The tool verifies the
manifest, archive sizes and SHA-256 digests, selected members and all six
configuration files. When switching releases, use a fresh cache and a suite
without previously staged assets. The tool rejects a stale manifest rather
than overwriting it, even when all the ZIP files are unchanged.

To use a network mirror, pass `--source-url https://mirror.example/dataset`.
The mirror must serve every selected dataset-relative path, including robot
and simulator packages pinned to separate revisions. All digest checks still
apply. For a local mirror without network access, use `--offline` as described below.

```bash
suite=examples/gensim/task20
mirror="${TASK20_DATASET:-$HOME/.cache/task20-f4446e21}"
task=1172
robot=tianji
state="$(mktemp -d /tmp/t20.XXXXXX)"
config="$suite/tasks/task$task/task.$robot.yaml"
python "$suite/prepare_stock_cli.py" "$task" --robot "$robot" \
    --dataset-root "$mirror" --state-root "$state"
HOME="$state/h" XDG_CACHE_HOME="$state/h/.cache" EMBODICHAIN_DATA_ROOT="$state/d" \
python .agents/skills/add-task-program/scripts/inspect_deployment.py \
    "$config" --strict-contracts
```

For an offline machine, prefetch all 60 deployments on a connected machine
with the command below. Transfer the mirror without changing its directory
layout, set `TASK20_DATASET` to its root and add `--offline` to the preparation
command above. To prefetch just one deployment, include its task number and
`--robot` in the download command.

```bash
python "$suite/prepare_stock_cli.py" --dataset-root "$mirror" --download-only
```

Without `--state-root` only the selected model inputs are staged under the
ignored `assets/` directory. Keep the relative robot tree intact. A fresh
`--state-root` also restores the registry, frozen collision meshes and exact
grasp-label subsets. Use a separate empty state directory for every run.
For deployments with labels, `--state-root` also loads the selected Default
scene headlessly. Run this step with simulator access. The download-only
step does not load the simulator.

Task20 keeps the original revision 12 files from DexSim 0.7.0 under
`$state/labels/frozen/`. For revision 13 on DexSim 0.7.0 or 0.7.1rc1, it
matches the mounted hand, mesh, collision settings, TCP and commands, then
checks each file's SHA-256 and the original command digest for width-aware
rows. The copies in `$state/labels/` use the current keys and bind the same
rows to those keys. These copies are for reproducing this deployment only.
They have not undergone a new physical validation. Keep them out of the
shared grasp cache. If you have an older state, prepare a fresh one from the
same dataset cache.

Do not apply historical subset indices to newly sampled labels. The remaining
label and URDF recipes are provenance, not runtime dependencies.

## Run from reset

The following Bash example uses the same sensor and diagnostic choices as the
fixed-input demonstration checks. Start from the repository root. Use a short
checkout path to avoid exceeding the simulator's path limit. The simulator
must be able to access the GPU; the CLI planning device is CPU.

```bash
flags=()
case "$task-$robot" in
    1171-franka) flags=(--disable_sensor --filter-dataset-saving) ;;
    1171-*|117[2-9]-*|1180-*) ;;
    1181-tianji) flags=(--dataset-dir "$state/diagnostics") ;;
    1185-tianji) flags=(--filter-dataset-saving) ;;
    *) flags=(--disable_sensor --filter-dataset-saving) ;;
esac
HOME="$state/h" XDG_CACHE_HOME="$state/h/.cache" EMBODICHAIN_DATA_ROOT="$state/d" \
python -m embodichain run-task --gym_config "$config" --grasp-labels "$state/labels" \
    --seed 0 --device cpu --headless --renderer no-render --max_episodes 1 \
    --record_trajectory --trajectory_save_dir "$state/trajectory" --debug-mode "${flags[@]}"
```

Offline inputs do not guarantee identical physics. Inspect the resulting episode
and required postconditions; a zero exit status alone is not acceptance.

## Validation boundary

These are reproduction deployments, not full native qualifications.
Where the original full-task or shared-support outcome remains unavailable,
the existing acceptance declarations still fail closed. Projected command
completion, separate support windows, and a recorded video are not proof of
the original measured outcome. The pour tasks demonstrate motion, not liquid
transfer.

## Standalone Docker checks

### Four Tianji integration updates

The changes cover grasp and release timing for Task1181, approach and lift
distances for Task1182, grasp selection and coordinated motion for Task1186,
and two bottle transport waypoints for Task1188. Only those four integration
digests changed in the asset manifest. No task programs, acceptance criteria,
scene archives, robot packages or grasp labels changed.

Two offline Docker runs used the same 60 deployments, default physics, seed 0
and a 25 Hz control rate. The runtime was
[EmbodiChain main `bb69ce336`](https://github.com/DexForce/EmbodiChain/commit/bb69ce3368cd94f5590db827b72b20090b4af7bb)
with DexSim 0.7.0. Each trial started from reset without a recorded trajectory.

| Run | First-attempt demonstrations | First-attempt native `success=true` | Tianji demonstrations that failed on the first attempt |
| --- | ---: | ---: | --- |
| 1 | 55/60 | 28/60 | 1173, 1179, 1181, 1182, 1186 |
| 2 | 58/60 | 29/60 | 1181, 1184 |

Across both runs, **113/120 first attempts passed the demonstration checks**
(94.17%). Of the 60 deployments, 54 passed on the first attempt in both runs.
After six additional trials with unchanged inputs, run 1 reached **60/60
cumulative demonstration coverage** and 31/60 native successes. These trials
included two extra attempts for Task1181/Tianji and do not count toward the
first-attempt rate.

Task1181/Tianji can fail to plan the cup hover after grasping. In run 2,
Task1184/Tianji did not meet the bottle support requirement in the tray.
These results describe the tested revision and inputs, not a guarantee for
other seeds, later runtime revisions or the original full TaskSpec.

### Earlier standalone checks

**60/60 deployments met the demonstration criteria cumulatively**, 20 per
robot. This is not a first-attempt success rate. The tested runtime was
[EmbodiChain main `cdecb49ea`](https://github.com/DexForce/EmbodiChain/commit/cdecb49eab8a9d7962715a9a85f5faa64ff54719)
with Python 3.12.14, DexSim 0.7.0, Newton 1.8.0 and Torch 2.11.0+cu128.
Runs used default physics, seed 0 and 25 Hz.

After regenerating incompatible labels, 35/60 deployments passed. The other
25 failed again on an unchanged retry. We retained the 35 passing runs,
adjusted 16 integrations and changed only label selections for the other nine.
The first cold recheck passed 22/25. The three remaining Tianji deployments
(1182, 1186 and 1188) required further tuning. Each of the 25 repairs has two
passing reset runs with matching final inputs in separate offline containers.
The task programs, physical environments and acceptance criteria did not change.

The 60 selected episodes cover 1,152 segments and 197 post-policy checks.
Only 31 reported native `success=true`; 57 had at least one unavailable
historical outcome. These groups overlap. Task1181/Tianji also passed the
independent contact checks for both handovers. Task1186/Franka passed the
arm-clearance and support checks, not the historical 64 s qualification.

After publication, an anonymous download into an empty cache verified all
28 files, including five separately pinned dependencies. In a network-disabled
container, all 60 deployments restored successfully, passed strict inspection
and matched the recorded program hashes. This was an input check, not a new
physics run. The videos and earlier Conda results below are historical.

## Paired reset checks

The following checks refer to the previous archive-based layout. They are not
new simulation results for the standalone configuration files.

All 60 deployments passed strict static inspection and met the demonstration
criteria in both Conda and offline Docker. The runtime was EmbodiChain main
`c7a128a92ae537359501c94ae0d6e873864b0ac0`.
Use the [previous Task20 tree](https://github.com/DexForce/EmbodiChain/tree/f2ef5d5f848a87f5ff5aa8b8a3ca23da37d3625b/examples/gensim/task20) for historical commands.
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
