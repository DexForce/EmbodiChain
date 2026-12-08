# GenSim Task20 reproduction bundles

This guide covers the published Task Program bundles for Task1171 through
Task1190 on Franka, UR10 and Tianji. The files are archived reproductions, not
installed task deployments: use the extracted bundle's `reproduce.py`, not
`embodichain run-task`. A native run replans from reset; review footage is not
an input or a new physical pass.

## Release and coverage

[Hugging Face release tree][release] at `e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7` contains
60 archive paths for 20 tasks by three configurations. The [qualification
index][manifest] lists 57 paths; the three Task1186 paths point to a single
review-only archive outside that index. The [task inputs][descriptions] and
[scene images][images] are published separately.

The table reports **previously published native passes**, not runs performed
for this guide. For Task1171 through Task1189 (except Task1186), each task's three
paths contain the same archive: download one copy and select the robot at
launch. Task1190 is different: its three files have the same basename but
different hashes, so download the file from the required robot directory and
keep each archive in a separate directory.

| Task | Task goal | Franka | UR10 | Tianji |
| --- | --- | --- | --- | --- |
| `1171` | Right the can, stock the tray and place the cup on the coaster. | [3/3][1171-franka] | [3/3][1171-ur10] | [3/3][1171-tianji] |
| `1172` | Move two fruits to a plate and close the drawer. | [3/3][1172-franka] | [3/3][1172-ur10] | [3/3][1172-tianji] |
| `1173` | Set the cup, tilt the coffee pot and ring the service bell. | [3/3][1173-franka] | [3/3][1173-ur10] | [3/3][1173-tianji] |
| `1174` | Cycle the cup through the coffee machine and serving tray. | [3/3][1174-franka] | [3/3][1174-ur10] | [3/3][1174-tianji] |
| `1175` | Store the can and bottle in the upper drawer. | [3/3][1175-franka] | [3/3][1175-ur10] | [3/3][1175-tianji] |
| `1176` | Store the block and cube, then press the confirmation button. | [3/3][1176-franka] | [3/3][1176-ur10] | [3/3][1176-tianji] |
| `1177` | Turn the oven knob and unload the bowl from the sliding tray. | [3/3][1177-franka] | [3/3][1177-ur10] | [3/3][1177-tianji] |
| `1178` | Clear the cup and bottle, then carry the empty tray with both arms. | [3/3][1178-franka] | [3/3][1178-ur10] | [3/3][1178-tianji] |
| `1179` | Set the bowl and cup in the tray, then tilt the kettle toward the bowl. | [3/3][1179-franka] | [3/3][1179-ur10] | [3/3][1179-tianji] |
| `1180` | Clear the cup and store the spoon in the cutlery drawer. | [3/3][1180-franka] | [3/3][1180-ur10] | [3/3][1180-tianji] |
| `1181` | Set the cup and hand over the bottle and spoon to their mats. | [3/3][1181-franka] | [3/3][1181-ur10] | [3/3][1181-tianji] |
| `1182` | Tilt the measuring cup, move the bowl and relocate the measuring cup. | [3/3][1182-franka] | [3/3][1182-ur10] | [3/3][1182-tianji] |
| `1183` | Set the bowl and spoon, turn the timer and press start. | [3/3][1183-franka] | [3/3][1183-ur10] | [3/3][1183-tianji] |
| `1184` | Press stop, turn the speed knob and stock the equipment tray. | [3/3][1184-franka] | [3/3][1184-ur10] | [3/3][1184-tianji] |
| `1185` | Unload the oven tray and arrange the bowl and cup. | [3/3][1185-franka] | [3/3][1185-ur10] | [3/3][1185-tianji] |
| `1186` | Review the tabletop fruit-transfer and loaded-plate carry variant. | [Review][1186-franka] | [Review][1186-ur10] | [Review][1186-tianji] |
| `1187` | Set the cup, tilt the kettle and move the cup into the serving tray. | [3/3][1187-franka] | [3/3][1187-ur10] | [3/3][1187-tianji] |
| `1188` | Tilt the bottle toward the cup and hand the cup to the other arm. | [3/3][1188-franka] | [3/3][1188-ur10] | [3/3][1188-tianji] |
| `1189` | Right the fallen cup, press start and move it to the serving tray. | [3/3][1189-franka] | [3/3][1189-ur10] | [3/3][1189-tianji] |
| `1190` | Store the block and hand the bottle into the right drawer. | [2/2][1190-franka] | [2/2][1190-ur10] | [3/3][1190-tianji] |

The pouring tasks in this table describe pouring **motions**; the bundle
results are not evidence of measured liquid transfer.

## Run an indexed bundle

Use Linux x86-64, a compatible NVIDIA driver with an available GPU and an
initialized Python 3.12 Conda environment named `embodichain` with the
project's base dependencies installed. The [installation guide][install]
covers environment setup. The bundle runners use pinned runtime wheels
without fetching dependencies at launch; they are not full environment
installers. Follow the bundle's resource checks and use a short extraction
path. The main indexed batch records EmbodiChain `f3b68e10b`; Task1190 records
`2c422afc6`. The bundles use DexSim `0.6.1rc1` and Newton `1.8.0`.
Bundled components retain their own licenses, including the proprietary DexSim
wheel.

Example: download the pinned Task1172 archive for Franka, verify its
SHA-256, extract it into a fresh directory and run once. For another task,
select the table link and use its filename and SHA-256 from
[`packages.json`][manifest]. Check the Hub file's scan status before running
downloaded code.

```bash
(
  set -e
  conda activate "embodichain"

  revision="e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7"
  root="https://huggingface.co/datasets/DexForceAI/embodichain_data/resolve/${revision}/gen_sim_assets/task20"
  robot="franka"
  archive="task1172-reproduction-f3b68e10b.tar.zst"
  digest="ca507fd270b8ad68effb3d57df605f8633e043a0dfea9be1c11298b5766d3d87"

  curl --fail --location --output "$archive" "$root/$robot/$archive"
  printf '%s  %s\n' "$digest" "$archive" | sha256sum --check -
  mkdir "t1172-franka"
  tar --zstd -xf "$archive" -C "t1172-franka"
  cd "t1172-franka"

  python -sBuP reproduce.py --check-inputs
  python -sBuP reproduce.py --robot "$robot" --runs 1 --run-id "franka-01"
)
```

`--check-inputs` validates the inputs, not the physics. Run from the extracted
archive, keep the selected `--robot` explicit, and use a new `--run-id` for
each independent repeat. Open the bundle's README and inspect the output
directory reported by the runner for execution and physical acceptance
receipts. A start denied by the resource guard is not a completed trial.

### Task1173: separate Newton wheel

Download the [Newton 1.8.0 wheel][newton] beside the archive and check its
SHA-256 against [the index][manifest]. The archive's `external-newton.json`
records the same expected file. The replacement archive retains its previous
basename, so verify the archive's SHA-256 even if it is already on disk. In
the extracted directory, with the environment active:

```bash
wheel="../newton-1.8.0-py3-none-any.whl"
python -sBuP reproduce.py --newton-wheel "$wheel" --check-inputs &&
  python -sBuP reproduce.py --newton-wheel "$wheel" --robot "franka" --runs 1 --run-id "franka-01"
```

### Task1186: tabletop review only

The review archive records a tabletop fruit-transfer variant, not a formal
pass of the original Task1186. Its SHA-256 is
`7e6017d0791cde6feea868db830fdb4e17639104710f1343897491c909c464a1`, identical at all three paths. The
archive includes deployment inputs and the runner, not SDK wheels or earlier
trajectories. Its `manifest.json` pins the five required wheels and base
environment versions. The bundled README explains how to obtain the
EmbodiChain, DexSim and Newton wheels from the published [Task1172
archive][1172-franka] and the other two wheels from [MuJoCo 3.17.0][mujoco]
and [MuJoCo Warp 3.17.0][mujoco-warp]. Verify wheel hashes before use.

With the wheel directory prepared and the environment active, run from the
extracted Task1186 directory. Select `franka`, `ur10` or `tianji` and choose
a fresh output path for each command:

```bash
robot="franka"
python -sBuP reproduce.py --robot "$robot" --wheel-dir "../runtime-wheels" --output "./${robot}-check" --check &&
  python -sBuP reproduce.py --robot "$robot" --wheel-dir "../runtime-wheels" --output "./${robot}-review" --review
```

`--review` replans and runs from reset, but success means that review capture
completed, not that strict full-task acceptance passed. Check
`tabletop/runs/<robot>-r001/` below the output path for the native receipts.
Qualification mode without `--review` still applies the original gates.

[release]: https://huggingface.co/datasets/DexForceAI/embodichain_data/tree/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20
[manifest]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/packages.json
[descriptions]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/task_descriptions.json
[images]: https://huggingface.co/datasets/DexForceAI/embodichain_data/tree/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/demo_image
[newton]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/dependencies/newton-1.8.0-py3-none-any.whl
[install]: https://dexforce.github.io/EmbodiChain/main/quick_start/install.html
[mujoco]: https://pypi.org/project/mujoco/3.17.0/#files
[mujoco-warp]: https://pypi.org/project/mujoco-warp/3.17.0/#files
[1171-franka]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/franka/task1171-reproduction-f3b68e10b.tar.zst
[1171-ur10]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/ur10/task1171-reproduction-f3b68e10b.tar.zst
[1171-tianji]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/tianji/task1171-reproduction-f3b68e10b.tar.zst
[1172-franka]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/franka/task1172-reproduction-f3b68e10b.tar.zst
[1172-ur10]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/ur10/task1172-reproduction-f3b68e10b.tar.zst
[1172-tianji]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/tianji/task1172-reproduction-f3b68e10b.tar.zst
[1173-franka]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/franka/task1173-reproduction-f3b68e10b.tar.zst
[1173-ur10]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/ur10/task1173-reproduction-f3b68e10b.tar.zst
[1173-tianji]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/tianji/task1173-reproduction-f3b68e10b.tar.zst
[1174-franka]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/franka/task1174-reproduction-f3b68e10b.tar.zst
[1174-ur10]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/ur10/task1174-reproduction-f3b68e10b.tar.zst
[1174-tianji]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/tianji/task1174-reproduction-f3b68e10b.tar.zst
[1175-franka]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/franka/task1175-reproduction-f3b68e10b.tar.zst
[1175-ur10]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/ur10/task1175-reproduction-f3b68e10b.tar.zst
[1175-tianji]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/tianji/task1175-reproduction-f3b68e10b.tar.zst
[1176-franka]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/franka/task1176-reproduction-f3b68e10b.tar.zst
[1176-ur10]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/ur10/task1176-reproduction-f3b68e10b.tar.zst
[1176-tianji]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/tianji/task1176-reproduction-f3b68e10b.tar.zst
[1177-franka]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/franka/task1177-reproduction-f3b68e10b.tar.zst
[1177-ur10]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/ur10/task1177-reproduction-f3b68e10b.tar.zst
[1177-tianji]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/tianji/task1177-reproduction-f3b68e10b.tar.zst
[1178-franka]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/franka/task1178-reproduction-f3b68e10b.tar.zst
[1178-ur10]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/ur10/task1178-reproduction-f3b68e10b.tar.zst
[1178-tianji]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/tianji/task1178-reproduction-f3b68e10b.tar.zst
[1179-franka]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/franka/task1179-reproduction-f3b68e10b.tar.zst
[1179-ur10]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/ur10/task1179-reproduction-f3b68e10b.tar.zst
[1179-tianji]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/tianji/task1179-reproduction-f3b68e10b.tar.zst
[1180-franka]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/franka/task1180-reproduction-f3b68e10b.tar.zst
[1180-ur10]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/ur10/task1180-reproduction-f3b68e10b.tar.zst
[1180-tianji]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/tianji/task1180-reproduction-f3b68e10b.tar.zst
[1181-franka]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/franka/task1181-reproduction-f3b68e10b.tar.zst
[1181-ur10]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/ur10/task1181-reproduction-f3b68e10b.tar.zst
[1181-tianji]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/tianji/task1181-reproduction-f3b68e10b.tar.zst
[1182-franka]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/franka/task1182-reproduction-f3b68e10b.tar.zst
[1182-ur10]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/ur10/task1182-reproduction-f3b68e10b.tar.zst
[1182-tianji]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/tianji/task1182-reproduction-f3b68e10b.tar.zst
[1183-franka]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/franka/task1183-reproduction-f3b68e10b.tar.zst
[1183-ur10]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/ur10/task1183-reproduction-f3b68e10b.tar.zst
[1183-tianji]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/tianji/task1183-reproduction-f3b68e10b.tar.zst
[1184-franka]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/franka/task1184-reproduction-f3b68e10b.tar.zst
[1184-ur10]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/ur10/task1184-reproduction-f3b68e10b.tar.zst
[1184-tianji]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/tianji/task1184-reproduction-f3b68e10b.tar.zst
[1185-franka]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/franka/task1185-reproduction-f3b68e10b.tar.zst
[1185-ur10]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/ur10/task1185-reproduction-f3b68e10b.tar.zst
[1185-tianji]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/tianji/task1185-reproduction-f3b68e10b.tar.zst
[1186-franka]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/franka/task1186-reproduction-2c422afc6.tar.zst
[1186-ur10]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/ur10/task1186-reproduction-2c422afc6.tar.zst
[1186-tianji]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/tianji/task1186-reproduction-2c422afc6.tar.zst
[1187-franka]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/franka/task1187-reproduction-f3b68e10b.tar.zst
[1187-ur10]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/ur10/task1187-reproduction-f3b68e10b.tar.zst
[1187-tianji]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/tianji/task1187-reproduction-f3b68e10b.tar.zst
[1188-franka]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/franka/task1188-reproduction-f3b68e10b.tar.zst
[1188-ur10]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/ur10/task1188-reproduction-f3b68e10b.tar.zst
[1188-tianji]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/tianji/task1188-reproduction-f3b68e10b.tar.zst
[1189-franka]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/franka/task1189-reproduction-f3b68e10b.tar.zst
[1189-ur10]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/ur10/task1189-reproduction-f3b68e10b.tar.zst
[1189-tianji]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/tianji/task1189-reproduction-f3b68e10b.tar.zst
[1190-franka]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/franka/task1190-reproduction-2c422afc6.tar.zst
[1190-ur10]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/ur10/task1190-reproduction-2c422afc6.tar.zst
[1190-tianji]: https://huggingface.co/datasets/DexForceAI/embodichain_data/blob/e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7/gen_sim_assets/task20/tianji/task1190-reproduction-2c422afc6.tar.zst
