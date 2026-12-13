# Task1171 / Franka stock-CLI sample

`task.franka.stock-cli.yaml` is an opt-in reproduction of the can set-down,
withdrawal, and regrasp sequence, followed by placing the bottle and cup.
It uses the standard configured Task Program launcher, without recorded motion,
package-local Python, or bundled SDK wheels as inputs.

The sample requires three seconds of native support for the upright can on
the table before the second grasp. Its terminal checks verify three seconds
of native support per object, in separate windows. It uses the calibrated
release and support tolerances in `task_program/integration.franka.stock-cli.yaml`.
This is distinct from the archived acceptance contract. The sample does not
qualify its original full-task acceptance or shared-support window.

## Prepare and run

Install this checkout in a Python 3.12 environment following the
[repository setup](../../../../../README.md#getting-started). The [paired checks](../../README.md#paired-reset-checks)
used EmbodiChain main `c7a128a9` and DexSim `0.7.0rc1`. The default physics
backend needs a compatible NVIDIA GPU even with `--device cpu` and rendering
disabled.

From the repository root, stage the Task1171 archive listed in
[`sources.yaml`](../../sources.yaml), or reuse it if already staged. The archive
contains configurations for other embodiments; only the Franka selector is
used by the following commands.

```bash
(
  set -eu
  suite="examples/gensim/task20"
  revision="e49ccb9bca0a5ab5fb6f6afdab1db97aa6b731a7"
  hf_root="https://huggingface.co/datasets/DexForceAI/embodichain_data/resolve/$revision/gen_sim_assets/task20"
  archive_path="franka/task1171-reproduction-f3b68e10b.tar.zst"
  sha="853364db962c57e73190b3de85578c9aeedebb7d26ff1d7ae647646a1cb977e2"
  assets="$suite/assets/task1171"

  mkdir -p "$suite/assets"
  mkdir "$assets"
  curl --fail --location --output "$assets/input.tar.zst" "$hf_root/$archive_path"
  printf '%s  %s\n' "$sha" "$assets/input.tar.zst" | sha256sum --check -
  tar --zstd --no-same-owner --no-same-permissions \
    --exclude='*.whl' --exclude='*.py' --exclude='*.pyc' --exclude='*.mp4' \
    -xf "$assets/input.tar.zst" -C "$assets"
)
```

Prepare labels with the same installation and data root that will run the
deployment. The first preparation can take several minutes. If interrupted,
rerun just the label command with the same output directory to reuse completed
labels. Do not substitute old label files for a missing cache key.

```bash
(
  set -eu
  suite="examples/gensim/task20"
  task="$suite/tasks/task1171/task.franka.stock-cli.yaml"
  run="$suite/runs/task1171-franka-stock-cli"
  cache_source="$suite/assets/task1171/task20-light-20261126/task1171/main-native/local_data"

  mkdir -p "$suite/runs"
  mkdir "$run"
  cp -a "$cache_source" "$run/data"
  export EMBODICHAIN_DATA_ROOT="$PWD/$run/data"

  python .agents/skills/add-task-program/scripts/inspect_deployment.py "$task" --strict-contracts
  python -m embodichain affordance label-grasps --gym-config "$task" --output-dir "$run/labels"
  python -m embodichain.lab.scripts.run_task \
    --gym_config "$task" --grasp-labels "$run/labels" \
    --seed 0 --device cpu --headless --renderer no-render --disable_sensor \
    --max_episodes 1 --filter-dataset-saving --record_trajectory \
    --trajectory_save_dir "$run/trajectory"
)
```

The expected output is `trajectory/traj_env0_000000.pt`. In
`meta.demo_episodes[0]`, check `completed`, `success`, and all 13 segment
results. The segment `metadata.post_policies` records the measured table,
tray, and coaster support windows. The can must have been released on the
table before the separate regrasp. After the bottle is released, the bottle
and can must both pass their support checks. Static validation, label
creation, and video replay are not substitutes for the native episode.

## Verified result

With a 25 mm approach and a narrower direction filter for the can grasp,
Franka executed all 13 segments in 78.88 s in each environment. The table,
tray and coaster support checks were unchanged.

## Earlier result on `32eaf155`

Two fresh-process runs from reset with seed 0 on an RTX 5060 Ti completed
all 13 segments in 86.32 simulated seconds each. The can passed its three
seconds of table support before regrasp. After bottle release, the bottle
and can each passed three seconds of support, and all three objects passed
their separate terminal support windows. After its initial tray support check,
the can tilted at most 0.56 degrees; the bottle's final tilt was 0.24 degrees.
