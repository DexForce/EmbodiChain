# Task1171: UR10 and Tianji stock CLI demonstration

The opt-in `task.ur10.stock-cli.yaml` and `task.tianji.stock-cli.yaml` execute from reset with the standard Task Program CLI. They use the Task1171 archive in [`sources.yaml`](../../sources.yaml), in its original layout. These demonstrations do not replace the original acceptance criteria. The [Franka stock CLI sample](README.md) has its own notes.

The tested runtime is EmbodiChain main `32eaf155aa91ce9e87359db6e0f0314d740e688e` (runtime tree identical to PR head `8609643263b13640b8f44fc0c92c60bbe15127fb`), with DexSim `0.7.0rc1` and seed 0. Do not install wheels or invoke scripts from the scenario archive. The reference passes used a dedicated data root and a single native simulator process at a time.

## Run from the repository root

Stage the pinned Task1171 archive following the verification and extraction commands in the [suite README](../../README.md). The asset destination is `examples/gensim/task20/assets/task1171`; do not substitute its visualization meshes for collision meshes. For each case, provide a writable data root initialized with the archived `task20-light-20261126/task1171/main-native/local_data` input cache. Use a fresh run output location; move neither the archived inputs nor any existing run.

```bash
(
  set -eu
  suite="examples/gensim/task20"
  robot="ur10"  # Repeat with tianji in a clean run directory.
  task="$suite/tasks/task1171/task.$robot.stock-cli.yaml"
  run="$suite/runs/task1171-$robot"
  assets="$suite/assets/task1171"
  mkdir -p "$suite/runs"
  mkdir "$run"
  cp -a "$assets/task20-light-20261126/task1171/main-native/local_data" "$run/data"
  export EMBODICHAIN_DATA_ROOT="$PWD/$run/data"
  python examples/gensim/task20/prepare_stock_cli.py 1171
  python ".agents/skills/add-task-program/scripts/inspect_deployment.py" "$task" --strict-contracts
  python -m embodichain.lab.scripts.run_task \
    --gym_config "$task" --seed 0 --device cpu --headless --renderer no-render \
    --max_episodes 1 --record_trajectory --trajectory_save_dir "$run/trajectory" --debug-mode
)
```

Leave contact sensors enabled. The diagnostic recording intentionally retains the native trajectory even when the original required acceptance capabilities are unavailable. Neither selector needs a sampled grasp cache for its calibrated pickups.

- **UR10:** The can uses its archive-matched TCP grasp and performs the roll above the tray to avoid striking the bottle. Its can and cup closing commands are independent. The upright bottle uses an exact object-local grasp with stock `Pick`.
- **Tianji:** The can uses the Tianji-specific fixed grasp and its authored upright targets. The bottle and cup use their calibrated contact and transfer targets. The right wrist aligns above the cup before descending, avoiding the approach sweep that tipped it.

## Evidence boundary

Both runs completed the visible can-to-tray, bottle-to-tray and cup-to-coaster actions from reset. The trace shows individual three-second native support windows for all three objects. The final strict result still reports `shared_native_support_window` and `original_full_task_native_acceptance` as unavailable. These are demonstration runs, not full original acceptance. Do not interpret a file, CLI exit code, or kinematic capture as a strict physics pass. The patch contains configuration and instructions only; assets, trajectories and videos are not included.
