# Task1171: UR10 and Tianji stock CLI demonstration

The opt-in `task.ur10.yaml` and `task.tianji.yaml` execute from reset with the standard Task Program CLI. They use the shared Task1171 scene package pinned by the [suite manifest lock](../../sources.yaml). These demonstrations do not replace the original acceptance criteria. The [Franka stock CLI sample](README.md) has its own notes.

The tested runtime is EmbodiChain main `32eaf155aa91ce9e87359db6e0f0314d740e688e` (runtime tree identical to PR head `8609643263b13640b8f44fc0c92c60bbe15127fb`), with DexSim `0.7.0rc1` and seed 0. Do not install wheels or invoke scripts from the scenario archive. The reference passes used a dedicated data root and a single native simulator process at a time.

## Run from the repository root

Use the [shared preparation and launch steps](../../README.md#stage-assets-and-inspect-a-deployment) with `task=1171` and `robot=ur10` or `robot=tianji`.

## Evidence boundary

Both runs completed the visible can-to-tray, bottle-to-tray and cup-to-coaster actions from reset. The trace shows individual three-second native support windows for all three objects. The final strict result still reports `shared_native_support_window` and `original_full_task_native_acceptance` as unavailable. These are demonstration runs, not full original acceptance. Do not interpret a file, CLI exit code, or kinematic capture as a strict physics pass. The patch contains configuration and instructions only; assets, trajectories and videos are not included.
