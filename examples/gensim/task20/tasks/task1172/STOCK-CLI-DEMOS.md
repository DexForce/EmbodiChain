# Task1172 stock-CLI demonstrations

These opt-in selectors reproduce the demonstration actions from reset: open
the drawer, put the apple and orange on the plate, close the drawer, and park.
The reference executions below used EmbodiChain main
`32eaf155aa91ce9e87359db6e0f0314d740e688e`, DexSim `0.7.0rc1`, the
`default` physics backend, seed 0, and 25 Hz. No recorded motion is an input.

| Embodiment | Reference execution | Max opening / closed position |
| --- | ---: | ---: |
| Franka | 63.80 s | 190.97 / 0.00 mm |
| UR10 | 63.60 s | 194.56 / 0.00 mm |
| Tianji | 68.08 s | 193.46 / approximately 0.00 mm |

An isolated repeat of UR10 with the frozen inputs, without grasp-label files,
reproduced the 63.60 s episode, 194.56 mm opening, and zero terminal opening.
The fruit each had an individual 1.52 s native support observation. This does
not mean they satisfied a common support window. The opt-in configurations
retain the unresolved shared support and original full-task outcomes; they
are not strict native qualifications.

In the [paired checks](../../README.md#paired-reset-checks), Tianji used
the same plate-relative offset for the orange hover and release, with
32 mm release clearance. It executed all 23 segments in 68.08 s in Conda
and 68.12 s in Docker.

## Run from the repository root

Stage the pinned Task1172 archive listed in
[`sources.yaml`](../../sources.yaml) at `examples/gensim/task20/assets/task1172`
using the [suite instructions](../../README.md#stage-assets-and-inspect-a-deployment).
Preserve the collision meshes and relative USD dependencies. For Tianji,
follow [the short-path staging step](../../README.md#stage-short-tianji-paths)
with `TASK20_TASK=1172` before using its selector.

Use an independent writable data root and a compatible installed runtime.
The standard robot asset resolver may need to prepare registry assets for
that data root. Keep contact sensors enabled. Run one simulator at a time
on a shared machine, under the workstation's resource supervisor.

```bash
(
  set -eu
  robot=ur10  # Or franka / tianji.
  config="examples/gensim/task20/tasks/task1172/task.$robot.stock-cli.yaml"
  root="$(mktemp -d)"
  export EMBODICHAIN_DATA_ROOT="$root/data"
  python examples/gensim/task20/prepare_stock_cli.py 1172
  python .agents/skills/add-task-program/scripts/inspect_deployment.py "$config" --strict-contracts
  python -m embodichain.lab.scripts.run_task \
    --gym_config "$config" --seed 0 --device cpu --headless --renderer no-render \
    --max_episodes 1 --record_trajectory --trajectory_save_dir "$root/native" --debug-mode
)
```

Use the recorded scene and segment evidence to check the episode. In
diagnostic mode a terminal validation failure can still produce a trajectory.
