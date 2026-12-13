# Task1173 stock-CLI demonstrations

These opt-in selectors reproduce cup placement, the pouring motion, pot
return, and the bell press and release from reset. No liquid transfer is
claimed. The reference executions below used EmbodiChain main
`32eaf155aa91ce9e87359db6e0f0314d740e688e`, DexSim `0.7.0rc1`, the
`default` physics backend, seed 0, and 25 Hz. No recorded motion is an input.

| Embodiment | Reference execution | Max tilt | Max bell press |
| --- | ---: | ---: | ---: |
| Franka | 64.20 s | 60.79° | 5.94 mm |
| UR10 | 52.12 s | 58.23° | 5.94 mm |
| Tianji | 60.24 s | 55.12° | 5.94 mm |

An isolated repeat of Tianji with the frozen inputs and two matching
grasp-label files ran for 59.08 s, reached 55.17° of tilt, and reproduced the
5.94 mm press and release. The cup and pot passed the separate terminal
support observations. The opt-in configurations retain the unresolved
shared support and original full-task outcomes; they are not strict native
qualifications.

For the [paired checks](../../README.md#paired-reset-checks), the Tianji
pot path uses a consistent world orientation for the cup reference frame.
Both runs executed all 12 segments (Conda 64.44 s, Docker 64.48 s).

## Run from the repository root

Stage the pinned Task1173 archive listed in
[`sources.yaml`](../../sources.yaml) at `examples/gensim/task20/assets/task1173`
using the [suite instructions](../../README.md#stage-assets-and-inspect-a-deployment).
Preserve the collision meshes and relative USD dependencies. For Tianji,
follow [the short-path staging step](../../README.md#stage-short-tianji-paths)
with `TASK20_TASK=1173` before using its selector.

Use an independent writable data root and a compatible installed runtime.
The standard robot asset resolver may need to prepare registry assets for
that data root. The frozen label binaries used by the references are not
in Git; the official label generator is the preparation path when matching
labels are not already available. The isolated repeat used the prepared
matching files rather than regenerating them. Do not substitute labels from
another robot, mesh, or cache key. Keep contact sensors enabled and run one
simulator at a time on a shared machine, under the resource supervisor.

```bash
(
  set -eu
  robot=tianji  # Or franka / ur10.
  config="examples/gensim/task20/tasks/task1173/task.$robot.stock-cli.yaml"
  root="$(mktemp -d)"
  export EMBODICHAIN_DATA_ROOT="$root/data"
  python examples/gensim/task20/prepare_stock_cli.py 1173
  python .agents/skills/add-task-program/scripts/inspect_deployment.py "$config" --strict-contracts
  python -m embodichain affordance label-grasps --gym-config "$config" --output-dir "$root/labels"
  python -m embodichain.lab.scripts.run_task \
    --gym_config "$config" --grasp-labels "$root/labels" --seed 0 \
    --device cpu --headless --renderer no-render --max_episodes 1 \
    --record_trajectory --trajectory_save_dir "$root/native" --debug-mode
)
```

Use the recorded scene and segment evidence to check the episode. In
diagnostic mode a terminal validation failure can still produce a trajectory.
