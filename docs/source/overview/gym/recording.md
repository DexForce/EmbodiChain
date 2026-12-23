# Recording & Replay

Choose the output by what you will do with it. Training a policy, replaying
an action and inspecting a video require different data. You can enable
several outputs for the same episode.

| Goal | Mechanism | What it retains |
| --- | --- | --- |
| Train from demonstrations | `env.dataset` and {doc}`dataset_functors` | Selected episode rows in a dataset such as LeRobot. |
| Reproduce or inspect a trajectory | `record_trajectory` or `run-task --record_trajectory` | Replay state, actions and episode metadata. |
| Review the motion visually | `record_camera_data` in {doc}`event_functors` | Camera frames and a video. |
| Feed an RL update | A trainer-supplied rollout buffer | Synchronized batched transitions, rewards and masks. |
| Collect variations of an expert task | {doc}`/overview/generative_sim/expansion_engine` | Validated episodes with commit receipts and optional media. |
| Feed an online learner | {doc}`/features/online_data` | Samples from a producer's shared buffer. |

## Follow a completed episode

Consider one successful transfer and one failed transfer in a two-arena
expert run. Assume the recorder accepts successes only.

1. **Capture.** Each step writes the enabled in-memory buffers. An expert
   row stops growing when its segment sequence ends. The other row may
   continue.
2. **Select.** At reset the environment consumes the previous episode
   before clearing that row. Success filtering, collection choices and
   recording eligibility determine which rows can be saved.
3. **Submit.** The environment calls `DatasetManager.apply(mode="save", ...)`
   for selected rows. In this example only the successful transfer reaches
   the writer. An asynchronous writer may still have pending work.
4. **Finalize.** Leaving the environment context drains committed dataset and
   camera writes and releases writer resources. Uncommitted data is discarded.
   Handle dataset write errors at reset or close, and camera flush errors at
   `flush_recordings()` or close.

### Control the reset boundary

For an application that owns the episode boundary, use one of these
options on the live environment. The ordinary {doc}`automatic reset path
<runtime>` already consumes finished rows during `step()`. Avoid resetting
those rows a second time just to save them.

| Intent | Call |
| --- | --- |
| Finish the current batch and apply the configured save policy | `env.reset(options={"save_data": True})` |
| Discard an unfinished attempt and restart | `env.reset(options={"save_data": False})` |
| Restart only row 1 without saving it | `env.reset(options={"reset_ids": [1], "save_data": False})` |
| Explicitly submit row 0 for the dataset and reset both rows | `env.reset(options={"reset_ids": [0, 1], "commit_env_ids": [0]})` |

`commit_env_ids` is an explicit dataset selection, even when
`save_data=False`. It must contain unique IDs from the rows being reset.
It does not select the trajectory or camera rows. Context eligibility
still applies. For a normal save, setting `save_failed_episodes=True`
on any save term enables failed-row submission for all save terms.
The {doc}`expert executor </guides/run_task>` also checks for empty
episodes, exceptions and fragment eligibility.

Use `env.unwrapped.flush_recordings()` for `record_camera_data` video
recorders when an application needs a camera write barrier before closing: it
discards uncommitted live camera frames across all arenas and waits for
already-committed camera video writes to finish. Flushing cannot turn a live
buffer into a committed episode and does not drain `DatasetManager` writers;
asynchronous dataset writers drain and finalize on `env.close()` (or
`dataset_manager.finalize()`).

## Two buffer layouts

| | Expert or demonstration | RL training |
| --- | --- | --- |
| Time axis | Each arena has its own `rollout_steps` cursor. | The batch shares `current_rollout_step`. |
| Completed rows | Freeze a row and use its `valid` mask to select frames. | A row can begin the next episode while the batch advances. |
| Storage | Rectangular tensors with per-row valid lengths. Recorders omit padding. | An external rollout with an extra time slot for the successor state. |

The environment initializes episode storage when dataset recording requires
it. Set `init_rollout_buffer=True` to request storage independently.
`filter_dataset_saving` disables dataset saving for debugging.
A replay trajectory can be captured separately, even without a dataset.

When training on saved actions, check `rollout_action_semantics` and the
expert command schema. A policy request, an absolute joint target and a
position-plus-velocity command can describe the same movement with different
values and widths. See {doc}`action_functors`.

## Replay a pick-and-place run

Use the Franka deployment from {doc}`configuration` with the official
extensions, a rendering GPU and the {doc}`LeRobot dependencies </guides/lerobot>`.
The commands below select the Default variant for both labeling and replay.
For the Newton variant with a short transfer, see {doc}`/tutorial/data/record`.

Start in an empty directory. Generate the grasp labels for this robot and
cube before asking the expert to execute three transfers. Reuse the label
directory on later runs with the same hand, geometry and physics settings.

```bash
TASK=embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.franka.yaml
embodichain affordance label-grasps --gym-config "$TASK" \
    --physics default --output-dir outputs/grasps
embodichain run-task --gym_config "$TASK" --physics default --headless \
    --grasp-labels outputs/grasps --num_envs 1 --max_episodes 1 --seed 7 \
    --dataset-dir outputs/pick-data --record_trajectory \
    --trajectory_save_dir outputs/pick-motion
```

Look under `outputs/pick-data` for the numbered dataset directory. Check
`meta/info.json` for the frame count and `meta/embodichain_episodes.jsonl`
for success and segment boundaries. One run with seed 7 recorded six
segments in a single 943-frame episode at 25 Hz. The length can vary.

For replay, use the file in `outputs/pick-motion`. Replace the example
filename with the one printed by the recorder. The dataset filter keeps
playback from opening another dataset writer.

```bash
embodichain run-task --gym_config "$TASK" --physics default --headless \
    --num_envs 1 --filter_dataset_saving --replay --replay_mode dynamic \
    --replay_trajectory outputs/pick-motion/traj_env0_000000.pt
```

- **Dynamic** restores the initial scene and steps recorded actions through
  physics. Inspect the resulting measurements to evaluate the replay.
- **Kinematic** restores recorded states at each frame for visual inspection.
- **Control** lets an operator seek through recorded frames with
  `go_to_step()`.

### Which outputs support physical validation?

Not every recording or playback mode certifies physical behavior:

| Output or replay mode | Steps physics? | Supports physical validation? |
| --- | --- | --- |
| Camera video (`record_camera_data`) | Recorded during rollout | No — visual inspection only; does not verify reproducibility or task acceptance. |
| Kinematic or control replay (`--replay_mode kinematic` / `control`) | No | No — writes saved states for visual inspection or re-rendering without recomputing physical dynamics, rewards, or contacts. |
| Dynamic replay (`--replay_mode dynamic`) | Yes (`env.step()`) | Yes, when initial state, physics, assets, and recorded reset context match the original run; inspect measured task metrics rather than playback completion alone. |
| Measured task reports & Expansion Engine receipts | Yes | Yes — authoritative physical qualification evidence (`DemoEpisodeResult`, `execution_report.json`, and confirmed `committed` episode receipts). |

For measured configured RL replay, keep one arena, perform a full reset
and restore the recorded virtual target. A newly sampled goal changes
the task. The end of a file is a playback boundary, independent of task
acceptance. See {doc}`/guides/run_task` for replay compatibility and
{doc}`/guides/offline_expert_datasets` for dataset validation.
