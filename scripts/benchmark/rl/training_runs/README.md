# Learning curves and run records for differentiable RL

One training run is one task, one method and one seed, in a directory of its own. `run_one` trains it, evaluates every checkpoint on held-out start states while it trains, stops it once it has passed, repeats the last evaluation with scaled physics parameters and writes `run_record.json`. `summarize_runs` and `metric_figures` read nothing but those records. `measure_engine` measures the simulation of a task with random actions and needs no training.

`scripts/benchmark/rl/differentiable_rl.py` trains every run to the end and evaluates one checkpoint. This package evaluates every checkpoint instead, which gives the success-rate curve against environment steps and against training time, the steps and time to the first pass, and a run that ends early once it has passed. Both evaluate with `embodichain.learning.rl.evaluation.evaluate_episodes`.

All commands run from the repository root in the environment that trains (`import embodichain` works); `metric_figures` also needs Matplotlib. `summarize_runs` and `metric_figures` read only the records and use no GPU, but they are imported through `scripts.benchmark.rl` and need that environment too.

## Rules of a benchmark run

| Item | Rule |
|---|---|
| Seeds | Five per task and method. Any five different seeds; all five are reported. |
| Task and trainer settings | The agent config of the task and method. Rewards and trainer settings may differ between methods. |
| Evaluation | Outside the training process; `trainer.enable_eval` is `false`, so the training time holds no evaluation. |
| Checkpoints | The same interval in environment steps for every method of a task (`--checkpoint-steps`). |
| Evaluation starts | 256 parallel environments reset with seed 777. The first episode of every environment counts and the policy acts deterministically. Every evaluation builds its own environment, so state a task keeps across resets (a curriculum level, start-state weights) does not pass from one checkpoint to the next. |
| Evaluation deployment | The gym config of the training, or the task's deployment for evaluation if it has one (`--test-gym-config`; `env.eval.yaml` of the Kuka-Allegro tasks). The same for every run of a task: `summarize_runs` and `metric_figures` refuse a task whose runs were evaluated on different gym configs. |
| Pass | At least 205 of the 256 episodes succeed (80%). Any checkpoint counts. |
| End of a run | After the first passing checkpoint two more checkpoints are evaluated, then the training is stopped. A run that never passes trains its whole budget. |
| Timings | Comparable only between runs on an exclusive GPU of the same model. The record keeps the GPU's load at the start of the run. |

## One run

```bash
python -m scripts.benchmark.rl.training_runs.run_one runs/cartpole/apg_s0 \
  --agent embodichain/extensions/tasks/configs/tasks/classic_control/diff_cartpole/agents/apg.yaml \
  --seed 0 --checkpoint-steps 524288
```

`--agent` writes `runs/cartpole/apg_s0/agent.yaml`: the given agent config with the seed, `enable_eval: false` and the checkpoint interval (`save_frequency_updates`; a `save_freq` of the config is set to 0, so that there is one interval). Without `--agent` the `agent.yaml` already in the directory is run as it is.

`run_one` exits with a non-zero code when one of its steps could not run and when the training failed. A training that failed after it had saved a checkpoint still gets its record, with `end: failed`; one that saved none leaves no record.

| Option | Effect |
|---|---|
| `--resume` | Continue an interrupted run in the same directory from its last checkpoint. Steps and training time carry on; evaluated checkpoints are not evaluated again. For a run whose training had already finished, the trainer starts once more without training, and the missing evaluations, the sweep and the record are made. |
| `--test-gpu N` | Run the evaluations on another GPU. Without it they share the GPU with the training and slow it down. |
| `--test-gym-config FILE` | Evaluate and sweep on this gym config instead of the one the training uses. |
| `--friction` | Sweep every friction coefficient as well as every body mass (tasks with contact). |
| `--sweep GROUP=F1,F2,...` | Sweep these parameter groups and factors instead. |
| `--no-sweep` | Skip the parameter sweep. |
| `--extra-checkpoints K` | Evaluate `K` checkpoints after the first passing one before stopping (default 2). |
| `--pass-count N` | Successes at which an evaluation passes (default 205). |
| `--batch N` | Most checkpoints one evaluation process takes (default 4). |
| `--poll SECONDS` | Wait between two looks for a new checkpoint (default 20). |
| `--commit SHA` | Commit to record when the code is not a git checkout. |
| `-- <arguments>` | Passed on to `python -m embodichain.learning.rl.train`. |

Files in the run directory:

| File | Written by | Content |
|---|---|---|
| `agent.yaml` | `run_one --agent` | The training config of the run. |
| `start.json` | `collect_run start` | Per training process: start time, the step of the checkpoint it resumed from, commit, uncommitted changes, package versions, GPU model and its load. |
| `train.log`, `outputs/<exp_name>_<stamp>/` | the trainer | Log; `checkpoints/<exp_name>_step_<steps>.pt`, `configs/train.yaml`, `configs/gym.yaml`, `logs/<exp_name>/events.out.tfevents.*`. |
| `tests/<checkpoint>.json` | `score_worlds` | Successes, mean return and mean length of one checkpoint, and success, return and length of every episode. |
| `tests.log` | `run_one` | Output of the evaluation processes. |
| `tests_beyond/` | `run_one` | Evaluations of checkpoints saved after the run ended. They are not part of the run. |
| `train.rc` | `run_one` | Exit code of the training process. |
| `sweep/<checkpoint>__<group>_x<factor>.json` | `score_worlds --sweep` | The same evaluation with one parameter group scaled. |
| `run_record.json` | `collect_run record` | The record of the run. |

The steps can be run one at a time:

```bash
python -m scripts.benchmark.rl.training_runs.collect_run start <run dir>      # right before the training command; add --resumed-from <checkpoint> when it resumes
python -m scripts.benchmark.rl.training_runs.score_worlds agent.yaml <checkpoint> ... --out-dir tests   # add --gym-config <file> to evaluate on another deployment
python -m scripts.benchmark.rl.training_runs.score_worlds agent.yaml <checkpoint> --out-dir sweep --sweep body_mass=0.5,0.6,0.7,0.8,0.9,1.0,1.1,1.2,1.3,1.4,1.5
python -m scripts.benchmark.rl.training_runs.collect_run record <run dir>
```

The training time of a checkpoint is the time of its file minus the start time of its process. Make the record on the machine that wrote the checkpoints, or copy them with their file times.

## The record

`run_record.json` has one entry per evaluated checkpoint and everything needed to tell two runs apart.

| Field | Source |
|---|---|
| `schema` | Version of the record layout, 1. |
| `task`, `algorithm`, `seed` | `configs/gym.yaml` (`id`) and `configs/train.yaml` saved by the trainer. |
| `run_dirs` | Names of the run directory and of the directories of its continuations, if they were trained elsewhere. |
| `code_and_machine_captured_at` | `start`, or `record` when the run has no `start.json` entry with them and they were taken while the record was made. |
| `code` | `start.json`: `commit`, `uncommitted_changes`, and the versions of `python`, `embodichain`, `dexsim`, `torch`, `warp-lang`, `newton`, `mujoco` and `mujoco-warp`. |
| `machine` | `start.json`: the `nvidia-smi` row of the GPU that `trainer.device` is on, before the training started: `gpu_index`, `gpu` (model), `gpu_memory_used_mib`, `gpu_utilization_pct`. |
| `task_settings` | `num_envs`, `episode_steps`, `physics_dt`, `physics_steps_per_control`, `control_dt` from the two saved configs; `observation_shape`, `action_shape`, `environment`, `gym_config_sha256` from the `metadata` of the last checkpoint. |
| `train_config` | The whole `configs/train.yaml` as the trainer saved it. A `gym_config` that was given relative to the agent file is an absolute path here. |
| `steps_per_update`, `budget_steps`, `checkpoint_every_steps`, `trainer_tests_enabled` | Derived from `train_config.trainer`. The budget is what the trainer of the run trains: the differentiable trainer stops at `total_timesteps` if the config has it and after `iterations` updates otherwise; the on-policy trainer runs `iterations` rollouts and does not read `total_timesteps`. One update collects `num_envs` times the rollout length: `update_horizon`, else `segment_length`, else 16 steps for the differentiable trainer, times `gradient_accumulation_steps` in the rollout modes `complete` and `checkpointed_bptt`; `buffer_size`, else `rollout_steps`, else 2048 steps for the on-policy trainer. |
| `segments` | One entry per training process: `run_dir`, `output_dir`, `start_epoch`, `exit_code` (`train.rc`, known for the last process; one that ended before it created its output directory has no entry, and its exit code shows in `end` only), `resumed_from_step`, first and last checkpoint step (`null` for a process that ended before its first checkpoint). A run that was never interrupted has one. |
| `tests` | One entry per evaluated checkpoint, by step: `step` (checkpoint file name), `train_seconds` (file time minus process start, plus the time of the checkpoint the process resumed from), `success`, `success_rate`, `mean_return`, `mean_length` (`tests/*.json`), the `checkpoint` file, the index `segment` of its process and the result `file`. |
| `test` | `worlds` and `seed` (one value each: `collect_run record` refuses a run whose evaluations or sweeps differ in them), `gym_config` (the gym config the evaluations ran on if it is not the one of the training, else `null`; a packaged task config is named by its repository-style path `embodichain/extensions/tasks/configs/...` however it was passed, any other file by its absolute path), `pass_count`, `extra_checkpoints_after_pass`. |
| `first_pass` | `step` and `train_seconds` of the first entry of `tests` with `success >= pass_count`, or `null`. |
| `held_after_pass` | Whether the `extra_checkpoints_after_pass` entries after it passed too; `null` when the run never passed or has fewer entries after it. |
| `last` | The last entry of `tests`: the checkpoint the run ends with. |
| `end` | `budget`: the last evaluated checkpoint is at the training budget. `stopped_after_pass`: the run passed and was stopped, by the rule or from outside. `stopped_before_pass`: it was stopped from outside without a pass. `failed`: the training process ended with an error before the budget and before the stop rule was met. |
| `untested_checkpoint_steps`, `checkpoints_after_last_test` | Checkpoints before the last evaluated one without an evaluation (should be empty), and the number saved after it. |
| `trainer_log` | `tb_summary` over the trainer's TensorBoard files up to the last evaluated step: `segments` (processes with a log), `steps`, `seconds`, `sps` between the first and last log line, `trainer_tests` (evaluations inside the trainer, 0 by the rules), `skipped` updates, the largest `nonfinite` and `clipped` action-gradient fractions, `grad_p10`, `grad_p90`, `grad_max` of the action-gradient norm. |
| `whole_run_steps_per_s` | `last.step / last.train_seconds`; start-up and compilation are included. |
| `sweeps` | Per parameter group: `factor`, `step`, `success` of every swept evaluation (`sweep/*.json`). |

## Metrics

| Metric | Read from | Shown as |
|---|---|---|
| Success rate against environment steps | `tests[].step`, `tests[].success_rate` | Curve with a band over seeds, `sample_efficiency.png` |
| Success rate against training time | `tests[].train_seconds`, `tests[].success_rate` | Curve with a band over seeds, `training_efficiency.png` |
| Steps and time to the first pass | `first_pass` | Table |
| Held after the first pass | `held_after_pass` | Table |
| Area under the success-rate curve | `tests`, over the smallest budget among the methods of a task | Table |
| Training throughput | `trainer_log.sps`, `whole_run_steps_per_s` | Table |
| Robustness to a parameter change | `sweeps.<group>` | Curve with a band over seeds: `robustness.png` for `body_mass`, `robustness_<group>.png` for any other group. The table has the worst drop for body-mass factors 0.8 to 1.2 and needs the factors 0.8, 1.0 and 1.2 |
| Gradient health during training | `trainer_log.skipped`, `nonfinite`, `clipped`, `grad_*` | Per-run CSV (`skipped_updates`, `nonfinite_grad_max`, `clipped_grad_max`, `grad_p10`, `grad_p90`, `grad_max`) |
| Simulation throughput, forward and with backward | `measure_engine`: `forward`, `both` | Curves, `forward_throughput.png`, `backward_throughput.png` |
| Memory of a rollout and its backward pass | `measure_engine`: `both.<steps>[].peak_bytes` | Curves, `memory.png` |
| Gradient against finite differences | `measure_engine --grad-check`: `gradient.<steps>.relative_error` | Curve with a band over environments, `gradient_quality.png` |

A band is the range over the seeds of a method and the line their mean, from the latest first evaluation to the latest last evaluation of the seeds. A seed that stopped earlier keeps its last value.

## Summary and figures

```bash
python -m scripts.benchmark.rl.training_runs.summarize_runs runs/*/*/run_record.json --out summary.csv --report summary.md
python -m scripts.benchmark.rl.training_runs.metric_figures --records runs/*/*/run_record.json --engine engine/cartpole/*.json --out figures
```

`summary.csv` has one row per run; the columns are explained at the top of `summarize_runs.py`. `summary.md` has one row per task and method with the mean and range over seeds. The figures have one panel per task. The method name comes from the training config: `PPO`, `APG`, `SHAC (Eager)`, `SHAC (CG)`, `AHAC`, `Grad-AdvDR`. A run on another deployment of the task than its `env.yaml` carries the variant of the gym config's file name, such as `PPO [isaaclab_reward]` for `env.isaaclab_reward.yaml`, and is drawn dashed in the colour of its method. Records with the same task and method name are taken as the seeds of one configuration, so two agent configs of one method on the same gym config have to be summarized in separate calls. A seed that was swept with other factors than the first seed of its method is left out of the robustness figure, with a note on the terminal.

## Engine measurements

One set per task, independent of seeds and of training. One process measures one number of parallel environments; pass the agent config of a differentiable method.

```bash
python -m scripts.benchmark.rl.training_runs.measure_engine <agent.yaml> --envs 4096 --out engine/cartpole/envs_4096.json
python -m scripts.benchmark.rl.training_runs.measure_engine <agent.yaml> --envs 256 --out engine/cartpole/envs_256.json --grad-check
```

Each process writes the JSON result and a Markdown report next to it. Wall time is `time.perf_counter()` with PyTorch and Warp synchronized around every pass; the first pass of every shape warms up and the median of `--repeats` passes is reported. Memory is the peak of PyTorch's CUDA allocator over a rollout and its backward pass; memory allocated outside PyTorch is not included. A rollout length is skipped once twice the last peak would pass `--cap-gb` (default 10).

## Limits

- The parameter sweep scales every entry of one parameter group of the MuJoCo-Warp differentiable backend, on top of the values the task has set itself (a randomized mass, friction or gain stays in force). Most tasks declare no physics parameters, so there is no public call for it; `score_worlds.ParameterGroupScale` wraps the parameter binding of the environment's step executor (`env.unwrapped._executor`) for the evaluation. Tasks that declare parameters under `env.differentiation.params` can also be evaluated at their bounds with `differentiable_rl.py --eval-ood-corners`.
- The sweep does not reach a copy of a parameter that a task keeps for itself. The Kuka-Allegro tasks compute the force that holds their parked objects from their own copy of the object mass, so a mass sweep is not consistent there.
- Scaling `body_mass` scales the mass entries. Whether the backend rescales rotational inertia with them is not checked.
- Peak memory of a training run is not recorded.
- Tasks with camera observations are not covered: like the evaluation of `differentiable_rl.py`, `score_worlds` and `measure_engine` build the environment without a renderer.
- A run is one training process on one GPU. With distributed training (several ranks) the steps per update and the budget derived from the config would be too small.
- Up to `--batch` checkpoints are evaluated by one process, each in an environment of its own, so a run can be told to stop a few checkpoints late; their evaluations go to `tests_beyond/` and the record ends at the right checkpoint.
