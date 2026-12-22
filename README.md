# Evidence for the training-run records PR

Figures, run records and measurements referenced by the pull request that adds `scripts/benchmark/rl/training_runs/`. This branch holds evidence only and shares no history with the code. It may be deleted once the pull request is merged or closed.

| Path | Content |
|---|---|
| `figures/` | Figures drawn by `metric_figures` from `records/` and `engine/` |
| `records/cartpole/<method>_s<seed>.json` | One `run_record.json` per run: PPO, APG and SHAC (Eager) on `DiffCartPole-v1`, seeds 0 to 4, written by `run_one` and built again from the run directories with the last commit of the pull request, which adds the field `test.gym_config` |
| `summary.csv`, `summary.md` | Output of `summarize_runs` over `records/` |
| `engine/envs_<N>.json`, `engine/envs_<N>.md` | Output of `measure_engine` for N parallel environments |
| `review/kuka_allegro_lift/` | Results of `score_worlds` for one Kuka-Allegro lift checkpoint on the evaluation deployment (`env.eval.yaml`), with the code `before/` and `after/` the last commit of the pull request: a plain evaluation (`plain.json`), a mass sweep with factor 1.0 (`body_mass_x1.json`) and the same weights evaluated twice in one process (`twice_first.json`, `twice_second.json`). The checkpoint does not lift yet (0 of 256), so the files are compared on `per_world` |
| `before/` | The same figures and summary for five seeds per method trained with the agent configs as shipped (a different checkpoint spacing per method, PPO evaluating inside its training process) and evaluated afterwards on the same 256 start states. These records were written by an earlier copy of the tools and name no commit; the training config in each of them equals the shipped agent config except for the seed and the experiment name |

The runs shared their GPUs with other jobs (utilization 54 to 100 % when a run started, 2 to 56 % when an engine measurement started), so times and throughputs show the shape of the curves, not the speed of the hardware.

To redraw the tables and figures from a checkout of the pull request:

```bash
python -m scripts.benchmark.rl.training_runs.summarize_runs records/cartpole/*.json --out summary.csv --report summary.md
python -m scripts.benchmark.rl.training_runs.metric_figures --records records/cartpole/*.json --engine engine/envs_*.json --out figures
```
