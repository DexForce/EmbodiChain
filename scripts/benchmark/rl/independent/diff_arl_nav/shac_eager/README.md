# DiffArlNav-v1 · shac_eager

The deterministic policy passed 206 of 256 first episodes at 5,079,040 simulator steps. The evaluation used seed 777 and the original task at `7cbec2828`.

Use the agent files from this directory. Set `RECIPE` to its absolute path. Start each stage in a clean copy of `7cbec2828` with the same simulation dependencies. Run the commands from that checkout with its core and `extensions/src` on the Python path. Preserve the full training run directories and their configuration snapshots between stages. Each step count is cumulative. Keep the configured training budget so the learning rate follows the original schedule.

## Stage 1

```bash
python -m embodichain.learning.rl.train --config "$RECIPE/stage-1.yaml"
```

Use the checkpoint at 4,915,200 steps. Set `PREVIOUS` to the absolute path of this stage’s run directory before continuing.

## Stage 2

```bash
python -m embodichain.learning.rl.train --config "$RECIPE/stage-2.yaml" --resume "$PREVIOUS/checkpoints/diff_arl_nav_shac_eager_step_4915200.pt" --resume-scheduler restart
```

Use the checkpoint at 5,079,040 steps.

## Evaluation

Use `evaluation.yaml` with the final checkpoint in a clean original checkout. Reset the 256 environments with seed 777. Evaluate deterministic actions and freeze each world's success at its first termination or time limit. All 256 worlds must finish. Passing requires at least 205 successes. Set the navigation task's fixed level to 0 before resetting.

A fresh process reproduced the same 206 successful worlds with seed 777. Additional evaluations scored 209/256 with seed 778 and 205/256 with seed 779. Only seed 777 determines the benchmark result.
