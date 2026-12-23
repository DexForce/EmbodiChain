# DiffOpenArmDrawer-v1 · shac_eager

The deterministic policy passed 206 of 256 first episodes at 62,914,560 simulator steps. The evaluation used seed 777 and the original task at `7cbec2828`.

Use the agent files from this directory. Set `RECIPE` to its absolute path. Start each stage in a clean copy of `7cbec2828` with the same simulation dependencies. Run the commands from that checkout with its core and `extensions/src` on the Python path. Preserve the full training run directories and their configuration snapshots between stages. Each step count is cumulative. Keep the configured training budget so the learning rate follows the original schedule.

## Stage 1

```bash
git apply "$RECIPE/stage-1.patch"
python -m embodichain.learning.rl.train --config "$RECIPE/stage-1.yaml"
```

Use the checkpoint at 26,214,400 steps. Set `PREVIOUS` to the absolute path of this stage’s run directory before continuing.

## Stage 2

```bash
git apply "$RECIPE/stage-2.patch"
python -m embodichain.learning.rl.train --config "$RECIPE/stage-2.yaml" --resume "$PREVIOUS/checkpoints/diff_openarm_drawer_clamp_shac_eager_step_26214400.pt" --resume-scheduler restart
```

Use the checkpoint at 55,050,240 steps. Set `PREVIOUS` to the absolute path of this stage’s run directory before continuing.

## Stage 3

```bash
git apply "$RECIPE/stage-3.patch"
python -m embodichain.learning.rl.train --config "$RECIPE/stage-3.yaml" --resume "$PREVIOUS/checkpoints/diff_openarm_drawer_clamp_shac_eager_step_55050240.pt" --resume-scheduler restart
```

Use the checkpoint at 62,914,560 steps.

## Evaluation

Use `evaluation.yaml` with the final checkpoint in a clean original checkout. Reset the 256 environments with seed 777. Evaluate deterministic actions and freeze each world's success at its first termination or time limit. All 256 worlds must finish. Passing requires at least 205 successes.
