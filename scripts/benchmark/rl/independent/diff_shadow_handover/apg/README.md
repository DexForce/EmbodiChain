# DiffShadowHandover-v1 · apg

The deterministic policy passed 208 of 256 first episodes at 15,728,640 simulator steps. The evaluation used seed 777 and the original task at `7cbec2828`.

Use the agent files from this directory. Set `RECIPE` to its absolute path. Start each stage in a clean copy of `7cbec2828` with the same simulation dependencies. Run the commands from that checkout with its core and `extensions/src` on the Python path. Preserve the full training run directories and their configuration snapshots between stages. Each step count is cumulative. Keep the configured training budget so the learning rate follows the original schedule.

## Stage 1

```bash
python -m embodichain.learning.rl.train --config "$RECIPE/stage-1.yaml"
```

Use the checkpoint at 7,864,320 steps. Set `PREVIOUS` to the absolute path of this stage’s run directory before continuing.

## Stage 2

```bash
git apply "$RECIPE/stage-2.patch"
python -m embodichain.learning.rl.train --config "$RECIPE/stage-2.yaml" --resume "$PREVIOUS/checkpoints/diff_shadow_handover_apg_step_7864320.pt" --resume-scheduler restart
```

Use the checkpoint at 12,582,912 steps. Set `PREVIOUS` to the absolute path of this stage’s run directory before continuing.

## Stage 3

```bash
git apply "$RECIPE/stage-3.patch"
# Same APG checkpoint, frozen input statistics and reduced exploration.
python -m embodichain.learning.rl.train --config "$RECIPE/stage-3.yaml" --resume "$PREVIOUS/checkpoints/diff_shadow_handover_apg_step_12582912.pt" --resume-scheduler restart
```

Use the checkpoint at 15,728,640 steps.

## Evaluation

Use `evaluation.yaml` with the final checkpoint in a clean original checkout. Reset the 256 environments with seed 777. Evaluate deterministic actions and freeze each world's success at its first termination or time limit. All 256 worlds must finish. Passing requires at least 205 successes.
