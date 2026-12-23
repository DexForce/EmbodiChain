# DiffSo101Keyboard-v1 · ppo

The deterministic policy passed 221 of 256 first episodes at 147,456 simulator steps. The evaluation used seed 777 and the original task at `7cbec2828`.

Use the agent files from this directory. Set `RECIPE` to its absolute path. Start each stage in a clean copy of `7cbec2828` with the same simulation dependencies. Run the commands from that checkout with its core and `extensions/src` on the Python path. Preserve the full training run directories and their configuration snapshots between stages. Each step count is cumulative. Keep the configured training budget so the learning rate follows the original schedule.

This run starts from random weights. The actor uses the original 1,422 observations. It identifies the next key from the target and typed text, estimates key travel by matching observed key positions to the supplied layouts, and uses the arm Jacobian to convert learned motions into joint offsets.

The policy learns the press depth, lateral speed, clearance, wrist correction and finger command. The training reward encourages clearance when changing keys and releasing the previous press between repeated characters. Evaluation uses the original keyboard dynamics, reward and success rule.

The moving jaw stays near the closed end of its joint range. The policy learns the final gap to reduce neighboring key presses.

## Stage 1

```bash
git apply "$RECIPE/stage-1.patch"
git apply "$RECIPE/keyboard-policy.patch"
python keyboard_policy.py --config "$RECIPE/stage-1.yaml"
```

Use the checkpoint at 147,456 steps.

## Evaluation

Use `evaluation.yaml` with the final checkpoint in a clean original checkout. Reset the 256 environments with seed 777. Evaluate deterministic actions and freeze each world's success at its first termination or time limit. All 256 worlds must finish. Passing requires at least 205 successes.

In the clean evaluation checkout, apply only the policy with `git apply "$RECIPE/keyboard-policy.patch"`. Register it before constructing the policy and loading its checkpoint. Use the original task reward and termination conditions.

```python
import keyboard_policy
keyboard_policy.register()
```
