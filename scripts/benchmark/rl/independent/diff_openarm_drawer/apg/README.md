# DiffOpenArmDrawer-v1 · apg

The deterministic policy passed 256 of 256 first episodes at 221,184 simulator steps. The evaluation used seed 777 and the original task at `7cbec2828`.

Use the agent files from this directory. Set `RECIPE` to its absolute path. Start each stage in a clean copy of `7cbec2828` with the same simulation dependencies. Run the commands from that checkout with its core and `extensions/src` on the Python path. Preserve the full training run directories and their configuration snapshots between stages. Each step count is cumulative. Keep the configured training budget so the learning rate follows the original schedule.

This run trains APG from random weights with 192 environments and 12-step segments. The actor uses the original 31 observations. Its network learns eight outputs, including the gripper command. The action mapping uses the arm geometry, reduces the reach when the wrist is above or below the handle, and compensates for gravity using the task’s link masses and joint drive stiffness.

The training reward encourages clearance during approach, seating both pads, and a steady pull after grasping. The training patch leaves the dynamics and success check intact. Evaluation uses the unmodified clamp environment.

## Stage 1

```bash
git apply "$RECIPE/stage-1.patch"
git apply "$RECIPE/openarm-policy.patch"
python drawer_compensated.py --config "$RECIPE/stage-1.yaml"
```

Use the checkpoint at 221,184 steps.

## Evaluation

Use `evaluation.yaml` with the final checkpoint in a clean original checkout. Reset the 256 environments with seed 777. Evaluate deterministic actions and freeze each world's success at its first termination or time limit. All 256 worlds must finish. Passing requires at least 205 successes.

Apply only the policy patch in a clean checkout with `git apply "$RECIPE/openarm-policy.patch"`. Register the policy before constructing the evaluation runtime and loading the checkpoint.

```python
import drawer_compensated
drawer_compensated.register()
```
