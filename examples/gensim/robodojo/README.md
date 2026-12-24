# RoboDojo GenSim scenes

The 50 deployments in [scenes](scenes) run through EmbodiChain's configured Task
Program entry point. Scene 12 uses Newton VBD for the garment and DexUni's MuJoCo
articulation solver. Scenes 14 and 42 use Newton DexUni for liquids. The other
scenes use Default.

## Configuration

- [Dual ARX5](components/dual_arx5.yaml) owns the robot, wrist and head
  cameras, IK and gripper profiles. Deployments select a named variant only
  when the hardware or calibration differs. For example, scene 12 selects
  `fabric_pads` and uses the paired gripper preset to release the hem.
- Common [environment and execution settings](components) are shared across
  tasks. Scene-specific reset events, collision geometry and initial poses
  stay with their tasks. Each `task.yaml` declares its physics backend or
  selects an environment that declares it.
- Each `integration.yaml` binds scene objects, contact frames and supported
  operations. The adjacent `program.json` sequences semantic calls. Grasp
  frames use object coordinates, placement targets use their supports and
  `park` resolves from the robot's initial joint positions. Tasks with native
  evaluation components include an `evaluation.yaml`.
- [Scene 19](scenes/19/program.json) requires segment-level `wait_before`
  support. The conveyor runs until the matching object reaches the pickup
  area. The program then plans its single `pick` from the observed pose.

## Interpreting a successful run

Check the final rules in each deployment before using completion as a label
for a demonstration. [Scene 03](scenes/03/evaluation.yaml) checks both T blocks
after the swap. [Scene 05](scenes/05/evaluation.yaml) checks the base position,
the horizontal offsets and the support heights of the ordered stack.
[Scene 17](scenes/17/evaluation.yaml) checks the headset bridge, the laptop in
its slot and the lid as well as both arms.

A completed program alone cannot establish every physical goal. Deployments
without an evaluation component need independent verification of the final
state. The reference replay also checks task-specific events during motion.

## Replay from an empty directory

Install EmbodiChain from this checkout with its simulation dependencies. This
revision uses DexSim Engine 0.7.0. Install the Hugging Face CLI for downloads.

Run from the repository root with any scene number from `01` through `50`.

```bash
set -euo pipefail
scene=21
repo=$(pwd)
prefix=examples/robodojo/v1
revision=870952c79695ffe8f7ab359f9476ea92902c1d2f
scratch=$(mktemp -d)

hf download DexForceAI/embodichain_data \
  "$prefix/common.zip" "$prefix/$scene.zip" "$prefix/SHA256SUMS" \
  --repo-type dataset --revision "$revision" --local-dir "$scratch/download"
assets="$scratch/download/$prefix"
(cd "$assets" && sha256sum --check --ignore-missing SHA256SUMS)

example="$repo/examples/gensim/robodojo"
replay="$scratch/scenes/$scene"
mkdir -p "$replay"
cp -R "$example/components" "$scratch/"
cp "$example/scenes/$scene/"* "$replay/"
python -m zipfile -e "$assets/common.zip" "$replay"
python -m zipfile -e "$assets/$scene.zip" "$replay"
ln -s "../scenes/$scene/assets" "$scratch/components/assets"
cd "$replay"
export EMBODICHAIN_DATA_ROOT="$PWD"

python -m embodichain affordance precompute-grasp-cache --gym-config task.yaml
python -m embodichain run-task --gym-config task.yaml \
  --headless --renderer no-render --disable-sensor --max_episodes 1 --debug-mode
```
