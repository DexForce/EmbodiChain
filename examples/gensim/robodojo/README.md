# RoboDojo GenSim scenes

The 50 deployments in [scenes](scenes) run through EmbodiChain's configured Task
Program entry point. Scene 12 uses Newton VBD for the garment and DexUni's MuJoCo
articulation solver. Scenes 14 and 42 use Newton DexUni for liquids. The other
scenes use Default.

The robot, cameras and execution policies live in [components](components).
Each task selects its components and declares only deployment overrides.
An arm's `park` command resolves from the deployment's initial joint positions.
Each gripper has its own opening and closing preset. Scene 12 also has a
paired preset to release both hem corners together. Grasp frames are relative
to the object and placement targets are relative to their supports.

## Replay from an empty directory

Install EmbodiChain from this checkout with its simulation dependencies. The
reference validation used DexSim Engine 0.7.0rc1. Install the Hugging Face CLI
for asset download. The independent checker also uses `trimesh` and `shapely`.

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

## Independently verify the physical goal

After unpacking and preparing the grasp cache above, run the verifier in place
of `run-task`. It uses the same configuration and EmbodiChain demo executor.
Its step observer reads simulator state and writes the measured goal and program
outcomes to a JSON report. A successful exit requires both outcomes to pass.

```bash
python "$repo/examples/gensim/robodojo/verification/verify_scene.py" \
  "$scene" "$PWD" "$scratch/verification.json"
```

The measurement parameters and predicates are in [verification](verification).
The checker uses the assets mounted by the deployment, including the vase
collision surface in 07 and the simulation mesh and particle landmarks in 12.
For 21 it uses measured spring travel and return to count nine left red presses,
one center red press, and one final blue confirmation. For 14 and 42 the native
evaluation uses the same receiver and residual observations as collection.

The physical result and the reference step budget are separate report fields.
An episode can meet the physical goal after the original reference budget.
