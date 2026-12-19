# Neural Motion Generator integration

EmbodiChain includes a built-in exported-graph `ModelBundle` provider (`provider="nmg"`)
that executes second-order physical-input NMG bundles (`manifest.json` + `policy.onnx` or `policy.pt2`) through `TensorGraphExecutor` (`format="onnx"` by default, or `format="pt2"`). Official `franka` and `piper` ONNX bundles
are downloaded and SHA256-verified from Hugging Face
(`DexForceAI/neural_motion_generator`) via `pretrained`, or loaded from local
disk via `bundle_path`.

## Responsibilities

The single-graph `policy.onnx` consumes named physical tensors; kinematic
preprocessing, candidate proposal, 2-step `6x6` Cholesky DLS refinement, and
physical constants are compiled inside the ONNX graph. EmbodiChain's
`embodichain.planning._nmg_onnx` validates `manifest.json` and artifact SHA256
digests, drives `embodichain.learning.inference.TensorGraphExecutor`, and runs
the second-order braking-box rollout and `100 Hz` quadratic trajectory
upsampling behind `embodichain.lab.sim.motion.planners.NeuralPlanner`.

## Use a bundle

With ONNX Runtime installed (see the
[policy-deploy extra](../../../quick_start/install.md#optional-policy-deployment-policy-deploy)
for GPU ORT), configure `NeuralPlannerCfg` with `pretrained` or `bundle_path`:

```python
from embodichain.lab.sim.motion.planners import NeuralPlannerCfg

config = NeuralPlannerCfg(
    robot_uid="my_robot",
    provider="nmg",
    provider_config={
        "pretrained": "franka",  # or "bundle_path": "/path/to/model-bundle"
        "task_config": {"goal_capacity": 12, "steps_per_goal": 75},
        "trajectory": {"dt": 0.01},
    },
)
```

An optional `expected_manifest_sha256` pins an independently trusted manifest
digest. `provider_config.bindings` maps model names to scene joints/reference/TCP
links for assembled or dual-arm robots.

## Examples

```bash
embodichain run-example sim/motion/planners/nmg/franka --headless --device cpu
embodichain run-example sim/motion/planners/nmg/piper --headless --device cpu
embodichain run-example sim/motion/planners/nmg/franka --scenario closed-loop-perturbation --headless --device cpu
embodichain run-example sim/motion/planners/nmg/dual_franka_free_space --headless --device cpu
```

Pass `--bundle-path /path/to/bundle` to override the default Hugging Face
pretrained download, or `--check-only` to validate the bundle without simulation.

See the [planner guide](../../../overview/sim/motion/planners/neural_planner.md)
and `examples/sim/motion/planners/nmg/README.md` for options and test locations.
