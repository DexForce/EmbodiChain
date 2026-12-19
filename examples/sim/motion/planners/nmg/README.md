# NMG bundle examples

These examples run second-order physical-input NMG ONNX `ModelBundle`s through
EmbodiChain's built-in `provider="nmg"` (`--format onnx` by default, or `--format pt2`). By default, each
example downloads and SHA256-verifies the official pinned `franka` (7-DoF FR3)
or `piper` (6-DoF PiPER V100) bundle from Hugging Face
(`DexForceAI/neural_motion_generator`). Pass `--bundle-path` to use a local
bundle directory instead.

```bash
embodichain run-example sim/motion/planners/nmg/franka --check-only
embodichain run-example sim/motion/planners/nmg/franka --headless --device cpu
embodichain run-example sim/motion/planners/nmg/piper --headless --device cpu
embodichain run-example sim/motion/planners/nmg/franka --scenario closed-loop-perturbation --headless --device cpu
embodichain run-example sim/motion/planners/nmg/dual_franka_free_space --headless --device cpu
embodichain run-example sim/motion/planners/nmg/dual_franka_interlock --headless --device cpu
embodichain run-example sim/motion/planners/neural_planner --headless
```

Tests live in `tests/learning/inference/test_executor.py`,
`tests/sim/motion/planners/test_neural_provider.py`, and
`tests/sim/motion/planners/test_nmg_onnx_provider.py`.
