# NMG bundle examples

These examples use EmbodiChain's built-in `provider="nmg"` without the
external `nmg` package. The core SDK provides `embodichain.learning.inference.nmg`.
The simulation examples use robot presets from `embodichain-extensions`.
By default each example downloads a pinned Franka FR3
or PiPER V100 v2 bundle from [GS-World/nmg](https://huggingface.co/GS-World/nmg)
and checks the SHA-256 digests. Install ONNX Runtime for the default ONNX
backend or select `--format pt2` with PyTorch 2.11. To use a local bundle,
pass `--bundle-path` with a directory containing `manifest.json` and the selected
`policy.onnx` or `policy.pt2` file.

```bash
embodichain run-example sim/motion/planners/nmg/franka --check-only
embodichain run-example sim/motion/planners/nmg/franka --headless --device cpu
embodichain run-example sim/motion/planners/nmg/piper --headless --device cpu
embodichain run-example sim/motion/planners/nmg/franka --scenario closed-loop-perturbation --headless --device cpu
embodichain run-example sim/motion/planners/nmg/piper --scenario closed-loop-perturbation --headless --device cpu
embodichain run-example sim/motion/planners/nmg/dual_franka_free_space --headless --device cpu
embodichain run-example sim/motion/planners/nmg/dual_franka_interlock --headless --device cpu
embodichain run-example sim/motion/planners/neural_planner --headless
```

## Joint limits and PT2 gradients

Free-motion plans use arrival-preserving retiming. Compare the default demo
limits (0.6 rad/s and 1.5 rad/s²) with tighter bounds on the same eight goals.

```bash
embodichain run-example sim/motion/planners/nmg/franka --format pt2 --headless --device cpu --no-playback --output baseline.json
embodichain run-example sim/motion/planners/nmg/franka --format pt2 --headless --device cpu --no-playback --velocity-limit 0.4 --acceleration-limit 1.0 --output limited.json
```

Compare `duration_s`, `planned_peak_velocity_rad_s` and
`planned_peak_acceleration_rad_s2` in the two reports. Each flag accepts a
scalar or one number per arm joint. These bounds affect offline timing.
The feedback scenario uses the model's own control limits for live commands.

For PT2 input gradients, see the [NMG integration guide](../../../../../docs/source/resources/models/policy/nmg.md#pt2-input-gradients).
The demos use inference mode by default.

Tests live in `tests/learning/inference/test_executor.py`,
`tests/sim/motion/planners/test_neural_provider.py`, and
`tests/sim/motion/planners/test_nmg_onnx_provider.py`.
