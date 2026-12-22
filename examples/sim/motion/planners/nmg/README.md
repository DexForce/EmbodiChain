# NMG bundle examples

These examples use Neural Motion Generator (NMG) for waypoint planning and
online tracking. See [Yang et al. (2026), arXiv:2612.18506](https://arxiv.org/abs/2612.18506)
for the method and the [NMG guide](../../../../../docs/source/resources/models/policy/nmg.md#references)
for the BibTeX entry.

Install the paired SDK and extensions with
`python -m pip install -e . -e ./extensions` from the checkout, or use
`python -m pip install 'embodichain[extensions]'` for a packaged release.
The official extension supplies `embodichain.extensions.models.policy.nmg`,
the `provider="nmg"` entry point and the robot presets. No private `nmg`
package is needed.

By default each example downloads a pinned Franka FR3
or PiPER V100 v3 bundle from [GS-World/nmg](https://huggingface.co/GS-World/nmg)
and checks the SHA-256 digests. Install ONNX Runtime for the default ONNX
backend or select `--format pt2` with PyTorch 2.11. For the earlier policies,
pass `--pretrained franka_v2` or `--pretrained piper_v2` to the respective
waypoint example. The [NMG guide](../../../../../docs/source/resources/models/policy/nmg.md#discover-and-prepare-a-bundle)
also covers the UR5 and Tianji Marvin bundles. To use a local bundle,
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

## Moving targets with one shared model

```bash
embodichain run-example sim/motion/planners/nmg/dynamic_tracking --robot franka --format pt2 --output tracking.json
embodichain run-example sim/motion/planners/nmg/dynamic_tracking --robot piper --format onnx --modality joint
embodichain run-example sim/motion/planners/nmg/dynamic_tracking --robot ur5 --format onnx
embodichain run-example sim/motion/planners/nmg/dynamic_tracking --robot tianji_left --format pt2
```

`NeuralMotionGenerator.step()` takes a new pose or joint target every 50 ms.
Two rows of one policy follow targets with a 0.5 s phase difference.
For Tianji, both rows use left-arm kinematics. See the [Marvin example](../../../../../docs/source/resources/models/policy/nmg.md#share-a-tianji-marvin-left-arm-bundle)
for the right shoulder transform in a physical pair.
The example uses differentiable FK and ideal command following without a
simulator. Use `--urdf` for a local robot description. The JSON compares
the moving-phase TCP position error, peak speed and acceleration for both
values of `stop_required`. Each run requests settling for the final 2 s.
PT2 also reports gradients of the difference in TCP y positions with respect
to the reference amplitude and both arm delays after eight ticks.

See the [tracking guide](../../../../../docs/source/resources/models/policy/nmg.md#track-moving-targets)
for the named inputs and measurements. The planner calls `rollout()` to
advance fixed goals and synchronize paired arrivals. For the perturbation
examples, the live control loop calls `planner.provider.step()` on the measured
state with `stop_required=True` and `sample_dt=sim.sim_config.physics_dt`.
It sends one position and velocity target per physics step and carries
the returned `NMGState` across goals. The injected state reset also resets
the interpolation reference to the displaced joint positions.

## Joint limits and PT2 gradients

Free-motion plans use arrival-preserving retiming. Compare the default demo
limits (0.6 rad/s and 1.5 rad/s²) with tighter bounds on the same eight goals.

```bash
embodichain run-example sim/motion/planners/nmg/franka --format pt2 --headless --device cpu --no-playback --output baseline.json
embodichain run-example sim/motion/planners/nmg/franka --format pt2 --headless --device cpu --no-playback --velocity-limit 0.4 --acceleration-limit 1.0 --output limited.json
```

Compare `duration_s`, `planned_peak_velocity_rad_s` and
`planned_peak_acceleration_rad_s2` in the two reports. Each flag accepts a
scalar or one number per arm joint. These bounds affect offline timing and
also feed the live policy and integrator in the feedback scenario. Check
measured joint motion separately from the drive targets.

For PT2 input gradients, see the [NMG integration guide](../../../../../docs/source/resources/models/policy/nmg.md#pt2-input-gradients).
The simulation demos use inference mode by default.

Tests live in `tests/learning/inference/test_executor.py`,
`tests/sim/motion/planners/test_neural_provider.py`, and
`tests/sim/motion/planners/test_nmg_onnx_provider.py`.
