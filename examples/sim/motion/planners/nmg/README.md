# NMG bundle examples

These examples require an explicitly supplied NMG model bundle and the NMG
integration package. No trained weights are bundled or downloaded. Published
v1 ONNX files do not implement this contract.

A bundle contains its manifest, physical control specification and one or more
weights/PT2/ONNX artifacts. Its controlled joints, limits and named frames must
match the selected robot. Franka uses seven FR3 joints; PiPER needs a separately
trained or authored six-joint bundle matching the assembly in `_robots.py`.

```bash
embodichain run-example sim/motion/planners/nmg/franka --bundle-path /path/to/franka-bundle --format weights --check-only
embodichain run-example sim/motion/planners/nmg/franka --bundle-path /path/to/franka-bundle --format pt2 --headless --device cpu
embodichain run-example sim/motion/planners/nmg/piper --bundle-path /path/to/piper-bundle --format weights --headless --device cpu
```

The examples explicitly register NMG's provider. `--format onnx` additionally
needs a compatible ONNX Runtime installation; native weights and PT2 use Torch.
`--expected-manifest-sha256` accepts an independently trusted manifest digest.
The bundle reader verifies the artifact hashes. `--check-only` checks the bundle
without creating a simulator; provider/backend errors remain explicit at use.

The free-motion scenario plans the complete heterogeneous target sequence and
uses arrival-preserving retiming under `--velocity-limit` and
`--acceleration-limit`. Each accepts one scalar or one value per arm joint.
Reports distinguish geometric arrival, solved timing and measured playback.
These authored targets are integration examples, not a training distribution,
benchmark population or success-rate estimate.

```bash
embodichain run-example sim/motion/planners/nmg/franka --bundle-path /path/to/franka-bundle --velocity-limit 0.4 --acceleration-limit 1.0 --headless --device cpu
embodichain run-example sim/motion/planners/nmg/franka --bundle-path /path/to/franka-bundle --scenario closed-loop-perturbation --headless --device cpu
```

The feedback scenario uses `nmg.deployment.NeuralMotionGenerator` directly.
It acknowledges each command with a fresh observation; the runtime alone owns
progress, previous actions, deadlines and arrival decisions. An authored joint
disturbance is applied while the second goal remains active, when reached.
The report records whether that disturbance occurred and whether the goal was
subsequently reached. Online commands are raw policy commands and do not receive
the offline trajectory retimer's velocity/acceleration guarantee.

For paired demonstrations, one compatible single-arm model serves explicit
`left_arm`/`right_arm` scene bindings. The provider advances matching goals
through a shared barrier. Both arms use one timing law and shared completion
indices; individual first arrivals remain available for the waiting history.

```bash
embodichain run-example sim/motion/planners/nmg/dual_franka_free_space --bundle-path /path/to/franka-bundle --headless --device cpu
embodichain run-example sim/motion/planners/nmg/dual_franka_interlock --bundle-path /path/to/franka-bundle --headless --device cpu
```

The interlock demonstrates task-owned staging and proximity checks. It does
not add collision or shared-payload constraints to the NMG policy. Physical
success is reported separately from the planning result.

`--no-playback` reports only the generated plan. `--output report.json` retains
the report, including the verified manifest identity. `--video output.mp4`
records playback; a renderer is required. For a browser viewer use
`--web --keep-open`; native viewing uses `--keep-open` without `--headless`.
Automatic rendering selects no-render for headless runs without recording or
web viewing. Ctrl+C closes a kept-open viewer.

The generic example also accepts an explicit bundle:

```bash
embodichain run-example sim/motion/planners/neural_planner --bundle-path /path/to/franka-bundle --format weights --headless
```

The generic single-step graph host remains
`embodichain.learning.inference.TensorGraphExecutor`; complete NMG planning
uses the registered provider and the NMG runtime. Tests for those production
contracts live in `tests/learning/inference/test_executor.py`,
`tests/sim/motion/planners/test_neural_provider.py`, and NMG's bundle/runtime/
integration suites.
