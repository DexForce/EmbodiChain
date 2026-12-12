# Neural Motion Generator integration

NMG planning uses an optional external provider and an explicit model bundle.
The bundle contains a manifest, physical control specification, tensor signature,
artifact hashes, and weights, PT2 and/or ONNX artifacts. No trained bundle is
included or downloaded by the examples. Historical v1 policies cannot be loaded
through this interface; use their frozen software for historical reproduction.

## Responsibilities

`nmg.models.ConstraintPolicy` consumes named physical tensors. Its preprocessing
and physical constants are part of the model. `nmg.deployment.ModelBundle`
validates metadata and hashes, while `NeuralMotionGenerator` owns the shared
online/offline task state machine. The integration provider binds those public
interfaces to `embodichain.lab.sim.motion.planners.NeuralPlanner`.

EmbodiChain's `embodichain.learning.inference.TensorGraphExecutor` remains a
generic graph host. It has no NMG observation layout, goal progression or robot
model. ONNX is inference-only. The PT2 host preserves autograd through supported
Torch operations; this does not imply every exported operator has a derivative.
CUDA ONNX execution binds tensors directly on the device and retains ORT's
normal run-end synchronization and internal buffer cleanup. It does not promise
a synchronization-free deployment loop.

## Use a bundle

Install the NMG integration and its required backends, then register its public
factory when using source checkouts:

```python
from nmg.integrations.embodichain import register_provider
from embodichain.lab.sim.motion.planners import NeuralPlannerCfg

register_provider()
config = NeuralPlannerCfg(
    robot_uid="my_robot",
    provider="nmg",
    provider_config={
        "bundle_path": "/path/to/model-bundle",
        "format": "weights",
        "task_config": {"goal_capacity": 12, "steps_per_goal": 30},
    },
)
```

Use `format="pt2"` or `format="onnx"` only when the bundle includes that
artifact. ONNX additionally needs a compatible ORT backend; the
[policy-deploy extra](../../../quick_start/install.md#optional-policy-deployment-policy-deploy)
installs GPU ORT. Native weights/PT2 loading through NMG does not require EC's
graph host. An optional `expected_manifest_sha256` in provider configuration
pins an independently trusted manifest digest.

The bundle's joint order, limits and named frames must match the robot.
`provider_config.bindings` maps model names to scene joints/reference/TCP links
for assembled robots, including two arms using one compatible single-arm model.
Complete task capacity is independent of the model's visible window. Missing
providers, invalid signatures and unsupported physical mappings raise errors.

## Examples

```bash
embodichain run-example sim/motion/planners/nmg/franka --bundle-path /path/to/franka-bundle --format weights --headless --device cpu
embodichain run-example sim/motion/planners/nmg/franka --bundle-path /path/to/franka-bundle --scenario closed-loop-perturbation --headless --device cpu
embodichain run-example sim/motion/planners/nmg/dual_franka_free_space --bundle-path /path/to/franka-bundle --headless --device cpu
```

PiPER requires its own compatible six-joint bundle. The examples do not imply
such trained weights have been released. `--check-only` validates the supplied
bundle without simulation. `--video output.mp4` records playback; a renderer is
required even with CPU physics. `--web --keep-open` opens browser visualization.

Free-motion examples apply arrival-preserving retiming. Feedback examples
acknowledge commands with measured observations through the public NMG runtime;
raw online commands have no offline retiming guarantee. A joint disturbance is
recorded only if the second goal remains active long enough for injection.
Reports distinguish planning, timing, measured arrivals and physical playback;
no historical v1 measurements are claimed for these examples.

See the [planner guide](../../../overview/sim/motion/planners/neural_planner.md)
and the repository's `examples/sim/motion/planners/nmg/README.md` for options and
production test locations.
