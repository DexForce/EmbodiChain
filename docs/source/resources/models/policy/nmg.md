# Neural Motion Generator integration

The built-in `provider="nmg"` runs the public Franka FR3 and PiPER V100 policies
without installing an external `nmg` package. The core SDK includes
`embodichain.learning.inference.nmg`. Standalone PT2 inference uses PyTorch.
For ONNX, install ONNX Runtime. The simulation demos also use the official
robot presets from `embodichain-extensions`.

Set `pretrained` to `"franka"` or `"piper"` to download a pinned v2 bundle from
[GS-World/nmg](https://huggingface.co/GS-World/nmg). The provider verifies
SHA-256 digests for the manifest and selected export. ONNX is the default.
Use `format="pt2"` for a PyTorch export.

For offline use, pass `bundle_path` with a directory containing `manifest.json`
and `policy.onnx` or `policy.pt2`. Choose one of `pretrained` and `bundle_path`.
The existing `embodichain.data.assets.download_neural_planner_checkpoint()`
function downloads a single file and returns its path. It defaults to
`v2/franka/policy.onnx` and still accepts custom repositories, filenames,
revisions and offline cache lookups.

## Responsibilities

The public `embodichain.learning.inference.nmg.ModelBundle` verifies the manifest and
export digests. `TensorGraphExecutor` runs one policy step on named physical
tensors. `MotionRuntime` integrates joint commands, advances goals and optionally
upsamples the trajectory. `NeuralPlanner` maps the scene frames and retimes the
result for execution.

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

## Retiming and joint limits

Offline NMG plans use arrival-preserving retiming by default. The policy sees
the original velocity and acceleration limits from the manifest throughout
the rollout. The planner then solves timing for the generated path. Each
unspecified limit defaults to the corresponding bundle value. Provider and
request bounds are intersected when both specify a limit. Robot speed caps
still apply. Use a scalar or one value per joint in scene control-part order.

```python
from embodichain.lab.sim.motion.planners import NeuralPlanOptions

options = NeuralPlanOptions(
    control_part="arm",
    constraints={"velocity": 0.4, "acceleration": 1.0},  # rad/s and rad/s²
)
```

For nominal timestamps set `"trajectory": {"constraints": None}` in
`provider_config` and leave request constraints unset. The raw rollout is also
available alongside a retimed plan in `result.policy_rollout_positions`.
Live feedback commands come directly from the policy runtime. Offline
retiming limits do not constrain those online commands.

## PT2 input gradients

A standalone PT2 graph uses frozen weights and follows PyTorch gradient mode.
Use PyTorch 2.11 for the published exports. ONNX supports inference only.
The same loaded executor can serve gradient and inference calls.

```python
import torch
from embodichain.learning.inference.nmg import ModelBundle

bundle = ModelBundle.from_pretrained("franka", format="pt2")
with bundle.load_executor(device="cpu") as policy:
    # A synthetic joint-goal observation with a fixed modality and goal window.
    inputs = {
        name: torch.zeros(1, *spec.shape[1:], dtype=spec.dtype)
        for name, spec in policy.signature.inputs.items()
    }
    q = torch.tensor([[0.0, -0.785, 0.0, -2.35, 0.0, 1.57, 0.785]])
    goal = (q[:, None] + 0.012).requires_grad_()
    inputs["joint_position"] = q
    inputs["target_joint_position"] = goal
    inputs["velocity_limit"] = torch.tensor([bundle.velocity_limit_rad_s])
    inputs["acceleration_limit"] = torch.tensor([bundle.acceleration_limit_rad_s2])
    inputs["tcp_position"][0] = torch.tensor([0.3, 0.0, 0.4])
    inputs["tcp_quaternion"][:, 0] = 1
    inputs["target_quaternion"][:, :, 0] = 1
    for key in ("valid", "joint_required", "stop_required"):
        inputs[key].fill_(True)
    action = policy(inputs)["normalized_action"]
    (gradient,) = torch.autograd.grad(action.sum(), goal)
    print(gradient)
    with torch.no_grad():
        inference = policy(inputs)["normalized_action"]
```

For a local bundle, use `ModelBundle.load(directory)` and explicitly pass
`"pt2"` to `load_executor`. For a rollout, set `enable_grad=True` when creating
the runtime or the planner. This selects PT2 when the format is omitted.
The following example assumes the demo's FR3 robot is at its home position.

```python
import torch
from embodichain.lab.sim.motion.planners import (
    NeuralPlanner, NeuralPlannerCfg, NeuralPlanOptions, PlanState,
)

planner = NeuralPlanner(NeuralPlannerCfg(
    robot_uid=robot.uid,
    sim_instance_id=sim.instance_id,
    provider="nmg",
    provider_config={"pretrained": "franka", "format": "pt2", "enable_grad": True},
))
try:
    start = robot.get_qpos(name="arm").detach().clone()
    goal = (start + 0.042).requires_grad_()
    targets = [PlanState.from_qpos(goal)]
    options = NeuralPlanOptions(control_part="arm", start_qpos=start)
    result = planner.plan(targets, options)
    if result.is_all_success():
        rows = torch.arange(goal.shape[0], device=goal.device)
        final_q = result.positions[rows, result.waypoint_indices[:, -1]]
        (gradient,) = torch.autograd.grad(final_q.sum(), goal)
    with torch.no_grad():
        inference = planner.plan(targets, options)
finally:
    planner.close()
```

Gradients describe continuous inputs along the chosen rollout. Goal switches,
termination indices, timing grid sizes and active constraint choices are
discrete. The retimer supports first-order gradients for fixed topology.
`NeuralPlanOptions` snapshots the start and constraints. For gradients with
respect to initial joints, use `MotionRuntime.from_bundle(bundle, enable_grad=True)`
and pass the initial tensor and a differentiable FK function to `rollout`.
Long rollouts retain activations for each step. Use `torch.no_grad()` for
inference and reset the runtime between independent requests.

## Examples

```bash
embodichain run-example sim/motion/planners/nmg/franka --headless --device cpu
embodichain run-example sim/motion/planners/nmg/franka --format pt2 --velocity-limit 0.4 --acceleration-limit 1.0 --no-playback --output limits.json --headless --device cpu
embodichain run-example sim/motion/planners/nmg/piper --headless --device cpu
embodichain run-example sim/motion/planners/nmg/franka --scenario closed-loop-perturbation --headless --device cpu
embodichain run-example sim/motion/planners/nmg/piper --scenario closed-loop-perturbation --headless --device cpu
embodichain run-example sim/motion/planners/nmg/dual_franka_free_space --headless --device cpu
embodichain run-example sim/motion/planners/nmg/dual_franka_interlock --headless --device cpu
```

The closed-loop examples use the planner's scene transforms. For PiPER,
the fixed connection between `link6` and `gripper_base` maps the solver tip to
the model frame. Both dual-arm examples use a larger Newton constraint buffer
to accommodate the two grippers.

Pass `--bundle-path /path/to/bundle` to override the default Hugging Face
pretrained download, or `--check-only` to validate the bundle without simulation.

See the [planner guide](../../../overview/sim/motion/planners/neural_planner.md)
and `examples/sim/motion/planners/nmg/README.md` for options and test locations.
