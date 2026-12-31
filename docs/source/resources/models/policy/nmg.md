# Neural Motion Generator integration

Neural Motion Generator (NMG) uses a closed-loop policy to reach joint and
end-effector goals in order. [Yang et al. (2026)](#references) describe how
to train a policy for each robot using its kinematics without demonstrations.

## Installation

The official `embodichain-extensions` package supplies
`embodichain.extensions.models.policy.nmg` for Franka FR3, PiPER V100,
UR5 and Tianji Marvin.
Install the matching SDK and extensions from the repository root. Reinstall
after updating the extension entry points.

```bash
python -m pip install -e . -e ./extensions
```

The extension registers `provider="nmg"` through `embodichain.neural_providers`.
The core SDK supplies the provider protocol and graph executor. A core-only
installation can still use other registered providers.

Standalone PT2 inference uses PyTorch. For ONNX, install ONNX Runtime.
Neither path requires the private `nmg` package or a running simulator.

Select a pinned bundle by setting `pretrained`. The provider downloads from
[GS-World/nmg](https://huggingface.co/GS-World/nmg). The provider verifies
SHA-256 digests for the manifest and selected export. ONNX is the default.
Use `format="pt2"` for a PyTorch export.

For offline use, pass `bundle_path` with a directory containing `manifest.json`
and `policy.onnx` or `policy.pt2`. Choose one of `pretrained` and `bundle_path`.
Use the extension's `download_pretrained_bundle()` to prepare both files.
It returns the directory you can pass to `bundle_path` or
`NeuralMotionGenerator.from_bundle()`.

## Discover and prepare a bundle

| Robot | v4 identifier | v3 identifier | v2 identifier | Arm joints |
| --- | --- | --- | --- | ---: |
| Franka FR3 | `franka` | `franka_v3` | `franka_v2` | 7 |
| PiPER V100 | `piper` | `piper_v3` | `piper_v2` | 6 |
| UR5 | `ur5` | `ur5_v3` | — | 6 |
| Tianji Marvin left arm | `tianji_left` | `tianji_left_v3` | — | 7 |
| DexForce W1 left arm | `w1_left` | — | — | 7 |

The unversioned identifiers now select v4. For reproducibility
with earlier runs, use the explicit `*_v3` or `*_v2` identifiers. Each revision has its own
cache directory. The v2 identifiers reuse the verified pre-v3 Franka and
PiPER directories, even if the Hub cache is unavailable. These releases
use the same physical-input manifest schema.

Read the pinned catalog to find the joint order, control interval, available
formats and checksums. This step and the cache probe use no Torch, ONNX Runtime
or Hugging Face client. A probe never creates a cache directory. It returns
`None` if the manifest or the selected export is missing or corrupt.

```python
from embodichain.extensions.models.policy.nmg.pretrained import (
    PRETRAINED_BUNDLES,
    download_pretrained_bundle,
    get_cached_bundle_path,
)

name, fmt = "franka", "pt2"
spec = PRETRAINED_BUNDLES[name]
print(spec.joint_names, spec.control_dt_s, tuple(spec.export_sha256))
directory = get_cached_bundle_path(name, format=fmt)
if directory is None:
    directory = download_pretrained_bundle(name, format=fmt)
```

Pass the same `cache_dir` to the probe, preparation and loader if an application
owns the cache. Otherwise they use `EMBODICHAIN_NMG_CACHE_DIR` or the default
NMG cache. `download_pretrained_bundle(..., local_files_only=True)` can stage
an export already present in the Hub cache. This operation writes verified
files but never loads the model. Open the prepared model only when needed.

```python
from embodichain.extensions.models.policy.nmg import NeuralMotionGenerator

with NeuralMotionGenerator.from_pretrained(
    name, format=fmt, local_files_only=True
) as model:
    print(model.model_spec.joint_names)
```

The catalog describes model inputs. The application still selects a compatible
robot and maps scene joints and coordinate frames.

## One policy for tracking and planning

`NeuralMotionGenerator` owns one verified graph and the model's physical
limits. It is also the official provider returned by `NeuralPlanner` for
`"nmg"`. Choose the interface according to who supplies the next target.

| Interface | Target selection | History and timing |
| --- | --- | --- |
| `model.step(observation, target, state)` | The caller supplies a new reference on every tick | The caller carries `NMGState` at the model control interval |
| `model.rollout(...)` | The model advances an ordered sequence on arrival | Each call starts an independent sequence with a step budget |
| `planner.plan(...)` | The planner packs scene targets and supplies forward kinematics | The provider runs `rollout()` and the planner retimes its result by default |

`ModelBundle` verifies the manifest and exports. Both control paths use the
same `TensorGraphExecutor`, velocity bounds and trapezoidal integration.
`model(inputs)` exposes the full named graph signature and returns only the
normalized action. Construct the model on its execution device and close it
after the last call. When using `planner.provider`, let the planner close it.

## Track moving targets

The v4 bundles accept the current target and one lookahead target per row.
The v2 and v3 bundles expose one slot. Check `model.bundle.window_capacity`
for the loaded model. Slot zero holds
the active target. Supply up to that capacity in path order and refresh the
window on each call. The caller advances the window. The stream has no
waypoint budget, arrival latch or group barrier. The independent sequence
capacity for `rollout()` defaults to 12 in `TaskConfig`.
These APIs require physical inputs. Flat v1 observations are unsupported.

The following loop assumes that `read_observation()` reports joints and TCP
in model coordinates, `moving_positions` yields a batch of references per
control tick, and `send_command` applies the command. The complete
`dynamic_tracking` example below supplies these values using differentiable FK.

```python
from embodichain.extensions.models.policy.nmg import NeuralMotionGenerator

with NeuralMotionGenerator.from_pretrained("franka", format="pt2") as model:
    state = None
    for position, settle in moving_positions:
        observation = read_observation()
        command, state = model.step(
            observation=observation,
            target={"target_position": position, "stop_required": settle},
            state=state,
        )
        send_command(command.joint_target, command.joint_velocity_target)
```

Use float32 tensors on the model device, in bundle joint order and the
policy reference frame. For the published models one tick is 0.05 s.
Provide the latest observation even when reusing history.

| Input | Shape and meaning |
| --- | --- |
| `joint_position`, optional `joint_velocity` | (B, J) in rad and rad/s. Measured velocity takes precedence over history. |
| `tcp_position`, `tcp_quaternion` | (B, 3) in metres and (B, 4) in xyzw order, including the bundle TCP offset |
| `target_position`, `target_quaternion`, `target_joint_position` | Supply at least one. Each accepts (B, D) or (B, C, D) with 1 ≤ C ≤ the bundle window capacity and D = 3, 4 or J respectively. Supply both position and quaternion for a pose. |
| `position_required`, `orientation_required`, `joint_required` | Default to the supplied targets. Use masks for different modalities per row. |
| `valid`, `stop_required` | Default to true and false respectively. Invalid rows brake toward rest. A stop requests settling at the current goal and leaves the stream open. |

A Python boolean or a boolean tensor of shape (B,) or (B, 1) applies across
the supplied slots. Use (B, C) for per-waypoint flags. A modality supplied
once applies only to slot zero. Unused capacity stays masked. For example,
with a two-slot bundle and (B, 3) positions, this window requests a pass
through the first target and a stop at the second.

```python
import torch

target = {
    "target_position": torch.stack((current, following), dim=1),
    "stop_required": torch.tensor(
        [[False, True]], device=current.device
    ).expand(current.shape[0], 2),
}
command, state = model.step(observation, target, state)
```

`NMGState` carries the last commanded velocity and normalized action.
Use `None` at the start or `model.init_state(q, v)` to seed a velocity.
Return the new state to the next call. A separate state per stream lets one
model serve interleaved requests. For two identical arms, stack their rows
in one batch and supply each arm's local reference on the same tick.
The task controls phase differences and any physical interaction.

For a fixed route with measured feedback, the caller owns the waypoint index.
Keep passing the current goal to `step()` with `stop_required=True`. After each
command, read the robot again, check the required position, orientation or
joint tolerances and check the settling speed. Advance the goal only when
these checks pass. Preserve `state` across goal changes.
The `closed-loop-perturbation` examples use this pattern with the model's
commanded velocity and measured joint positions. Passing `joint_velocity`
explicitly can change tracking accuracy depending on the feedback delay.

```bash
embodichain run-example sim/motion/planners/nmg/dynamic_tracking --robot franka --format pt2
embodichain run-example sim/motion/planners/nmg/dynamic_tracking --robot piper --format onnx --modality joint
embodichain run-example sim/motion/planners/nmg/dynamic_tracking --robot ur5 --format onnx
embodichain run-example sim/motion/planners/nmg/dynamic_tracking --robot tianji_left --format pt2
```

This example tracks two phase-shifted references with ideal command following.
It uses a URDF from the asset catalog or `--urdf` and requires no simulation.
The pose experiment generates targets by moving the first joint sinusoidally
with amplitude 0.16 rad and period 4 s. The second reference lags by 0.5 s.
Both rows start on their references, move for 80 ticks and hold the final
target for 40 more ticks with `stop_required=True`. The table gives the
moving-phase TCP position RMSE over both rows and the peak joint acceleration
over the run, measured with the pinned v3 PT2 exports on CPU.

| Robot | Moving stop flag | TCP RMSE (mm) | Peak acceleration (rad/s²) |
| --- | --- | ---: | ---: |
| Franka | False | 4.23 | 3.52 |
| Franka | True | 3.81 | 1.28 |
| PiPER | False | 4.64 | 3.88 |
| PiPER | True | 8.27 | 1.69 |
| UR5 | False | 2.58 | 3.80 |
| UR5 | True | 8.71 | 2.47 |
| Tianji left | False | 6.23 | 3.12 |
| Tianji left | True | 5.52 | 1.83 |

Requesting a stop on every tick reduced peak acceleration in all four runs.
The effect on position error varied by robot. Validate the choice for your
reference speed and feedback latency. The example models kinematics only. It does not evaluate contacts,
collision avoidance or hardware response. PT2 also differentiates the two
executed TCP y coordinates' difference after eight ticks with respect to
amplitude and both time delays.

## Roll out fixed waypoints

Use `targets` to supply a sequence of stops. Each entry uses the position,
quaternion or joint fields from `step()` and may specify per-row modality
masks. Each entry is a valid stop for every row. The `valid` and
`stop_required` flags belong to live tracking. The FK callback maps model
joints to (B, 4, 4) policy-frame TCP transforms.

This example assumes `q`, `first` and `last` have shape (2, J). The two arms
wait for each other at each stop. A new call starts from `initial_q` at
rest and leaves any live tracking states untouched.

```python
from embodichain.extensions.models.policy.nmg import NeuralMotionGenerator

with NeuralMotionGenerator.from_pretrained("franka", device=q.device) as model:
    result = model.rollout(
        initial_q=q,
        targets=[
            {"target_joint_position": first},
            {"target_joint_position": last},
        ],
        forward_kinematics=policy_frame_fk,
        groups=((0, 1),),
    )
```

Omit `groups` for independent progress. Groups partition the batch, and each
group must have equal goal counts. `result.arrival_indices` records each
row's first visit. An arm that drifts outside tolerance while braking resumes
tracking the same goal. The group advances only when every arm meets the goal
and stop tolerances on the same tick. If the group times out, its shared
`result.completion_indices` entry stays at -1 even for arms that arrived
earlier. Check `result.success` and use `result.lengths` to exclude padding.
The standalone rollout keeps nominal policy time, with
optional finer sampling via `sample_dt`.

For variable counts across rows or already packed planner inputs, omit
`targets` and pass all five tensors below. The planner uses this form.

| Argument | Shape and contents |
| --- | --- |
| `goal_position` | (B, K, 3) TCP positions in metres |
| `goal_quaternion` | (B, K, 4) TCP orientations in xyzw order |
| `goal_joint_position` | (B, K, J) model-order joints in radians |
| `goal_mask` | (B, K, 3) boolean flags for position, orientation and joints |
| `goal_count` | (B,) int64 count of valid leading goals for each row |

With packed inputs, the optional boolean `goal_stop_required` has shape (B, K).
Omitting it makes every waypoint a stop. Set intermediate entries to false
for fly-through. With `sample_dt=0.01` and a 50 ms control interval, the
rollout checks intermediate crossings every 10 ms. It still evaluates stops
and runs the policy at control ticks. Arrival and completion indices refer to
the returned samples. Without `sample_dt`, checks use the control interval.

## Configure the scene planner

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

### Match the UR5 position limits

The v3 `ur5` bundle uses `joint1` through `joint6`, `base_link` and `ee_link`.
The UR5 asset specifies ±6.2832 rad. Some backends report ±2π instead,
which differs by more than the planner's joint-limit tolerance. For this
asset, preserve the authored values explicitly before adding the robot.

```python
from embodichain.extensions.robots import URRobotCfg

cfg = URRobotCfg.from_dict({"robot_type": "ur5"})
cfg.qpos_limits = {joint: [-6.2832, 6.2832] for joint in cfg.control_parts["arm"]}
```

For a dual assembly, use the prefixed joint names in the assembled config.
Verify the limits and link frames before using a different asset.

### Share a Tianji Marvin left-arm bundle

The v3 `tianji_left` bundle uses `base_link`, `left_ee` and the left J1–J7
joint order. Use the stock Marvin URDF and supply both bindings to the same
planner.

```python
from embodichain.extensions.robots import TianjiMarvinCfg
from embodichain.lab.sim.motion.planners import NeuralPlanner, NeuralPlannerCfg

planner = NeuralPlanner(NeuralPlannerCfg(
    robot_uid=robot.uid,
    sim_instance_id=sim.instance_id,
    provider="nmg",
    provider_config={
        "pretrained": "tianji_left",
        "format": "onnx",  # or "pt2"
        "bindings": TianjiMarvinCfg.left_arm_policy_bindings(),
    },
))
plans = planner.plan_multi_part(
    {"left_arm": left_targets, "right_arm": right_targets},
    synchronize_waypoints=True,
)
```

Pass equally long lists of world-frame TCP targets. The planner applies
the right mount offset to both targets and FK observations. For direct
`provider.step()` calls, use `planner.scene_transforms(part)` to convert
both poses into the policy frame.

## Retiming and joint limits

Offline NMG plans use arrival-preserving TOPPRA retiming by default. Choose
where to apply the requested limits for each control part.

| `NeuralPlanOptions.apply_limits_to_policy` | Policy and second-order integrator | TOPPRA |
|---|---|---|
| `False` (default) | Bundle limits | Resolved limits |
| `True` | Resolved limits | Resolved limits |

The planner resolves velocity and acceleration separately. Each unspecified
limit defaults to the corresponding bundle value. Provider and request bounds
are intersected when both specify a limit. Robot speed caps still apply.
Use a scalar or one value per joint in scene control-part order.

```python
from embodichain.lab.sim.motion.planners import NeuralPlanOptions

options = NeuralPlanOptions(
    control_part="arm",
    constraints={"velocity": 0.4, "acceleration": 1.0},  # rad/s and rad/s²
    apply_limits_to_policy=True,
)
result = planner.plan(targets, options)
```

With policy limits enabled, changing a limit can change the path and the
number of policy ticks to reach a goal. For tighter limits, check the
rollout success and adjust `provider_config["task_config"]["steps_per_goal"]`
if the task permits more time. The graph accepts finite, positive symmetric
magnitudes. Use the default retiming-only mode for asymmetric or zero bounds.

For nominal timestamps set `"trajectory": {"constraints": None}` in
`provider_config`, leave request constraints unset and keep
`apply_limits_to_policy=False`. The raw rollout is also available alongside
a retimed plan in `result.policy_rollout_positions`.

For live feedback, pass limits directly to the loaded NMG provider on each
tick. The same values condition the policy and bound its integration step.

```python
command, state = model.step(
    observation, target, state,
    velocity_limit=0.4,      # rad/s
    acceleration_limit=1.0,  # rad/s²
)
```

`step()` and standalone `rollout()` accept a positive scalar, a `(J,)` vector
or a `(B, J)` tensor per limit in **model joint order**. Omitted limits use
the bundle defaults on each call. These calls bypass scene speed caps and
TOPPRA. Supply limits appropriate for the robot. When the current velocity
exceeds a newly lowered speed limit, braking can take several ticks. If an
observation leaves insufficient stopping distance, `step()` applies the
maximum permitted braking and clamps the position target at the joint stop.
The velocity target can remain nonzero at that boundary. Check measured
motion separately from the commanded trajectory.

### Drive a faster simulation clock

For a 50 ms policy and 10 ms physics, request five samples per policy call.
Send the position and velocity together, advancing the simulation once per
sample. The example assumes the arm's joint order matches the model.

```python
state = None
joint_ids = robot.get_joint_ids("arm")
for target in targets_per_tick:
    command, state = model.step(
        read_observation(), target, state,
        velocity_limit=0.6, acceleration_limit=1.5,
        sample_dt=sim.sim_config.physics_dt,
    )
    for q, v in zip(command.joint_position_samples.unbind(1),
                    command.joint_velocity_samples.unbind(1), strict=True):
        robot.set_state(joint_ids=joint_ids, target_qpos=q, target_qvel=v)
        sim.update(step=1)
```

`sample_dt` must divide `bundle.control_dt_s` exactly. Both sample tensors
have shape `(B, S, J)`, excluding the start and including the final command.
Omit `sample_dt` for the original single command with both sample fields set
to `None`. The sampling interval does not change inference or the policy clock.

The first interval starts at the observation. Subsequent intervals start
at the last commanded position and velocity carried in `NMGState`. Velocity
ramps linearly. When you supply measured `joint_velocity`, the policy and
integrator still use that measurement. Across consecutive sampled calls the
new velocity target also respects the acceleration bound from the last drive
target. If these bounds conflict, the drive reference changes at most by the
allowed acceleration times the control period.

Position follows the model's constant-acceleration integration
with any feedback correction distributed across the interval. After a reset
that also resets the drive, restart the state at the new position and velocity.

The velocity ramp limits changes in the **velocity reference**. Feedback
corrections and joint stops can make finite differences of position targets
depart from that reference. For execution checks, sample measured velocities
at every physics step, including startup and contacts. Leave tracking margin
when the controller overshoots.

The closed-loop example reports `measured_peak_velocity_rad_s` and
`measured_peak_acceleration_rad_s2` in JSON. Both use the simulator's joint
velocity at each physics step, including the final hold. The injected pose
reset starts a new velocity history.
Acceleration is the first velocity difference divided by the physics
period. Check clearance along the entire motion. Contacts and joint
stops can still cause large peaks. If the solver integrates several substeps
per update, a velocity difference over the outer update can hide shorter
peaks. At small time steps, second differences of float32 joint positions
also amplify rounding errors by the inverse square of the step duration.

## PT2 input gradients

A standalone PT2 graph uses frozen weights and follows PyTorch gradient mode.
Use PyTorch 2.11 for the published exports. ONNX supports inference only.
The same loaded executor can serve gradient and inference calls.

```python
import torch
from embodichain.extensions.models.policy.nmg import ModelBundle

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
the model or the planner. This selects PT2 when the format is omitted.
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
respect to initial joints, use `NeuralMotionGenerator.from_bundle(bundle, enable_grad=True)`
and pass the initial tensor and a differentiable FK function to `rollout`.
Long rollouts retain activations for each step. Use `torch.no_grad()` for
inference. Start each independent tracking stream with a fresh state.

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
download. The simulation examples accept `--check-only` for bundle validation.

See the [planner guide](../../../overview/sim/motion/planners/neural_planner.md)
and `examples/sim/motion/planners/nmg/README.md` for options and test locations.

## References

Chen Yang et al. (2026). *Neural Motion Generator: Learning Ordered Multi-Goal
Motion without Demonstrations*. [arXiv:2612.18506](https://arxiv.org/abs/2612.18506)

```bibtex
@misc{yang2026neuralmotiongeneratorlearning,
  title = {Neural Motion Generator: Learning Ordered Multi-Goal Motion without Demonstrations},
  author = {Chen Yang and Yueci Deng and Zhiyuan Hong and Xudong Han and
            Jian Chen and Jietao Chen and Kui Jia and Guiliang Liu},
  year = {2026},
  eprint = {2612.18506},
  archivePrefix = {arXiv},
  primaryClass = {cs.RO},
  url = {https://arxiv.org/abs/2612.18506}
}
```
