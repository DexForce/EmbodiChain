# NeuralPlanner

`NeuralPlanner` is a scene facade for explicitly registered neural planning
providers. It routes named control parts, physical target poses and joint order,
then converts provider output to `PlanResult`. A provider owns model loading,
features and closed-loop task progression. The official NMG provider runs
verified ONNX or PT2 bundles for planning and closed-loop feedback.

Providers implement `NeuralPlanningProvider`. Import the protocol, request,
result and model types from `embodichain.learning.inference.neural_planning`.
The previous `embodichain.neural_planning` import has been removed.
Register the factory through `embodichain.planner_registry`.

```python
from embodichain.learning.inference.neural_planning import (
    NeuralPlanningProvider,
    NeuralPlanRequest,
    NeuralPlanOutput,
)
from embodichain.planner_registry import register_neural_provider
```

## Configure an explicit provider

```python
from embodichain.lab.sim.motion.motion_generator import (
    MotionGenCfg, MotionGenOptions, MotionGenerator,
)
from embodichain.lab.sim.motion.planners import (
    NeuralPlannerCfg, NeuralPlanOptions, PlanState,
)

generator = MotionGenerator(MotionGenCfg(planner_cfg=NeuralPlannerCfg(
    robot_uid=robot.uid,
    sim_instance_id=sim.instance_id,
    provider="nmg",
    provider_config={
        "pretrained": "franka",  # or "bundle_path": "/path/to/nmg-bundle"
        "task_config": {"goal_capacity": 12, "steps_per_goal": 75},
        "trajectory": {"dt": 0.01},
    },
)))
try:
    result = generator.generate(
        [PlanState.from_qpos(goal_qpos)],
        MotionGenOptions(
            control_part="arm", start_qpos=start_qpos,
            plan_opts=NeuralPlanOptions(waypoint_modalities=["joint"]),
        ),
    )
finally:
    generator.planner.close()
```

The official extensions register `provider="nmg"` through the
`embodichain.neural_providers` entry point group. Install
the local `extensions/` project for the `NeuralMotionGenerator` implementation.
It uses ONNX Runtime for `format="onnx"` and PyTorch for `format="pt2"`.
The external `nmg` package is unnecessary. Select a pinned `pretrained` bundle
(`franka`, `piper`, `ur5`, `tianji_left` or `w1_left` for v4, `*_v3` for v3, `franka_v2` or `piper_v2` for
v2) or provide a local `bundle_path`. Missing providers and invalid bundles
raise errors.

The planner uses `rollout()` for fixed sequences. To refresh a target every
control tick, use the same loaded model via `planner.provider.step()` in
model coordinates. Carry the returned state between observations.
See [moving targets](../../../../resources/models/policy/nmg.md#track-moving-targets)
for the coordinate and timing requirements. For a fixed sequence with live
feedback, keep calling `step()` on the current goal with `stop_required=True`
until the measured pose and speed meet the task tolerances. Keep the state
when advancing to the next goal.

`planner.model_spec` exposes complete goal capacity, visible window capacity,
modalities, joint names and batch limits. Complete target sequences are never
truncated to the visible window. `provider_config.bindings` supplies explicit
scene joint/reference/TCP names when an assembled robot differs from the model.
The live scene supplies world-frame transforms. A position-only target cannot
specify a translated model TCP without the missing orientation; ambiguous
mappings reject at the request boundary.

When a part has a different physical mount, set its binding's
`reference_offset` to a local pose `(x, y, z, qx, qy, qz, qw)` in metres
with a unit quaternion. The planner composes
`world_T_link @ binding_offset @ model_reference_offset` and uses the
inverse for both world targets and FK feedback. Omitting the binding
offset preserves the model offset. This adjustment leaves the robot's
physical frames, joint coordinates and TCP calibration unchanged.

`planner.scene_transforms("arm")` returns owned policy-from-world transforms
for the selected scene rows and a runtime-TCP-from-policy-TCP transform. This
uses the same name, limit and frame validation as planning. A solver TCP and
model TCP may name different links only when their relative transform follows
fixed joints in the assembled robot URDF; a moving relative link is rejected.

## Timing and synchronized parts

The official `nmg` provider defaults to arrival-preserving retiming. By default
the model rolls out with its published physical limits. The planner uses the bundle
limits as timing defaults, reordered to match the scene joints. Set
`NeuralPlanOptions.constraints` or `provider_config["trajectory"]["constraints"]`
to override velocity or acceleration. If both specify the same quantity, the
stricter bounds apply. Robot speed caps remain authoritative.

Set `NeuralPlanOptions(apply_limits_to_policy=True, constraints=...)` to
also pass the resolved limits to the policy and integrator for that part.
Providers opt in with `NeuralModelSpec.supports_policy_limits`. The planner
packs `NeuralPlanRequest.velocity_limit` and `acceleration_limit` in model
joint order, following `row_map`. See the [NMG limit examples](../../../../resources/models/policy/nmg.md#retiming-and-joint-limits)
for supported bounds and separate live `step()` overrides.

For nominal policy timing, set `provider_config["trajectory"] = {"constraints": None}`
and omit request constraints. The benchmark uses this explicitly for its raw
rows. Other providers still opt into retiming by supplying constraints.
The original policy path remains available as `result.policy_rollout_positions`.
See the [PT2 gradient example](../../../../resources/models/policy/nmg.md#pt2-input-gradients)
for differentiation through a rollout.

`MotionGenerator.generate_multi_part()` routes independent named parts through
the facade's packed multi-part capability with singleton groups, independent
goal counts, and per-part retiming (falling back to sequential per-part calls
when ``batch_size_range`` cannot fit the packed batch). Calling
``plan_multi_part(..., synchronize_waypoints=True)`` explicitly opts into
synchronized dual-arm goal boundaries and a single combined joint-space retiming
clock. Collision avoidance and shared-payload constraints are not added by this
synchronization.

`policy_waypoint_indices` indexes each part's first raw arrival;
`policy_completion_indices` indexes the shared raw completion boundary.
`waypoint_indices` indexes the returned trajectory events (individual arrivals
for independent plans and shared completion boundaries for synchronized plans,
including after retiming). Raw indices refer to `policy_rollout_positions`, whose valid lengths
include the initial point. Keep these coordinate systems distinct when reporting
completion steps or resampling.

```bash
embodichain run-example sim/motion/planners/neural_planner --headless
```
