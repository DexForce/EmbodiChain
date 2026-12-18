# NeuralPlanner

`NeuralPlanner` is a scene facade for explicitly registered neural planning
providers. It routes named control parts, physical target poses and joint order,
then converts provider output to `PlanResult`. A provider owns model loading,
features and closed-loop task progression. The optional NMG provider uses the
same runtime for deployment and differentiable training task semantics.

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

EmbodiChain includes a built-in exported-graph (`ONNX` / `PT2`) `ModelBundle` provider
for `provider="nmg"` with no external `nmg` package dependency (`format="onnx"` uses
ONNX Runtime; `format="pt2"` uses `torch.export`). Pass `pretrained`
(`"franka"` or `"piper"`) to download and SHA256-verify official Hugging Face
bundles, or `bundle_path` for an explicit local bundle. See the
[NMG guide](../../../../resources/models/policy/nmg.md). Missing providers and
invalid bundles fail rather than invoking another planner.

`planner.model_spec` exposes complete goal capacity, visible window capacity,
modalities, joint names and batch limits. Complete target sequences are never
truncated to the visible window. `provider_config.bindings` supplies explicit
scene joint/reference/TCP names when an assembled robot differs from the model.
The live scene supplies world-frame transforms. A position-only target cannot
specify a translated model TCP without the missing orientation; ambiguous
mappings reject at the request boundary.

`planner.scene_transforms("arm")` returns owned policy-from-world transforms
for the selected scene rows and a runtime-TCP-from-policy-TCP transform. This
uses the same name, limit and frame validation as planning. A solver TCP and
model TCP may name different links only when their relative transform follows
fixed joints in the assembled robot URDF; a moving relative link is rejected.

## Timing and synchronized parts

Without constraints, policy-step timestamps are nominal. Add velocity and
acceleration limits to `NeuralPlanOptions.constraints` or the provider's
`trajectory.constraints` to select arrival-preserving retiming. Robot speed
caps remain authoritative. Durations and padding retain their ordinary
`PlanResult` contracts.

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
