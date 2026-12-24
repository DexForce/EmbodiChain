(action-functors)=
# Actions

```{currentmodule} embodichain.lab.gym.envs.managers
```

`ActionManager` binds a flat policy action to robot commands. Each
`ActionTermCfg` owns an ordered slice of a floating tensor with shape
`(num_envs, action_dim)`. The manager calls `process_actions()` on each
slice, then `apply_actions()` before physics. A term can opt into refresh
during the control interval.

## From six numbers to six joint targets

The only action term in the PushCube deployment controls the arm.

```{literalinclude} ../../../../extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/push_cube/env.configured_rl.yaml
:language: yaml
:start-at: delta_qpos:
:end-before: extensions:
:dedent: 4
```

This relative term adds `0.1 × action` to the measured arm positions.
A value of `0.5` on the first axis requests a change of `0.05` rad.
The arm has six controlled joints even though the robot state includes
the gripper. Use `env.action_space.shape` to size the policy output.

A `ControllerAction` normally takes the direct controller route. With
`expert_trajectory.use_action_manager=True`, a position-only expert can
instead use compatible terms through `process_joint_targets()`. A policy
Task Program requires policy-owned commands. See {doc}`execution`.

## Quick Reference

- Configure each term with {class}`~cfg.ActionTermCfg`; action terms have no
  `mode` field.
- Persisted configurations should use a versioned semantic `contract` ID. The
  contract selects the current implementation without storing its Python
  class name in the policy interface.
- The config attribute name becomes the stable term name and descriptor name.
- The policy width is the sum of term `action_dim` values in config order.
- Terms writing the same command type cannot own overlapping joint IDs.
- A custom term implements the {ref}`action term contract <gym-action-term-contract>`.
  See also {doc}`/guides/custom_functors`.

## Built-in Actions

```{list-table}
:header-rows: 1
:widths: 30 70

* - Action
  - Policy and command mapping
* - {class}`~actions.JointPositionAction`
  - Absolute selected-joint position targets with optional scale and offset.
* - {class}`~actions.JointPositionToLimitsAction`
  - Per-joint normalized `[-1, 1]` values mapped to selected joint limits.
* - {class}`~actions.RelativeJointPositionAction`
  - Scaled offsets added to the current selected-joint positions.
* - {class}`~actions.DefaultJointPositionAction`
  - Normalized offsets around a configured default pose, with
    current/previous raw buffers and encoder bias.
* - {class}`~actions.JointVelocityAction`
  - Scaled selected-joint velocity targets.
* - {class}`~actions.JointEffortAction`
  - Scaled selected-joint force or torque targets.
* - {class}`~actions.EefPoseAction`
  - A selected arm's absolute `xyz_rpy` or `xyz_quat_xyzw` target converted by
    IK to selected-arm joint positions. Failed rows hold measured arm qpos.
* - {class}`~actions.ParallelGripperAction`
  - One normalized scalar mapped continuously or binarily to explicit
    independent gripper-joint commands.
```

## Configuration Examples

Relative joint control:

```yaml
actions:
  arm_action:
    contract: joint_position.relative@1
    params: {part_name: arm, scale: 0.1}
```

Composed Cartesian arm and parallel gripper control:

```yaml
control_parts: [arm, hand]
actions:
  arm_action:
    contract: eef_pose.absolute@1
    params: {part_name: arm, pose_representation: xyz_rpy}
  gripper_action:
    contract: gripper.parallel@1
    params:
      part_name: hand
      command_mode: continuous
      use_joint_limits: true
```

The second configuration has seven policy dimensions: the six-dimensional arm
slice followed by the one-dimensional gripper slice. A joint-position arm with
seven independent joints plus the same gripper term has eight dimensions.

(gym-action-term-contract)=
## Action Term Contract

Every action term exposes:

- `action_dim` and a one-dimensional Gymnasium `Box`;
- `raw_actions` and `processed_actions` buffers;
- `command_type` and ordered `controlled_joint_ids`;
- an immutable `ActionTermDescriptor` describing names, units, normalization,
  controlled joints, and metadata;
- `process_actions(actions)`, `apply_actions()`, and selected-row `reset()`.

The manager binds term descriptors to flat slices as `ActionDescriptor` values.
Descriptors carry the versioned semantic contract ID. Dataset and policy
contracts use these descriptors directly; they do not infer semantics from
implementation class names. The built-in locomotion mapping is
`joint_position.default_offset@1`, which is also valid for non-locomotion
joint-position policies.
