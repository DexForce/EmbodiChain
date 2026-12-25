---
name: capabilities
description: Make a robot pick, place or run another EmbodiChain controller through capability YAMLs (attach, command, step until done, verify)
---

# EmbodiChain capabilities

A capability is one controller the project enables: which robot it drives,
which Scene objects it works on (its roles) and which commands it accepts. The
controller plans and executes the motion; do not write IK, trajectories or
gripper control yourself.

## Tools

- `list_capabilities(robot_id?, variant?, family?)`: lists both project
  capability YAMLs and session-attachable EmbodiChain policies from
  `embodichain.policy_registry`. Each entry includes `id`, `robot_id`,
  `variants`, `family`, `execution_mode` (`continuous` or `episodic`), `roles`,
  `commands`, and `needs_prepare`.
- `prepare_capability(capability, device?)`: downloads and verifies weights for
  a policy capability into the shared EmbodiChain policy cache.
- `attach_capability(capability, robot, bindings)`: once per robot. `robot` is
  the articulation's Scene path; `bindings` maps roles to Scene paths.
- `command_capability(capability, robot, command, bindings, values)`.
- `execute_capability(capability, robot, command?, bindings?, values?, duration_s?, steps?)`:
  commands and steps the simulation. For `episodic` skills/clips it steps until
  `controllers_idle`; for `continuous` locomotion policies (e.g. velocity RL)
  pass `duration_s` or `steps` so execution finishes cleanly.
- `controller_status(robot)`, `reset_controller(robot)`, `detach_controller(robot)`.

## Steps

1. `list_capabilities`, pick the capability that matches the robot and task,
   and find the Scene paths of the robot and the objects for its roles.
2. `attach_capability`.
3. `command_capability`, then `dexsim_step_simulation` with
   `until="controllers_idle"`, the capability's physics step as `dt` (the
   attach result's `physics_dt`) and a step limit such as 2000.
4. `controller_status`: `adapter_report.state` `done` only means the
   motion finished playing. Read the objects' poses to confirm the result.

Send `pick` and `place` as separate commands: the place target is computed
when its command arrives, from where the held object is then.
