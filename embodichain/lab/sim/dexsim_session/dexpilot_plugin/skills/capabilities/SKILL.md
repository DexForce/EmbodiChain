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

- `list_capabilities`: each capability's `id`, description, `roles` and
  `commands`; a command lists the roles it binds or the numeric `fields` it takes.
- `attach_capability(capability, robot, bindings)`: once per robot. `robot` is
  the articulation's Scene path; `bindings` maps roles to Scene paths.
- `command_capability(capability, robot, command, bindings, values)`.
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
