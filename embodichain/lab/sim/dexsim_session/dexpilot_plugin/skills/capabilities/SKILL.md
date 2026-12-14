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
- `describe_command(capability, command)`: the command's template and what
  `overrides` can change (grasp offset, approach direction, pre-grasp distance,
  lift height, where on the support to place and how to turn the object, ...):
  the skill's `goal` keys and `options`, each with what it means (units, frame),
  options with defaults; `goal_modes` lists which goal keys go together;
  `end_effector` names the link that end-effector poses refer to.
- `attach_capability(capability, robot, bindings, overrides)`: once per robot.
  `robot` is the articulation's Scene path; `bindings` maps roles to Scene
  paths; `overrides` changes the controller configuration (e.g. gripper
  `open`/`grasp` joint values); attach again to change it.
- `command_capability(capability, robot, command, bindings, values, overrides)`:
  `values` sets declared parameters; `overrides` sets `goal`/`options` fields
  for this call only.
- `execute_capability(...)`: the same arguments; sends the command, steps until
  the controller is idle and returns `state` with a checked `outcome` (arm
  error, each named object's world `pose` (4x4) and `rotation_deg` since the start, error to an `object_pose`, `grasped` after a pick)
  and `disturbed`: other objects the motion moved, with their poses before and after.
- `controller_status(robot)`, `reset_controller(robot)`, `detach_controller(robot)`.

## Steps

1. `list_capabilities`, pick the capability that matches the robot and task,
   and find the Scene paths of the robot and the objects for its roles.
2. `attach_capability`.
3. `execute_capability`; on `failed` read `error` (or `outcome.grasped`), and
   on `done` check the `outcome` errors against what the task needs; adjust
   and run it again. To move two robots at once, send each a
   `command_capability`, then `dexsim_step_simulation` with
   `until="controllers_idle"` and the attach result's `physics_dt` as `dt`,
   and read `controller_status` (`done` there only means the motion finished
   playing).

While the gripper holds an object, move it only with a command whose skill is
`move_held_object` (`carry`), `place` or `release`. `move_end_effector` and
`move_joints` commands (such as `move`, `home`) plan the arm alone: the gripper
stops squeezing and the object drops, yet the command reports `done`.

An `axis_align` command (`upright`) grasps a lying object and stands it up.
The `upright` key of a place on a support (default true) is different: it only
levels the held object as it is set down.

The defaults are tuned for the robot: override only what the task asks for
(a target position, a grasp height), not gripper values or motion settings.
Before moving, a command checks that each of its phases can be reached and
fails naming the phase that cannot; on a failure, read `controller_status`'s
error, adjust, command again. To check reachability first, use `dry_run` (plans
the command or `sequence` without moving; the result is in `controller_status`'s
`adapter_report.dry_run`) or an IK query, then pick the robot or grasp that works.

A place on a support computes its target when its command arrives, from where
the held object is then: send `pick` and `place` as separate commands, or as one
`sequence` when the grasp is not expected to shift.
