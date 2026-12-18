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

`list_capabilities`, `describe_command`, `attach_capability`, `command_capability`,
`execute_capability`, `controller_status`, `reset_controller`, `detach_controller`;
each tool's description gives its arguments and result.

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
fails naming the phase that cannot.

A place on a support computes its target when its command arrives, from where
the held object is then: send `pick` and `place` as separate commands, or as one
`sequence` when the grasp is not expected to shift.
