(dexsim-session-controllers)=
# DexSim Runtime

Use a running DexSim World to control a robot with an EmbodiChain policy or
Atomic Skill. The Runtime host owns the World and runs the controller.
For read-only access to joint positions and velocities from an MCP client,
follow the {doc}`MCP connection guide <mcp>`.

## Connect to a session

Run `dexsim session list` to find a local host. Set `SESSION_ID` to its ID
and check the scene paths before choosing a robot.

```bash
export SESSION_ID=dsws_example
dexsim session status "$SESSION_ID"
dexsim session exec "$SESSION_ID" 'scene.get_paths()'
```

Use the same ID in Python. Run the controller calls below inside the
`with` block. Leaving the block closes the client connection and keeps
the host running.

```python
import os
from dexsim.runtime import Session

CONTROL = "dexsim.kit.motion_policy.session_control"
CAPABILITIES = "embodichain.lab.sim.dexsim_session.capabilities"

with Session.connect(os.environ["SESSION_ID"]) as session:
    print(session.session_id)
    # Attach and command a controller here.
```

## Choose a controller

DexSim's `ControlHub` lets one adapter own one articulation. Other robots
can remain under manual control. The hub calls the adapter before each
scheduled control step. Install EmbodiChain in the host environment.
For Visual ACT, use the Python 3.12 training profile in the
{doc}`LeRobot guide <lerobot>`.

Short module names in the table are relative to
`embodichain.lab.sim.dexsim_session`.

| Controller | Module | Input | Output |
|---|---|---|---|
| Motion Profile policy | `policies` | Policy Spec + adapter from a registered Motion Profile | the profile adapter's joint targets |
| Flat-Velocity RL bundle | `embodichain.extensions.models.policy.flat_velocity_rl:FlatVelocityRLSessionAdapter` | trained flat-velocity RL checkpoint + velocity command | joint position targets for `g1_flat`, `go1_flat`, `go2_flat`, `h1_2_flat`, `anymal_c_flat`, or `microduck_flat` |
| Atomic Skills | `skills:AtomicSkillAdapter` | skill commands sent with `command` | one planned trajectory sample per control period |
| Visual ACT | `act:ACTAdapter` | session camera RGB + measured joints | arm joint targets + parallel-gripper opening |
| RP1 reference carry | `rp1:RP1ClipAdapter` | sparse5 reference clip + measured state | named whole-body joint targets |

The host imports an adapter by its full `module:Class` path or from a
Policy Spec when you attach it. The built-in `dexsim_list_controllers`
listing omits these project adapters. Use the deployment's capability
YAMLs and the shared `embodichain.policy_registry` catalog to discover them.

## Capability YAMLs

A capability YAML declares one controller a project enables: the adapter (an
`entrypoint` or an existing Policy `spec`), the scene roles it works on, its
timing, models and resources (paths relative to the YAML), its configuration and
named commands. A `"$role"` string is replaced with the Scene path bound to that
role when attaching or commanding.

```yaml
schema_version: 1
id: ur5_pgi_pick_place
entrypoint: embodichain.lab.sim.dexsim_session.skills:AtomicSkillAdapter
roles: {robot: articulation, object: movable_object, destination: support_surface}
timing: {physics_dt: 0.008333333333333333, sim_steps_per_control: 4}
config:
  arm_joints: [joint1, joint2, joint3, joint4, joint5, joint6]
  end_link: ee_link
  gripper: {joints: [gripper_finger1_joint_1, gripper_finger2_joint_1], open: [0.0, 0.0], grasp: [0.04, 0.04]}
commands:
  pick: {skill: pick_up, goal: {object: "$object", grasp_offset: [[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0.167], [0, 0, 0, 1]]}, options: {lift_height: 0.15}}
  place: {skill: place, goal: {object: "$object", support: "$destination", clearance: 0.005}}
```

```python
from pathlib import Path

cap = str(Path.home() / "dexpilot-plugins/plugins/embodichain/capabilities/ur5_pgi_pick_place.yaml")
session.invoke(CAPABILITIES, action="attach", capability=cap, robot="ur5",
               bindings={"object": "cube"})
session.invoke(CAPABILITIES, action="command", capability=cap, robot="ur5",
               command="pick", bindings={"object": "cube"})
session.invoke(CONTROL, action="step", dt=1 / 120, steps=1200, until="controllers_idle")
# Later, once the destination is chosen:
session.invoke(CAPABILITIES, action="command", capability=cap, robot="ur5",
               command="place", bindings={"object": "cube", "destination": "platform"})
```

`attach` and `command` expand to the existing `ControlHub.attach` and
`ControlHub.command`; step, status and detach stay the hub's own calls. The YAML
is checked before anything is written: its schema version, exactly one of
`entrypoint` and `spec`, every model and resource file, the command name and
every role used. A command whose template declares `fields` and `control_key`
takes named numbers, e.g. `values={"vx_mps": 0.4, "vy_mps": 0.0,
"yaw_rate_radps": 0.0}`, and sends them in the declared order. A `place` goal
with `support` is resolved at planning time. The target is centred on the
support's top face with the object's bottom `clearance` metres above it.
By default, the object is levelled before applying any requested yaw.

The example above uses a local checkout of `dexpilot-plugins` in the user's
home directory. Pass a path readable by the World host. The EC repository
also provides ANYmal-C and RP1 examples in `examples/sim/dexsim_session/`.

### Unified Discovery in DexPilot MCP

Install `plugins/embodichain` from the separate `dexpilot-plugins` repository
with DexPilot 0.2.0. The plugin supplies the manifest, preparation scripts,
capability YAMLs and agent skill. The Agent Python environment runs
`python -m embodichain.mcp.capabilities` and needs `embodichain[mcp]`.
The World host needs the matching SDK and controllers. Execution requires
`Session.invoke_cancellable`, `ControlHub.adapter` and
`session_control.step_session(watch=True)`. The host's `ControlHub` must also
call the adapter's `after_step()` after each physics update and expose
`command_state` in controller status. DexSim 0.7.1rc1 lacks these last two
features.

`embodichain.mcp.capabilities` exposes both directory capability YAMLs and
session-attachable policies registered in `embodichain.policy_registry` through
the same MCP tools:

* `list_capabilities(robot_id=..., variant=..., family=...)` filters across
  both sources and reports `execution_mode` (`continuous` or `episodic`),
  `needs_prepare`, `roles`, and `commands`.
* `prepare_capability(capability, device=...)` downloads and verifies policy
  weights into the shared cache via
  `python -m embodichain.lab.policy._prepare_capability` and writes a ready
  capability YAML under `--data-directory`.
* `describe_command` lists the accepted overrides. Pass `dry_run=True` to
  `command_capability` to plan one skill without starting it.
* `execute_capability(...)` steps `episodic` skills with
  `until="controllers_idle"` and advances `continuous` locomotion policies over
  a finite `duration_s` / `steps` horizon (falling back to `default_duration_s`
  or `5.0` s). Clips without a busy signal use their declared duration or
  step budget. The result distinguishes the controller's measured `outcome`
  from `disturbed`, the other bodies moved during execution.

Pass `--no-registry` to `python -m embodichain.mcp.capabilities` to expose only
explicit directory YAMLs. See {doc}`policy_playground` for the unified policy
catalog and Playground CLI.

## Cancellation, motion reports and replay

Inside a host adapter, `hub.adapter(robot)` returns the currently attached
policy adapter for an articulation path. Keep that object on the host. For
a remote client use `controller_status` to read its report.

`execute_capability` reports `moved` and `disturbed` by default. Pass
`watch=False` to skip both. The returned `steps` is the actual step count. Cancelling the
call signals the host between updates. Each command, status query and step
request uses the Session's `request_timeout` in wall-clock seconds, independently
of the simulated duration. A timeout signals cancellation and returns a tool
error. Completed steps are retained. Check controller status and wait for the
active request to finish before retrying.

Use DexSim's native batch queries with `object_refs` and its own
`dexsim_save_snapshot` and `dexsim_restore_snapshot` tools. Newton posture
snapshots cover rigid and articulation poses. Restoration clears velocities,
restarts affected controllers and preserves time. Plastic history is outside
the snapshot. Use the object reset API for a fresh specimen.

`dexsim session export-script SESSION_ID --output replay.py` exports recorded
operations. Keep the original adapters, model files and initial scene available.
Replaying a journal cannot recover unrecorded solver state.

## Motion Profile policies

A Motion Profile builds a Policy Spec in code. To use it from a capability YAML,
write the Spec to a file once on the deployment, then name that file:

```bash
python examples/learning/policy_evaluation/export_spec.py \
    examples/sim/dexsim_session/anymal_c_velocity.policy.yaml
```

```python
cap = "examples/sim/dexsim_session/anymal_c_velocity.yaml"
session.invoke(CAPABILITIES, action="attach", capability=cap, robot="policy_robot")
session.invoke(CAPABILITIES, action="command", capability=cap, robot="policy_robot",
               command="velocity",
               values={"vx_mps": 0.5, "vy_mps": 0.0, "yaw_rate_radps": 0.0})
session.invoke(CONTROL, action="step", dt=0.005, steps=400)
```

A profile registered in the host process can also be attached by name:

```python
session.invoke(
    "embodichain.lab.sim.dexsim_session.policies",
    robot="policy_robot",
    profile="newton-anymal-c-velocity",
    checkpoint="/path/to/mjw_anymal.pt",
    resource_root="/path/to/upstream",
    provider="anymal_c",                      # module whose register() adds it
    provider_path="/path/to/examples/learning/policy_evaluation",
)
```

The profile's Spec supplies timing, models, joint drives and its initial command.
The host's own joint drives are kept unless the call passes
`apply_drive_control=True` (`apply_drive_control: true` in a capability YAML),
which writes the Spec's drives; use it when the scene was not authored with the
profile's drives. `attach_motion_profile(hub, ...)` does the same for a
`ControlHub` you own. The ANYmal-C adapter lives in
`embodichain.extensions.models.policy.anymal_c`, so an installed EmbodiChain is
enough to import it. In the ANYmal-C example scene, the session reproduces
Motion Policy Evaluator's result exactly.

## Atomic Skills

```python
session.invoke(
    CONTROL, action="attach", robot="ur5_a",
    entrypoint="embodichain.lab.sim.dexsim_session.skills:AtomicSkillAdapter",
    config={"robot_cfg": "URRobot", "variant": "ur5", "planner": "trapezoidal"},
    physics_dt=0.005, sim_steps_per_control=4,
)
session.invoke(CONTROL, action="command", robot="ur5_a", controls={
    "skill": "move_end_effector", "goal": {"offset": [0.0, 0.1, 0.1]}})
# Step until the command has been played or has failed (at most 1000 steps).
result = session.invoke(CONTROL, action="step", dt=0.005, steps=1000,
                        until="controllers_idle")
```

Over MCP the same calls are `dexsim_attach_controller`,
`dexsim_command_controller` and `dexsim_step_simulation` with
`until="controllers_idle"`.

At bind the adapter binds an EmbodiChain `Robot` to the existing articulation
with `Articulation.bind_existing` (no spawn-time configuration is applied) and
passes it to the planner through `MotionGenerator(robot=...)`. Each command
plans one skill from the current scene and plays its trajectory on the control
grid. The adapter then holds the pose. `busy` is true while the trajectory plays.
The controller's `command_state` is `pending` until the next inference.
The adapter report identifies the current `skill`, its progress and its state
(`idle`, `running`, `completed` or `failed`). When a command finishes,
`adapter_report.outcome` measures it: `joint_error` (rad, arm vs the plan's
end), and for each object the command named its world `pose`, `rotation_deg`,
`risen` (m) and, for an `object_pose` goal, `position_error` and
`angle_error_deg`. After `pick_up` it adds `grasped` (the object rose
at least 1 cm and the fingers stopped short of closed) and
`gripper_short_of_closed`. The adapter applies the planned task state after
the last physics update. A failed grasp or an interrupted motion leaves the
previous task state in place. A failure never detaches the controller.

`AtomicSkillAdapter.plan(controls)` accepts the same single command as
`ControlHub.command`. It returns `{planned, error}` without replacing the
current motion. DexSim's `ControlHub.adapter(robot)` returns the attached
adapter, so a session module can call it.

A robot loaded from its own URDF needs no registry entry: leave out `robot_cfg`
and name its parts instead.

```python
config={
    "arm_joints": ["fr3_joint1", "fr3_joint2", "fr3_joint3", "fr3_joint4",
                   "fr3_joint5", "fr3_joint6", "fr3_joint7"],
    "end_link": "fr3_hand_tcp",          # link the arm IK targets
    "gripper": {"joints": ["fr3_finger_joint1"], "open": [0.04], "grasp": [0.0]},
}
```

The arm then uses a generic numerical IK solver on the scene's URDF.
`arm_limits` (`[[low, high], ...]` per arm joint) narrows the joints IK may use.
With a `robot_cfg` or a factory, `gripper.joints` may be left out: the robot's
`eef` control part names the finger joints.

| Skill | Goal |
|---|---|
| `move_end_effector` | `pose` (4x4 world pose), `poses` (waypoints) or `offset` (world translation of the current pose) |
| `move_joints` | `target` (joint values of the motion part), `targets` (waypoints) or a named target |
| `pick_up` | `object` (session rigid-body path) and optionally `grasp_pose` (4x4 world), `grasp_offset` (4x4 object-to-end-effector) or `offset` (world shift of the default grasp) |
| `place` | end-effector release `pose`, `poses` or `offset`, like `move_end_effector`; or `object` with `object_pose` (4x4 world pose of the held object), carried with the grasp `pick_up` recorded for it |
| `move_held_object` | `object` with `object_pose`: carry the held object there, keeping the grasp |
| `push_object` | `object` and either `offset` (world shift on the table plane) or `object_pose`. The default motion strategy is `ik_interp`. |
| `axis_align` | `object`, a required object-local `axis`, and a required world-frame `options.target_axis`. The gripper holds the object after alignment. |

Send separate commands for successive skills. For example, finish `pick` and
check `outcome.grasped` before issuing `place`. A single move can still use
multiple waypoints in `goal.poses` or `goal.targets`. Each skill may carry
`options` (e.g. `lift_height`, `pre_grasp_distance`, `hand_interp_steps`) and
`motion_policy` fields.

`pick_up` and `place` need a robot with a gripper control part and its joint
commands. Registry robots expose only their arm, so use a configuration factory,
and load the URDF that factory assembles:

```python
from embodichain.lab.sim.dexsim_session.skills import (
    assemble_robot_urdf, resolve_session_robot_cfg)

factory = "examples.sim.atomic_skill.support:create_ur5_gripper_robot_cfg"
urdf = assemble_robot_urdf(resolve_session_robot_cfg(factory=factory))
# load `urdf` into the session builder, then:
session.invoke(CONTROL, action="attach", robot="ur5", entrypoint=..., config={
    "robot_cfg_factory": factory,
    "gripper": {"open": [0.0], "grasp": [0.036]},
}, physics_dt=0.005, sim_steps_per_control=4)
session.invoke(CONTROL, action="command", robot="ur5", controls={
    "skill": "pick_up", "goal": {"object": "cube"}, "options": {"lift_height": 0.16}})
```

Every dynamic rigid body and single-link articulation in the session Scene at
bind can be picked by its path; its pose comes from the read-only `objects`
observation DexSim provides before each planning step. The
default grasp is the object's centre with the gripper's current orientation, so
bring the gripper above the object pointing down first (for example with
`move_end_effector`). Grasp sampling from object meshes is not connected. Which
object is held is planned state carried from `pick_up` to the next command and
cleared on reset; `outcome.grasped` reports whether the grasp held.

## Visual ACT

```python
session.invoke(
    CONTROL, action="attach", robot="franka",
    entrypoint="embodichain.lab.sim.dexsim_session.act:ACTAdapter",
    models={"policy": "/path/to/pretrained_model"},
    config={
        "device": "cuda:0",
        "camera": {"name": "cam_high", "width": 224, "height": 224,
                   "intrinsics": [200.0, 200.0, 112.0, 112.0],
                   "extrinsics": {"eye": [-0.52, -0.48, 0.65],
                                  "target": [-0.42, -0.08, 0.1]}},
        "gripper": {"joints": ["fr3_finger_joint1"], "lower": 0.0, "upper": 0.04},
    },
    physics_dt=1 / 240, sim_steps_per_control=8,
)
```

The adapter follows the native ACT manifest: the state is the measured joints in
the manifest's order, joint-named actions are clipped to joint limits, and
`gripper` maps [-1, 1] onto `[lower, upper]` like `gripper.parallel@1`. Its camera
uses the same pose construction as an EmbodiChain `Camera` sensor, so the
example values above reproduce `cam_high` of the visual PushCube task. The
adapter declares the camera and DexSim creates it at attach, renders it before
each inference and removes it at detach; configurations keep the same `camera`
block. Attaching at a control period other than the manifest's `action.step_dt`
is rejected. The policy only sees
what the session renders: author the session scene like the training scene.
`metrics` reports the last frame's mean intensity and the raw action.

## RP1 reference carry

`RP1ClipAdapter` drives RP1 with the PartyMimic sparse5 policy along a reference
clip, carrying a payload welded to both wrists. The clip is produced by the
example, not by the adapter:

```bash
python -m examples.learning.partymimic.export_clip step_up.npz --actor rp1_sparse5.onnx
```

It stores the poses already in the policy's mirrored frame with the swing
clearance applied (`frame: mirrored`), the keypoint and joint order, the 20 ms
period, the initial stance, and the payload and platform the motion was made
for. At attach the adapter rejects a clip whose order or period differs from
the actor; at bind it checks DexUni, the payload mass, the platform height and
both wrist welds against the clip. At run time it only takes the current window
and mirrors state and joint targets. See
`examples/sim/dexsim_session/rp1_loaded_step_up.yaml`.
