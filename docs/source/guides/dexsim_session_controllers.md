# DexSim session controllers

A DexSim Runtime session keeps one World alive for SDK, CLI and MCP clients.
DexSim's `ControlHub` lets one Policy Adapter own one articulation of that World
while every other articulation stays under manual control, and runs each
controller before the physics steps it is due. The hub, its rules and its SDK/MCP
calls are documented in DexSim's *Session robot controllers* tutorial.

EmbodiChain supplies three controllers in `embodichain.lab.sim.dexsim_session`.
They run inside the session host, so the host environment needs EmbodiChain
installed; ACT additionally needs the Python 3.12 profile with
`lerobot[training]==0.6.1`.

| Controller | Module | Input | Output |
|---|---|---|---|
| Motion Profile policy | `policies` | Policy Spec + adapter from a registered Motion Profile | the profile adapter's joint targets |
| Atomic Skills | `skills:AtomicSkillAdapter` | skill commands sent with `command` | one planned trajectory sample per control period |
| Visual ACT | `act:ACTAdapter` | session camera RGB + measured joints | arm joint targets + parallel-gripper opening |

Installing EmbodiChain declares the Atomic Skill and ACT adapters in DexSim's
`dexsim.policy_adapters` entry-point group, so the host can attach them by name
without any registration code:

| Name | Adapter |
|---|---|
| `embodichain.atomic_skills` | `skills:AtomicSkillAdapter` |
| `embodichain.act` | `act:ACTAdapter` |

MCP clients and agents find them with `dexsim_list_controllers`, which returns
each adapter's summary, and its full documentation (this module's docstring)
when given the name. Motion Profile policies are not listed: their adapter comes
from a profile's Spec, so they are attached through the SDK as shown below.

All examples below assume `session` is a connected `dexsim.runtime.Session` and

```python
CONTROL = "dexsim.kit.motion_policy.session_control"
```

## Motion Profile policies

```python
session.invoke(
    "embodichain.lab.sim.dexsim_session.policies",
    robot="policy_robot",
    profile="newton-anymal-c-velocity",
    checkpoint="/path/to/mjw_anymal.pt",
    resource_root="/path/to/upstream",
)
session.invoke(CONTROL, action="command", robot="policy_robot",
               controls={"command": [0.5, 0.0, 0.0]})
session.invoke(CONTROL, action="step", dt=0.005, steps=400)
```

The profile's Spec supplies timing, models, joint drives and its initial command.
The host's own joint drives are kept unless the call passes
`apply_drive_control=True`, which writes the Spec's drives; use it when the
scene was not authored with the profile's drives. `attach_motion_profile(hub, ...)`
does the same for a `ControlHub` you own. Installed profiles are found by name
through the `embodichain.motion_profiles` entry points, so EmbodiChain must be
installed in the host. The `provider` and `provider_path` arguments that imported
a profile from a source directory are deprecated. In the ANYmal-C example scene, the
session reproduces Motion Policy Evaluator's result exactly.

## Atomic Skills

```python
session.invoke(
    CONTROL, action="attach", robot="ur5_a",
    entrypoint="embodichain.atomic_skills",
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
passes it to the planner through `MotionGenerator(robot=...)`. Each command is
planned on the control grid, skill by skill from the state the previous skill
projects, and played back sample by sample; the adapter then holds the pose and
accepts the next command. `busy` is true while a trajectory plays;
`adapter_report` gives `idle`, `running`, `done` (the last target was sent) or
`failed` with the planning error, plus progress. Neither checks the physical
outcome: read object poses or contacts for that. A failure never detaches the
controller.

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

| Skill | Goal |
|---|---|
| `move_end_effector` | `pose` (4x4 world pose), `poses` (waypoints) or `offset` (world translation of the current pose) |
| `move_joints` | `target` (joint values of the motion part), `targets` (waypoints) or a named target |
| `pick_up` | `object` (session rigid-body path) and optionally `grasp_pose` (4x4 world), `grasp_offset` (4x4 object-to-end-effector) or `offset` (world shift of the default grasp) |
| `place` | end-effector release `pose`, `poses` or `offset`, like `move_end_effector` |

`{"skills": [...]}` plans several skills as one sequence. Each skill may carry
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
cleared on reset; check the object's pose to confirm a physical grasp.

## Visual ACT

```python
session.invoke(
    CONTROL, action="attach", robot="franka",
    entrypoint="embodichain.act",
    config={
        "policy": "/path/to/pretrained_model",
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
