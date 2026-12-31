# Parallel-jaw grippers

Concrete `ParallelJawGripperCfg` subclasses own flat native simulation and grasp
fields: model identity, opening bounds, root/collision/pad links, contact frame,
TCP and complete joint commands. Their `grasp_generators` declaration names the
supported algorithm kinds; there is no nested physical model Cfg. Shared pure
defaults back both Cfg construction and static catalog resolution.
They are registered in the existing `embodichain.robots` catalog and can be
previewed independently with `embodichain preview-robot --robot DHPGI14080`.

## Grippers with contact geometry

| Catalog ID | Native source |
|---|---|
| `FrankaPandaHand` | Pinned FR3/Panda Hand subtree |
| `DHPGI14080` | DH PGI-140-80 |
| `DH_PGC_140_50_M` with `variant: antipodal` | DH PGC-140-50-M with long fingers |
| `CobotMagicV100Gripper` | V100 hand subtree, distinct from V70 |
| `PikaGripper` | Standalone Pika hand including its root adapter |
| `TianjiMarvinGripper` | Explicit `left` or `right` variant |
| `RobotiqArg2F85` | ARG2F-85 in the existing Robotiq archive |
| `RobotiqArg2F140` | ARG2F-140 in the existing Robotiq archive |

`RobotiqArg2F85` does not select the separate `Robotiq2F85` asset. Independent
simulation drive defaults are presets, not manufacturer actuator calibration.
Embedded hands are materialized as content-addressed source subtrees only when
used independently; original assets are retained and derivatives record hashes.

The `ur10_dh_pgc_140_50_m` embodiment selects `variant: antipodal` for
`repeated_pick_place`. This variant places the TCP and contact frame 170 mm
along the hand's positive Z axis and declares a 5–53 mm opening range for
`antipodal_parallel_jaw`. The mounted `eef` commands `FINGER1` through
`control_joint_names: [FINGER1]`. The URDF makes `FINGER2` follow it.
Omitting the variant preserves the joint-space preset below.

## Joint-space presets

These presets expose standalone preview and native open/close joint commands.
They preserve the URDF mimic relationships. The default TCP is the native
mount frame. Opening width, contact geometry and grasp generators require a
separate calibration.

| Catalog ID | Native source | Independent + mimic joints |
| --- | --- | --- |
| `CobotMagicV70` | CobotMagic V70 gripper | 1 + 1 |
| `AgxGripper` | AgileX AGX Gripper | 1 + 2 |
| `DH_AG95` | DH-Robotics AG-95 | 1 + 5 |
| `DH_PGC_140_50` | DH-Robotics PGC-140-50 | 1 + 1 |
| `DH_PGC_140_50_M` without a variant | DH-Robotics PGC-140-50-M | 1 + 1 |
| `WheelTecFA2F` | WHEELTEC FA2F | 1 + 1 |
| `ZH_CTM2F110` | ChangingTek CTM2F110 | 2 + 4 |

```bash
embodichain preview-robot --robot CobotMagicV70 --viser
embodichain preview-robot --robot DH_AG95 --viser
```

Both PGC-140-50 models open at 0 m and close at 0.025 m. Positive
displacement moves each finger toward the other. Existing callers that
previously reversed the two commands should remove that workaround.

## Standalone hands for GraspValidator

Pass the prepared hand object to retain its contact frame and physical
settings. This matters for embedded hands. Loading a subtree by its catalog
name reads the static joint description and skips model-specific pad settings.
Select the side when building the hand. Leave `variant` unset on the validator
when passing an object.

```python
from embodichain.extensions.robots import ChangingTekCTM2F110Cfg
from embodichain.lab.sim.affordance.grasp.grasp_validation import GraspValidator

hand = ChangingTekCTM2F110Cfg.standalone_gripper()
validator = GraspValidator(object_cfg, hand, num_envs=len(poses), physics="newton")
try:
    results = validator.validate(poses)
finally:
    validator.close()
```

Here `object_cfg` is a dynamic `RigidObjectCfg` and `poses` contains one
object-relative TCP transform per arena. Use `physics="default"` for PhysX.
The default trial uses the hand's full grasp command. To target an unloaded
contact distance, pass one width in metres per arena as `open_length`.

| Hand | Configuration from `embodichain.extensions.robots` |
| --- | --- |
| G2 OmniPicker | `AgibotG2Cfg.standalone_gripper("left")` or `"right"` |
| ZH CTM2F110 | `ChangingTekCTM2F110Cfg.standalone_gripper()` |
| SO101 | `SO101FollowerCfg.standalone_gripper()` |
| CobotMagic V100 | `CobotMagicV100GripperCfg.from_dict({})` |
| Tianji Marvin | `TianjiMarvinGripperCfg.from_dict({"variant": "left"})` or `"right"` |
| CobotMagic V70 | `CobotMagicV70Cfg.standalone_gripper()` |
| AgileX AGX | `AgxGripperCfg.standalone_gripper()` |
| DH AG95 | `DHAG95Cfg.standalone_gripper()` |
| DH PGC | `DHPGC14050Cfg.standalone_gripper()` or `DHPGC14050MCfg.standalone_gripper(physics=physics)` |
| WHEELTEC FA2F | `WheelTecFA2FCfg.standalone_gripper()` |

The G2 TCP is 128 mm along the hand's Z axis. Gap calibration samples the
flatter pad surfaces at 100 mm along Z and measures separation along Y.
The ZH TCP is 173 mm along Z and closure is along X. The AG95 contact
frame is at (40.5, 14.3, 173) mm in the hand base. A grasp too close to
the base can hold the object between the inner knuckles while the pads stay
clear of it. The validator requires contact on both pads.

The G2 and ZH validation hands use higher drive gains to maintain contact under the
smaller preload of width-based grasps. These settings apply only to the
independent hand. AGX, AG95 and ZH use stiffer Newton mimic constraints
on the independent hand to keep the followers aligned with the drive.

Joint-space catalog entries keep their original mount frames. The standalone
factories supply measured frames for physical validation without registering
a grasp generator. Tianji's independent sliders use 0.064 kg of simulated joint
inertia to match the finger scale in the Tianji embodiment.

The long-finger PGC uses `DH_PGC_140_50_M_visacd_v1.zip` with six hulls per
finger. The original model used the short fingers' inertial properties.
Integrating the long finger meshes at the same estimated density of
1,000 kg/m³ gives 17.85 g per finger and a center of mass 21.73 mm along
its local Z axis. These values and the FA2F inertial properties below
are simulation estimates.

For the long fingers, pass the same `physics` value to the hand factory
and the validator. It defaults to `"default"`. PhysX needs higher preload
to resist slip. MuJoCo uses a lower closing force and higher pad friction
to limit rotation during the hold.

```python
from embodichain.extensions.robots import DHPGC14050MCfg

physics = "newton"
hand = DHPGC14050MCfg.standalone_gripper(physics=physics)
validator = GraspValidator(object_cfg, hand, num_envs=len(poses), physics=physics)
try:
    results = validator.validate(poses)
finally:
    validator.close()
```

The WheelTec FA2F preset uses the `WheelTecFA2F_visacd_v1.zip` archive.
The original visual meshes are unchanged. The base has six collision hulls
and each finger has four. The inertial estimates use 1,000 kg/m³ for
the solid collision pieces, giving a 143 g base and two 42.5 g fingers.
The standalone hand limits closing torque to 0.5 N·m.

For Robotiq ARG2F-85, ARG2F-140, PGI and Pika, pass the catalog ID directly.
Use a new output directory for independent Newton labels or benchmarks
computed with earlier contact settings.

## Override pad contacts

In the `RobotiqArg2F85`, `ZH_CTM2F110` and `AgibotG2` presets, a custom
`link_attrs` group takes over every pad matched by its `link_names_expr`.
Unmatched pads keep their preset settings. To change individual fields
while retaining the other contact settings, use the preset group name
(`newton_gripper_contacts`, `zh_pads` or `omnipicker_pads`, respectively).
Set `link_attrs: null` to clear all groups. Each link may belong to only one
user-defined group.

## Embodiment binding

```yaml
grippers:
  tool:
    class_type: DHPGI14080
    mode: mounted
    component_type: hand
    motion_part: arm
    control_part: eef
```

A mounted binding owns the hand component and control group. Its optional
`transform` is the existing URDF-component installation transform. `existing`
binds a hand already present in the selected robot; it appends no component.
Marvin requires `variant: left` or `variant: right`. Native names are mapped
through the same name-normalization policy as ordinary URDF assembly.

A declared grasp endpoint opts into reuse with `gripper: tool`, its matching
`control_part`, and explicit `interaction.grasp` capability. Omitted presets
receive `gripper.tool`; a default grasp generator is created only for those
explicit endpoints. A unique declared `grasp_generators` kind supplies the
default; multiple kinds require an explicit policy kind. An empty declaration
grants no service and an undeclared kind fails validation. Existing preset IDs may be retained, but their physical
commands must not also be repeated inline. Algorithm policy remains under the
existing `runtime_services.grasp_pose_generators` target and task override route.
Handwritten/RL embodiments may omit the semantic profile completely.

Commands are complete mappings of native joint names, including mimic followers.
`control_joint_names` can explicitly project an active-only control group. The
binding's optional `commands` replaces complete commands by command name; task
integrations cannot replace hardware, native commands or calibration.

## TCP and asset validation

A calibrated hand supplies `default_root_from_tcp` and a separate
`root_from_contact_frame`. Joint-space presets have no contact frame. A binding may explicitly replace `root_from_tcp` or
`root_from_contact_frame`. Authors do not need to duplicate solver TCP values:

```text
T_solver_end_tcp = T_solver_end_hand_root @ T_hand_root_tcp
T_contact_tcp = inverse(T_hand_root_contact) @ T_hand_root_tcp
```

Static composition reads no asset and creates no Robot. Complete configuration
construction projects known fixed references; runtime assembly verifies actual
joint ownership, mimic commands, collision meshes and fixed end/root linkage.
An explicit solver TCP must agree with the binding. GraspKit converts canonical
candidates to the selected TCP once; consumers must not add another copy of the
hand calibration. Fixed TCP/object-to-EEF inputs retain their existing bypass.

## Grasp validation timing

`GraspValidator` uses 32 solver substeps per 10 ms interval on Default
(PhysX) and Newton. Each substep integrates 0.3125 ms. The control rate and
hold duration stay unchanged. Pass `physics_config={"num_substeps": 16}`
to the validator to select a different resolution.

For `physics="newton"`, `GraspValidator` defaults to DexUni with
`coupling="auto"`. For compatible rigid scenes, MuJoCo solves the fingers
and the target together. A `num_substeps` override keeps this selection.
An explicit `physics_config["solver_cfg"]` replaces the solver defaults.
To request the previous coupled path, pass
`physics_config={"solver_cfg": {"solver_type": "dexuni", "coupling": "two_way"}}`.
Newton label keys and placement checkpoints include the resolved solver
configuration. Regenerate labels and start a new output directory for trials
that previously relied on implicit two-way coupling.

The grasp-pose-generator benchmark uses the same default. Explicit per-hand
`dexuni.solver_substeps` values still apply. The benchmark records the
effective count in the checkpoint key, so a run using the former default of
four substeps will be recomputed on resume. Offline label caches and labeling
checkpoints use validation revision 13. Regenerate physical labels from
earlier revisions before using them for planning. The
{ref}`Task20 reproduction workflow <task20-frozen-grasps>`
keeps its original label selections. Gym tasks retain their own physics settings.

For mounted hands, Newton labeling uses the robot's `newton_mimic_solref`,
`newton_mimic_solimp` and `newton_mimic_stabilizer` settings. Changing these
settings requires new Newton labels. Default ignores them.

## Python and migration

```python
from embodichain.robot_registry import resolve_gripper_defaults, resolve_robot_cfg
from embodichain.toolkits.graspkit.pg_grasp import (
    AntipodalGraspPoseGenerator,
)
from embodichain.lab.sim.utility.gripper_geometry import (
    build_gripper_collision_geometry, grasp_generator_parameters,
)

data = resolve_gripper_defaults("DHPGI14080")  # Pure declarations, no asset I/O.
hand = resolve_robot_cfg("DHPGI14080")        # Full standalone RobotCfg.
generator = AntipodalGraspPoseGenerator(
    **grasp_generator_parameters(data),
    collision_geometry=build_gripper_collision_geometry(data),
)
```

`ParallelJawGripperModelCfg` and the nested `grasp_cfg` field are removed.
GraspKit accepts scalar limits plus numerical geometry; asset and frame
adaptation belongs to the Sim adapter shown above.

The former `get_parallel_jaw_gripper_model` and
`get_parallel_jaw_collision_geometry` APIs are removed. The former generator
`model` string/mapping is removed; select a bound gripper or supply an explicit
physical description. No similarly named hardware is selected as a fallback.
