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
| `CobotMagicV100Gripper` | V100 hand subtree, distinct from V70 |
| `PikaGripper` | Standalone Pika hand including its root adapter |
| `TianjiMarvinGripper` | Explicit `left` or `right` variant |
| `RobotiqArg2F85` | ARG2F-85 in the existing Robotiq archive |
| `RobotiqArg2F140` | ARG2F-140 in the existing Robotiq archive |

`RobotiqArg2F85` does not select the separate `Robotiq2F85` asset. Independent
simulation drive defaults are presets, not manufacturer actuator calibration.
Embedded hands are materialized as content-addressed source subtrees only when
used independently; original assets are retained and derivatives record hashes.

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
| `DH_PGC_140_50_M` | DH-Robotics PGC-140-50-M | 1 + 1 |
| `WheelTecFA2F` | WHEELTEC FA2F | 1 + 1 |
| `ZH_CTM2F110` | ChangingTek CTM2F110 | 2 + 4 |

```bash
embodichain preview-robot --robot CobotMagicV70 --viser
embodichain preview-robot --robot DH_AG95 --viser
```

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
