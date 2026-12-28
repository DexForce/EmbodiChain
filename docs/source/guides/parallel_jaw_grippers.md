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
| `SO101Follower` | Integrated fixed finger and pivoting jaw |
| `AlohaMini` | {ref}`Right tabletop gripper <robot-aloha-mini>` |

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

## Measuring a pivoting jaw

For a single rotating finger opposite a stationary finger, `open_length` is the
full distance between the object's two intended contacts, in metres. To check
the unloaded joint command for a 25 mm object on the SO101, run

```bash
python scripts/tools/gripper_open_length.py --gripper SO101Follower --physics newton \
    --open-length 0.025 --preload-ratio 0 --measure
```

To test retention with a 50 g cube, run

```bash
python scripts/tools/gripper_open_length.py --gripper AlohaMini --physics newton \
    --open-length 0.020 --test-block
```

The tool defaults to Newton for `--gripper AlohaMini` and `--gripper SO101Follower`.
For these hands, Newton uses DexUni with automatic coupling so the hand and
rigid target share one MuJoCo solve. The trial report shows `solver_backend: pure_mujoco` and
`vbd_body_count: 0`. The default solver enables multi-point contact, an
elliptic friction cone and `impratio=1000`. A supplied `solver_cfg` replaces
these defaults. Remove explicit `one_way` or `two_way` coupling from older
hand configurations and regenerate their physical labels. The validator
checks the selected backend before settling the object.

Both standalone hands and the box support use the default MuJoCo contact
response (`solref=(0.02, 1)`). For these two hands, Newton defaults to 32
substeps per 10 ms step, giving a solver interval of 0.3125 ms. Pass
`physics_config={"num_substeps": 10}` to `GraspValidator` to use 10 substeps
with the same solver settings. A replacement hand URDF retains its own link
properties. The Newton block report includes the prepared `mass_properties`
of the cube and each collision link. Read `com_local_m` in that body's local
frame and `principal_inertia_kg_m2` about its center of mass.

To watch the grasp in a native DexSim window, replace `--measure` with
`--test-block --window`. The tool reports the first trial and repeats the
grasp until you close the window. You can also use `--window` with
`--label-id` to replay a saved grasp. Choose either `--window` or `--viser`.

Calibration looks for a flat area shared by both inner faces near the nominal
contact origin at the sampled angle closest to zero. It stores the center hit
on each finger in that link's local coordinates. You can use the existing
`pad_links` and `root_from_contact_frame` without specifying point coordinates
or collision names. The same two points follow the fingers throughout closure.
Their separation projected onto the opening axis in the jaw bisector frame
defines the nominal opening. If no suitable patch exists or the projection
fails the monotonicity check, calibration tries tracking the surfaces with rays.

`contact_qpos` gives the unloaded contact angle. The default preload subtracts
10% of the calibrated open gap before solving for `close_qpos`. The complete
collision geometry still determines physical contact, so check the grasp and
support clearance separately. Regenerate saved grasp labels after changing
calibration.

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
