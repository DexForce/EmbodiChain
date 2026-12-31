(robot-catalog)=
# Robot Catalog

Use the robot catalog to discover installed configurations before choosing a
robot for a Gym task, workspace analysis, or dual-arm composition. Install the
{ref}`official extensions <official-task-environments>` for `embodichain.extensions.robots`.
The core can also discover independently installed robot providers.

```bash
embodichain list-robot
embodichain list-robot --with-policies
python -m embodichain list-robot
embodichain list-robot --help
```

Listing reads catalog metadata without importing robot implementations,
starting simulation, or downloading assets. See {ref}`cli-list-robots` for the
table columns, including the `Policies` column that reports how many runnable
policies are registered for each robot (`--with-policies` filters to robots
with at least one policy). See {doc}`/features/policy_playground` to inspect
and launch built-in policies, or {doc}`policy_playground` to compose and
register custom policies.

## Read the Control Summary

The `Class` column reports explicit vendor, morphology, and arm count metadata.
Morphology describes the authored body, for example `fixed_manipulator`,
`wheeled_manipulator`, or `wheeled_humanoid`. It is independent of the number of
arms and whether the simulation anchors the base. `-` means unknown; an arm
count of zero means a known absence. Missing variant fields inherit the family
metadata, while explicit `None` stays unknown. Differently classified variants
remain separate rows even if they share control DOFs.

`Control DOF` counts unique independent joints in the default control parts.
The count excludes mimic followers and counts joints shared by groups such as
`dual_arm` and `full_body` once. It describes the configured control groups;
other movable joints in the asset can be outside those groups.

`Control Parts` uses independent-plus-mimic notation. For example,
`eef (1+1m)` describes a two-joint gripper with one independent joint and one
follower. Official presets use `eef` for a single arm and `left_eef` /
`right_eef` for a dual arm. Custom control-part names remain valid.

`Mimic Joints` lists follower names from the default URDF, including passive
followers outside the control parts. W1's BrainCo PIP joints are an example:
they appear in this column while each hand's six selected control joints are
independent. The displayed follower count therefore need not equal the sum
of the `m` counts in the control parts.

A `*` marks the default variant. `-` means that a provider has not supplied a
summary, and `None` in the mimic column means a known absence of followers.
When a provider omits per-part mimic membership, part counts are marked
`total` instead of being presented as independent counts.

Selected examples from the [robot catalog](../resources/robot/index.md) illustrate how control DOFs are counted.

| Robot ID | Independent control DOF | Variant coverage |
|---|---|---|
| `ARX5` | 8 | Six arm joints and two independent parallel fingers |
| `AlohaMini` | 15 | Complete Aloha Mini 2 Pro default control groups |
| `CobotMagic` | 14 | Default dual six-joint arms and two independent gripper commands |
| `DexforceW1` | 20, 22, or 32 | Four body releases: six profiles per V021/V022/V025 and standard V030 bare body |
| `DualArmRobot` | 12 or 14 | A pair of six-axis UR arms or seven-axis FR3 arms |
| `FrankaPanda` | 7 | Bare FR3 arm selected for compatibility |
| `FlexivRizon4S` | 7 | Seven-joint Rizon 4S arm |
| `SO101Follower` | 6 | Five arm axes and one jaw command |
| `TianjiMarvin` | 16 | Default dual seven-joint arms with grippers |
| `URRobot` | 6 | `ur3`, `ur3e`, `ur5`, `ur5e`, `ur10`, and `ur10e` |

These summaries describe catalog defaults. Configuration overrides can change
the control groups or attached end effectors. See {doc}`/resources/robot/index`
for the individual robot configurations and their additional options.

## Select a Variant

Use the `Robot ID` to resolve a configuration and supply its variant fields as
overrides. UR model IDs are also registered individually, even though their
display rows are grouped under `URRobot`:

```python
from embodichain.robot_registry import list_robot_cfgs, resolve_robot_cfg

robot_ids = list_robot_cfgs()
ur5_cfg = resolve_robot_cfg("URRobot", {"robot_type": "ur5"})
ur5_preset_cfg = resolve_robot_cfg("ur5")
```

`list_robot_cfgs()` returns all registered IDs, including the six UR presets.
`resolve_robot_cfg()` imports and constructs the selected configuration, so
asset resolution and robot dependencies can be required at that point.
Gym uses registered IDs in `robot.class_type`. For workspace analysis, select an
arm with a configured solver. Dual-arm composition requires a compatible
single-arm base.

### Dual-arm Bases

The default base is `ur10`. Every listed UR base contributes six independent
arm joints per side, giving 12 control DOFs. A `FrankaPanda` base contributes
seven joints per bare arm, giving 14 independent control DOFs. The overlapping `dual_arm` group is
counted once.

```python
panda_pair_cfg = resolve_robot_cfg(
    "DualArmRobot", {"base_robot": "FrankaPanda"}
)
```

See {doc}`/guides/dual_arm` for mounts and the base-robot contract.

### W1 Body and Hand Profiles

W1 advertises body releases `v021`, `v022`, `v025`, and `v030`, for **19
variants**. V021/V022/V025 each have the six profiles below. V030 adds only
`v030/bare`. Equivalent profiles can share a display row while retaining
their version labels and hand-specific DOFs.

| Hand profile | Body revisions | Left hand | Right hand | Control DOF |
|---|---|---|---|---|
| `BrainCo` | V021/V022/V025 | `BRAINCO_HAND` | `BRAINCO_HAND` | 32 |
| `DH_PGC` | V021/V022/V025 | `DH_PGC_GRIPPER` | `DH_PGC_GRIPPER` | 22 |
| `DH_PGC_M` | V021/V022/V025 | `DH_PGC_GRIPPER_M` | `DH_PGC_GRIPPER_M` | 22 |
| `L=DH_PGC,R=DH_PGC_M` | V021/V022/V025 | `DH_PGC_GRIPPER` | `DH_PGC_GRIPPER_M` | 22 |
| `L=DH_PGC_M,R=DH_PGC` | V021/V022/V025 | `DH_PGC_GRIPPER_M` | `DH_PGC_GRIPPER` | 22 |
| `bare` | V021/V022/V025/V030 | No default end effector | No default end effector | 20 |

The default is `v021/BrainCo`. Dexterous-hand/two-finger-gripper mixtures are
omitted from the advertised profiles. Body and hand release versions are
independent: all registered hand brands currently use hand revision `v021`.
V030 defaults to no hands and uses FEP with flange TCPs. Its optional tool
assemblies require their own mount/TCP validation before catalog promotion;
there are no advertised V030 hand-equipped variants.

Choose an exact displayed profile with `variant`. The slash-qualified label
is a variant of `DexforceW1`, not a separate robot ID:

```python
w1_gripper_cfg = resolve_robot_cfg("DexforceW1", variant="v025/DH_PGC")
w1_bare_cfg = resolve_robot_cfg("DexforceW1", variant="v030/bare")
```

Equivalent configuration fields can be supplied through `version`,
`hand_types`, and `with_default_eef`:

```python
w1_gripper_cfg = resolve_robot_cfg(
    "DexforceW1",
    {
        "version": "v025",
        "hand_types": {
            "left": "DH_PGC_GRIPPER",
            "right": "DH_PGC_GRIPPER",
        },
        "hand_versions": {"left": "v021", "right": "v021"},
    },
)
w1_bare_cfg = resolve_robot_cfg(
    "DexforceW1", {"version": "v030", "with_default_eef": False}
)
```

See {ref}`robot-dexforce-w1` for hardware releases and calibration.

## Register a Third-party Catalog

An installed package exposes a lightweight mapping through an
`embodichain.robots` entry point:

```toml
[project.entry-points."embodichain.robots"]
acme = "acme_robots.catalog:ROBOTS"
```

```python
# acme_robots/catalog.py
ROBOTS = {
    "acme.arm": {
        "class_path": "acme_robots.arm:ArmCfg",
        "defaults": {"variant": "standard"},
        "dof": 6,
        "control_parts": {"arm": 6},
        "mimic_joints": {},
        "control_part_mimics": {},
        "supports_dual_arm": True,
    },
}
```

Keep the catalog module and package initializer free of robot implementation
imports. `class_path` is required, and the selected class must implement the
`RobotCfg.from_dict()` contract. Defaults and display metadata are optional.
In catalog metadata, `control_parts` maps names to raw joint counts;
`RobotCfg.control_parts` itself maps names to joint patterns.
`mimic_joints` maps followers to leaders, and `control_part_mimics` lists each
part's followers. Set `supports_dual_arm=True` only for a compatible single-arm
base that satisfies the assembly contract.

Robot IDs must be unique across installed catalogs. Use a vendor prefix for
third-party IDs; duplicate IDs produce a CLI error. Discovery is cached for
the process lifetime, so refresh the package's installation metadata and
restart the process after changing an entry point. See {doc}`add_robot` for
the configuration implementation checklist.

## Import and Selector Migration

Import concrete presets from `embodichain.extensions.robots`. Generic dual-arm APIs remain
in the core:

```python
from embodichain.extensions.robots import FrankaPandaCfg, URRobotCfg
from embodichain.lab.sim.robots import DualArmRobotCfg, build_dual_arm_cfg
from embodichain.lab.sim.robots.dual_arm import resolve_mounts
```

Former concrete modules and exports under `embodichain.lab.sim.robots` have
been removed. Select robots by exact registered IDs such as `FrankaPanda`,
`CobotMagic`, `URRobot`, and `ur5`. Historical aliases such as `franka`,
`franka_panda`, `cobotmagic`, and `ur`, and unregistered `Cfg`-suffixed IDs are
no longer accepted. This does not change custom robot UIDs or asset joint names.

See {doc}`/api_reference/robot_catalogs` for the resolver API and canonical
configuration imports.
