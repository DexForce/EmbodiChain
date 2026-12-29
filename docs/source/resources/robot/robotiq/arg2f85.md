`RobotiqArg2F85Cfg` is a `ParallelJawGripperCfg` registered as `RobotiqArg2F85`.
It exposes the native finger joints in `eef`, including source mimic followers,
and declares no arm IK solver or serial FK chain. Drive values are
presets for the simulator. They do not describe the physical motor.

```python
from embodichain.extensions.robots import RobotiqArg2F85Cfg

cfg = RobotiqArg2F85Cfg.from_dict({})
```

The six V3 finger joints in the standalone preset use a force drive with
stiffness 10 N·m/rad, damping 0.2 N·m·s/rad, torque limit 0.25 N·m,
velocity limit 2 rad/s,
and reflected inertia (armature) 0.0001 kg·m² per joint. The torque limit
lets a grasp stop at contact even when the controller requests full closure.
The low reflected inertia helps the pads maintain contact during lateral motion.
The mounted defaults retain 0.001 kg·m² per finger joint for light loads,
including both Panda assemblies.
The V3 link inertias, signed joint limits and mimic multipliers stay in effect.

The standalone preset and both Panda 85 assemblies tune the Newton mimic
constraints and both pad contacts. With DexUni and a rigid object, select the
MuJoCo path explicitly when reproducing the validation. Pass `**trial_options` to
`GraspValidator` and check that the resolved backend is `pure_mujoco` before
stepping.

```python
trial_options = dict(
    physics="newton",
    physics_config={
        "num_substeps": 32,
        "solver_cfg": {
            "solver_type": "dexuni",
            "coupling": "auto",
            "joint_mode": "dynamic",
            "contact_mode": "auto",
        },
    },
)
```

Custom mounted hands inherit native drive fields unless the host overrides
them. Carry over the `root_props.newton_mimic_solref`,
`root_props.newton_mimic_solimp` and `link_attrs.newton_gripper_contacts`
settings from `franka_panda_robotiq85.yaml` for equivalent Newton behavior.
Adjust the pad names for any prefix. Recheck retention for different masses,
materials and step sizes.
See [parallel-jaw binding and TCP resolution](../../guides/parallel_jaw_grippers.md) for
command ownership, static metadata access, source verification and migration.

See the {ref}`shared Robotiq archive <robotiq-shared>` for model files and provenance.
