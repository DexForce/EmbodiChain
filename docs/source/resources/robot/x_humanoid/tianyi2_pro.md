# X-Humanoid Tianyi 2.0 Pro

`XHumanoidTianyi2ProCfg` configures the 21-joint wheeled humanoid from the
`tianyi_description` ROS 2 package. The supplied URDF models the chassis
as a single link and the two wrists as the ends of the arms.

:::{figure} ../../../_static/robots/x_humanoid/tianyi2_pro.png
:alt: Tianyi 2.0 Pro with silver-white panels, a dark wheeled base, and a cyan indicator
:width: 500px
:align: center

Tianyi 2.0 Pro in its default pose, rendered in DexSim OfflineRT using its embedded PBR materials.
:::

## Usage

The preview fetches the published archive on first use. You can also cache
it in advance with the data CLI. [Download the PBR asset ZIP](https://huggingface.co/datasets/DexForceAI/embodichain_data/resolve/7cbd7ba246cd38f5c268da9a74417f003de3bc5b/robot_assets/XHumanoidTianyi2Pro-PBR-v1.zip)

```bash
embodichain data download --name XHumanoidTianyi2Pro
embodichain preview-robot --robot XHumanoidTianyi2Pro
```

```python
from embodichain.extensions.robots import XHumanoidTianyi2ProCfg

cfg = XHumanoidTianyi2ProCfg.from_dict({"uid": "robot"})
robot = sim.add_robot(cfg=cfg)
```

## Simulation defaults

| Item | Default |
| --- | --- |
| Asset | `XHumanoidTianyi2Pro/tianyi_urdf.urdf` |
| Control parts | `torso` (4), `head` (3), `left_arm` (7), `right_arm` (7) |
| Arm FK/IK | From `body_yaw_link` to each native `wrist_roll_*_link` |
| Base | Fixed, 1 mm above the ground in the zero joint pose |
| Joint drives | Position PD, stiffness 150 N·m/rad and damping 8 N·m·s/rad |
| Joint limits | Source URDF position, effort, and velocity limits |

The right wrist joint keeps the source spelling `wrist_roll_r_joinst`.
Wheel and hand actuators are outside the supplied kinematic tree. The
head camera link is a geometric mounting frame. The preset uses simulation
drive gains and an identity TCP at each wrist.
