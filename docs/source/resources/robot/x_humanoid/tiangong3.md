# X-Humanoid Tiangong 3.0 V3

`XHumanoidTiangong3Cfg` configures the 31-joint bipedal humanoid from
`tiangong3_urdf-V3.zip`. The V3 archive's main URDF retains the internal
`tiangong3_0_V2_urdf` name. Its two hand endpoints are fixed TCP links.

## Usage

After placing the ZIP in the [local asset source directory](index.rst), prepare
the model and launch the preview:

```bash
embodichain data download --name XHumanoidTiangong3
embodichain preview-robot --robot XHumanoidTiangong3
```

```python
from embodichain.extensions.robots import XHumanoidTiangong3Cfg

cfg = XHumanoidTiangong3Cfg.from_dict({"uid": "robot"})
robot = sim.add_robot(cfg=cfg)
```

## Simulation defaults

| Item | Default |
| --- | --- |
| Asset | `XHumanoidTiangong3/tiangong3.urdf` |
| Control parts | `left_leg` (6), `right_leg` (6), `waist` (3), `head` (2), `left_arm` (7), `right_arm` (7) |
| Arm FK/IK | From `waist_pitch_link` to `left_tcp_link` and `right_tcp_link` |
| Base | Pelvis fixed 1.0 m above the ground in the zero joint pose |
| Joint drives | Position PD, stiffness 150 N·m/rad and damping 8 N·m·s/rad |
| Joint limits | Source URDF position, effort, and velocity limits |

The preset covers fixed-base joint control and manipulation. The camera, IMU,
and radar links are geometric mounting frames. The main URDF supplies the
complete simulated assembly, including the fixed meshes at the wrists.
