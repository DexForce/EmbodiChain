`XHumanoidTiangong3Cfg` configures the 31-joint bipedal humanoid from
`tiangong3_urdf-V3.zip`. The V3 archive's main URDF retains the internal
`tiangong3_0_V2_urdf` name. Its two hand endpoints are fixed TCP links.

<a href="../../_static/robots/x_humanoid/tiangong3.png">Reference render · Tiangong 3.0 V3 in its default pose, rendered in DexSim OfflineRT using its embedded PBR materials.</a>

**Usage**

The preview fetches the published archive on first use. You can also cache
it in advance with the data CLI. [Download the PBR asset ZIP](https://huggingface.co/datasets/DexForceAI/embodichain_data/resolve/7cbd7ba246cd38f5c268da9a74417f003de3bc5b/robot_assets/XHumanoidTiangong3-PBR-v1.zip)

```bash
embodichain data download --name XHumanoidTiangong3
embodichain preview-robot --robot XHumanoidTiangong3
```

```python
from embodichain.extensions.robots import XHumanoidTiangong3Cfg

cfg = XHumanoidTiangong3Cfg.from_dict({"uid": "robot"})
robot = sim.add_robot(cfg=cfg)
```

**Simulation defaults**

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

**Hand-motion example**

Record a wave, a wrist turn and a two-hand reach using fixed-base kinematic
poses. The example writes an MP4 and a joint trajectory JSON. It requires
OfflineRT and FFmpeg with libx264.

```bash
embodichain run-example sim/motion/x_humanoid_hand_motion --robot XHumanoidTiangong3
```
