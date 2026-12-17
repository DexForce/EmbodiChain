| Bare PiPER-X | PiPER-X with AGX gripper |
| --- | --- |
| <a href="../../_static/robots/agilex_piper_x.png">Bare PiPER-X in DexSim</a> | <a href="../../_static/robots/agilex_piper_x_agx_gripper.png">PiPER-X with its AGX gripper in DexSim</a> |

The two images use the same arm pose, camera and default scene. DexSim
captured both at 960 × 1200 with OfflineRT and DLSS Ray Reconstruction after
48 warmup frames. [Bare-arm capture](../../_static/robots/agilex_piper_x.render.json) ·
[Mounted capture](../../_static/robots/agilex_piper_x_agx_gripper.render.json)

**Bare arm**

The `AgilexPiperX` catalog preset provides six revolute joints in the `arm`
control group. Its numerical FK and IK use the portable URDF through the
mounting flange. The source models and their MIT license are pinned to the
[official AgileX description](https://github.com/agilexrobotics/agx_arm_urdf/tree/680fa925cd00db7e2628563d2edc5540963045de).
The preset uses the URDF's J6 position limits of ±2.9670597 rad (±170°)
in simulation and IK.

```bash
embodichain data download --name AgilexPiperX
embodichain preview-robot --robot AgilexPiperX
```

```python
from embodichain.extensions.robots import AgilexPiperXCfg

cfg = AgilexPiperXCfg.from_dict({})
```

See {ref}`AGX gripper <robot-agilex-agx-gripper>` for the mounted configuration.
