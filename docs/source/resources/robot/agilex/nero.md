# AgileX Nero

![AgileX Nero in EmbodiChain OfflineRT](../../../_static/robots/agilex_nero.png)

EmbodiChain captured the bare arm in its default simulation scene, matching
the PiPER-X preview's 960 × 1200 output, OfflineRT renderer, DLSS Ray
Reconstruction, 1 sample per pixel, and 48 warmup frames. The camera framing
and joint pose are specific to Nero.
{download}`Capture parameters <../../../_static/robots/agilex_nero.render.json>`

The `AgilexNero` preset provides a fixed-base arm with seven revolute joints
(`joint1` through `joint7`) in the `arm` control group. It starts at zero
joint angles and uses `base_link` as the kinematic root and `flange_link`
as the default tool center point. The default IK solver is Warp SSIK in strict
mode, using Nero's spherical shoulder and wrist geometry. Tools can be attached
to `flange_link` through the regular URDF component assembly.

The portable URDF includes the manufacturer's flange and references the
original visual and collision meshes. The asset cache verifies the source
files and retains their MIT license. The drive effort and velocity caps are
100 N·m and 5 rad/s per joint as authored in the URDF. The position-drive
gains are simulation defaults.
[Pinned AgileX model](https://github.com/agilexrobotics/agx_arm_urdf/tree/680fa925cd00db7e2628563d2edc5540963045de/nero)

```bash
embodichain data download --name AgilexNero
embodichain preview-robot --robot AgilexNero
```

```python
from embodichain.extensions.robots import AgilexNeroCfg

cfg = AgilexNeroCfg.from_dict({})
```
