# Task01: Click bell

Close the pressing hand, approach the bell, depress its cap once, release it,
and return both arms to their initial postures.

The archived bell mesh, prismatic joint, 5 mm physical travel, spring drive,
scene and robot calibration are preserved. The original custom Press factory
is expressed as geometry-derived Cartesian goals and a stock joint command.
For Franka the closed-fingertip offset is 33.16 mm, derived from the pinned
Robotiq finger collision meshes and URDF at the archived close command.
The measured stroke gate remains at least 4.8 mm and the release window is
within 1.5 mm of zero.

Tianji retains the original deployment's 120 mm X installation override,
robot configuration and vertical press direction. Its closed-fingertip
geometry supplies the 51.40 mm offset. Both embodiments share the Task Program,
physical environment and measured evaluation component.

## Historical stock-CLI results (059f59f)

| Embodiment | Segments | Simulation seconds | Peak depression (mm) | Final depression (mm) |
| --- | ---: | ---: | ---: | ---: |
| Franka native / live recording | 6/6 | 11.56 / 11.56 | 5.00 / 5.00 | 0.98 / 0.98 |
| Tianji native / live recording | 6/6 | 13.92 / 13.92 | 5.00 / 5.00 | 0.98 / 0.98 |

The live recordings have 290 and 349 frames at 25 Hz (11.60 and 13.96 s).
Each recorded articulation had one contiguous full-stroke interval followed by
release. Both deployments passed all three configured final rules; Tianji's
measured maximum arm error from reset was less than 0.001 rad. The original native-substep finger
contact and unintended-contact qualification has not been reacquired.

Use the [suite preparation and run instructions](../README.md) with
`task=1`, `name=click_bell`. The verified camera used eye
`[0.35, 0.90, 1.70]`, target `[0.64, 0.20, 0.88]`, up `[0, 0, 1]` and
intrinsics `[800, 800, 480, 360]`.
