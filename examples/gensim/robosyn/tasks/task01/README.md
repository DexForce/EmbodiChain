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

## Measured stock-CLI results

| Embodiment | Segments | Simulation seconds | Peak depression (mm) | Final depression (mm) |
| --- | ---: | ---: | ---: | ---: |
| Franka native / live recording | 6/6 | 11.56 / 11.56 | 5.00 / 5.00 | 0.98 / 0.98 |

The live recording has 290 frames at 25 Hz (11.60 s). The recorded articulation
had one contiguous interval above the required depression, followed by release.
All three configured final rules passed. The original native-substep finger
contact and unintended-contact qualification has not been reacquired.

Use the [suite preparation and run instructions](../../README.md) with
`task=1`, `name=click_bell`. The verified Franka camera used eye
`[0.35, 0.90, 1.70]`, target `[0.64, 0.20, 0.88]`, up `[0, 0, 1]` and
intrinsics `[800, 800, 480, 360]`.
