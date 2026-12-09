# Task02: Handle basket

The left hand grasps the milk carton and releases it inside the basket. The
right hand grasps the handle, carries the loaded basket across the table, sets
it down, and both arms return to their initial postures.

The original generated carton, basket and compound basin/handle collisions are
preserved. Franka uses the archived carton grasp and basket handle calibration.
The basket approach and withdrawal are Cartesian goals. During lift, transport
and setdown, geometric handle goals are solved into a small set of joint
postures with the closing hand command included. This preserves squeeze while
the stock joint planner generates motion from the live state; these postures
are not a sampled or replayed trajectory. The decomposed calls need a longer
episode horizon (1100 controls versus the archived 815).

## Measured stock-CLI results

| Embodiment | Segments | Simulation seconds | Basket lift (mm) | Final Y shift (mm) |
| --- | ---: | ---: | ---: | ---: |
| Franka native / live recording | 14/14 | 38.96 / 38.96 | 67.52 / 67.52 | 198.71 / 198.71 |

Both runs passed the three final YAML conditions. At each measured carry
control boundary, all carton corners met the original elliptical footprint and
bottom-height checks, with relative tilt below 15 degrees. The original loaded
displacement state (>150 mm) held for 388 consecutive controls (minimum 55).
The native and live-recorded basket geometry results matched. The 975-frame
live video was decoded and visually checked at 25 Hz (39.00 s).

This is a stock CLI demonstration, not the archived timing and native-substep
bilateral finger contact/support/unintended-contact qualification.

Use the [suite preparation and run instructions](../../README.md) with
`task=2`, `name=handle_basket`. The Franka recording used eye
`[1.35, -0.25, 1.92]`, target `[0.57, 0.0, 0.98]`, up `[0, 0, 1]` and
intrinsics `[770, 770, 480, 360]`.
