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

Tianji retains the archived installation override `[0.13, 0, 0.045]` and
the same physical scene and collision assets. It uses the inverse division of
the two grasps: the archived carton TCP and basket-entry poses become
geometry-derived Cartesian and joint goals, while the handle uses the stock
Pick, MoveHeldObject and Place services to keep the gripper closing command
throughout transport. The Tianji handle grasp uses a basket-local TCP X offset
of -21 mm to grip closer to the center of the handle and reduce basket tilt.
Placement preserves the current basket orientation.
The archived basket transport rate (48 samples,
1.12 rad/s and 1.9 rad/s²) is used for the deployment. Its environment component
differs only in the longer 1650-control horizon needed for the decomposed calls.

## Historical stock-CLI results (059f59f)

| Embodiment | Segments | Simulation seconds | Basket lift (mm) | Final Y shift (mm) |
| --- | ---: | ---: | ---: | ---: |
| Franka native / live recording | 14/14 | 38.96 / 38.96 | 67.52 / 67.52 | 198.71 / 198.71 |
| Tianji native / live recording | 15/15 | 60.80 / 60.88 | 77.57 / 78.37 | 201.66 / 202.17 |

All four runs passed the three final YAML conditions. At each measured carry
control boundary, all carton corners met the original elliptical footprint and
bottom-height checks, with relative tilt below 15 degrees. The original loaded
displacement state (>150 mm) held for 388 consecutive controls (minimum 55).
For Tianji that state held for 352 / 353 consecutive controls and the basket
did not drift after setdown. The Franka native and live-recorded basket
geometry results matched. The 975- and 1523-frame live videos were decoded
and visually checked at 25 Hz (39.00 and 60.92 s, respectively).

This is a stock CLI demonstration, not the archived timing and native-substep
bilateral finger contact/support/unintended-contact qualification.

Use the [suite preparation and run instructions](../README.md) with
`task=2`, `name=handle_basket`. Both recordings used eye
`[1.35, -0.25, 1.92]`, target `[0.57, 0.0, 0.98]`, up `[0, 0, 1]` and
intrinsics `[770, 770, 480, 360]`.
