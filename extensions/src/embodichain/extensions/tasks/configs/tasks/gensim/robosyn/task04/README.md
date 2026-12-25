# Task04: Table rearrangement

Lift the fork and spoon together, move both to the archived arrangement beside
the plate, release them, then return both arms. The generated meshes, physical
scene and original object-to-gripper calibrations are reused. Each paired
phase uses one geometry-derived dual-arm joint goal, including both gripper
commands, so the stock joint planner generates both arms' movement on the
same control grid from the observed state. No recorded motion is an input.

Tianji retains the archived 100 mm X installation override and its own final
utensil heading. The spoon's calibrated TCP was moved 5 mm along the approach
axis and 6 mm along the closing axis after observing missed/slipping grasps.
Its hand-drive stiffness is 1000 rather than 500, and the slower joint motion
keeps both utensils held during the large turn. The physical environment is
identical except for the 750-control episode horizon.

The final layout follows the generated archive's qualified same-side
placement convention: fork at negative plate-relative Y and spoon at positive
Y, both lying flat and parallel. The original benchmark's object-specific
side/height rule was not satisfied by that archived convention either; this
example does not claim to restore it or the strict 80 ms native synchrony gate.

After release, after the arms return and at final acceptance, the fork and
spoon must be parallel within 8 degrees. The check compares their long
axes in the table plane and allows either end to point forward.

## Historical stock-CLI results (059f59f)

| Embodiment | Segments | Simulation seconds | Peak lift, fork / spoon (mm) | Parallel error |
| --- | ---: | ---: | ---: | ---: |
| Franka native / live recording | 10/10 | 11.24 / 11.24 | 57.62 / 158.08 | 3.31 degrees |
| Tianji native | 10/10 | 25.00 | 61.56 / 141.27 | 2.28 degrees |
| Tianji live recording | 10/10 | 25.00 | 61.54 / 134.18 | 2.05 degrees |

Both Franka runs passed the seven conditions configured at the time. Both
utensils were airborne together for 36 controls. Final plate-relative Y was -156.23 mm
for the fork and +161.73 mm for the spoon. Neither utensil moved during the
returns; the plate was undisturbed. The independent live camera recording
matched the native geometry measurements and was visually checked (282
frames at 25 Hz, 11.28 s).

Both Tianji runs also passed the seven final conditions. Both utensils were
airborne together for 68 / 66 controls; final plate-relative Y was
-159.56 / -159.82 mm for the fork and +162.14 / +157.03 mm for the spoon.
Neither utensil drifted during the returns. The 626-frame live recording
was decoded and visually checked at 25 Hz (25.04 s).

Use the [suite preparation and run instructions](../README.md) with
`task=4`, `name=table_rearrangement`. The recording used eye
`[1.15, -0.05, 1.78]`, target `[0.51, 0, 0.86]`, up `[0, 0, 1]`, and
intrinsics `[900, 900, 480, 360]`.
