# Task07: Mixer operating

Pick up the beaker with the right hand, place it on the mixer cross, park
the right arm, press and release the side switch with the left hand, then
return both arms. The generated meshes, beaker compound collision, physical
switch proxy with a 4.5 mm prismatic stroke and spring drive, and archived
pickup/placement calibration are retained.

The archived custom press factory is represented by stock Cartesian and
joint goals. Franka's measured closed pad-to-TCP depth is 33.16 mm; the
archived contact surface, direction, tangent offset and standoff define the
geometric targets. The program requires at least the original 3.6 mm native
switch travel and a measured spring release.
Tianji uses its measured 51.40 mm closed-pad depth and the archived
Tianji-specific press stroke. Its placement preserves the measured held
orientation, and its separate 900-control horizon accommodates the return.

## Historical stock-CLI results (059f59f)

| Embodiment | Segments | Simulation seconds | Beaker cross error (mm) | Switch stroke (mm) |
| --- | ---: | ---: | ---: | ---: |
| Franka native / live recording | 10/10 | 25.40 / 25.40 | 3.41 / 3.41 | 4.50 / 4.50 |
| Tianji native / live recording | 10/10 | 28.80 / 28.76 | 2.71 / 1.00 | 3.80 / 3.80 |

All runs passed the five final YAML conditions. For Franka the beaker was upright
(0.06 degrees tilt), its bottom was 1.66 mm above the plate plane, and it
did not move after placement. The switch exceeded the native minimum travel
during one contiguous 42-control interval and returned to zero. The
636-frame live recording was decoded and visually checked at 25 Hz (25.44 s).
For Tianji the beaker tilt was 0.56 / 1.08 degrees and its bottom was
1.69 / 1.52 mm above the plate, with zero measured drift in both runs.
The switch exceeded the native travel threshold for nine consecutive controls
and returned to zero. The 720-frame live recording was decoded and visually
checked at 25 Hz (28.80 s).
The measured outcome covers physical switch travel and spring release only,
not electrical/motor operation or the original native-substep contact-impulse
qualification.

Use the [suite preparation and run instructions](../README.md) with
`task=7`, `name=mixer_operating`. For this task's transparent beaker material,
record with `--renderer rt` rather than `hybrid`. The camera used eye
`[0.95, 0.70, 1.60]`, target `[0.60, 0, 0.92]`, up `[0, 0, 1]`, and
intrinsics `[900, 900, 480, 360]`.
