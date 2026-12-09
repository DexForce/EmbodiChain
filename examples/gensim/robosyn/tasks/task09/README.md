# Task09: Dry articulated-tool manipulation

The generated workcell contains exactly one empty beaker and a floating
articulated tool with a spring-driven prismatic joint. There is no fluid
or second container. This demonstration covers the mechanical manipulation
only, not any liquid transfer or laboratory procedure.

The original scene and native prismatic mechanism are retained. Instead of
the archived custom root-object projection, the deployment uses stock joint
goals calibrated from the archived geometry and the current reset/hold poses.
Full joint goals maintain the donor jaw command while the other arm moves.
For Franka the contact-limited jaw needs a wider tracking tolerance; the
actual arm terminal error is independently checked against 0.04 rad. The
2600-control horizon accommodates the additional stock command boundaries.

## Measured stock-CLI results

| Embodiment | Segments | Simulation seconds | Joint minimum (mm) | Released joint (mm) |
| --- | ---: | ---: | ---: | ---: |
| Franka native / live recording | 18/18 | 77.36 / 77.36 | -6.00 / -6.00 | 14.00 / 14.00 |

Both runs passed six final YAML conditions. The tool remained upright
within the archived 20-degree limit during the dry mechanical stroke,
returned to a horizontal resting pose, and showed less than 0.01 mm of
measured release drift. The maximum arm terminal error was 0.00751 rad.
The 1935-frame live recording was decoded and visually checked at 25 Hz
(77.40 s). Native-substep contact qualification was not reacquired.

The legacy projective UV replacement is disabled to preserve the authored
mesh UVs with the pinned SDK. Franka's original beaker collision mesh is
staged automatically at the current cache key by the archive preparation
tool. Use the [suite instructions](../../README.md) with `task=9`,
`name=manipulate_pipette`, and `--renderer rt` for recording. The camera
used eye `[1.06, 0.34, 1.63]`, target `[0.52, -0.09, 1.00]`, up
`[0, 0, 1]`, and intrinsics `[830, 830, 480, 360]`.
