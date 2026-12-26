# Task08: Item assembly

Pick up the first connector, present its socket, pick up the second
connector, engage the two ends, release both and return the arms. The
original generated connector meshes and individual convex socket wall and
floor components are retained; no weld or attachment is added.

The stock Pick skill uses one fixed object-to-TCP option. The task-specific
left gripper TCP encodes the difference between the archived left and right
grasp transforms, without moving the physical fingers or collision
geometry. This preserves both original physical grasp targets with one
option, rather than modifying the shared robot preset or skill.
Franka releases the seated left connector before the right connector.

At docking, after both releases and at final acceptance, the left tip must
sit 6.0–14.2 mm inside the right socket. The fit check uses the archived
mouth and tip centers, a radial error limit of about 2.87 mm and a maximum
axis angle of 7 degrees. The original origin-spacing check also applies.

## Historical stock-CLI results (059f59f)

| Embodiment | Segments | Simulation seconds | Final insertion (mm) | Final radial error (mm) | Axis angle (deg) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Franka native / live recording | 8/8 | 21.32 / 21.32 | 9.16 / 9.16 | 2.40 / 2.40 | 1.79 / 1.79 |
| Tianji native / live recording | 8/8 | 26.08 / 26.08 | 10.70 / 11.00 | 2.51 / 2.29 | 0.91 / 1.76 |

All runs passed all three YAML final conditions. The measured connector
poses also satisfied the archived 6.0--14.2 mm insertion window, radial
error below 2.87 mm, and axis angle at most 7 degrees at the docking boundary and
throughout the return following release. Both connectors were lifted at
least 60 mm and their final mesh bottoms were within 0.4 mm of the table.
There was no measured drift during the returns. These are pose and input
geometry witnesses, not the original native-substep contact, bore-cooking
or control-budget qualification. The Franka (534 frames, 21.36 s) and Tianji
(653 frames, 26.12 s) live recordings were decoded and visually checked at 25 Hz.

Use the [suite instructions](../README.md) with `task=8`,
`name=item_assembly`. The recording used eye `[1.03, 0.07, 1.64]`, target
`[0.58, 0, 0.91]`, up `[0, 0, 1]`, and intrinsics `[980, 980, 480, 360]`.
