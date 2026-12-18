# Task10: Inert model and rack loading

The original scene contains a dry, empty model tube and rack. The right
hand picks the model, transfers it to the left hand, and the left hand
seats it in the original two-guide opening before both arms return.
There is no liquid or biological sample in this simulation.

The archived pickup and exchange datums and the original rack meshes are
retained. Franka uses stock Pick and MoveHeldObject; Tianji uses stock Pick
and a nearby reachable geometric exchange datum. Both then use explicitly
calibrated joint goals for the physical exchange and seating. A receiver-only
lift follows donor opening and withdrawal; the manual exchange does not
claim a stock symbolic HandOver transition. The stock goals retain both
gripper commands, and the guided placement has a measured alignment
condition before release and a separate final seated condition.
Tianji uses a deeper geometric receiver grasp, smaller orientation increments
and a measured alignment correction. Its stock pickup attachment monitor
accounts for axial roll of the round model; the measured pickup axis, final
guide geometry and floor placement remain independently checked.

## Original pinned-runtime results

| Embodiment | Segments | Simulation seconds | Receiver-only lift (mm) | Final tilt (deg) | Floor gap (mm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Franka native / live recording | 20/20 | 36.88 / 36.88 | 34.88 / 34.88 | 3.30 / 3.30 | 0.04 / 0.04 |
| Tianji native / live recording | 24/24 | 31.72 / 31.72 | 34.86 / 35.18 | 4.38 / 2.76 | -0.01 / 0.05 |

All runs passed six final YAML conditions and the archived final
two-guide geometry limits. The maximum guide overrun was 1.11 mm for
Franka and 1.23 / 1.34 mm for Tianji (limit 1.50 mm). Both the model and
rack had zero return drift. The maximum measured arm terminal error was
0.02494 rad for Franka and 0.00251 rad for Tianji. Both live recordings
(923 and 794 frames; 36.92 and 31.76 s) were decoded and visually checked
at 25 Hz. This does not recreate
the original native-substep bilateral contact or control-budget evidence.

## Historical shared-runtime cold runs

Both migrated selectors ran from reset at seed 0 with the shared Conda
runtime: local EmbodiChain `d3e6b5a`, DexSim `0.6.0rc2`, and the installed
MuJoCo pair `3.15.0`. Each case started with verified source assets and the
official rendering resources, without a home seed, archived trajectory or
collision cache. The main-camera videos were decoded and visually checked.

| Embodiment | Segments | Final checks | Final tilt (deg) | Center error (mm) | Main-camera frames |
| --- | ---: | ---: | ---: | ---: | ---: |
| Franka | 20/20 | 6/6 | 5.015 | 4.604 | 923 |
| Tianji | 24/24 | 6/6 | 3.736 | 4.653 | 794 |

Franka uses a 5.1-degree demo-only limit after release. The 5-degree
pre-release check and Tianji's limit are unchanged. Franka's 5.015-degree
measurement is not a pass against the original 5-degree post-release rule.

Use the [suite instructions](../README.md) with `task=10`,
`name=sample_loading` and `--renderer rt` for the built-in main camera.
