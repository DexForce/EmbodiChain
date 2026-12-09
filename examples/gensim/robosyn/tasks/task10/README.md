# Task10: Inert model and rack loading

The original scene contains a dry, empty model tube and rack. The right
hand picks the model, transfers it to the left hand, and the left hand
seats it in the original two-guide opening before both arms return.
There is no liquid or biological sample in this simulation.

The archived pickup and exchange datums and the original rack meshes are
retained. The stock Pick and MoveHeldObject skills precede explicitly
calibrated joint goals for the physical exchange and seating. A receiver-only
lift follows donor opening and withdrawal; the manual exchange does not
claim a stock symbolic HandOver transition. The stock goals retain both
gripper commands, and the guided placement has a measured alignment
condition before release and a separate final seated condition.

## Measured stock-CLI results

| Embodiment | Segments | Simulation seconds | Receiver-only lift (mm) | Final tilt (deg) | Floor gap (mm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Franka native / live recording | 20/20 | 36.88 / 36.88 | 34.88 / 34.88 | 3.30 / 3.30 | 0.04 / 0.04 |

Both runs passed six final YAML conditions and the archived final
two-guide geometry limits. The maximum guide overrun was 1.11 mm (limit
1.50 mm), both the model and rack had zero return drift, and the maximum
measured arm terminal error was 0.02494 rad. The 923-frame live recording
was decoded and visually checked at 25 Hz (36.92 s). This does not recreate
the original native-substep bilateral contact or control-budget evidence.

Use the [suite instructions](../../README.md) with `task=10`,
`name=sample_loading`, and `--renderer rt` for recording. The camera used
eye `[1.05, 0.43, 1.56]`, target `[0.61, -0.03, 0.96]`, up `[0, 0, 1]`,
and intrinsics `[930, 930, 480, 360]`.
