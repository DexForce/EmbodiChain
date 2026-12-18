# Task05: Items handover

Grasp the pen with the right hand, transfer it to the left, place it inside
the holder, and return both arms. Both deployments use the generated pen
and repaired holder, with a convex hull for the pen and explicit contact
friction. Only Franka requires sampled receiver labels.

Franka uses the stock Pick, MoveHeldObject, HandOver and Place services. The
receiving grasp is selected from newly generated physical labels (3061 in
the measured preparation), not the archived label file. Before the exchange,
the held pen is rolled 45 degrees around its long axis to make the stock
receiver approach feasible. The placement rotates the pen 60 degrees about
the same axis relative to the archived vertical target. Place uses the
world-frame `pen_insertion_datum` (Z = 0.95134 m), not a holder-relative
release height. The gripper retreats in the release orientation before
turning to park. The episode horizon is 700 controls.

Tianji's two IK root frames coincide, so the stock held-object HandOver
cannot resolve a root-to-root receiving direction for this embodiment. Its
deployment uses the stock right-hand Pick and MoveHeldObject followed by
geometry-derived paired joint goals for the physical exchange and insertion.
The right hand closes across the pen at table clearance and lifts vertically.
The receiver approaches above the holder without commanding the donor arm
to a new pose during closure. The donor aims at (0.599, 0.002, 0.975) m
to move the pen farther between the receiving pads. The checks still use
the original exchange point (0.600, 0, 0.965) m, with a 25 mm approach
tolerance and a 40 mm handover tolerance. Tianji has its own table friction,
motion limits and 1150-control horizon.

On main `c7a128a9`, the handover errors were 9.33 mm (Conda) and 10.67 mm
(Docker). After the donor withdrew, the receiver alone lifted the pen
34.65 mm and 36.68 mm, respectively. Both runs passed the final containment
and return checks.

## Historical stock-CLI results (059f59f)

| Embodiment | Segments | Simulation seconds | Final center distance (mm) | Mesh overlap (mm) |
| --- | ---: | ---: | ---: | ---: |
| Franka native / live recording | 7/7 | 21.32 / 21.32 | 7.96 / 7.96 | 90.81 / 90.81 |
| Tianji native / live recording | 16/16 | 31.36 / 31.32 | 12.86 / 14.60 | 90.81 / 90.86 |

Both runs passed four final rules and verified the stock transfer to the left
hand. The final pen axis was 17.42 degrees from upright, the maximum measured
pen radius below the holder rim was 25.47 mm, and neither the pen nor the
holder moved materially during the returns. The original geometric position,
axis, mesh-overlap and retention bounds passed in both runs. The 534-frame
live recording (21.36 s at 25 Hz) was decoded and visually checked through
the actual receiver-close, source-release and withdrawal phases. The original
bilateral native-substep grasp/contact/support qualification is not claimed.

Both Tianji runs passed the four final YAML rules and the original geometric
subset. After the donor visibly opened and withdrew, the receiver alone
raised the pen by 33.92 / 34.88 mm. The final pen axis was 18.92 / 5.17 degrees
from upright. The pen did not drift during returns. The 784-frame live video
(31.36 s at 25 Hz) was decoded and visually checked, including the exchange
and receiver-only lift. This is physical geometric transfer evidence, not a
stock HandOver symbolic-state verification.

Use the [suite preparation and run instructions](../README.md) with
`task=5`, `name=items_handover`. Run `affordance precompute-grasp-cache`
for the Franka deployment before `run-task`. The historical Franka and Tianji
runs used verified pen and holder collision inputs. The current preparation
tool intentionally does not seed those caches; fresh-run equivalence is not
implied by the historical results.

The recording used eye `[1.15, -0.02, 1.58]`, target `[0.55, 0, 0.98]`,
up `[0, 0, 1]`, and intrinsics `[880, 880, 480, 360]`.
