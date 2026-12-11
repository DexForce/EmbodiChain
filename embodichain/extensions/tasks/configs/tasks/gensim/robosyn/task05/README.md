# Task05: Items handover

Grasp the pen with the right hand, transfer it to the left, place it inside
the holder, and return both arms. The archived generated pen, repaired holder,
right pickup calibration, and left receiving-ready posture are preserved.

Franka uses the stock Pick, MoveHeldObject, HandOver and Place services. The
receiving grasp is selected from newly generated physical labels (3061 in
the measured preparation), not the archived label file. Before the exchange,
the held pen is rolled 45 degrees around its long axis to make the stock
receiver approach feasible. The placement rotates the pen 60 degrees about
the same axis relative to the archived vertical target; this preserves its
insertion axis. The release height is 140 mm rather than 121 mm above the
holder origin for finger clearance, with a longer controlled opening and
settle interval. The decomposed workflow has a 700-control episode horizon.

Tianji's two IK root frames coincide, so the stock held-object HandOver
cannot resolve a root-to-root receiving direction for this embodiment. Its
deployment uses the stock right-hand Pick and MoveHeldObject followed by
geometry-derived paired joint goals for the physical exchange and insertion.
The original vertical marker pickup station, screened receiver TCP, 60-degree
insertion spin, 121 mm release target and insertion turn offset are reused.
The receiver TCP depth is increased by 8 mm, the receiver/donor hand stiffnesses
are 2000/1500, and the short joint-call grid and archived loaded transfer speed
preserve the physical squeeze between phases. The empty receiver approaches
above the holder rather than sweeping through it. The environment YAML
differs only in its 1150-control horizon. No sampled grasp cache is required
by this Tianji deployment.

## Measured stock-CLI results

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
