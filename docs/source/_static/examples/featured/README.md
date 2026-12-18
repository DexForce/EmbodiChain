# Gallery captures

Captured on 2026-12-17 from the checkout based on `5d1bf1765` with the
gallery changes, Python 3.12 and DexSim 0.7.0. Reproduce each case with the
commands in [the gallery](../../../examples/index.rst). These are illustrative
frames, not cross-hardware accuracy or performance targets.

| File | Source |
| --- | --- |
| cloth.jpg | Cloth and gel recording at 1.3 s |
| gaussian.jpg | Office sensor_full.mp4 at 6 s, third-person and wrist cameras |
| handover.jpg | Upright can playback at 14.4 s with --n_sample 12 |
| recovery.jpg | Push recovery native.mp4 at 10 s |
| instruction.jpg | Semantic task graph in English. Execution is checked separately in the report. |
| expansion.jpg | Quick viewer, default-combined, focus on the motion difference after preparing the UR5 cache and resuming collection. All four selected cases passed. |
| prediction.jpg | MOVi-Sphere rollout.mp4 at 1.5 s |

The retiming card uses the interactive viewer capture in the original example.
The tabletop lesson uses the RGB output of the camera script directly.

## Workflow gallery refresh · 2026-12-18

The instruction recording uses the gallery command with `--record`. Its
side camera captured 406 frames at 25 Hz during the measured scripted
workflow. The graph screenshot shows the earlier unbound plan.
The embodiment comparison videos and their trial conditions are in
`../../atomic_actions/embodiment_switching/validation.json`.

The streaming poster and `../../streaming/progress.js` come from the default
Panda comparison on CPU with seed 7. The viewer is shared with the example.
The replay contains recorded measurements, including wall times for this host.
To refresh it, run the command in the gallery and copy the completed run's
`progress.js` only after checking all three histories against `report.json`.
