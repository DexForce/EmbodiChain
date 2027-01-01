# GS-World

`embodichain/lab/gs_world/` owns value-only Motion, Physics, Renderer and
StateDecoder protocols plus source-frame identity. Importing the public ports
does not initialize an engine or policy. `SimulationManager.create_gaussian_renderer`
uses current managed capture; World, target resolution, publication and writes
remain owned by [the simulation system](../simulation-system/simulation-system.md).

Scene rendering consumes logical world poses and renderer-local visual keys.
Tensor rendering consumes explicit point tables grouped by environment. Camera
selection preserves IDs, calibration, clipping and duplicates together. Returned
images preserve source identity and describe channel units/validity. Weighted
and expected optical depth are distinct; Camera's existing depth API is separate.

The converter reads checked original flat-PLY leaf geometry and snapshots its
instance baseline. Its initial supported profile is configured SH0 assets with
positive uniform instance placement. It preserves explicitly supplied tensor
graphs, exposes independent base parameters and explicit sharing groups, and
records source row ranges. Per-call gains multiply the frozen instance gains;
the baseline visibility combines owner and element visibility per environment.
Include every intended contributor explicitly.
Numerical rigid placement and SE(3) kernels live in Compute without sim imports.

Pose fitting is read-only and optimizes only selected rigid pose rows. Applying
an estimate is separate and requires its originating live managed identity and
an explicit target selection. Logical-root writes preserve visual-element
offsets. Native partial failures retain per-element outcomes and reconcile
managed readback where possible; they do not imply rollback. Rebind after
topology, replacement or fixed-offset changes. A snapshot remains scene-owned,
and an external point-table estimate does not acquire scene write access.

Use the owning [Gaussian guide](../../../docs/source/features/gaussian_splatting.md)
and stereo example for the concrete workflow. Focused contracts are in
`tests/lab/gs_world/`, numerical checks in `tests/compute/geometry/test_gaussian.py`,
and native integration in `tests/sim/test_gaussian_visuals_e2e.py`. Reuse SDK
numerical/lifecycle tests for backend behavior instead of duplicating them.
