# GS-World G0 qualification

G0 for [#1489](https://github.com/DexForce/EmbodiChain/issues/1489) established a
working SDK/device baseline before migrating the GS-World draft in #1340.
This report retains the historical outcome and identifies existing tests to
reuse. It introduces no runtime API, diagnostic CLI or executable configuration.

## Recorded result

The 2026-12-30 run used EmbodiChain da6d37f12, DexSim 0.7.1rc1 build
ae694806f8965e805a2b44f98e3d0e53c9d69a40, Python 3.12.16, PyTorch 2.11.0+cu128
and one RTX PRO 5000 72GB Blackwell GPU (driver 580.126.20). The CPython 3.12
wheel matched its uv.lock SHA256 and all 1,505 installed SDK package files.

| Check | Historical observation |
|---|---|
| Scene capture | One visual object, two 64x64 views: finite RGB/alpha and nonzero finite pose gradients; physics step/time unchanged. |
| Tensor capture | Finite point-attribute gradients; backward worked after Session close while World remained alive. |
| Extended Tensor operations | Depth normalization, features, winner/statistics, ray surface/attribution and surface/field queries passed small-fixture checks. Split projection/compositing matched full standard RGB/alpha on that fixture. |
| Gaussian Kit | Fitting, evaluation and export entry points were importable. No extractor plugins were installed; these Kit workflows were not executed. |

The first Scene attempt aborted before capture because SDL had no video device.
Its retry passed with SDL_VIDEODRIVER=dummy, as used by repository CI.
Conservative GPU accounting, including that failure and polling overhead, was
0.103903 GPU-hours. These observations establish availability on the tested
installation, not numerical gradient accuracy, stereo pose recovery,
multi-environment isolation, physical success or latency.

## Reuse existing verification

Coverage below was inspected during PR simplification; these suites were **not
rerun** as part of that documentation-only change. Their fixtures and numerical
references stay with their owning project instead of being duplicated here.

| Boundary | Existing coverage |
|---|---|
| Managed Scene capture and pose writeback | [test_gaussian_070_geometry_outputs_sort_mode_and_differentiable_capture](https://github.com/DexForce/EmbodiChain/blob/da6d37f12842b61f8c80d456f0b2744b9418b867/tests/sim/test_gaussian_visuals_e2e.py#L913) |
| Tensor RGB/alpha, gradients and backward after close | DexSim test_gaussian_tensor_sdk.py: test_tensor_rgb_and_alpha_match_fp64_after_close |
| Features, depth and source-row attribution | Same SDK module: test_tensor_direct_rgb_features_and_depth_vjp, test_tensor_winner_preserves_source_rows_and_stable_ties |
| Projection/compositing | DexSim test_gaussian_tensor_projection.py: test_tensor_composite_matches_fused_feature_depth_and_camera_vjp |
| Ray surface, attribution and queries | DexSim test_gaussian_tensor_ray.py: test_ray_surface_matches_e0, test_ray_attribution_uses_depth_even_when_radial_weights_disagree, test_ray_queries_match_e0 |
| Screen statistics | DexSim test_gaussian_tensor_statistics.py: test_tensor_stats_publish_latest_success_without_changing_saved_results |

The SDK files are under modules/dexsim/python/test/render/ in Dexverse; the
listed tests were checked at build source ae694806f8. Use the owning SDK test
runner and a matching source/build. For the EmbodiChain case, use its existing
pytest entry with --run-gpu and the headless environment above. Record device,
versions and allowance before a new GPU run. G1–G6 extend the existing
EmbodiChain suite for new adapter behavior, including clock/snapshot semantics,
environment routing and selected visual writes.

## Evidence and next work

The original G0 checkout retains raw logs, arrays, source snapshots, wheel
verification and process receipts in ignored output/gs_world_g0_1489/.
The simplification checkout also preserves the original tracked JSON, script,
fixture and documents under ignored output/g0-slim-1490/original-tree/, with
an archive digest manifest. These are local experiment artifacts, not files
distributed by this PR. The original versioned record remains available at
[commit e1b5cb0ad](https://github.com/DexForce/EmbodiChain/tree/e1b5cb0ad86677280684c0404016d76036355464/docs/architecture/gs-world-071).

G1–G6 adapt #1340's protocols to current managed capture and add Scene/Tensor
stereo pose recovery with selected visual writes. See the
[runnable example](../../../examples/sim/gs_world/stereo_pose/README.md) for
usage and qualification limits. NMG adaptation, contact VJPs (#1429), and
FR3/cloth runtime and asset qualification remain separate work. The detailed
40-file migration inventory is retained with the experiment artifacts.
