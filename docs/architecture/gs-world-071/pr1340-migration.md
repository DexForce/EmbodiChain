# PR #1340 migration register

This register covers the 40 changed paths in
[`ac4364651`](https://github.com/DexForce/EmbodiChain/pull/1340/commits/ac4364651626c9d8c4ae1b2cb057d38329748847),
relative to its original base `16445a741`. The destination baseline for G0 is
`da6d37f12842b61f8c80d456f0b2744b9418b867`. All migrations remain **planned**.
Historical checks are evidence for their recorded source and SDK only.

| Source paths in #1340 | Destination / work package | Required reconciliation |
|---|---|---|
| `embodichain/lab/gs_world/__init__.py`, `gaussian_types.py`, `tests/lab/test_gs_world.py` | G1: value-only protocols, frame identity, typed states and cameras | Extract contracts without engine initialization. Preserve frame identity and graph ownership; define visual publication/binding revisions. |
| `embodichain/lab/gs_world/gaussian.py` | G1 Scene adapter; G4 routing/sharing; G6 writeback integration | Use current managed capture, retain capability distinctions and live/snapshot semantics. Revalidate on the pinned wheel. |
| `embodichain/lab/__init__.py` | G1 lazy public export | Importing contracts must neither construct a World nor load a policy. |
| `embodichain/lab/sim/sim_manager.py`, `spawn/_visuals.py`, `spawn/scene.py` | G1/G6 integration with current SimulationManager/Spawn | Current main already owns Gaussian target resolution, capture and pose binding. Reuse these owners instead of copying the draft's parallel resolver. |
| `tests/sim/test_gaussian_visuals_e2e.py` | G1/G4/G6 production integration coverage | Carry over meaningful cases for native USD and multi-element roots; extend current coverage only for remaining gaps. |
| `embodichain/extensions/models/policy/nmg_motion.py`, `tests/models/policy/test_nmg.py` | NMG adapter after G1, under current `extensions/src/embodichain/extensions/models/` ownership | Reconcile the current NMG package, graph/bundle format, joint/TCP mapping, feedback and controller timing. Do not restore obsolete package paths or tune NMG training on downstream tasks. |
| `embodichain/lab/sim/diff/_contact_vjp.py`, `_newton_contacts.py`, `_newton_convex_contacts.py`, `_newton_convex_features.py`, `_newton_hull_features.py`, `_newton_manifold.py`, `_newton_soft_contacts.py` | #1429 contact work packages C1/C2 | Separate pure Compute kernels from native contact adaptation, centralize Newton compatibility, qualify exact/surrogate/fallback paths and Warp/CUDA parity. |
| `tests/sim/diff/test_newton_contacts.py`, `test_newton_convex_contacts.py`, `test_newton_soft_contacts.py` | C1/C2 production tests at their final owning layer | Preserve independent forward/gradient references and fixed-feature assumptions; no undeclared patch/native-extension prerequisite. |
| `examples/sim/gs_world/convex_contact_gradients/README.md`, `newton-trace.patch` | C2 compatibility evidence and C3 reproduction | Preserve historical patch provenance. The supported delivery path must resolve its mandatory manual patch dependency; do not silently apply the old patch. |
| `examples/sim/gs_world/cloth_over_rod/README.md`, `__main__.py`, `_image.py`, `_rollout.py` | C3 cloth example requalification | Record NDM runtime/version and source inputs. Re-run optimization and execution separately; preserve historical results. |
| `examples/sim/gs_world/ping_pong/README.md`, `__main__.py`, `_camera.py`, `_flight.py`, `_state.py`, `_vision.py`, `compare.py` | FR3 application after the rendering/calibration and deployment prerequisites | Reuse numerical helpers after contract review. Keep execution, stereo estimation and control fixed when swapping forecasting providers. |
| `tests/examples/test_gs_world_ping_pong.py` | FR3 runtime/production contract coverage | Test the owning runtime/adapter contracts; retain an executable example smoke separately from production tests. |
| `docs/source/api_reference/gs_world.rst`, `docs/source/api_reference/index.rst` | Documentation in each delivering PR | Document only landed public APIs and their verified support matrix. |
| `agent_context/MAP.yaml`, `topics/simulation-system/simulation-system.md`, `topics/differentiable-env/differentiable-env.md` | Routed context updates with each affected change | Map the final owners and supported behavior. Avoid duplicating shared contracts. |

## Closure rule

Every source path must be linked to a merged change, an explicit follow-up or a
recorded deferral before #1340 is closed as superseded. Closing the historical PR
does not mark unfinished G/R/C work complete. G0 neither changes that PR nor
migrates its implementation.

## Later deployment inputs checked during G0

| Input | Observed state | Remaining qualification |
|---|---|---|
| Office scene | Current main has the `RoboSplatterOfficeGS` deployment under `extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/gaussian_pick_place/`. | Freeze the actual cached asset bytes, scale and authored transform at R1; G0 did not download or load this asset. |
| FR3 embodiment | The existing Office deployment declares an FR3 and parallel hand; the draft predictor example expects an FR3 URDF/mesh tree. | Select and verify the exact embodiment/TCP/control mapping before the FR3 experiment. |
| NMG policy | `/root/sources/neural_motion_generator/models/franka.pt` is present locally (21,717,847 bytes). The draft explicitly expects a historical v1 ONNX actor. | Select a supported export and record its digest and source lineage. File presence does not establish draft/current-runtime compatibility; no weights were loaded or exported in G0. |
| Execution/prediction runtime | The draft requires deployment-supplied `--runtime module:factory`, with independent execution and prediction identities. No factory has been selected for this delivery. | Freeze the provider, dependencies and configuration before FR3 integration. |
| NDM cloth runtime | The draft's accepted-state experiment has an external runtime dependency. | Freeze and qualify the deployment version in C3; historical results are retained as references. |
| Mesh extraction | G0 Kit discovery returns no installed extractors. | Select and install the declared R3 plugins in an isolated environment; E0/X3 additionally needs its original model state and matching calibrated inputs. |
