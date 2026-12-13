# GS-World cloth over a round guide

Two Franka FR3 arms pull a marked cloth across a static cylinder, lay it on a
table and release one side at a time. A separately generated goal RGB image
drives the comparison. The demo uses DexSim 3DGS, NDM and the FR3 NMG actors and
keeps their weights fixed. The accepted-state adjoint comes from the external
NDM runtime. Axis translation and the late shared wrist movement are part of
this fixture.

The EmbodiChain soft-contact adapter takes the particle rows selected by
Newton. Its forward returns the original point and normal, in their original
order. Its backward replays Newton's own soft-contact kernel on those rows.
This example routes VJPs for particle–static-cylinder points and normals. NDM
continues to handle the full surface contact snapshot, including the table.

## Reproduction

Use the Python 3.12 physics and rendering environments described in the
[NDM tabletop instructions](https://github.com/gs-world/ndm/blob/e24d6973c9af6610c64db9dad6104b73c37907c3/scripts/gs_world_tabletop/README.md).
They use separately installed Newton and DexSim runtimes. The physics process
uses [Newton 25298aea](https://github.com/newton-physics/newton/commit/25298aea1691e060c86f95e8d2b773c898c006d3)
and the NDM v24 cloth40 checkpoint. Use the EmbodiChain checkout containing
this example for the FR3 NMG and particle contact adapter.

```bash
git clone https://github.com/gs-world/ndm.git ndm-demo
git -C ndm-demo fetch origin pull/1/head
git -C ndm-demo switch --detach e24d6973c9af6610c64db9dad6104b73c37907c3
git -C ndm-demo fetch origin pull/4/head
git -C ndm-demo worktree add --detach ../ndm-core 6ee08caadcfbfc59e9a94f060e0719f57ae11e27
export NDM_DEMO="$(realpath ndm-demo)"
export NDM_CORE="$(realpath ndm-core)"
```

The accepted-state integrator is reviewed in [NDM #4](https://github.com/gs-world/ndm/pull/4).

Set `EMBODICHAIN`, `NEWTON`, `PHYSICS_PYTHON` and `RENDER_PYTHON` to the
absolute checkout and environment paths. Set `ASSETS` to the directory where
the tabletop preparation script will put the Reading Room and NMG assets.
Set `SEED_RUN` to an unused output directory. The existing Reading Room cloth
runner generates `arms.json`, `input/camera.json` and `input/background.png`
for the guide example. A previous seed run with those files can be reused.

```bash
cd "$NDM_DEMO"
"$PHYSICS_PYTHON" scripts/fetch_model_snapshot.py
"$PHYSICS_PYTHON" scripts/gs_world_tabletop/prepare_assets.py \
  --case cloth --assets "$ASSETS"
"$PHYSICS_PYTHON" scripts/gs_world_tabletop/run.py cloth \
  --stage physics --assets "$ASSETS" --output "$SEED_RUN" \
  --embodichain "$EMBODICHAIN" --newton "$NEWTON" \
  --physics-python "$PHYSICS_PYTHON" --render-python "$RENDER_PYTHON"

cd "$EMBODICHAIN"
PYTHONPATH="$EMBODICHAIN" CUDA_VISIBLE_DEVICES=0 \
  "$PHYSICS_PYTHON" examples/sim/gs_world/cloth_over_rod \
  --ndm-demo "$NDM_DEMO" --ndm-core "$NDM_CORE" --newton "$NEWTON" \
  --seed-run "$SEED_RUN" --nmg "$ASSETS/franka.pt2" \
  --render-python "$RENDER_PYTHON" --render-gpu 0 \
  --output outputs/cloth-over-rod
```

The output directory must be new. It contains the goal image, initial and
terminal hashes, per-step adjoint norms, the finite differences, candidate
scores, and the recorded cloth, joints and release states. Use `--audit-only`
for the rollout gradients and finite differences without the placement trials.
With two GPUs, set `CUDA_VISIBLE_DEVICES` for physics and `--render-gpu` for
the image process. A source-built SDK can be supplied with
`--render-pythonpath` here and `--dexsim-path` in the seed runner.

To check the local particle operator against Newton collision queries, run
the following from the EmbodiChain checkout with the physics environment.

```bash
PYTHONPATH="$NEWTON:$EMBODICHAIN" \
  "$PHYSICS_PYTHON" -m pytest -q tests/sim/diff/test_newton_soft_contacts.py
```

## Recorded ablation

All branches start from the same cloth state and use the same RGB target and
the same 36-step, 90 Hz forecast. The fixed-geometry and Newton-VJP variants
share forward states. On the selected cylinder sidewall pairs, the local
point and normal relative errors against centered differences were each
approximately 0.001% in the original diagnostic.

| Adjoint | Action gradient L2 | Peak state adjoint |
| --- | ---: | ---: |
| Unrolled, frozen geometry | 2.63e10 | 2.70e14 |
| Unrolled, Newton contact point only | 2.75e10 | 2.82e14 |
| Unrolled, Newton normal only | 2.61e10 | 2.69e14 |
| Unrolled, Newton point and normal | 2.73e10 | 2.80e14 |
| Unrolled, elastic force derivative detached | 0.00405 | 2.54e3 |
| Accepted-state, Newton point and normal | 0.0619 | 2.63 |

The original direction gave centered differences −0.338, +0.216 and +0.193
at normalized steps 0.006, 0.012 and 0.08. At step 0.024 one side lost a color
marker. The corrected adjoint in that original direction was −0.0599. These
numbers reflect contact and solver branch changes in the full rollout. The
after-release lateral image derivative was −2.683 per metre, compared with
−3.118 and −2.952 per metre from the ±3 and ±6 mm centered differences.

Each placement row uses four forward stroke candidates and two released
shortlist evaluations. The last row adds three matching lateral candidates
per branch. The selected lateral move was +18 mm in both. The RMS is measured
over the trailing edge about 0.54 seconds after the second side is released.

| Replay | Frozen geometry | Newton point and normal |
| --- | ---: | ---: |
| Warm start | 35.78 mm | 35.78 mm |
| Unrolled | 22.46 mm | 24.52 mm |
| Accepted-state adjoint | 22.55 mm | 22.99 mm |
| Accepted-state adjoint and lateral movement | 12.89 mm | 7.17 mm |

The release metrics are scenario results. Small pose or numeric changes can
alter contact branches and the winning candidate. A fresh run of the
packaged example selected +12 mm for the native branch and reached 12.59 mm.
Its warm-start error was 35.78 mm.

For a fixed-action check of the recorded 7.17 mm row, run the same command
with a new output directory and append the following four wrist parameters
in metres. This takes the recorded stroke directly through the sequential
release.

```bash
--replay-theta 0.13980142465154746 0.007018230850250359 0.02862178314298898 0.018
```
