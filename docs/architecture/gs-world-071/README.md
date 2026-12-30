# GS-World 0.7.1 qualification — G0

This record implements the first stage of
[#1489](https://github.com/DexForce/EmbodiChain/issues/1489): qualify the pinned
SDK/device, account for #1340, and freeze the initial validation contract before
implementing the proposed adapters.

## Baseline and authorization

- EmbodiChain: `da6d37f12842b61f8c80d456f0b2744b9418b867` (current main when G0 began).
- PR #1340: `ac4364651626c9d8c4ae1b2cb057d38329748847`; see the
  [40-path migration register](pr1340-migration.md).
- SDK: `dexsim-engine==0.7.1rc1`, build
  `ae694806f8965e805a2b44f98e3d0e53c9d69a40`.
- Primary interpreter: `/root/miniconda3/envs/py312/bin/python`, Python 3.12.16,
  PyTorch 2.11.0+cu128. The existing Python 3.11 environment has an old 0.6.0 SDK
  and is excluded from this qualification.
- User-authorized resources: GPU 5, UUID
  `GPU-569c23a7-9291-45ef-c727-ba74d63708db`, one GPU process, at most 0.5 GPU-hours,
  including initialization and one repair retry. No training or latency benchmark.
- Source changes are isolated in branch `codex/gs-world-g0-1489`; existing
  worktrees and their uncommitted work remain untouched.

The machine-readable [acceptance configuration](acceptance.json) freezes the
fixture, core probes, resource ceiling and contracts to resolve in G1.

## Result: G0 passed

The core Scene and Tensor probes completed with exit code 0 on GPU 5. The
installed SDK's 1,505 package files match the authenticated CPython 3.12 wheel,
whose SHA256 equals the value in `uv.lock`:
`28e40ba044b1f7994dbce1ffac2cdf86760987b8b4f8e859a175b5812c4fe769`.

| Probe | Outcome and scope |
|---|---|
| Scene, first attempt | Native abort before capture: SDL had no video device. Retained exit code 134 and console; consumed the one repair retry. |
| Scene, CI headless configuration | Passed two-view RGB/alpha and finite nonzero six-DoF pose gradients. Physics step/time remained `0 / 0.0`. |
| Tensor core | Passed RGB/alpha and point-attribute gradient smoke; backward succeeded after Session close while World remained live. |
| Standard extensions | Passed depth normalization, features, winner row range and screen gradient statistics. |
| Projection/composite | RGB and alpha maximum absolute differences were both `0.0` against the complete standard render on this fixture; chained position gradient was finite and nonzero. |
| Ray surface and attribution | Surface hits/normals and finite surrogate gradients passed; attribution was forward-only with valid source rows. |
| Surface/field queries | Hit/out-of-view behavior and finite query surrogate passed; field opacity remained forward-only. |
| Gaussian Kit | Camera fitting, model load/evaluate/export and extraction entry points are importable. Only `standard-3dgs/1` is available; no extractor plugins are installed. No Kit optimization/evaluation/export/extraction was executed. |

The [capability matrix](capabilities.json) distinguishes SDK smoke results from
the still-planned GS-World adapters. The [qualification manifest](qualification.json)
links each result, process handle/exit receipt, source snapshot and artifact
digest. GPU accounting is a conservative **374.05 seconds / 0.103903 GPU-hours**,
including the failed attempt and polling overhead, below the authorized 0.5
GPU-hours. No GPU process remains active. No repair retry remains.

The missing mesh extractors are a later K1/R3 dependency gap, not a failure of
the core G0 gate. Install and qualify selected plugins with compatible inputs
before advertising extraction support.

## Evidence retention

Generated evidence is retained under ignored `output/gs_world_g0_1489/`.
Each probe creates a fresh directory with process/source/fixture identity,
progress, final JSON when Python exits normally, and raw arrays when available.
Console logs and external exit receipts retain native aborts as failed attempts.
Passing a G0 smoke does not establish G1–G8 integration, gradient accuracy,
stereo recovery, multiple environments, physical success or planner latency.

The raw wheel verification checks, native logs and arrays stay in the evidence
directory; the versioned records contain their identities and measured scope.

## Reproduction

Use the locked SDK and compatible Python/PyTorch environment. From the repository
root, set `PYTHONPATH` to this checkout and its `extensions/src` directory so an
unrelated editable install cannot select another source tree. Headless native
rendering requires `SDL_VIDEODRIVER=dummy`, matching the repository CI.

```bash
export PYTHONPATH="$PWD:$PWD/extensions/src"
export SDL_VIDEODRIVER=dummy
export CUDA_VISIBLE_DEVICES=GPU-569c23a7-9291-45ef-c727-ba74d63708db

python scripts/tools/qualify_gaussian_071.py --probe inventory \
  --output output/gs_world_g0_1489/inventory_new
python scripts/tools/qualify_gaussian_071.py --probe scene \
  --gpu-uuid "$CUDA_VISIBLE_DEVICES" --output output/gs_world_g0_1489/scene_new
python scripts/tools/qualify_gaussian_071.py --probe tensor \
  --gpu-uuid "$CUDA_VISIBLE_DEVICES" --output output/gs_world_g0_1489/tensor_new
python scripts/tools/qualify_gaussian_071.py --probe tensor-extended \
  --gpu-uuid "$CUDA_VISIBLE_DEVICES" --output output/gs_world_g0_1489/extensions_new
python scripts/tools/qualify_gaussian_071.py --probe kit \
  --output output/gs_world_g0_1489/kit_new
```

Run GPU commands serially in fresh processes. Select the appropriate UUID on a
different host and retain that identity with the results. Existing evidence
directories are never overwritten. The probe does not install dependencies,
download scene assets, advance physics, apply an estimate or train a policy.

## G0 exit criterion and next work

G0 is passed only when the pinned installed SDK identity is verified, both core
Scene/Tensor probes finish successfully, and all extension capabilities have an
explicit evidence/status entry. Missing optional plugins are separate dependency
gaps; they do not imply an implemented or tested EmbodiChain adapter.

The next implementation package is G1 (contracts/current Scene adapter), followed
by G2 and G3. Start from the migration register and current managed capture
interfaces; do not merge the whole draft as a prerequisite. G1 implementation
has not started in this change.

For a later reproduction, first record a fresh resource allowance and use a new
evidence directory. The remaining G0 GPU allowance does not authorize another
repair retry or expand this task into later-stage experiments.

## Validation of this change

The diagnostic directly exercises existing production APIs. Existing Gaussian
integration coverage was reviewed; no parallel unit-test suite was added for
this study tool. Its new evidence-preservation contract was checked by requesting
an existing output directory and verifying rejection plus unchanged result bytes.
All tracked JSON records parse successfully. Black checked the full checkout;
API coverage passed with 5,516/5,516 exports. The affected context is
`simulation-system`; its production ownership/behavior remains accurate, so no
context rewrite is needed. The owning Gaussian user guide documents the tool.

The Sphinx dummy build succeeded in an isolated Python 3.12 documentation
environment with CUDA hidden. It reported 16 warnings in other pages/docstrings
(motion benchmark duplicates, TensorDict labels and Task Program references),
and none in the modified Gaussian page. The initial documentation environment
lacked CPU Open3D support; the isolated environment installs `open3d-cpu==0.19.0`
and its dependencies without changing the validated simulation environment.
The first two documentation failures and the successful log are retained.
