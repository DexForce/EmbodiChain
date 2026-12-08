---
pretty_name: EmbodiChain Technical Report Assets
language:
  - en
tags:
  - robotics
  - simulation
  - benchmark
  - reproducibility
  - embodichain
---

# EmbodiChain Technical Report Assets

Public asset repository: [DexForceAI/embodichain_reports](https://huggingface.co/datasets/DexForceAI/embodichain_reports).

This repository stores report-specific benchmark inputs, published measurement
artifacts, figures, and videos for EmbodiChain technical reports.
The checked-in [asset index](index.json) records the published input bundles
for the DexUni release. The dataset index provides the inventory at each
published revision.
The [R-04 rendering experiment](../rendering/README.md#r-04-batched-camera-rendering)
downloads its pinned Preview V4 inputs. The [DexUni release](physics/dexuni/publication.json)
pins the runtime inputs, with download commands in the
[setup guide](../physics/experiments/dexuni/SETUP.md). The
[download design](DOWNLOAD_DESIGN.md) describes the proposed shared interface.

## Ownership

- Benchmark scripts, suite configurations, and runtime implementations remain in
  [DexForce/EmbodiChain](https://github.com/DexForce/EmbodiChain).
- General robot and scene assets continue to use the existing EmbodiChain asset
  resolver and [embodichain_data](https://huggingface.co/datasets/DexForceAI/embodichain_data).
- Model weights continue to use their existing model repositories and download
  helpers. This repository does not duplicate those assets or change their
  access requirements.
- This repository owns report-specific inputs and supporting results/media.
  Downloading benchmark inputs will not automatically download results or media.

The dataset index at the selected commit is authoritative. The code copy of
`index.json` is a publication snapshot, not a replacement for newer remote
entries. Preserve unrelated bundles during publication. Publish inputs, report
metadata and their index entries together; never upload the entire source assets
directory as a dataset root.

## Benchmark source assets

The code repository reserves these directories under `scripts/benchmark/tech_reports/assets/`
for small authored inputs, input descriptions, and references:

```text
shared/
loading/
rendering/
physics/
expert_generation/
demonstrations/
```

These match the L/R/P/G/D families in
[issue #679](https://github.com/DexForce/EmbodiChain/issues/679). Store
experiment-specific material under the appropriate family and experiment ID,
with reusable definitions in `shared/`. Keep Git placeholder files in the
source tree. The dataset uses the report layout below.

Large input binaries remain in the selected asset repository and download to
the external cache. Generated run artifacts and reports belong in
`outputs/benchmarks/`. DexUni publishes its runtime inputs, readable reports,
and JSON/CSV evidence. Videos and complete result archives remain local.

## Layout

```text
README.md
DOWNLOAD_DESIGN.md
index.json
reports/<report-id>/
  README.md
  inputs/<benchmark-id>/...
  results/<benchmark-id>/...
  figures/...
  videos/...
```

The DexUni report is available under `reports/dexuni-physics-2026-10-27/`.
Hugging Face may also maintain repository metadata such as `.gitattributes`.

## Access

The dataset is public and supports anonymous downloads. Publishing changes
requires an account or token with write access to this repository. Publishers
can use `hf auth login` or provide `HF_TOKEN` through the execution environment.
Credentials must not be written into report files, commands recorded in reports,
or benchmark provenance. Downloads use `https://huggingface.co` directly.

This Hugging Face SDK example reads the current published index anonymously.

```python
from huggingface_hub import HfApi, hf_hub_download

repo_id = "DexForceAI/embodichain_reports"
endpoint = "https://huggingface.co"
revision = HfApi(endpoint=endpoint, token=False).dataset_info(repo_id).sha
index_path = hf_hub_download(
    repo_id=repo_id,
    repo_type="dataset",
    filename="index.json",
    revision=revision,
    endpoint=endpoint,
    token=False,
)
```

For reproducible benchmark runs, use a tested full commit SHA instead of
discovering the latest revision. See the [version and cache contract](DOWNLOAD_DESIGN.md#versions-authentication-and-cache).

## Publish report assets

1. Assign a stable report ID and benchmark ID. Prepare the input files and
   supporting outputs under the corresponding report directories.
2. Add `reports/<report-id>/README.md` recording the report title/version,
   EmbodiChain Git commit, benchmark/suite identity, exact run commands, seeds,
   hardware/software environment, input sources, and output interpretation.
3. Record each file's source and license in that report README, with attribution
   or license files where required. No blanket asset license is assigned by
   this initialization; the code repository's license does not automatically
   license report data or third-party media.
4. Add input bundles to `index.json` following the
   [index contract](DOWNLOAD_DESIGN.md#asset-index). Compute byte sizes and
   SHA-256 values from the actual uploaded bytes. Keep results/media outside
   input bundles.
5. Publish inputs, report metadata, and their index entries in one dataset
   commit. Review files and checksums at that commit before declaring it usable.
6. Record the verified dataset commit in the report release metadata and in
   the future benchmark integration's tested default. An optional release tag
   is a human-readable alias; record the resolved full SHA with results.

Later corrections create a new dataset commit and a new validated pin. Report
publication, migration of historical assets, and implementation of the download
interfaces are separate follow-up work.
