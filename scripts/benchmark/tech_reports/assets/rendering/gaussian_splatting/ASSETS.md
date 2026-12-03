# 3D Gaussian Splatting benchmark assets

The [asset manifest](assets_manifest.json) pins byte sizes, SHA-256 hashes,
attribution and full Hugging Face dataset commit IDs. Both datasets store
inputs under `reports/3dgs-benchmark/inputs/gaussian_splatting/`.

| Bundle | Inputs | Access |
| --- | --- | --- |
| [Splatting and HLOD](https://huggingface.co/datasets/DexForceAI/embodichain_reports/tree/545e8593add596e195dfa7151daf99268d9a6cf2/reports/3dgs-benchmark/inputs/gaussian_splatting) | DexShop3 PLY, University PLY, HLOD sidecar, University attribution | Anonymous |
| [Garden relighting](https://huggingface.co/datasets/DexForceAI/embodichain_3dgs_garden/tree/e50b4fc75a0bde6c2c7c318fcc7578be4b4b8b44/reports/3dgs-benchmark/inputs/gaussian_splatting) | Garden PLY and its exact `.ply.gsmesh` companion | Authorized organization members |

The required files total approximately 4.62 GB. Use `hf auth login` or a read
`HF_TOKEN` to access Garden. The suite downloads only the selected scene inputs
into the Hub cache. Both the index and files are read at the pinned commit.
The default cache is `~/.cache/embodichain/report-assets/3dgs/`; override it with
`BENCH_3DGS_CACHE_DIR`. Use `--offline` to run with cached or local files.

Supply an existing inventory with `--asset-root DIR` or `BENCH_ASSET_ROOT`.
Relative names appear in the manifest. The Garden paths are
`Garden/garden_normals.ply` and `Garden/garden_normals.ply.gsmesh` under that
root, or the pair selected by `BENCH_RELIGHTING_PLY`. Provide both files together
for a local Garden override. The package checks both size and SHA-256 before use.
Legacy fixtures from a Garden ZIP have a different mesh-proxy companion and need
the pinned sidecar.

The asset utility lists the full inventory with `assets --list` and verifies
existing local files and cached downloads with `assets --verify-only`. Use
`--asset ID` to select exact files or `--group NAME` to select a scene's complete
inventory, including its optional local inputs. A failed checksum leaves an
existing local copy in place and identifies the affected file.

## Attribution

- DexShop3 is a DEXFORCE-authored capture under the author's recorded MIT terms.
- University of Opole is by Andrii Shramko under CC BY 4.0. Its original
  attribution file accompanies the two runtime variants. The benchmark PLY
  omits higher-order spherical harmonics, and the HLOD is a precomputed variant.
- Garden is a company-generated dataset for internal sharing.
- See the manifest for each optional input's author, source and license.
