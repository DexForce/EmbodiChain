# Genesis / Nyx runtime

The benchmark worker supports the following compatible release set:

- `genesis-world==1.4.5`
- `gs-nyx==0.1.9`
- `gs-nyx-plugin==0.1.10`
- Genesis pins `quadrants==1.3.3` and `gs-madrona==0.0.10`.

Install this competitor in its own environment, then pass its Python executable
through `GENESIS_PYTHON=/absolute/path/to/python ./run_benchmark.sh`.
For example, with a suitable NVIDIA PyTorch build already installed:

```sh
uv venv --python 3.10 .venv-genesis
uv pip install --python .venv-genesis/bin/python torch torchvision
uv pip install --python .venv-genesis/bin/python \
  genesis-world==1.4.5 gs-nyx==0.1.9 gs-nyx-plugin==0.1.10 nvidia-ml-py
uv pip check --python .venv-genesis/bin/python
```

The local verified environment is
`$GENESIS_PYTHON`. It uses independently
installed Genesis/Nyx packages and compatible read-only hardlinks of the existing
Torch 2.10.0+cu128 and other dependencies. Creating this environment did not modify
`dex10`. Its exact dependency inventory is saved with the benchmark evidence.

Nyx runs through its native graphics/driver backend and exchanges CUDA buffers
with Torch. `torch.version.cuda` is **not** a capability test for Nyx. Let native
startup report a real driver/device problem. On a machine with several GPUs,
isolate the desired GPU with `CUDA_VISIBLE_DEVICES` and use local GPU ordinal 0.

The worker preserves the PLY transform and passes the raw viewport poses to the
Genesis camera API, which owns native Nyx coordinate conversion. The PLY and its
spherical harmonics are unchanged. The pinhole camera requires the source aspect ratio:
DexShop uses `1280x754`, or `640x377` at half resolution. The reported camera
matrices are the same raw matrices used by the gsplat reference.

Every timed batch advances the scene, reads every RGB sensor, and waits for
completion. Genesis sensors render lazily, so timing `scene.step()` alone is
invalid. The current plugin drives Nyx's native `render_batch` and returns all
camera images. The single Gaussian field is registered once to avoid duplicating
the asset for each camera. Denoising, tone mapping, and post-process AA are off.
An explicit constant-black environment map matches gsplat's black background;
omitting this map selects Nyx's gray fallback and invalidates comparisons of
transparent scene regions.

RGB captures contain every camera as `uint8[C,H,W,3]`; PSNR and SSIM are computed
against gsplat without image alignment or color fitting. Native rendering and
camera processing can still produce quality differences, which the report must
retain alongside performance.
