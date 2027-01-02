# Installation

EmbodiChain runs on the [DexSim](https://github.com/DexForce) simulation engine. The SDK provides
simulation, the CLI, and plugin discovery. The optional `embodichain-extensions`
package supplies official tasks, robot presets, models, Playground scenarios,
solver adapters, sensor presets and benchmarks. Both packages use the same release version.

> [!NOTE]
> PyPI provides the SDK. For the official catalog, [install from source](#install-from-source).
> The published 0.4.0 SDK lists an `extensions` extra. Use the local
> `extensions/` project whenever that version needs the official packages.

## Licensing before installation

The EmbodiChain framework and official extensions use Apache-2.0, subject to
any component-specific terms and
[NOTICE](https://github.com/DexForce/EmbodiChain/blob/main/NOTICE)
attributions. The required `dexsim-engine` package is proprietary software
from DexForce. Both physics backends—default and Newton—use this runtime.

Starting with `dexsim-engine` `0.7.1`, package metadata
declares `License-Expression: LicenseRef-Proprietary` and bundles the full
**DexSim Runtime License Agreement v1.0** (`LICENSE.txt`, English text followed
by a Chinese reference translation) and `THIRD_PARTY_NOTICES.txt` in
`.dist-info/licenses/`. Earlier releases (such as `0.7.0`) carried only a
legacy `Proprietary` label without a bundled agreement; obtain the applicable
terms from DexForce or your distributor before installing those versions.

### DexSim Runtime License Agreement v1.0 summary

The table below summarizes common scenarios for `dexsim-engine` `0.7.1`.
The bundled `LICENSE.txt` is the authoritative text—review it in full
(especially Sections 4, 5, and 7–9) and keep a copy with your release or
deployment records.

| Scenario | Status under v1.0 | Key conditions |
| --- | --- | --- |
| **Development, research, teaching, and internal production** (Section 2) | **Permitted, royalty-free** | Covers personal and commercial development, teaching, research, and internal production (simulation, data generation, training, testing, evaluation, validation) with no license fees and no license limits on team size, concurrent users, GPUs, compute nodes, parallel environments, or batch jobs. Deploy on owned or rented infrastructure whose access you control (including a self-managed private cloud), and make reasonable internal copies (backups, offline installs, private package repos, build caches, container images) while restricting access and retaining notices. Organizations may authorize employees, enrolled students, and contractors working on their behalf; other legal entities (including affiliates) need their own license unless authorized in writing. |
| **Your applications, datasets, and trained models** (Section 3) | **Permitted; you retain your rights** | Publish, distribute, deploy, license, or sell independent applications (under open-source or proprietary terms, with instructions for recipients to obtain DexSim separately) and outputs containing **no copy of DexSim** (such as trajectories, synthetic datasets, videos, trained weights, and production robot policies) without additional DexSim fees or revenue sharing. Using DexSim gives DexForce no ownership of your inputs, applications, or outputs and no permission to use them for its own model training. Still verify third-party libraries, models, and assets contained in your deployment or reconstructible from outputs. |
| **Non-commercial teaching and free preset demos** (Section 5.3) | **Permitted without separate approval** | Covers non-commercial classes, workshops, labs, and online instruction (instructor-led exercises), as well as free, non-commercial public interactive demos of preset scenarios within provided options and parameter ranges. You must retain control of the runtime and may not distribute DexSim or expose a general-purpose endpoint for external users to upload custom scenes or code or submit arbitrary jobs. |
| **Redistribution and preinstallation** (Section 4) | **Prior written authorization required** | Required before supplying any part of DexSim outside Section 2 (free or paid), including bundled apps, installers, offline packages, **container images**, public mirrors, and preinstalled or OEM devices. Assisting a licensed customer as an authorized contractor to install their licensed version from an authorized source in a customer-controlled environment is permitted (Section 4.2), but does not authorize supplying your own copy. |
| **Hosted simulation services** (Sections 5.1–5.2) | **Prior written authorization required** | Required before letting third parties initiate, configure, or control DexSim jobs (web interfaces, cloud simulation APIs, remote sessions, multitenant training, interactive data generation, including asynchronous jobs and free trials), even if users cannot download DexSim. Running workflows under your own control for a customer and delivering only outputs is permitted (Section 5.2); standalone inference using trained models without running DexSim is outside Section 5.1. |

Additional points to check before deploying:

- **Open-source integration and third-party notices (Section 6):** Integrating
  DexSim with EmbodiChain and Apache-2.0, MIT, BSD, or other compatible
  projects is permitted; combinations or distributions that would require
  disclosing or freely redistributing DexSim's proprietary parts require prior
  written consent. Bundled third-party components (such as Newton/DexUniCHA,
  `yyjson`, streaming libraries, and sample assets) retain their own terms and
  attributions—see `THIRD_PARTY_NOTICES.txt` and component notice files.
- **Restrictions, safety validation, and version continuity (Sections 7–9):**
  Do not reverse engineer, decompile, bypass license controls, or remove
  proprietary notices. The runtime is provided as is—independently validate
  simulation results, datasets, and trained policies for suitability and safety
  before deploying on physical equipment. Lawfully obtained versions remain
  usable under their version's terms; later terms do not apply retroactively.
- **Docker images:** The EmbodiChain Docker image includes the DexSim runtime
  and other separately licensed software. Review the
  [container image licensing guide](https://github.com/DexForce/EmbodiChain/blob/main/docker/LICENSING.md)
  before transferring or redistributing an image.
- **Licensing questions and written authorization:** Contact
  `contact@dexforce.com` with your DexSim version and intended use.

### Inspect the bundled license offline

**Before installing**, download the `dexsim-engine` wheel without installing it
(from the [DexForce index](#package-indexes)) and read `LICENSE.txt` and
`THIRD_PARTY_NOTICES.txt` directly from the wheel archive:

```bash
python -m pip download --no-deps --only-binary=:all: \
  -d /tmp/dexsim-license dexsim-engine==0.7.1 \
  --extra-index-url http://pyp.open3dv.site:2345/simple/ \
  --trusted-host pyp.open3dv.site

python - <<'PY'
import glob
import zipfile

wheel = sorted(glob.glob("/tmp/dexsim-license/dexsim_engine-*.whl"))[-1]
with zipfile.ZipFile(wheel) as archive:
    for name in archive.namelist():
        if ".dist-info/licenses/" in name:
            print(f"=== {name} ===")
            print(archive.read(name).decode("utf-8"))
PY
```

**After installing**, inspect the runtime version, license metadata, and
installed notice file paths without importing or starting the simulator:

```bash
python - <<'PY'
from importlib.metadata import distribution

dist = distribution("dexsim-engine")
meta = dist.metadata
print("dexsim-engine", dist.version, meta.get("License-Expression") or meta.get("License"))
for path in dist.files or ():
    if ".dist-info/licenses/" in str(path):
        print(path.locate())
PY
```

## Choose your setup

| Path | Best for | Notes |
|------|----------|-------|
| **Docker** | First run, reproducible GPU sim | Pre-built Python 3.12 runtime with CUDA 12.8 and an isolated Blender worker |
| **Local + [uv](https://github.com/astral-sh/uv)** | Day-to-day development | Fast installs; recommended with a virtual environment |
| **Local + pip** | Simple environments | Use a virtual environment |

## System requirements

| Component | Requirement |
|-----------|-------------|
| **OS** | Native Linux x86_64 (Ubuntu 20.04+ recommended); WSL2 does not support native GPU rendering |
| **GPU** | NVIDIA GPU with compute capability 7.0+ |
| **NVIDIA driver** | ≥ 580.00 (tested on driver branches up to 595.x) |
| **CUDA** | 12.x (aligned with the Docker image and `dexsim_engine` wheels) |
| **Vulkan** | Native NVIDIA Vulkan 1.3+ ICD matching the CUDA device UUID (see {ref}`vulkan-and-wsl2`) |
| **Python** | Core / GenSim: 3.11 or 3.12; isolated Blender worker: 3.11 |
| **Display** (optional) | X11 `DISPLAY` for interactive viewer windows |

The current DLSS integration uses SDK and Super Resolution (SR) **310.7.0**
and the OVRTX-aligned Ray Reconstruction (RR) runtime **310.7.128**. These
versions require an NVIDIA driver **≥ 580.00** for both local and Docker
installations. For Docker, this requirement applies to the host driver.

> [!IMPORTANT]
> GenSim runs in the main EmbodiChain environment, while Blender operations can
> run in an isolated Python 3.11 worker selected by `EMBODICHAIN_BLENDER_PYTHON`.
> The public Docker image configures this worker automatically. For local
> installs, see [generative simulation](#optional-generative-simulation-gensim).

NVIDIA drivers are backward compatible with applications built against older
CUDA toolkits. A 595-series host driver therefore works with the current CUDA
12.8 Docker image and wheels; installing a CUDA 13 toolkit on the host is not
required. See NVIDIA's [CUDA compatibility documentation](https://docs.nvidia.com/deploy/cuda-compatibility/latest/index.html)
for details.

(vulkan-and-wsl2)=
### Vulkan and WSL2 notes

All native DexSim renderers (interactive windows and offscreen camera outputs
with `headless=True`) initialize Vulkan and require:

- A **native Linux NVIDIA Vulkan 1.3+ ICD** (`nvidia_icd.json`,
  `vendorID == 0x10DE`), not a software driver such as `llvmpipe`.
- **Exact CUDA–Vulkan device UUID matching**: the Vulkan physical device's
  `deviceUUID` must match the visible CUDA device selected by `gpu_id` (after
  `CUDA_VISIBLE_DEVICES` filtering), with no fallback to a mismatched device.
- **Core interop and rendering extensions**, notably `VK_KHR_push_descriptor`,
  `VK_KHR_external_memory_fd`, and `VK_KHR_external_semaphore_fd` (Linux
  `OPAQUE_FD` CUDA–Vulkan interop), plus standard surface/swapchain extensions
  (`VK_KHR_surface`, `VK_KHR_swapchain`, `VK_KHR_get_surface_capabilities2`,
  and `VK_KHR_xlib_surface` when a desktop display is present).

**WSL2 and Docker Desktop on Windows are not supported for native GPU
rendering.** WSL2 lacks a native Linux NVIDIA Vulkan ICD with `OPAQUE_FD`
CUDA–Vulkan interop (defaulting to CPU `llvmpipe`, while D3D12 translation
layers such as Mesa Dozen do not meet the UUID, Vulkan 1.3, and interop
requirements), and Docker Desktop on Windows runs GPU containers on the same
WSL2 backend. Use a **native Linux** host for native windows or DexSim camera
frames. On WSL2, run physics-only workflows with
`RenderCfg(renderer="no-render")` and `SimulationManagerCfg(headless=True)`
(optionally paired with
{doc}`Viser browser visualization </overview/sim/visualization/viser>` for mesh
and pose inspection).

## Python and LeRobot compatibility

The `learning` and `extensions` profiles select LeRobot and TorchCodec by
Python version. The core SDK installs Torch and torchvision independently.

| Python | LeRobot | Hugging Face Hub | Torch / torchvision / TorchCodec | TensorDict |
| --- | --- | --- | --- | --- |
| 3.11 | 0.4.4 | >=0.35.3, <0.36 | 2.10.x / 0.25.x / 0.10.x | >=0.13, <0.15 |
| 3.12 | 0.7.1, including training/dataset dependencies | >=1.6, <2 | 2.11.x / 0.26.x / >=0.11.1, <0.12 | >=0.15.3, <0.16 |

TorchCodec must match the Torch binary interface. LeRobot's wider
dependency ranges alone do not enforce that pairing. CI pins exact patch
versions within each supported profile; package metadata allows patch updates
within those version lines. Further qualification is tracked in
[#883](https://github.com/DexForce/EmbodiChain/issues/883).
Select matching CPU or CUDA wheels when installing the Torch stack. For the
Python 3.12 GPU profile, select the CUDA 12.8 wheels explicitly when using the
existing CUDA 12.8 runtime; PyPI's default Torch wheel may select CUDA 13:

```bash
python -m pip install torch==2.11.0 torchvision==0.26.0 torchcodec==0.11.1 \
  --index-url https://download.pytorch.org/whl/cu128
```

The SDK matrix CI checks a clean CPU installation, recording/loading, video
decoding, and an official ACT update/checkpoint/reset. GPU simulation and full policy learning acceptance
are separate checks. Install EmbodiChain with the DexForce index enabled so
the package manager selects the matching `dexsim_engine` wheel. This checkout
pins DexSim `0.7.1rc1` for the plasticity and object reset APIs. The index
provides Linux x86_64 wheels for CPython 3.11 and 3.12.

Recordings retain the existing task/subtask table and depth-sidecar schema on
both routes. LeRobot 0.6.1 exposes `subtask_index` but does not automatically
resolve `meta/subtasks.parquet`; the EmbodiChain preview resolves it explicitly.
Use the [standalone exporter](https://github.com/DexForce/EmbodiChain/blob/main/tools/lerobot_export/README.md) for native 0.6.1
persistent-language annotations and depth features. The [ACT example](https://github.com/DexForce/EmbodiChain/blob/main/examples/learning/act/README.md) uses the official LeRobot
0.7.1 trainer and policy on Python 3.12. Historical custom ACT checkpoints require
retraining.

## Package indexes

Use PyPI for released SDK packages and the DexForce index for the native DexSim wheels. The isolated Blender worker uses Blender's index for the `bpy` wheel.

| Index | URL | Used for |
|-------|-----|----------|
| **DexForce (required)** | `http://pyp.open3dv.site:2345/simple/` | `dexsim_engine` and related wheels |
| **Blender (worker only)** | `https://download.blender.org/pypi/` | `bpy` |

Use these flags when installing EmbodiChain or its extras:

```bash
DEXFORCE_INDEX="http://pyp.open3dv.site:2345/simple/"
DEXFORCE_TRUSTED_HOST="pyp.open3dv.site"

PIP_EXTRA_ARGS="--extra-index-url ${DEXFORCE_INDEX} --trusted-host ${DEXFORCE_TRUSTED_HOST}"
```

> [!TIP]
> To avoid repeating flags, you can configure pip once:  
> `pip config set global.extra-index-url "${DEXFORCE_INDEX}"` and  
> `pip config set global.trusted-host "${DEXFORCE_TRUSTED_HOST}"`.

## Docker (recommended for first run)

The public image built from this checkout includes both packages, Python 3.12, GPU simulation, GenSim,
cuRobo, and ONNX CUDA deployment. Blender runs in an isolated Python 3.11
worker. The `ubuntu22.04-cuda12.8` and `ubuntu22.04-cuda12.8-py312` tags refer
to the same public image.

The internal image additionally provides a Python 3.11 business environment;
select `py311` or `py312` with `EMBODICHAIN_ENV`. See the
[container guide](https://github.com/DexForce/EmbodiChain/blob/main/docker/README.md)
for internal registry access, environment selection, source development, and
dependency locks.

The container guide's published image digests describe an earlier dependency
set. To match this checkout, build the image from source or follow the guide's
source-development instructions to update the selected environment.

### Prerequisites

- Native Linux host with [Docker](https://docs.docker.com/engine/install/) and [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html) (Docker Desktop on Windows runs on WSL2 and cannot mount native Linux NVIDIA Vulkan ICDs for GPU rendering; see {ref}`vulkan-and-wsl2`)
- NVIDIA driver ≥ 580.00 on the host (required by the current DLSS integration)
- For **GUI** runs: working X11 forwarding (`DISPLAY`, `~/.Xauthority`, `/tmp/.X11-unix`)
- For **headless** servers: no display required; use `--headless` in tutorial scripts

### Pull and start a container

**1. Pull the image:**

```bash
docker pull dexforce/embodichain:ubuntu22.04-cuda12.8
```

**2. Start a container** using the repo script `docker/docker_run.sh` (mounts GPU drivers, Vulkan, shared memory, and your data directory):

```bash
git clone https://github.com/DexForce/EmbodiChain.git
cd EmbodiChain
./docker/docker_run.sh <container_name> <data_path>
```

| Argument | Meaning |
|----------|---------|
| `container_name` | Name for the new container |
| `data_path` | Host directory mounted at `/root/workspace` inside the container |

The script mounts available Vulkan ICD/layer and EGL vendor JSON files from
`/etc` and `/usr/share`. Headless startup does not require X11 files.

**3. Attach to the running container:**

```bash
docker exec -it <container_name> bash
```

EmbodiChain is already installed in the container; continue with
[verification](#verify-installation). For editable source development, follow the
[container guide](https://github.com/DexForce/EmbodiChain/blob/main/docker/README.md#install-and-run)
to preserve the selected environment's dependency locks.

> [!NOTE]
> The script uses `--network=host`, `--gpus all`, and a large `--shm-size` for simulation workloads. Set `EMBODICHAIN_DOCKER_IMAGE` to select a different image.

## Local installation

Use a dedicated virtual environment to avoid conflicts with system Python packages.
For the core package, choose Python 3.11 or 3.12. The examples below use
Python 3.12. Check the [compatibility matrix](#python-and-lerobot-compatibility)
before choosing a version for an existing dataset or learning workflow.

### 1. Create a virtual environment

**With uv (recommended):**

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv venv --seed --python 3.12 .venv
source .venv/bin/activate
```

**With pip:**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 2. Install EmbodiChain

Set the variables in [Package indexes](#package-indexes) in your current shell.
For CUDA 12.8, follow the [Torch wheel instructions](#python-and-lerobot-compatibility)
or use `uv pip install --torch-backend cu128` with the desired packages.

#### Install the SDK from PyPI

| Workflow | Command |
| --- | --- |
| Simulation and external tasks | `python -m pip install embodichain ${PIP_EXTRA_ARGS}` |
| Training and LeRobot with your own tasks | `python -m pip install 'embodichain[learning]' ${PIP_EXTRA_ARGS}` |

You can replace `python -m pip install` with `uv pip install` in an active
environment. For development tools, add `dev` to your selected extras.
Blender and cuRobo have separate installation steps below.

(install-from-source)=
#### Install from source

Use a separate environment for each checkout. To reproduce a release, clone
its tag. Omit `--branch v0.4.0` to develop on the default branch.

```bash
git clone --branch v0.4.0 --depth 1 https://github.com/DexForce/EmbodiChain.git
cd EmbodiChain
```

Run one of the following installation methods from the repository root.
Both install the SDK and the local official extensions. Keep the checkout
in place while using the editable packages.

```bash
# Locked workspace, both editable projects and development tools
uv sync --locked --all-packages --python 3.12
source .venv/bin/activate
```

The lock covers Linux x86-64 on Python 3.11 and 3.12. For a custom Torch
build or an existing environment, install both projects directly instead.

```bash
python -m pip install -e . -e ./extensions ${PIP_EXTRA_ARGS}
```

For SDK-only development, run `python -m pip install -e . ${PIP_EXTRA_ARGS}`
in a fresh environment. Reinstall both projects after switching checkouts or
changing entry points. Use `python scripts/install_dev.py --extra gensim -- ${PIP_EXTRA_ARGS}`
to add GenSim to the paired editable installation.

(official-task-environments)=
### 3. Official task environments

The local extension project registers `embodichain.extensions.tasks` through the
`embodichain.tasks` entry point and ships its JSON and YAML files. Existing
`embodichain.extensions.*` imports and configuration references such as
`embodichain/extensions/tasks/configs/tasks/manipulation/tableware/pour_water/task.cobotmagic.yaml`
still work. Use the logical path above even though the checkout stores these
files under `extensions/src/`.

#### Upgrade from a bundled release

Set the [package index variables](#package-indexes) in your current shell.
From the [checkout](#install-from-source), upgrade the SDK and install the local extensions together.

```bash
python -m pip install -e . -e ./extensions ${PIP_EXTRA_ARGS}
embodichain doctor
embodichain list-task
embodichain list-robot
```

To remove the official package after upgrading, run
`python -m pip uninstall embodichain-extensions`. Pip leaves the SDK and
previously installed dependencies in place. External task packages that use
only core APIs remain available.

(verify-install)=
## Verify installation

### Check the active environment

```bash
embodichain doctor
python -c "import embodichain, dexsim; print('embodichain', embodichain.__version__); print('dexsim', dexsim.__version__)"
```

`doctor` reports the SDK version and import location. A core-only installation
reports `Official extensions absent (core only).` With the official package,
both versions should match. From a checkout, {ref}`run a scene <first-run-scene>`
with the SDK. With the extensions installed, you can
{ref}`preview an official task <first-run-task>`.

### Simulation tutorial (source tree or Docker with repo)

See {ref}`first-run-scene` for the tutorial command and local or remote display setup.

## Optional: policy deployment (`policy-deploy`)

Install the `policy-deploy` dependencies alongside the official extensions
from the repository root to run ONNX policies. The extra installs `onnxruntime-gpu>=1.20,<1.27` for the
CUDA 12.x stack; ORT 1.27 and later default to CUDA 13. The base EmbodiChain
installation does not request ONNX Runtime.

Use the [package index variables](#package-indexes) and install from the checkout.

The GPU package also provides CPU execution. Install only one of
`onnxruntime` and `onnxruntime-gpu` in an environment; see the
[ONNX Runtime installation guide](https://onnxruntime.ai/docs/get-started/with-python.html#install-onnx-runtime).
For GPU execution, match the installed ORT version to the environment's CUDA
and cuDNN libraries using the
[CUDA provider requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html#requirements).
Installing the extra does not override a policy's execution-provider selection.

When switching from the CPU package, run `python -m pip uninstall onnxruntime`
first. If both packages are already installed, remove both with
`python -m pip uninstall onnxruntime onnxruntime-gpu` to clear overlapping
files. Then install the deployment dependencies and local extensions.

```bash
python -m pip install -e ".[policy-deploy]" -e ./extensions ${PIP_EXTRA_ARGS}
```

## NMG exported graph deployment

Install the official extensions from the checkout to use the NMG provider, including
standalone PT2 inference. The matching extension package supplies
`embodichain.extensions.models.policy.nmg` and registers the `nmg` provider.
A source checkout needs both editable projects so the entry point is visible.

```bash
python -m pip install -e . -e ./extensions
```

The core `embodichain.learning.inference.TensorGraphExecutor` runs the
verified `policy.onnx` or `policy.pt2` export. The private training package is
unnecessary. The default ONNX format uses ONNX Runtime. The
`policy-deploy` extra supplies GPU ONNX Runtime. For PT2 input gradients,
set `enable_grad=True` in
`provider_config` or when constructing `NeuralMotionGenerator`.

See the [NMG integration guide](../resources/models/policy/nmg.md) for bundle
configuration and [planner guide](../overview/sim/motion/planners/neural_planner.md)
for scene integration.

## Newton planning geometry

Native convex planning queries reuse the isolated Newton collision pipeline.
They require the supported Newton runtime and do not require `python-fcl` or
an additional FCL extra. Queries run on CPU independently of the live physics
backend; missing Newton entry points fail before native scene capture.

Distance diagnostics are capped contact-band estimates, not global exact
minimum distances. Precision intervals spanning a requested contact threshold
remain unavailable. CPU query tests do not establish GPU or physical-task
qualification.

## Optional: cuRobo V2 motion planning

Install cuRobo separately to use EmbodiChain's CUDA-accelerated,
collision-aware motion planner. cuRobo is intentionally not part of the core
dependency set, and its Git source requirement cannot be included in metadata
published to PyPI. Select exactly one command that matches the CUDA version
used by PyTorch in the active environment:

```bash
python -c "import torch; print(torch.version.cuda)"
```

`nvidia-smi` reports the newest CUDA version supported by the installed driver,
which can be newer than the CUDA runtime used by PyTorch and is therefore not
the value to use when choosing the cuRobo extra.

The normal EmbodiChain environment already provides PyTorch, so prefer one of
the non-`torch` variants:

```bash
# CUDA 12.x
uv pip install \
  "nvidia-curobo[cu12] @ git+https://github.com/NVlabs/curobo.git@v0.8.0"

# CUDA 13.x
uv pip install \
  "nvidia-curobo[cu13] @ git+https://github.com/NVlabs/curobo.git@v0.8.0"
```

For a fresh environment that also needs cuRobo to select and install PyTorch,
replace `cu12` or `cu13` with `cu12-torch` or `cu13-torch`. The same source
requirements work with `pip`; replace `uv pip install` with `pip install`.

**Recommended for the current CUDA 12.x EmbodiChain stack:**

```bash
uv pip install \
  "nvidia-curobo[cu12] @ git+https://github.com/NVlabs/curobo.git@v0.8.0"

python -c "import curobo; print(curobo.__version__)"
pytest --pyargs curobo.tests
```

The dependency is installed from NVIDIA's source repository and pinned to the
cuRobo V2 `v0.8.0` release. cuRobo has stricter requirements than the core
EmbodiChain installation: Linux, a supported NVIDIA GPU with at least 4 GB
VRAM, and a driver that supports CUDA 12 or newer. See
[NVIDIA's official installation guide](https://nvlabs.github.io/curobo/latest/getting-started/installation.html)
for the current compatibility requirements, and see
[cuRobo V2 Planner](../overview/sim/motion/planners/curobo_planner.md) for EmbodiChain
configuration and usage. cuRobo planning always runs on CUDA, but the
SimulationManager physics device may be either CPU or CUDA.
cuRobo's upstream Python range does not expand this release's EmbodiChain
runtime matrix; use Python 3.11 or 3.12 when installing them together.

## Optional: generative simulation (`gensim`)

Install the `gensim` extra in your main EmbodiChain environment for the
Python-facing GenSim dependencies. Blender is supplied by a separate runtime;
the extra does not install `bpy`.

Use the index variables from [Package indexes](#package-indexes).

| Source | Tool | Command |
|--------|------|---------|
| Published package | uv | `uv pip install "embodichain[gensim]" ${PIP_EXTRA_ARGS}` |
| Published package | pip | `pip install "embodichain[gensim]" ${PIP_EXTRA_ARGS}` |
| Git clone | uv | `uv pip install -e ".[gensim]" ${PIP_EXTRA_ARGS}` |
| Git clone | pip | `pip install -e ".[gensim]" ${PIP_EXTRA_ARGS}` |

For GenSim with the official robot presets, run
`python -m pip install -e ".[gensim]" -e ./extensions ${PIP_EXTRA_ARGS}`
from the checkout. For all SDK runtime extras and the official catalog,
use `-e ".[all]" -e ./extensions` in the same command.

The Docker images already configure the isolated Blender worker. For a local
installation, run the following from a source checkout with `uv` installed:

```bash
uv venv --python 3.11 .venv-blender
EMBODICHAIN_CONSTRAINTS_DIR="$PWD/docker/locks" \
  bash docker/install-profile.sh blender311 "$PWD/.venv-blender"
export EMBODICHAIN_BLENDER_PYTHON="$PWD/.venv-blender/bin/python"
```

Keep your main EmbodiChain environment active when launching GenSim. Blender
mesh and rendering jobs are handed off to the selected worker automatically.
The installer applies the locked Blender dependencies and the wheel metadata
correction described in the
[Blender runtime notes](https://github.com/DexForce/EmbodiChain/blob/main/docker/README.md#blender-and-native-library-isolation).

Start with [Generative Simulation](../overview/generative_sim/index.rst) to choose an engine.
For credentials and role selection, see [Configure GenSim model services](../guides/gensim_model_services.md).

## Troubleshooting

| Symptom | What to try |
|---------|-------------|
| `embodichain doctor` is unavailable | Check `python -m pip show embodichain` and the active environment. Older bundled releases lack this command. |
| Official tasks are missing or a robot preset is unknown | Follow {ref}`official task installation <official-task-environments>`, then restart the process to refresh entry points. |
| Versions differ or the CLI reports an unexpected checkout | Reinstall the matched pair in one environment and check both paths with `embodichain doctor`. |
| `Could not find a version` / `No matching distribution` for `embodichain` or `dexsim_engine` | Add the DexForce index and `--trusted-host pyp.open3dv.site` (see [Package indexes](#package-indexes)). |
| `No module named 'dexsim'` after install | Reinstall with the DexForce index; `dexsim` is provided by the `dexsim_engine` package. |
| Docker Vulkan / EGL rendering errors | Check NVIDIA Container Toolkit and host driver installation on a native Linux host; the run script mounts available JSON files under `/etc` and `/usr/share`. |
| WSL2 Vulkan device mismatch or missing extension errors | Native GPU rendering requires native Linux with an NVIDIA Vulkan 1.3+ ICD matching the CUDA UUID (Docker Desktop on Windows shares the WSL2 limitation). On WSL2, use `renderer="no-render"` with `headless=True` (and optional Viser) for physics-only runs; see {ref}`vulkan-and-wsl2`. |
| Viewer does not open | Export `DISPLAY`, allow X11 access (`xhost +local:` on the host), and ensure `~/.Xauthority` is mounted (the run script does this by default). |
| PyTorch / CUDA errors at runtime | Reinstall a PyTorch build that matches your driver/CUDA from [pytorch.org](https://pytorch.org/get-started/locally/). |
| `No module named 'curobo'` | Install the CUDA-matched cuRobo source requirement separately, such as `uv pip install "nvidia-curobo[cu12] @ git+https://github.com/NVlabs/curobo.git@v0.8.0"`. |
| Blender worker fails or `bpy` is missing | Install the isolated Python 3.11 worker and set `EMBODICHAIN_BLENDER_PYTHON` to its interpreter (see [GenSim setup](#optional-generative-simulation-gensim)). |

## Next steps

- [Quick Start Tutorial](../tutorial/index.rst)
- [Simulation Manager](../overview/sim/sim_manager.md)
- [Browser visualization with Viser](../overview/sim/visualization/viser.md)

If you are editing the documentation, see {doc}`docs`.
