#!/usr/bin/env bash
# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------
#
# Run the full cross-renderer 3DGS benchmark and generate the HTML report.
#
# The default DexShop3 invocation compares DexSim splatting with Genesis/Nyx,
# using gsplat as the image reference. Request HLOD or compression explicitly
# for a scene with the corresponding sidecars. --comparison relighting compares
# the four DexSim lighting configurations with Isaac Sim's native RTX pipeline.
# Isaac Sim uses batches up to 16 cameras by default.
#
# Exit codes: 0 all cells completed, 1 some cells failed (report still written),
#             2 preflight failed, 3 no result JSON was produced.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_paths.sh"

DEXSIM_PYTHON="${DEXSIM_PYTHON:-}"
if [[ -z "$DEXSIM_PYTHON" ]]; then
    # Use the active environment unless an interpreter is supplied explicitly.
    DEXSIM_PYTHON="$(command -v python3 || true)"
fi
DEXSIM_PYTHONPATH="${DEXSIM_PYTHONPATH:-}"
BENCH_PLY="${BENCH_PLY:-}"
BENCH_ASSET=""
CAMERA_FILE_EXPLICIT=0
[[ -z "${BENCH_CAMERA_FILE:-}" ]] || CAMERA_FILE_EXPLICIT=1
BENCH_CAMERA_FILE="${BENCH_CAMERA_FILE:-$ASSET_CONFIG_DIR/cameras_viewports.json}"
ISAACSIM_EXPERIENCE="${ISAACSIM_EXPERIENCE:-$ASSET_CONFIG_DIR/isaacsim_render.kit}"
GENESIS_PYTHON="${GENESIS_PYTHON:-$DEXSIM_PYTHON}"
ISAACSIM_PYTHON="${ISAACSIM_PYTHON:-$DEXSIM_PYTHON}"
GPU_ID="${GPU_ID:-0}"

# Defaults: three participant engines, including three DexSim modes.
ENGINES="dexsim-splatting,genesis-nyx"
COMPARISON="splatting"
RELIGHTING_RIG="$ASSET_CONFIG_DIR/relighting_rig.json"
ISAAC_RELIGHTING_MDL="${ISAAC_RELIGHTING_MDL:-$ASSET_CONFIG_DIR/GardenSHDiffuse.mdl}"
CAMERAS="1,4,16,32"
WIDTH=640
HEIGHT=377
HEIGHT_EXPLICIT=0
WARMUP=64
MEASURE=120
REPEATS=1
TIMEOUT=1200
CAMERA_MOTION="static"
QUALITY_REFERENCE="gsplat"
DEXSIM_LOD=""
DEXSIM_COMPRESSED=""
LOD_TARGET_PX=1
LOD_MAX_GAUSSIANS=0
MIN_FREE_VRAM_MIB=0
VRAM_GUARD_ENGINES="isaacsim"
DEXSIM_RT_MODE="dlss-rr"
MAX_BOUNCES=8
CAPTURE_ONLY_ARGS=()
DEXSIM_OUTPUT_ARGS=()
OUTPUT_DIR=""
MODE=""
ALLOW_UNSAFE_ISAAC_BATCH="${ALLOW_UNSAFE_ISAAC_BATCH:-0}"
SKIP_CELLS=()
ENGINES_EXPLICIT=0
CAMERAS_EXPLICIT=0
PLY_EXPLICIT=0
PROFILE_ARGS=()
ISAAC_BATCH_ARGS=()
ISAAC_AUDIT_ARGS=()
RESUME_ARGS=()

usage() {
    cat <<'EOF'
Run the cross-renderer 3DGS benchmark and generate the HTML report.

Default (no arguments) compares DexSim flat splatting, HLOD and bit compression
with Genesis Nyx, using SH3 dexshop3.ply. gsplat runs automatically
only to capture the PSNR/SSIM reference image. 1/4/16/32 cameras, 64 warmup / 120 measured frames,
one fresh process per cell. Isaac Sim batch 32 in relighting is skipped automatically;
DexSim, gsplat and Genesis Nyx run all four counts.

Usage:
  ./run_benchmark.sh                # default: three DexSim modes and competitors
  ./run_benchmark.sh --quick        # fast smoke: flat DexSim plus quality reference
  ./run_benchmark.sh --full         # explicit alias for the default full matrix
  ./run_benchmark.sh --help         # this help

--comparison relighting selects DexSim hybrid-raytracing, DexSim raytrace and
IsaacSim, with the shared foliage-light rig and per-case indirect lighting.
Relighting exports use sRGB=True. No gsplat reference, PSNR or SSIM is used.
IsaacSim uses the bundled GardenSHDiffuse.mdl and needs its own
runtime. Missing requested runtimes stop the run; --engines narrows the matrix.

Options (each overrides the corresponding environment default):
  --comparison MODE       splatting (default, versus Genesis) or relighting (versus IsaacSim).
  --relighting-rig PATH    Shared direct-light rig JSON (default relighting_rig.json).
                          Garden mesh-baked normals + mesh-proxy are the default relighting scene.
                          BENCH_RELIGHTING_PLY and BENCH_RELIGHTING_CAMERA_FILE override its inputs.
  --isaac-relighting-mdl P Override bundled GardenSHDiffuse.mdl for IsaacSim relighting.
  --dexsim-rt-mode MODE    dlss-rr (default, native-resolution DLAA) or raw diagnostic; relighting only.
  --max-bounces N          Standard-case path budget (default 8); raytrace-quality uses 16; 1 SPP.
  --capture-only           Unmeasured single-camera quality capture, separate from batch efficiency.
  --dexsim-output-srgb     Relighting uses sRGB=True in both engines (default).
  --no-dexsim-output-srgb  Captured-SH splatting uses sRGB=False (default).
  --resume-from PATH      Reuse matching completed relighting cells; no repeat launches.
  --quick                 Flat DexSim plus quality reference, 1 camera, 4/20 frames, 1 repeat.
  --full                  Same as the default full matrix (kept for explicitness).
  --engines LIST          Participants: dexsim-splatting,dexsim-hlod,
                          dexsim-bit-compressed,genesis-nyx for splatting;
                          dexsim-hybrid-raytracing,dexsim-hybrid-raytracing-indirect,dexsim-raytrace,dexsim-raytrace-quality,isaacsim for relighting.
                          gsplat is reference-only in splatting.
  --cameras LIST          Comma list of camera counts, e.g. 1,4,16,32.
  --skip CELL             Skip one engine/camera cell, repeatable (e.g. isaacsim:32).
  --warmup N              Warmup frames per process (default 64).
  --measure N             Measured frames per process (default 120).
  --repeats N             Fresh processes per cell (default 1).
  --timeout N             Per-cell timeout in seconds (default 1200).
  --width N               Frame width (default 640).
  --height N              Frame height (default 377).
  --camera-motion MODE    static, orbit or dolly (default static).
  --camera-file PATH      Camera/viewport JSON; required for non-DexShop --asset.
  --asset-root DIR        Override the local asset directory.
  --asset-manifest PATH   Asset inventory (default BENCH_ASSET_MANIFEST or assets_manifest.json).
  --isaac-experience PATH Isaac Sim experience (default ISAACSIM_EXPERIENCE or isaacsim_render.kit).
  --isaac-batch-api MODE  tiled (default) or render-products diagnostic.
  --verify-isaac-emissive-transport
                          Untimed emission off/on HDR check after IsaacSim c1 timing.
  --quality-reference ENGINE
                          gsplat (default) or dexsim-splatting for PSNR/SSIM.
  --lod PATH              HLOD input (default SOURCE.bhatt.dgslod), DexSim HLOD only.
  --compressed PATH       Bit-compressed input (default SOURCE.high.gsq), DexSim only.
                          High or Medium tier must be packed from the same source PLY.
  --lod-target-px N       Projected detail threshold for HLOD (default 1).
  --lod-max-gaussians N   Per-camera HLOD cap (default 0 = automatic).
  --min-free-vram-mib N   Do not launch IsaacSim below this free VRAM. DexSim is not gated.
  --gpu-id N             GPU ordinal (default GPU_ID or 0).
  --vram-guard-engines L  Only isaacsim can be gated (default isaacsim); other names ignored.
  --profile-stages        Reserved diagnostic option; no internal renderer timings are exported.
  --ply PATH              Original Gaussian PLY (default Assets/dexshop3.ply, SH3).
  --asset ID_OR_PATH      Manifest ID (e.g. opole-sh0), PLY, or directory;
                          mutually exclusive with --ply. Directories prefer
                          scene.sh0.ply, then scene.ply, otherwise exactly one PLY.
  --output-dir DIR        Result directory (default BENCH_OUTPUT_ROOT/benchmark_<timestamp>).
  --offline               Use local inputs or cached Hugging Face assets.
  --allow-unsafe-isaac-batch
                          Also run Isaac Sim batch 32. Skipped by default: batch 32 is
                          known to crash/jam this host (historic desktop blackout).

Environment overrides:
  DEXSIM_PYTHON           Python interpreter that can import dexsim with 3DGS support
                          (default: python3 from the active environment).
  DEXSIM_PYTHONPATH       Extra PYTHONPATH for an uninstalled 3DGS build. Use only
                          for DexSim/gsplat runs; install the wheel for the full matrix.
  BENCH_PLY               Original Gaussian PLY (default Assets/dexshop3.ply, SH3).
                          Custom PLYs need matching HLOD/GSQ files for those modes;
                          use --engines dexsim-splatting for flat-only runs.
  BENCH_CAMERA_FILE       Camera/viewport JSON (default cameras_viewports.json).
  BENCH_ASSET_ROOT        Local asset directory override.
  BENCH_ASSET_MANIFEST    Asset inventory (default the adjacent assets_manifest.json).
  ISAACSIM_EXPERIENCE     Isaac Sim experience (default the adjacent isaacsim_render.kit).
  GENESIS_PYTHON          Genesis/Nyx interpreter.
  ISAACSIM_PYTHON         Isaac Sim interpreter.
  GPU_ID                  GPU ordinal (default 0).
  OMNI_KIT_ACCEPT_EULA    Must be YES to enable Isaac Sim.
  ALLOW_UNSAFE_ISAAC_BATCH
                          Set to 1 to include Isaac Sim batch 32 (skipped by default).

The first gsplat cell may JIT-compile its CUDA extension (~1-3 min, CPU only);
do not interrupt it, the per-cell timeout is 1200 s.
Explicit relative paths are resolved from the directory where you invoke this script.
EOF
}

fail() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 2
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --gpu-id)
            [[ $# -ge 2 && "$2" =~ ^[0-9]+$ ]] || fail "--gpu-id needs a nonnegative integer"
            GPU_ID="$2"
            shift
            ;;
        --comparison)
            [[ $# -ge 2 && ( "$2" == splatting || "$2" == relighting ) ]] || fail "--comparison must be splatting or relighting"
            COMPARISON="$2"
            shift
            ;;
        --relighting-rig)
            [[ $# -ge 2 ]] || fail "--relighting-rig needs a path"
            RELIGHTING_RIG="$2"
            shift
            ;;
        --isaac-relighting-mdl)
            [[ $# -ge 2 ]] || fail "--isaac-relighting-mdl needs a path"
            ISAAC_RELIGHTING_MDL="$2"
            shift
            ;;
        --max-bounces)
            [[ $# -ge 2 && "$2" =~ ^[1-9][0-9]*$ ]] || fail "--max-bounces needs a positive integer"
            MAX_BOUNCES="$2"
            shift
            ;;
        --capture-only)
            CAPTURE_ONLY_ARGS=(--capture-only)
            ;;
        --dexsim-rt-mode)
            [[ $# -ge 2 && ( "$2" == dlss-rr || "$2" == raw ) ]] || fail "--dexsim-rt-mode must be dlss-rr or raw"
            DEXSIM_RT_MODE="$2"
            shift
            ;;
        --dexsim-output-srgb)
            DEXSIM_OUTPUT_ARGS=("$1")
            ;;
        --no-dexsim-output-srgb)
            DEXSIM_OUTPUT_ARGS=("$1")
            ;;
        --resume-from)
            [[ $# -ge 2 ]] || fail "--resume-from needs a JSON path"
            RESUME_ARGS=(--resume-from "$(realpath -m -- "$2")")
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --quick)
            [[ "$MODE" != "full" ]] || fail "--quick and --full are mutually exclusive"
            MODE="quick"
            ;;
        --full)
            [[ "$MODE" != "quick" ]] || fail "--quick and --full are mutually exclusive"
            MODE="full"
            ;;
        --engines)
            [[ $# -ge 2 ]] || fail "--engines needs a value"
            ENGINES="$2"
            ENGINES_EXPLICIT=1
            shift
            ;;
        --cameras)
            [[ $# -ge 2 ]] || fail "--cameras needs a value"
            CAMERAS="$2"
            CAMERAS_EXPLICIT=1
            shift
            ;;
        --skip)
            [[ $# -ge 2 ]] || fail "--skip needs ENGINE:COUNT (e.g. isaacsim:32)"
            SKIP_CELLS+=("$2")
            shift
            ;;
        --warmup)
            [[ $# -ge 2 ]] || fail "--warmup needs a value"
            WARMUP="$2"
            shift
            ;;
        --measure)
            [[ $# -ge 2 ]] || fail "--measure needs a value"
            MEASURE="$2"
            shift
            ;;
        --repeats)
            [[ $# -ge 2 ]] || fail "--repeats needs a value"
            REPEATS="$2"
            shift
            ;;
        --timeout)
            [[ $# -ge 2 ]] || fail "--timeout needs a value"
            TIMEOUT="$2"
            shift
            ;;
        --width)
            [[ $# -ge 2 ]] || fail "--width needs a value"
            WIDTH="$2"
            shift
            ;;
        --height)
            [[ $# -ge 2 ]] || fail "--height needs a value"
            HEIGHT="$2"
            HEIGHT_EXPLICIT=1
            shift
            ;;
        --camera-motion)
            [[ $# -ge 2 ]] || fail "--camera-motion needs a value"
            CAMERA_MOTION="$2"
            shift
            ;;
        --camera-file)
            [[ $# -ge 2 ]] || fail "--camera-file needs a value"
            BENCH_CAMERA_FILE="$2"
            CAMERA_FILE_EXPLICIT=1
            shift
            ;;
        --offline)
            export BENCH_3DGS_OFFLINE=1
            ;;
        --asset-root)
            [[ $# -ge 2 && -n "$2" ]] || fail "--asset-root needs a value"
            BENCH_ASSET_ROOT="$2"
            shift
            ;;
        --asset-manifest)
            [[ $# -ge 2 && -n "$2" ]] || fail "--asset-manifest needs a value"
            BENCH_ASSET_MANIFEST="$2"
            shift
            ;;
        --isaac-experience)
            [[ $# -ge 2 && -n "$2" ]] || fail "--isaac-experience needs a value"
            ISAACSIM_EXPERIENCE="$2"
            shift
            ;;
        --verify-isaac-emissive-transport)
            ISAAC_AUDIT_ARGS=(--verify-isaac-emissive-transport)
            ;;
        --isaac-batch-api)
            [[ $# -ge 2 && ( "$2" == "tiled" || "$2" == "render-products" ) ]] \
                || fail "--isaac-batch-api must be tiled or render-products"
            ISAAC_BATCH_ARGS=(--isaac-batch-api "$2")
            shift
            ;;
        --quality-reference)
            [[ $# -ge 2 ]] || fail "--quality-reference needs a value"
            QUALITY_REFERENCE="$2"
            [[ "$QUALITY_REFERENCE" == "gsplat" || "$QUALITY_REFERENCE" == "dexsim-splatting" ]] \
                || fail "--quality-reference must be gsplat or dexsim-splatting"
            shift
            ;;
        --lod)
            [[ $# -ge 2 ]] || fail "--lod needs a value"
            DEXSIM_LOD="$2"
            shift
            ;;
        --compressed)
            [[ $# -ge 2 ]] || fail "--compressed needs a value"
            DEXSIM_COMPRESSED="$2"
            shift
            ;;
        --lod-target-px)
            [[ $# -ge 2 ]] || fail "--lod-target-px needs a value"
            LOD_TARGET_PX="$2"
            shift
            ;;
        --lod-max-gaussians)
            [[ $# -ge 2 ]] || fail "--lod-max-gaussians needs a value"
            LOD_MAX_GAUSSIANS="$2"
            shift
            ;;
        --min-free-vram-mib)
            [[ $# -ge 2 ]] || fail "--min-free-vram-mib needs a value"
            MIN_FREE_VRAM_MIB="$2"
            shift
            ;;
        --vram-guard-engines)
            [[ $# -ge 2 ]] || fail "--vram-guard-engines needs a value"
            VRAM_GUARD_ENGINES="$2"
            shift
            ;;
        --profile-stages)
            PROFILE_ARGS=(--profile-stages)
            ;;
        --ply)
            [[ $# -ge 2 ]] || fail "--ply needs a value"
            [[ -z "$BENCH_ASSET" ]] || fail "--asset and --ply are mutually exclusive"
            BENCH_PLY="$2"
            PLY_EXPLICIT=1
            shift
            ;;
        --asset)
            [[ $# -ge 2 && -n "$2" ]] || fail "--asset needs a value"
            [[ "$PLY_EXPLICIT" == "0" ]] || fail "--asset and --ply are mutually exclusive"
            BENCH_ASSET="$2"
            shift
            ;;
        --output-dir)
            [[ $# -ge 2 ]] || fail "--output-dir needs a value"
            OUTPUT_DIR="$2"
            shift
            ;;
        --allow-unsafe-isaac-batch)
            ALLOW_UNSAFE_ISAAC_BATCH=1
            ;;
        *)
            fail "unknown option: $1 (see --help)"
            ;;
    esac
    shift
done

# Keep the invocation directory and anchor file paths, including paths with spaces.
if [[ "$COMPARISON" == relighting ]]; then
    GARDEN_PLY="${BENCH_RELIGHTING_PLY:-$BENCH_ASSET_ROOT/Garden/garden_normals.ply}"
    export BENCH_RELIGHTING_PLY="$GARDEN_PLY"
    if [[ -z "$BENCH_PLY" && -z "$BENCH_ASSET" ]]; then BENCH_PLY="$GARDEN_PLY"; fi
    if (( CAMERA_FILE_EXPLICIT == 0 )); then
        [[ "$BENCH_PLY" == "$GARDEN_PLY" && -z "$BENCH_ASSET" ]] || fail "custom relighting assets require an explicit --camera-file"
        BENCH_CAMERA_FILE="${BENCH_RELIGHTING_CAMERA_FILE:-$ASSET_CONFIG_DIR/cameras_garden_relighting.json}"
    fi
    (( HEIGHT_EXPLICIT == 1 )) || HEIGHT=360
fi
BENCH_ASSET_ROOT="$(realpath -m -- "$BENCH_ASSET_ROOT")"
BENCH_ASSET_MANIFEST="$(realpath -m -- "$BENCH_ASSET_MANIFEST")"
BENCH_PLY="$(realpath -ms -- "${BENCH_PLY:-$BENCH_ASSET_ROOT/dexshop3.ply}")"
BENCH_CAMERA_FILE="$(realpath -m -- "$BENCH_CAMERA_FILE")"
ISAACSIM_EXPERIENCE="$(realpath -m -- "$ISAACSIM_EXPERIENCE")"
[[ -z "$DEXSIM_LOD" ]] || DEXSIM_LOD="$(realpath -ms -- "$DEXSIM_LOD")"
[[ -z "$DEXSIM_COMPRESSED" ]] || DEXSIM_COMPRESSED="$(realpath -ms -- "$DEXSIM_COMPRESSED")"
[[ -z "$OUTPUT_DIR" ]] || OUTPUT_DIR="$(realpath -m -- "$OUTPUT_DIR")"
for interpreter_var in DEXSIM_PYTHON GENESIS_PYTHON ISAACSIM_PYTHON; do
    if [[ "${!interpreter_var}" == */* ]]; then
        printf -v "$interpreter_var" '%s' "$(realpath -ms -- "${!interpreter_var}")"
    fi
done
if [[ -n "$BENCH_ASSET" && ( -e "$BENCH_ASSET" || "$BENCH_ASSET" == */* || "$BENCH_ASSET" == *.ply ) ]]; then
    BENCH_ASSET="$(realpath -ms -- "$BENCH_ASSET")"
fi

# --quick shrinks the run without overriding explicit engine/camera choices.
if [[ "$MODE" == "quick" ]]; then
    WARMUP=4
    MEASURE=20
    REPEATS=1
    [[ "$CAMERAS_EXPLICIT" == "1" ]] || CAMERAS="1"
    [[ "$ENGINES_EXPLICIT" == "1" ]] || ENGINES="dexsim-splatting"
fi

# The runner tolerates spaces in comma lists; normalize so the engine probes and
# report see the same values.
ENGINES="${ENGINES// /}"
CAMERAS="${CAMERAS// /}"
RELIGHTING_ARGS=()
if [[ "$COMPARISON" == relighting ]]; then
    [[ "$ENGINES_EXPLICIT" == 1 ]] || ENGINES="dexsim-hybrid-raytracing,dexsim-hybrid-raytracing-indirect,dexsim-raytrace,dexsim-raytrace-quality,isaacsim"
    QUALITY_REFERENCE=none
    RELIGHTING_RIG="$(realpath -m -- "$RELIGHTING_RIG")"
    [[ -f "$RELIGHTING_RIG" ]] || fail "relighting rig not found: $RELIGHTING_RIG"
    RELIGHTING_ARGS=(--relighting-rig "$RELIGHTING_RIG")
    if [[ ",$ENGINES," == *",genesis-nyx,"* || ",$ENGINES," == *",dexsim-splatting,"* || ",$ENGINES," == *",dexsim-hlod,"* || ",$ENGINES," == *",dexsim-bit-compressed,"* ]]; then
        fail "relighting supports dexsim-hybrid-raytracing,dexsim-hybrid-raytracing-indirect,dexsim-raytrace,dexsim-raytrace-quality,isaacsim; Genesis belongs in splatting"
    fi
    if [[ ",$ENGINES," == *",isaacsim,"* ]]; then
        [[ -f "$ISAAC_RELIGHTING_MDL" ]] || fail "IsaacSim relighting MDL not found: $ISAAC_RELIGHTING_MDL"
        RELIGHTING_ARGS+=(--isaac-relighting-mdl "$(realpath -m -- "$ISAAC_RELIGHTING_MDL")")
    fi
else
    if [[ ",$ENGINES," == *",isaacsim,"* || ",$ENGINES," == *",dexsim-hybrid-raytracing"* || ",$ENGINES," == *",dexsim-raytrace"* ]]; then
        fail "IsaacSim belongs in --comparison relighting; splatting supports DexSim splatting/HLOD/compression and Genesis"
    fi
fi

if [[ -z "$ENGINES" || -z "$CAMERAS" ]]; then
    fail "--engines and --cameras must not be empty"
fi
# Accept old lists including gsplat without adding it to performance output.
ENGINES=",$ENGINES,"
ENGINES="${ENGINES//,gsplat,/,}"
ENGINES="${ENGINES#,}"
ENGINES="${ENGINES%,}"
[[ -n "$ENGINES" ]] || fail "select a benchmark participant; gsplat is reference-only"
if ! [[ "$TIMEOUT" =~ ^[0-9]+$ ]] || (( TIMEOUT < 1 )); then
    fail "--timeout must be a positive integer number of seconds (got '$TIMEOUT')"
fi

# ---------------------------------------------------------------------------
# Preflight: fail before touching the GPU with a clear, actionable message.
# Every requested engine is a hard requirement; nothing is dropped silently.
# ---------------------------------------------------------------------------
[[ -x "$DEXSIM_PYTHON" ]] || fail "DEXSIM_PYTHON is not executable: $DEXSIM_PYTHON"
if [[ -n "$BENCH_ASSET" ]]; then
    BENCH_PLY="$("$DEXSIM_PYTHON" -B - "$BENCH_ASSET" "$CAMERA_FILE_EXPLICIT" "$BENCH_ASSET_MANIFEST" "$BENCH_ASSET_ROOT" <<'PYTHON'
import sys
from pathlib import Path

from scripts.benchmark.tech_reports.rendering.experiments.gaussian_splatting._gaussian_compare_common import (
    is_dexshop_asset,
    resolve_benchmark_asset,
)

try:
    paths = {"manifest_path": Path(sys.argv[3]), "assets_root": Path(sys.argv[4])}
    source = resolve_benchmark_asset(sys.argv[1], **paths, require_existing=False)
    if sys.argv[2] != "1" and not is_dexshop_asset(source, **paths):
        raise ValueError("non-DexShop --asset requires explicit --camera-file; "
                         "the default DexShop viewports cannot be reused")
except (OSError, ValueError) as error:
    raise SystemExit(str(error)) from error
print(source)
PYTHON
    )" || fail "invalid --asset selection"
fi

BENCH_INPUTS=("$BENCH_PLY")
if [[ ",$ENGINES," == *",dexsim-hlod,"* && -z "$DEXSIM_LOD" ]]; then
    DEXSIM_LOD="${BENCH_PLY%.*}.bhatt.dgslod"
fi
if [[ ",$ENGINES," == *",dexsim-bit-compressed,"* && -z "$DEXSIM_COMPRESSED" ]]; then
    DEXSIM_COMPRESSED="${BENCH_PLY%.*}.high.gsq"
fi
[[ -z "$DEXSIM_LOD" ]] || BENCH_INPUTS+=("$DEXSIM_LOD")
[[ -z "$DEXSIM_COMPRESSED" ]] || BENCH_INPUTS+=("$DEXSIM_COMPRESSED")
if [[ "$COMPARISON" == "relighting" ]]; then
    BENCH_INPUTS+=("$BENCH_PLY.gsmesh")
fi
resolved="$(bench_resolve_inputs "${GARDEN_PLY:-}" "${BENCH_INPUTS[@]}")" \
    || fail "Required asset preparation failed"
mapfile -t RESOLVED_INPUTS <<< "$resolved"
BENCH_PLY="${RESOLVED_INPUTS[0]}"
input_index=1
EXTRA_ARGS=()
if [[ -n "$DEXSIM_LOD" ]]; then
    DEXSIM_LOD="${RESOLVED_INPUTS[input_index]}"
    EXTRA_ARGS+=(--dexsim-lod "$DEXSIM_LOD")
    input_index=$((input_index + 1))
fi
if [[ -n "$DEXSIM_COMPRESSED" ]]; then
    DEXSIM_COMPRESSED="${RESOLVED_INPUTS[input_index]}"
    EXTRA_ARGS+=(--dexsim-compressed "$DEXSIM_COMPRESSED")
    input_index=$((input_index + 1))
fi
if [[ "$COMPARISON" == "relighting" && "${RESOLVED_INPUTS[input_index]}" != "$BENCH_PLY.gsmesh" ]]; then
    fail "Provide the Garden PLY and its companion together under the local override"
fi
EXTRA_ARGS+=(--lod-target-px "$LOD_TARGET_PX" --lod-max-gaussians "$LOD_MAX_GAUSSIANS")
[[ -f "$BENCH_CAMERA_FILE" ]] || fail "camera JSON not found: $BENCH_CAMERA_FILE"
command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi not found; an NVIDIA GPU is required"

export DEXSIM_PYTHONPATH

if [[ ",$ENGINES," == *",dexsim-"* || "$QUALITY_REFERENCE" == "dexsim-splatting" ]]; then
    DEXSIM_INFO="$(PYTHONPATH="${DEXSIM_PYTHONPATH:+$DEXSIM_PYTHONPATH:}$PYTHONPATH" "$DEXSIM_PYTHON" - <<'PY' 2>&1
import dexsim
from dexsim import GaussianRenderApproach  # noqa: F401  (3DGS API probe)
config = dexsim.WorldConfig()
assert hasattr(config, "gaussian_config"), "WorldConfig has no gaussian_config"
print(f"{getattr(dexsim, '__version__', 'unknown')} ({dexsim.__file__})")
PY
    )" || fail "the installed dexsim has no 3DGS API (GaussianRenderApproach/gaussian_config).
Build and install a dexsim from a 3DGS-capable branch, or set DEXSIM_PYTHONPATH
to an uninstalled 3DGS build. Probe output:
${DEXSIM_INFO}"
    printf 'DexSim: %s\n' "$DEXSIM_INFO"
fi

if [[ "$QUALITY_REFERENCE" == "gsplat" ]]; then
    GSPLAT_INFO="$("$DEXSIM_PYTHON" -c 'import gsplat; print(f"{gsplat.__version__} ({gsplat.__file__})")' 2>&1)" \
        || fail "gsplat is not importable from $DEXSIM_PYTHON (gsplat is the quality reference)"
    printf 'gsplat: %s\n' "$GSPLAT_INFO"
fi

if [[ ",$ENGINES," == *",genesis-nyx,"* && ! -x "$GENESIS_PYTHON" ]]; then
    fail "genesis-nyx is in the requested matrix but GENESIS_PYTHON is not executable: $GENESIS_PYTHON.
Install the Genesis/Nyx environment or set GENESIS_PYTHON, or intentionally narrow
the matrix with --engines dexsim-splatting."
fi

# Isaac is never dropped implicitly: only its 32-camera batch is skipped. If the
# runtime or the NVIDIA terms are missing, stop and say exactly what to do.
if [[ ",$ENGINES," == *",isaacsim,"* ]]; then
    if [[ ! -x "$ISAACSIM_PYTHON" ]]; then
        fail "isaacsim is in the requested matrix but ISAACSIM_PYTHON is not executable: $ISAACSIM_PYTHON.
Install Isaac Sim or set ISAACSIM_PYTHON, or intentionally narrow the matrix with
--engines dexsim-splatting,genesis-nyx."
    fi
    if [[ "${OMNI_KIT_ACCEPT_EULA:-}" != "YES" ]]; then
        fail "isaacsim is in the requested matrix but NVIDIA's Omniverse/Isaac Sim terms are
not accepted in this environment. Accept them once, then run:
  export OMNI_KIT_ACCEPT_EULA=YES
Isaac Sim then runs 1/4/16 cameras; its batch 32 stays skipped automatically.
To run without Isaac, narrow the matrix explicitly, e.g.
  ./run_benchmark.sh --engines dexsim-splatting,genesis-nyx"
    fi
fi

# Isaac Sim at 32 cameras previously blacked out/restarted the desktop on this
# host. Only that engine/camera family is skipped: DexSim splatting, gsplat
# and Genesis Nyx keep running 32 cameras.
if [[ ",$ENGINES," == *",isaacsim,"* && ",$CAMERAS," == *",32,"* ]]; then
    if [[ "$ALLOW_UNSAFE_ISAAC_BATCH" == "1" ]]; then
        printf 'WARNING: Isaac Sim batch 32 will run (--allow-unsafe-isaac-batch).\n\n'
    else
        SKIP_CELLS+=("isaacsim:32")
        printf 'NOTE: skipping isaacsim:32 (known unstable on this host); requested DexSim relighting modes keep 32 cameras.\n\n'
    fi
fi

# Deduplicate explicit and automatic skips, validate ENGINE:COUNT shape, and
# reject removal of a required gsplat reference capture.
if [[ ${#SKIP_CELLS[@]} -gt 0 ]]; then
    DEDUP=()
    for cell in "${SKIP_CELLS[@]}"; do
        [[ "$cell" =~ ^[a-z0-9-]+:[0-9]+$ ]] || fail "--skip expects ENGINE:COUNT (got '$cell')"
        [[ " ${DEDUP[*]} " == *" $cell "* ]] || DEDUP+=("$cell")
        if [[ "$cell" == gsplat:* ]]; then
            fail "gsplat quality-reference captures cannot be skipped"
        fi
    done
    SKIP_CELLS=("${DEDUP[@]}")
fi
SKIP_ARGS=()
for cell in "${SKIP_CELLS[@]}"; do
    SKIP_ARGS+=(--skip-engine-camera "$cell")
done

# Keep an independent direct invocation from joining an active GPU matrix.
if pgrep -f '(^| )scripts\.benchmark\.tech_reports\.rendering\.experiments\.gaussian_splatting\.run_gaussian_compare( |$)' >/dev/null 2>&1; then
    fail "another 3DGS comparison is running; GPU runs must be serial"
fi

if [[ -z "$OUTPUT_DIR" ]]; then
    OUTPUT_DIR="$BENCH_OUTPUT_ROOT/benchmark_$(date +%Y%m%d_%H%M%S)"
fi
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR="$(cd "$OUTPUT_DIR" && pwd)"
AVAILABLE_KB="$(df -Pk "$OUTPUT_DIR" | awk 'NR==2 {print $4}')"
if [[ -n "$AVAILABLE_KB" && "$AVAILABLE_KB" -lt 1048576 ]]; then
    fail "less than 1 GiB free under $OUTPUT_DIR (captures need ~0.7 MiB per camera)"
fi
RUN_LOG="$OUTPUT_DIR/run.log"
RESULT_JSON="$OUTPUT_DIR/comparison.json"
RESULT_HTML="$OUTPUT_DIR/comparison.html"

GPU_USED="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_ID" 2>/dev/null | tr -d ' ' | head -1 || true)"

IFS=',' read -r -a _ENGINE_LIST <<< "$ENGINES"
IFS=',' read -r -a _CAMERA_LIST <<< "$CAMERAS"
CELL_TOTAL=$(( ${#_ENGINE_LIST[@]} * ${#_CAMERA_LIST[@]} * REPEATS - ${#SKIP_CELLS[@]} * REPEATS ))
REFERENCE_TOTAL=$(( ${#_CAMERA_LIST[@]} * REPEATS ))

printf '\n=== 3DGS benchmark ===\n'
printf 'interpreter : %s\n' "$DEXSIM_PYTHON"
printf 'asset       : %s\n' "$BENCH_PLY"
printf 'cameras     : %s (first N viewports of %s)\n' "$CAMERAS" "$BENCH_CAMERA_FILE"
printf 'resolution  : %sx%s\n' "$WIDTH" "$HEIGHT"
printf 'frames      : %s warmup / %s measured / %s repeats (%ss per-cell timeout)\n' \
    "$WARMUP" "$MEASURE" "$REPEATS" "$TIMEOUT"
printf 'engines     : %s\n' "$ENGINES"
printf 'cells       : %s\n' "$CELL_TOTAL"
if [[ "$QUALITY_REFERENCE" == "dexsim-splatting" ]]; then
    printf 'reference   : dexsim-splatting (reuses timed flat participant captures; no extra reference process)\n'
elif [[ "$QUALITY_REFERENCE" == gsplat ]]; then
    printf 'reference   : gsplat (%s capture processes, excluded from performance comparison)\n' "$REFERENCE_TOTAL"
fi
printf 'motion      : %s\n' "$CAMERA_MOTION"
printf 'gpu         : %s (currently %s MiB used)\n' "$GPU_ID" "${GPU_USED:-unknown}"
if [[ -n "$DEXSIM_LOD" ]]; then printf 'HLOD        : %s\n' "$DEXSIM_LOD"; fi
if [[ -n "$DEXSIM_COMPRESSED" ]]; then printf 'Compression : %s\n' "$DEXSIM_COMPRESSED"; fi
if (( MIN_FREE_VRAM_MIB > 0 )); then
    printf 'VRAM guard  : min %s MiB free; only IsaacSim is eligible (requested %s)\n' "$MIN_FREE_VRAM_MIB" "$VRAM_GUARD_ENGINES"
fi
if [[ ${#SKIP_CELLS[@]} -gt 0 ]]; then printf 'skip cells  : %s\n' "${SKIP_CELLS[*]}"; fi
if [[ -n "$DEXSIM_PYTHONPATH" ]]; then printf 'PYTHONPATH  : %s\n' "$DEXSIM_PYTHONPATH"; fi
printf 'output      : %s\n\n' "$OUTPUT_DIR"

if [[ "$MODE" != "quick" ]]; then
    printf 'NOTE: the requested matrix may take several minutes. Use --quick for a smoke check.\n'
fi
if [[ "$WARMUP" -lt 32 || "$MEASURE" -lt 50 ]]; then
    printf 'NOTE: short warmup/measurement/repeats; label this a smoke check, not a qualified matrix row.\n'
fi
if [[ "$QUALITY_REFERENCE" == "gsplat" ]]; then
    printf 'NOTE: the first gsplat cell may JIT-compile its CUDA extension (CPU-only, ~1-3 min); the GPU stays idle until it finishes. Let it run; the per-cell timeout is %ss.\n' "$TIMEOUT"
fi
printf '\n'

# ---------------------------------------------------------------------------
# Run the matrix. The runner records per-cell failures and still writes reports,
# so a non-zero exit means "some cells failed", not "nothing to show".
# ---------------------------------------------------------------------------
set +e
"$DEXSIM_PYTHON" -B -m "$EXPERIMENT_MODULE.run_gaussian_compare" \
    --ply "$BENCH_PLY" \
    --asset-root "$BENCH_ASSET_ROOT" \
    --asset-manifest "$BENCH_ASSET_MANIFEST" \
    --camera-file "$BENCH_CAMERA_FILE" \
    --isaac-experience "$ISAACSIM_EXPERIENCE" \
    "${ISAAC_BATCH_ARGS[@]}" \
    "${ISAAC_AUDIT_ARGS[@]}" \
    --quality-reference "$QUALITY_REFERENCE" \
    --comparison "$COMPARISON" \
    --dexsim-rt-mode "$DEXSIM_RT_MODE" \
    --max-bounces "$MAX_BOUNCES" \
    "${CAPTURE_ONLY_ARGS[@]}" \
    "${DEXSIM_OUTPUT_ARGS[@]}" \
    "${RELIGHTING_ARGS[@]}" \
    "${RESUME_ARGS[@]}" \
    --engines "$ENGINES" \
    --cameras "$CAMERAS" \
    --width "$WIDTH" \
    --height "$HEIGHT" \
    --warmup "$WARMUP" \
    --measure "$MEASURE" \
    --repeats "$REPEATS" \
    --timeout "$TIMEOUT" \
    --gpu-id "$GPU_ID" \
    --camera-motion "$CAMERA_MOTION" \
    --min-free-vram-mib "$MIN_FREE_VRAM_MIB" \
    --vram-guard-engines "$VRAM_GUARD_ENGINES" \
    "${PROFILE_ARGS[@]}" \
    "${SKIP_ARGS[@]}" \
    "${EXTRA_ARGS[@]}" \
    --output-dir "$OUTPUT_DIR" \
    --output-stem comparison \
    2>&1 | tee "$RUN_LOG"
RC=${PIPESTATUS[0]}
set -e

if [[ ! -s "$RESULT_JSON" ]]; then
    fail "the runner produced no comparison JSON; see $RUN_LOG"
fi

# The runner writes comparison.html itself; regenerate it from the saved JSON so
# the HTML always matches the final result set (and works after a partial run).
"$DEXSIM_PYTHON" -B -m "$EXPERIMENT_MODULE.gaussian_compare_html" "$RESULT_JSON" --output "$RESULT_HTML" >/dev/null
[[ -s "$RESULT_HTML" ]] || fail "HTML report was not written: $RESULT_HTML"

# ---------------------------------------------------------------------------
# Summarize cell status and point at the artifacts.
# ---------------------------------------------------------------------------
"$DEXSIM_PYTHON" - "$RESULT_JSON" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as stream:
    report = json.load(stream)
results = report.get("results", [])
references = report.get("reference_results", [])
ok = [r for r in results if r.get("status") == "ok"]
failed = [r for r in results if r.get("status") != "ok"]
skipped = (report.get("configuration") or {}).get("skipped_cells") or []
capture_only = bool((report.get("configuration") or {}).get("capture_only"))
kind = "quality captures" if capture_only else "measured cells"
print(f"\n{kind}: {len(results)}, {len(ok)} ok, {len(failed)} failed")
reference_engine = (report.get("configuration") or {}).get("reference_engine", "gsplat")
if reference_engine == "dexsim-splatting":
    references = [r for r in results if r.get("case_engine") == reference_engine]
    capture_label = "reused timed flat participant captures"
else:
    capture_label = "captures"
reference_failures = [r for r in references if r.get("status") != "ok"]
print(f"quality reference: {reference_engine}, {len(references)} {capture_label}, {len(reference_failures)} failed")
if skipped:
    print(f"skipped: {', '.join(str(value) for value in skipped)}")
for result in results:
    engine = str(result.get("case_engine", "?"))
    cameras = result.get("camera_count", "?")
    repeat = result.get("repeat", 0)
    status = result.get("status", "?")
    metrics = result.get("metrics") or {}
    quality = result.get("quality") or {}
    line = f"  {engine:20s} c{cameras:<3} r{repeat}  {status}"
    if status == "ok" and capture_only:
        line += "  quality capture; unmeasured"
    elif status == "ok":
        line += f"  batch_fps={float(metrics.get('batch_fps', 0.0)):9.2f}"
        if quality.get("psnr_db") is not None:
            line += f"  psnr_db={float(quality['psnr_db']):.2f}"
        line += f"  peak_mib={float(result.get('sampled_process_peak_mib') or 0.0):.0f}"
    print(line)
if failed or reference_failures:
    print("\nWARNING: failed cells are recorded in the report; inspect "
          f"{sys.argv[1]} and the per-cell logs under logs/.")
PY

printf '\nResults : %s\n' "$OUTPUT_DIR"
printf 'JSON    : %s\n' "$RESULT_JSON"
printf 'HTML    : %s\n' "$RESULT_HTML"
printf 'CSV/MD  : %s/comparison.csv, %s/comparison.md\n' "$OUTPUT_DIR" "$OUTPUT_DIR"
printf 'Logs    : %s/logs\n' "$OUTPUT_DIR"

if [[ "$RC" -ne 0 ]]; then
    printf '\nCompleted with failed cells (runner exit %s); the report above is incomplete.\n' "$RC" >&2
    exit 1
fi
printf '\nAll cells completed.\n'
