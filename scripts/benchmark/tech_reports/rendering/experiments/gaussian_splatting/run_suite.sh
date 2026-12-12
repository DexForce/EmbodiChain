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
# Run DexShop3 and Opole splatting comparisons against Genesis, then build HTML.
# --with-relighting adds the five-case relighting matrix including IsaacSim full native lighting and the
# Gaussian indirect on/off cases on the generated Garden. Each cell runs once by default.
# Saved JSON can be rebuilt with ./build_report.sh --session-dir results/suite_...
# --dry-run only prints commands.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_paths.sh"
DEXSHOP_CAMERA_FILE="${BENCH_CAMERA_FILE:-$ASSET_CONFIG_DIR/cameras_viewports.json}"
HLOD_CAMERA_FILE="${BENCH_HLOD_CAMERA_FILE:-$ASSET_CONFIG_DIR/camera_viewport_university.json}"
ISAACSIM_EXPERIENCE="${ISAACSIM_EXPERIENCE:-$ASSET_CONFIG_DIR/isaacsim_render.kit}"
REPORT_BUILT=0
EXTRA_REPORTS=()

# A failed cell must not cost the report: if the suite exits early after saving
# at least one stage JSON, rebuild the combined HTML from that saved data.
build_report_on_exit() {
    local rc=$?
    if (( rc == 0 || REPORT_BUILT == 1 )); then
        return 0
    fi
    [[ -n "${SESSION_DIR:-}" ]] || return 0
    if [[ -f "$SESSION_DIR/dexshop3/comparison.json" || -f "$SESSION_DIR/hlod/comparison.json" || -f "$SESSION_DIR/relighting/comparison.json" ]]; then
        printf '\nERROR: suite stopped early (exit %s); rebuilding the combined report from saved JSON...\n' "$rc" >&2
        build_combined_report >&2 || true
    fi
    return 0
}
trap build_report_on_exit EXIT

build_combined_report() {
    local command=("$SCRIPT_DIR/build_report.sh" --session-dir "$SESSION_DIR")
    local report
    for report in "${EXTRA_REPORTS[@]}"; do
        command+=(--splatting-json "$report")
    done
    "${command[@]}"
}

DEXSIM_PYTHON="${DEXSIM_PYTHON:-}"
if [[ -z "$DEXSIM_PYTHON" ]]; then
    DEXSIM_PYTHON="$(command -v python3 || true)"
fi
GPU_ID="${GPU_ID:-0}"

DEXSHOP_CAMERAS="1,4,16,32"
# Opole timed cells. DexSim runs the requested matrix without VRAM prediction.
HLOD_CAMERAS="1,4,16,32"
# IsaacSim camera subset for the optional Garden relighting stage.
# IsaacSim does not participate in either splatting stage.
DEXSHOP_ISAAC_CAMERAS="1,4,16"
HLOD_ISAAC_CAMERAS=""
WARMUP=64
MEASURE=120
# One process per cell: load the asset once, measure FPS/VRAM/quality/captures
# together. Extra repeats are opt-in and each one reloads the asset in a new
# process (DexSim cannot tear down and reinitialize a world in-process).
REPEATS=1
MIN_FREE_VRAM_MIB=12288
LOD_TARGET_PX=0.000001
LOD_MAX_GAUSSIANS=1000000
OUTPUT_ROOT="$BENCH_OUTPUT_ROOT"
SESSION_DIR=""
SKIP_ISAAC=0
WITH_RELIGHTING=0
RELIGHTING_RIG="$ASSET_CONFIG_DIR/relighting_rig.json"
RELIGHTING_PLY="${BENCH_RELIGHTING_PLY:-}"
RELIGHTING_CAMERA_FILE="${BENCH_RELIGHTING_CAMERA_FILE:-$ASSET_CONFIG_DIR/cameras_garden_relighting.json}"
ISAAC_RELIGHTING_MDL="${ISAAC_RELIGHTING_MDL:-$ASSET_CONFIG_DIR/GardenSHDiffuse.mdl}"
ALLOW_UNSAFE_ISAAC_BATCH=0
STAGE="both"
QUICK=0
PREVIEW_VIEWS=1
PREVIEW_EXPLICIT=0
PREVIEW_ONLY=0
PREVIEW_GROUP_SIZE=2
DRY_RUN=0
DEXSHOP_CAMERAS_EXPLICIT=0
HLOD_CAMERAS_EXPLICIT=0
DEXSHOP_ISAAC_CAMERAS_EXPLICIT=0
HLOD_ISAAC_CAMERAS_EXPLICIT=0
WARMUP_EXPLICIT=0
MEASURE_EXPLICIT=0
REPEATS_EXPLICIT=0

usage() {
    cat <<'EOF'
Run the splatting suite and build one combined HTML report.
Use ./run_all.sh to include all relighting workloads by default.

Sheet 1: DexShop3 splatting (DexSim versus Genesis, gsplat image reference).
Sheet 2: University of Opole splatting and HLOD, with Genesis and gsplat.
Relighting: optional the five-case relighting matrix including IsaacSim full native lighting, plus the
            both Gaussian pipelines with indirect off/on. Enable --with-relighting.
            Without saved relighting data, the report shows unmeasured cells.

IsaacSim is excluded from both splatting stages. Relighting uses the same
camera-count list as Sheet 1, with separate Garden cameras; --isaac-cameras controls its IsaacSim subset (default 1,4,16).

Usage:
  ./run_suite.sh                     # both sheets, full counts
  ./run_suite.sh --quick             # 1 camera, 4/20 frames, 1 repeat
  ./run_suite.sh --dry-run           # print the exact commands, run nothing
  ./run_suite.sh --skip-isaac        # safe run without Isaac Sim
  ./run_suite.sh --preview-only --session-dir results/suite_...  # rebuild 32-view previews

Options:
  --with-relighting        Add separate relighting batch efficiency and 1080p quality phases.
  --no-relighting          Disable relighting (override run_all.sh).
  --splatting-json NAME=P   Include another saved scene/variant report in final HTML.
  --relighting-rig PATH     Shared point-light rig (default relighting_rig.json).
  --relighting-ply PATH     Garden mesh-baked-normal PLY for relighting (existing .ply.gsmesh required).
  --relighting-camera-file P World-space Garden cameras (default cameras_garden_relighting.json).
  --isaac-relighting-mdl P  Override bundled GardenSHDiffuse.mdl for IsaacSim.
  --quick                    Short smoke configuration.
  --session-dir DIR          Output session directory (default BENCH_OUTPUT_ROOT/suite_<timestamp>).
  --output-root DIR          Parent of the default session directory (BENCH_OUTPUT_ROOT).
  --asset-root DIR           Asset directory (BENCH_ASSET_ROOT, default the 3DGS cache inputs directory).
  --asset-manifest PATH      Asset inventory (BENCH_ASSET_MANIFEST, default assets_manifest.json).
  --dexshop-camera-file PATH Sheet 1 viewports (BENCH_CAMERA_FILE).
  --hlod-camera-file PATH    Sheet 2 viewports (BENCH_HLOD_CAMERA_FILE).
  --isaac-experience PATH    Isaac experience (ISAACSIM_EXPERIENCE, default isaacsim_render.kit).
  --dexshop-cameras LIST     Sheet 1 camera counts (default 1,4,16,32).
  --hlod-cameras LIST        Sheet 2 camera counts (default 1,4,16,32; Opole is 23.2M splats).
                              c32 is close to the 24 GB OOM limit.
  --isaac-cameras LIST       IsaacSim relighting camera subset (default 1,4,16).
  --dexshop-isaac-cameras L   Legacy alias for --isaac-cameras.
  --hlod-isaac-cameras LIST  Removed: IsaacSim does not participate in HLOD splatting.
  --warmup N                 Warmup frames (default 64; --quick 4).
  --measure N                Measured frames (default 120; --quick 20).
  --repeats N                Independent process repeats per cell (default 1;
                              each extra repeat reloads the asset).
  --min-free-vram-mib N      Free-VRAM floor before Isaac cells (default 12288).
  --gpu-id N                 GPU ordinal for benchmarks and previews (GPU_ID or 0).
  --lod-target-px N          Opole HLOD projected-detail threshold (default 0.000001).
  --lod-max-gaussians N      Opole HLOD per-camera cap (default 1000000).
  --stage NAME               Run both (default), dexshop3, or hlod only.
  --skip-isaac               Exclude IsaacSim from the optional relighting stage.
  --preview-views            Render the 32 university views for Sheet 2 walls (default on).
  --no-preview-views         Skip the 32-view preview render; use benchmark captures only.
  --preview-group-size N     CameraGroup size for the grouped 32-view preview (default 2).
  --preview-only             Render/rebuild only the 32-view preview walls and HTML report;
                             no benchmark stage runs. Requires --session-dir (or newest suite).
  --allow-unsafe-isaac-batch Allow Isaac batch 32 where requested.
  --offline                 Use local inputs or cached Hugging Face assets.
  --dry-run                  Print commands and exit without touching the GPU.
  -h, --help                 Show this help.

After a crash:
  ./build_report.sh --session-dir <SESSION_DIR>
rebuilds the combined HTML from dexshop3/comparison.json and
hlod/comparison.json without starting a renderer.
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
            export GPU_ID
            shift
            ;;
        --with-relighting)
            WITH_RELIGHTING=1
            ;;
        --no-relighting)
            WITH_RELIGHTING=0
            ;;
        --splatting-json)
            [[ $# -ge 2 ]] || fail "--splatting-json needs NAME=PATH"
            EXTRA_REPORTS+=("$2")
            shift
            ;;
        --relighting-rig)
            [[ $# -ge 2 ]] || fail "--relighting-rig needs a path"
            RELIGHTING_RIG="$2"
            shift
            ;;
        --relighting-ply)
            [[ $# -ge 2 ]] || fail "--relighting-ply needs a path"
            RELIGHTING_PLY="$2"
            shift
            ;;
        --relighting-camera-file)
            [[ $# -ge 2 ]] || fail "--relighting-camera-file needs a path"
            RELIGHTING_CAMERA_FILE="$2"
            shift
            ;;
        --isaac-relighting-mdl)
            [[ $# -ge 2 ]] || fail "--isaac-relighting-mdl needs a path"
            ISAAC_RELIGHTING_MDL="$2"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        --quick)
            QUICK=1
            ;;
        --session-dir)
            [[ $# -ge 2 ]] || fail "--session-dir needs a value"
            SESSION_DIR="$2"
            shift
            ;;
        --output-root)
            [[ $# -ge 2 ]] || fail "--output-root needs a value"
            OUTPUT_ROOT="$2"
            shift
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
        --dexshop-camera-file)
            [[ $# -ge 2 && -n "$2" ]] || fail "--dexshop-camera-file needs a value"
            DEXSHOP_CAMERA_FILE="$2"
            shift
            ;;
        --hlod-camera-file)
            [[ $# -ge 2 && -n "$2" ]] || fail "--hlod-camera-file needs a value"
            HLOD_CAMERA_FILE="$2"
            shift
            ;;
        --isaac-experience)
            [[ $# -ge 2 && -n "$2" ]] || fail "--isaac-experience needs a value"
            ISAACSIM_EXPERIENCE="$2"
            shift
            ;;
        --dexshop-cameras)
            [[ $# -ge 2 ]] || fail "--dexshop-cameras needs a value"
            DEXSHOP_CAMERAS="$2"
            DEXSHOP_CAMERAS_EXPLICIT=1
            shift
            ;;
        --hlod-cameras)
            [[ $# -ge 2 ]] || fail "--hlod-cameras needs a value"
            HLOD_CAMERAS="$2"
            HLOD_CAMERAS_EXPLICIT=1
            shift
            ;;
        --isaac-cameras)
            [[ $# -ge 2 ]] || fail "--isaac-cameras needs a value"
            DEXSHOP_ISAAC_CAMERAS="$2"
            DEXSHOP_ISAAC_CAMERAS_EXPLICIT=1
            HLOD_ISAAC_CAMERAS_EXPLICIT=1
            shift
            ;;
        --dexshop-isaac-cameras)
            [[ $# -ge 2 ]] || fail "--dexshop-isaac-cameras needs a value"
            DEXSHOP_ISAAC_CAMERAS="$2"
            DEXSHOP_ISAAC_CAMERAS_EXPLICIT=1
            shift
            ;;
        --hlod-isaac-cameras)
            fail "IsaacSim is excluded from HLOD splatting; use --with-relighting and --isaac-cameras"
            ;;
        --warmup)
            [[ $# -ge 2 ]] || fail "--warmup needs a value"
            WARMUP="$2"
            WARMUP_EXPLICIT=1
            shift
            ;;
        --measure)
            [[ $# -ge 2 ]] || fail "--measure needs a value"
            MEASURE="$2"
            MEASURE_EXPLICIT=1
            shift
            ;;
        --repeats)
            [[ $# -ge 2 ]] || fail "--repeats needs a value"
            REPEATS="$2"
            REPEATS_EXPLICIT=1
            shift
            ;;
        --min-free-vram-mib)
            [[ $# -ge 2 ]] || fail "--min-free-vram-mib needs a value"
            MIN_FREE_VRAM_MIB="$2"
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
        --stage)
            [[ $# -ge 2 ]] || fail "--stage needs a value"
            STAGE="$2"
            [[ "$STAGE" == "both" || "$STAGE" == "dexshop3" || "$STAGE" == "hlod" ]] \
                || fail "--stage must be both, dexshop3 or hlod"
            shift
            ;;
        --preview-views)
            PREVIEW_VIEWS=1
            PREVIEW_EXPLICIT=1
            ;;
        --no-preview-views)
            PREVIEW_VIEWS=0
            PREVIEW_EXPLICIT=1
            ;;
        --preview-only)
            PREVIEW_ONLY=1
            ;;
        --preview-group-size)
            [[ $# -ge 2 ]] || fail "--preview-group-size needs a value"
            PREVIEW_GROUP_SIZE="$2"
            shift
            ;;
        --skip-isaac)
            SKIP_ISAAC=1
            ;;
        --allow-unsafe-isaac-batch)
            ALLOW_UNSAFE_ISAAC_BATCH=1
            ;;
        --offline)
            export BENCH_3DGS_OFFLINE=1
            ;;
        --dry-run)
            DRY_RUN=1
            ;;
        *)
            fail "unknown option: $1 (see --help)"
            ;;
    esac
    shift
done

BENCH_ASSET_ROOT="$(realpath -m -- "$BENCH_ASSET_ROOT")"
RELIGHTING_PLY="${RELIGHTING_PLY:-$BENCH_ASSET_ROOT/Garden/garden_normals.ply}"
BENCH_ASSET_MANIFEST="$(realpath -m -- "$BENCH_ASSET_MANIFEST")"
DEXSHOP_CAMERA_FILE="$(realpath -m -- "$DEXSHOP_CAMERA_FILE")"
HLOD_CAMERA_FILE="$(realpath -m -- "$HLOD_CAMERA_FILE")"
RELIGHTING_PLY="$(realpath -ms -- "$RELIGHTING_PLY")"
RELIGHTING_CAMERA_FILE="$(realpath -m -- "$RELIGHTING_CAMERA_FILE")"
RELIGHTING_RIG="$(realpath -m -- "$RELIGHTING_RIG")"
[[ -z "$ISAAC_RELIGHTING_MDL" ]] || ISAAC_RELIGHTING_MDL="$(realpath -m -- "$ISAAC_RELIGHTING_MDL")"
ISAACSIM_EXPERIENCE="$(realpath -m -- "$ISAACSIM_EXPERIENCE")"
OUTPUT_ROOT="$(realpath -m -- "$OUTPUT_ROOT")"
[[ -z "$SESSION_DIR" ]] || SESSION_DIR="$(realpath -m -- "$SESSION_DIR")"
[[ "$DEXSIM_PYTHON" != */* ]] || DEXSIM_PYTHON="$(realpath -ms -- "$DEXSIM_PYTHON")"
OPOLE_DIR="$BENCH_ASSET_ROOT/University of Opole — FPV Simulator Scan with XGRIDS L2 Pro"
DEXSHOP_PLY="$BENCH_ASSET_ROOT/dexshop3.ply"
OPOLE_PLY="$OPOLE_DIR/scene.sh0.ply"
OPOLE_LOD="$OPOLE_DIR/scene.sh0.bhatt.dgslod"

if (( QUICK == 1 )); then
    (( WARMUP_EXPLICIT == 1 )) || WARMUP=4
    (( MEASURE_EXPLICIT == 1 )) || MEASURE=20
    (( REPEATS_EXPLICIT == 1 )) || REPEATS=1
    (( DEXSHOP_CAMERAS_EXPLICIT == 1 )) || DEXSHOP_CAMERAS="1"
    (( HLOD_CAMERAS_EXPLICIT == 1 )) || HLOD_CAMERAS="1"
fi
if (( QUICK == 1 && PREVIEW_EXPLICIT == 0 )); then
    PREVIEW_VIEWS=0
fi
if (( PREVIEW_ONLY == 1 )); then
    PREVIEW_VIEWS=1
fi

DEXSHOP_CAMERAS="${DEXSHOP_CAMERAS// /}"
HLOD_CAMERAS="${HLOD_CAMERAS// /}"
DEXSHOP_ISAAC_CAMERAS="${DEXSHOP_ISAAC_CAMERAS// /}"
HLOD_ISAAC_CAMERAS="${HLOD_ISAAC_CAMERAS// /}"
for value in "$MIN_FREE_VRAM_MIB" "$WARMUP" "$MEASURE" "$REPEATS"; do
    [[ "$value" =~ ^[0-9]+$ ]] || fail "numeric option expected, got '$value'"
done
(( MIN_FREE_VRAM_MIB >= 0 )) || fail "--min-free-vram-mib cannot be negative"

DEXSHOP_ENGINES="dexsim-splatting,genesis-nyx"
HLOD_ENGINES="dexsim-splatting,dexsim-hlod,genesis-nyx"
if (( PREVIEW_ONLY == 1 )) && [[ -z "$SESSION_DIR" ]]; then
    SESSION_DIR="$(find "$OUTPUT_ROOT" -maxdepth 1 -type d -name 'suite_*' -print 2>/dev/null | sort -r | head -1)"
    [[ -n "$SESSION_DIR" ]] || fail "--preview-only needs --session-dir or an existing suite_* session"
fi
if [[ -z "$SESSION_DIR" ]]; then
    SESSION_DIR="$OUTPUT_ROOT/suite_$(date +%Y%m%d_%H%M%S)"
fi
if (( DRY_RUN == 0 )); then
    if (( PREVIEW_ONLY == 1 )); then
        [[ -d "$SESSION_DIR" ]] || fail "--preview-only session does not exist: $SESSION_DIR"
        SESSION_DIR="$(cd "$SESSION_DIR" && pwd)"
    else
        mkdir -p "$SESSION_DIR/dexshop3" "$SESSION_DIR/hlod"
        SESSION_DIR="$(cd "$SESSION_DIR" && pwd)"
    fi
    mkdir -p "$SESSION_DIR/scratch"
    export TMPDIR="$SESSION_DIR/scratch" TEMP="$SESSION_DIR/scratch" TMP="$SESSION_DIR/scratch"
    export PYTHONDONTWRITEBYTECODE=1
    export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SESSION_DIR/scratch/torch_extensions}"
else
    SESSION_DIR="$(realpath -m "$SESSION_DIR")"
fi
SESSION_JSON="$SESSION_DIR/session.json"

if (( DRY_RUN == 0 )); then
    [[ -x "$SCRIPT_DIR/run_benchmark.sh" ]] || fail "run_benchmark.sh is not executable"
    [[ -x "$SCRIPT_DIR/build_report.sh" ]] || fail "build_report.sh is not executable"
    if [[ "$STAGE" != "hlod" ]] && (( PREVIEW_ONLY == 0 )); then
        DEXSHOP_PLY="$(bench_resolve_inputs "" "$DEXSHOP_PLY")" || fail "DexShop3 asset preparation failed"
        [[ -f "$DEXSHOP_CAMERA_FILE" ]] || fail "Sheet 1 camera file missing"
    fi
    if [[ "$STAGE" != "dexshop3" ]]; then
        resolved="$(bench_resolve_inputs "" "$OPOLE_PLY" "$OPOLE_LOD" "$OPOLE_DIR/license.txt")" \
            || fail "University asset preparation failed"
        mapfile -t OPOLE_INPUTS <<< "$resolved"
        OPOLE_PLY="${OPOLE_INPUTS[0]}"
        OPOLE_LOD="${OPOLE_INPUTS[1]}"
        [[ -f "$HLOD_CAMERA_FILE" ]] || fail "Sheet 2 camera file missing"
    fi
fi

if (( WITH_RELIGHTING == 1 && DRY_RUN == 0 && PREVIEW_ONLY == 0 )); then
    resolved="$(bench_resolve_inputs "$RELIGHTING_PLY" "$RELIGHTING_PLY" "$RELIGHTING_PLY.gsmesh")" \
        || fail "Garden asset preparation failed"
    mapfile -t GARDEN_INPUTS <<< "$resolved"
    RELIGHTING_PLY="${GARDEN_INPUTS[0]}"
    [[ "${GARDEN_INPUTS[1]}" == "$RELIGHTING_PLY.gsmesh" ]] \
        || fail "Provide the Garden PLY and its companion together under the local override"
    [[ -f "$RELIGHTING_RIG" ]] || fail "relighting rig not found: $RELIGHTING_RIG"
    [[ -f "$RELIGHTING_PLY" ]] || fail "Garden relighting PLY not found: $RELIGHTING_PLY"
    [[ -f "$RELIGHTING_PLY.gsmesh" ]] || fail "Garden mesh-proxy companion not found: $RELIGHTING_PLY.gsmesh"
    [[ -f "$RELIGHTING_CAMERA_FILE" ]] || fail "Garden relighting cameras not found: $RELIGHTING_CAMERA_FILE"
    if (( SKIP_ISAAC == 0 )) && [[ -n "$DEXSHOP_ISAAC_CAMERAS" ]]; then
        [[ -f "$ISAAC_RELIGHTING_MDL" ]] || fail "IsaacSim relighting MDL not found: $ISAAC_RELIGHTING_MDL"
    fi
fi

DEXSHOP_CMD=(
    "$SCRIPT_DIR/run_benchmark.sh"
    --asset-root "$BENCH_ASSET_ROOT"
    --asset-manifest "$BENCH_ASSET_MANIFEST"
    --ply "$DEXSHOP_PLY"
    --camera-file "$DEXSHOP_CAMERA_FILE"
    --isaac-experience "$ISAACSIM_EXPERIENCE"
    --engines "$DEXSHOP_ENGINES"
    --quality-reference gsplat
    --cameras "$DEXSHOP_CAMERAS"
    --width 640 --height 377
    --warmup "$WARMUP" --measure "$MEASURE" --repeats "$REPEATS"
    --output-dir "$SESSION_DIR/dexshop3"
    --min-free-vram-mib "$MIN_FREE_VRAM_MIB"
    --vram-guard-engines isaacsim
)
if (( ALLOW_UNSAFE_ISAAC_BATCH == 1 )); then
    DEXSHOP_CMD+=(--allow-unsafe-isaac-batch)
fi

HLOD_CMD=(
    "$SCRIPT_DIR/run_benchmark.sh"
    --asset-root "$BENCH_ASSET_ROOT"
    --asset-manifest "$BENCH_ASSET_MANIFEST"
    --ply "$OPOLE_PLY"
    --lod "$OPOLE_LOD"
    --camera-file "$HLOD_CAMERA_FILE"
    --isaac-experience "$ISAACSIM_EXPERIENCE"
    --engines "$HLOD_ENGINES"
    --quality-reference gsplat
    --cameras "$HLOD_CAMERAS"
    --width 640 --height 360
    --warmup "$WARMUP" --measure "$MEASURE" --repeats "$REPEATS"
    --lod-target-px "$LOD_TARGET_PX"
    --lod-max-gaussians "$LOD_MAX_GAUSSIANS"
    --profile-stages
    --output-dir "$SESSION_DIR/hlod"
    --min-free-vram-mib "$MIN_FREE_VRAM_MIB"
    --vram-guard-engines isaacsim
)
if (( ALLOW_UNSAFE_ISAAC_BATCH == 1 )); then
    HLOD_CMD+=(--allow-unsafe-isaac-batch)
fi

RELIGHTING_ENGINES="dexsim-hybrid-raytracing,dexsim-hybrid-raytracing-indirect,dexsim-raytrace,dexsim-raytrace-quality,isaacsim"
if (( SKIP_ISAAC == 1 )) || [[ -z "$DEXSHOP_ISAAC_CAMERAS" ]]; then
    RELIGHTING_ENGINES="dexsim-hybrid-raytracing,dexsim-hybrid-raytracing-indirect,dexsim-raytrace,dexsim-raytrace-quality"
fi
RELIGHTING_CMD=(
    "$DEXSIM_PYTHON" -B -m "$EXPERIMENT_MODULE.run_relighting_plan"
    --asset-root "$BENCH_ASSET_ROOT" --asset-manifest "$BENCH_ASSET_MANIFEST"
    --ply "$RELIGHTING_PLY" --camera-file "$RELIGHTING_CAMERA_FILE"
    --isaac-experience "$ISAACSIM_EXPERIENCE"
    --engines "$RELIGHTING_ENGINES" --batch-cameras "$DEXSHOP_CAMERAS"
    --isaac-cameras "$DEXSHOP_ISAAC_CAMERAS"
    --warmup "$WARMUP" --measure "$MEASURE" --repeats "$REPEATS"
    --gpu-id "$GPU_ID" --relighting-rig "$RELIGHTING_RIG"
    --min-free-vram-mib "$MIN_FREE_VRAM_MIB"
    --output-dir "$SESSION_DIR/relighting"
)
if [[ -n "$ISAAC_RELIGHTING_MDL" ]]; then
    RELIGHTING_CMD+=(--isaac-relighting-mdl "$ISAAC_RELIGHTING_MDL")
fi
if (( ALLOW_UNSAFE_ISAAC_BATCH == 1 )); then
    RELIGHTING_CMD+=(--allow-unsafe-isaac-batch)
fi

write_manifest() {
    "$DEXSIM_PYTHON" - "$SESSION_JSON" "$SESSION_DIR" "$DEXSHOP_ENGINES" \
        "$HLOD_ENGINES" "$DEXSHOP_CAMERAS" "$HLOD_CAMERAS" \
        "$DEXSHOP_ISAAC_CAMERAS" "$HLOD_ISAAC_CAMERAS" \
        "$WARMUP" "$MEASURE" "$REPEATS" "$MIN_FREE_VRAM_MIB" "$STAGE" \
        "$BENCH_ASSET_ROOT" "$BENCH_ASSET_MANIFEST" "$ISAACSIM_EXPERIENCE" \
        "$DEXSHOP_PLY" "$OPOLE_PLY" \
        "$OPOLE_LOD" "$DEXSHOP_CAMERA_FILE" "$HLOD_CAMERA_FILE" \
        "$WITH_RELIGHTING" "$RELIGHTING_ENGINES" "$RELIGHTING_RIG" "$ISAAC_RELIGHTING_MDL" \
        "$RELIGHTING_PLY" "$RELIGHTING_CAMERA_FILE" <<'PY'
import json
import sys
from datetime import datetime
from pathlib import Path

(
    manifest_path,
    session_dir,
    dexshop_engines,
    hlod_engines,
    dexshop_cameras,
    hlod_cameras,
    dexshop_isaac_cameras,
    hlod_isaac_cameras,
    warmup,
    measure,
    repeats,
    min_free_vram_mib,
    stage,
    asset_root,
    asset_manifest,
    isaac_experience,
    dexshop_asset,
    hlod_asset,
    hlod_sidecar,
    dexshop_camera_file,
    hlod_camera_file,
    with_relighting,
    relighting_engines,
    relighting_rig,
    isaac_relighting_mdl,
    relighting_ply,
    relighting_camera_file,
) = sys.argv[1:]
manifest = {
    "schema": "dexsim.3dgs_comparison_suite/v2",
    "relighting_enabled": with_relighting == "1",
    "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
    "session_dir": session_dir,
    "asset_root": asset_root,
    "asset_manifest": asset_manifest,
    "isaac_experience": isaac_experience,
    "sheets": {
        "dexshop3": {
            "asset": dexshop_asset,
            "camera_file": dexshop_camera_file,
            "engines": [e for e in dexshop_engines.split(",") if e],
            "cameras": [int(c) for c in dexshop_cameras.split(",") if c],
            "json": str(Path(session_dir) / "dexshop3" / "comparison.json"),
        },
        "hlod": {
            "asset": hlod_asset,
            "hlod_sidecar": hlod_sidecar,
            "camera_file": hlod_camera_file,
            "engines": [e for e in hlod_engines.split(",") if e],
            "cameras": [int(c) for c in hlod_cameras.split(",") if c],
            "json": str(Path(session_dir) / "hlod" / "comparison.json"),
        },
    },
    "dexshop_isaac_cameras": [int(c) for c in dexshop_isaac_cameras.split(",") if c],
    "hlod_isaac_cameras": [int(c) for c in hlod_isaac_cameras.split(",") if c],
    "warmup": int(warmup),
    "measure": int(measure),
    "repeats": int(repeats),
    "min_free_vram_mib": int(min_free_vram_mib),
    "vram_guard_engines": ["isaacsim"],
    "stage": stage,
    "combined_html": str(Path(session_dir) / "comparison.html"),
}
if with_relighting == "1":
    manifest["sheets"]["relighting"] = {
        "comparison": "relighting", "asset": relighting_ply,
        "camera_file": relighting_camera_file,
        "engines": relighting_engines.split(","),
        "cameras": [int(c) for c in dexshop_cameras.split(",") if c],
        "rig": relighting_rig, "isaac_mdl": isaac_relighting_mdl or None,
        "case_lighting": {
            engine: {
                "indirect_lighting_enabled": engine in ("isaacsim", "dexsim-raytrace-quality") or engine.endswith("-indirect"),
                "gs_shadow_on_gs": True,
                "light_shadows_enabled": True,
            }
            for engine in relighting_engines.split(",")
        },
        "output_srgb": True,
        "quality_resolution": [1920, 1080],
        "batch_json": str(Path(session_dir) / "relighting" / "batch" / "comparison.json"),
        "quality_json": str(Path(session_dir) / "relighting" / "quality" / "comparison.json"),
        "json": str(Path(session_dir) / "relighting" / "comparison.json"),
    }
Path(manifest_path).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
PY
}

PREVIEW_ROOT="$SESSION_DIR/university-views"
PREVIEW_FLAT_CMD=(
    env "PYTHONPATH=${DEXSIM_PYTHONPATH:+$DEXSIM_PYTHONPATH:}$PYTHONPATH"
    "$DEXSIM_PYTHON" -B -m "$PLATFORMS_MODULE.render_university_views"
    --ply "$OPOLE_PLY"
    --camera-file "$HLOD_CAMERA_FILE"
    --width 640 --height 360
    --gpu-id "$GPU_ID"
    --group-size "$PREVIEW_GROUP_SIZE"
    --output-dir "$PREVIEW_ROOT/dexsim-flat"
)
PREVIEW_HLOD_CMD=(
    env "PYTHONPATH=${DEXSIM_PYTHONPATH:+$DEXSIM_PYTHONPATH:}$PYTHONPATH"
    "$DEXSIM_PYTHON" -B -m "$PLATFORMS_MODULE.render_university_views"
    --ply "$OPOLE_PLY"
    --camera-file "$HLOD_CAMERA_FILE"
    --width 640 --height 360
    --gpu-id "$GPU_ID"
    --group-size "$PREVIEW_GROUP_SIZE"
    --lod-sidecar "$OPOLE_LOD"
    --lod-target-px "$LOD_TARGET_PX"
    --lod-max-gaussians "$LOD_MAX_GAUSSIANS"
    --output-dir "$PREVIEW_ROOT/dexsim-hlod"
)

render_university_previews() {
    printf '\n=== University 32-view preview walls (display only) ===\n'
    mkdir -p "$PREVIEW_ROOT"
    local flat_rc=0 hlod_rc=0
    set +e
    "$DEXSIM_PYTHON" -B -m "$EXPERIMENT_MODULE.public_worker" \
        --scratch-dir "$SESSION_DIR/scratch" -- "${PREVIEW_FLAT_CMD[@]}"
    flat_rc=$?
    "$DEXSIM_PYTHON" -B -m "$EXPERIMENT_MODULE.public_worker" \
        --scratch-dir "$SESSION_DIR/scratch" -- "${PREVIEW_HLOD_CMD[@]}"
    hlod_rc=$?
    set -e
    if (( flat_rc == 0 && hlod_rc == 0 )); then
        printf 'preview walls: %s and %s\n' \
            "$PREVIEW_ROOT/dexsim-flat/wall_flat_32.npy" \
            "$PREVIEW_ROOT/dexsim-hlod/wall_hlod_32.npy"
    else
        printf 'WARNING: preview render failed (flat exit %s, HLOD exit %s).\n' "$flat_rc" "$hlod_rc" >&2
        printf 'The report will fall back to the timed benchmark captures for those figures.\n' >&2
    fi
}

printf '\n=== Complete 3DGS comparison suite ===\n'
printf 'session     : %s\n' "$SESSION_DIR"
printf 'sheet 1     : DexShop3 | cameras %s | engines %s\n' "$DEXSHOP_CAMERAS" "$DEXSHOP_ENGINES"
printf 'sheet 2     : University Opole | cameras %s | engines %s\n' "$HLOD_CAMERAS" "$HLOD_ENGINES"
if [[ -f "$OPOLE_PLY" && -f "$OPOLE_LOD" ]]; then
    OPOLE_PLY_MIB=$(( $(stat -Lc %s "$OPOLE_PLY") / 1048576 ))
    OPOLE_SIDECAR_MIB=$(( $(stat -Lc %s "$OPOLE_LOD") / 1048576 ))
    printf 'sheet 2 data: scene.sh0.ply %s MiB + sidecar %s MiB\n' \
        "$OPOLE_PLY_MIB" "$OPOLE_SIDECAR_MIB"
fi
if (( SKIP_ISAAC == 1 )); then
    printf 'isaac       : excluded by --skip-isaac\n'
elif (( WITH_RELIGHTING == 1 )); then
    printf 'isaac relit : cameras %s | runs last | free-VRAM guard %s MiB\n' "${DEXSHOP_ISAAC_CAMERAS:-none}" "$MIN_FREE_VRAM_MIB"
else
    printf 'relighting  : not run; enable with --with-relighting\n'
fi
printf 'frames      : %s warmup / %s measured / %s repeats\n' "$WARMUP" "$MEASURE" "$REPEATS"
if (( PREVIEW_VIEWS == 1 )) && [[ "$STAGE" != "dexshop3" ]]; then
    printf 'preview     : 32 university views (flat+HLOD), group size %s → Sheet 2 walls\n' "$PREVIEW_GROUP_SIZE"
fi
printf 'stage       : %s\n' "$STAGE"
if (( SKIP_ISAAC == 1 )); then
    printf 'safety      : Isaac Sim excluded by --skip-isaac\n'
fi
printf 'report      : %s\n\n' "$SESSION_DIR/comparison.html"

if (( DRY_RUN == 1 )); then
    printf 'DRY RUN — no benchmark or report is executed.\n'
    if (( PREVIEW_ONLY == 1 )); then
        printf 'Preview flat command:\n  '
        printf '%q ' "${PREVIEW_FLAT_CMD[@]}"
        printf '\nPreview HLOD command:\n  '
        printf '%q ' "${PREVIEW_HLOD_CMD[@]}"
        printf '\n'
    else
        if [[ "$STAGE" != "hlod" ]]; then
            printf 'Sheet 1 command:\n  '
            printf '%q ' "${DEXSHOP_CMD[@]}"
            printf '\n'
        fi
        if [[ "$STAGE" != "dexshop3" ]]; then
            printf 'Sheet 2 command:\n  '
            printf '%q ' "${HLOD_CMD[@]}"
            printf '\n'
            if (( PREVIEW_VIEWS == 1 )); then
                printf 'Preview flat command:\n  '
                printf '%q ' "${PREVIEW_FLAT_CMD[@]}"
                printf '\nPreview HLOD command:\n  '
                printf '%q ' "${PREVIEW_HLOD_CMD[@]}"
                printf '\n'
            fi
        fi
    fi
    if (( WITH_RELIGHTING == 1 && PREVIEW_ONLY == 0 )); then
        printf 'Relighting plan command (batch 640x360 + quality 1920x1080):\n  '
        printf '%q ' "${RELIGHTING_CMD[@]}"
        printf '\n'
    fi
    printf 'Report command:\n  %q --session-dir %q' \
        "$SCRIPT_DIR/build_report.sh" "$SESSION_DIR"
    for report in "${EXTRA_REPORTS[@]}"; do
        printf ' --splatting-json %q' "$report"
    done
    printf '\n\n'
    exit 0
fi

if (( PREVIEW_ONLY == 1 )); then
    render_university_previews
    printf '\n=== Build combined report ===\n'
    set +e
    build_combined_report
    rc=$?
    set -e
    REPORT_BUILT=1
    exit "$rc"
fi

write_manifest

DEXSHOP_RC=0
HLOD_RC=0
RELIGHTING_RC=0
STAGE_RC=0
run_stage() {
    local name="$1"
    shift
    printf '\n=== Stage %s ===\n' "$name"
    set +e
    "$@"
    local rc=$?
    set -e
    STAGE_RC=$rc
    printf 'Stage %s exit=%s\n' "$name" "$rc"
    return 0
}

if [[ "$STAGE" != "hlod" ]]; then
    run_stage dexshop3 "${DEXSHOP_CMD[@]}"
    DEXSHOP_RC=$STAGE_RC
fi
if [[ "$STAGE" != "dexshop3" ]]; then
    if (( PREVIEW_VIEWS == 1 )); then
        render_university_previews
    fi
    run_stage hlod "${HLOD_CMD[@]}"
    HLOD_RC=$STAGE_RC
fi

if [[ "$STAGE" != "hlod" && ! -f "$SESSION_DIR/dexshop3/comparison.json" ]]; then
    printf '\nERROR: Sheet 1 stopped before writing comparison.json (stage exit %s).\n' "$DEXSHOP_RC" >&2
    printf 'Stage 1 log: %s\n' "$SESSION_DIR/dexshop3/run.log" >&2
    sed -n '1,8p' "$SESSION_DIR/dexshop3/run.log" 2>/dev/null | sed 's/^/  /' >&2 || true
fi
if [[ "$STAGE" != "dexshop3" && ! -f "$SESSION_DIR/hlod/comparison.json" ]]; then
    printf '\nERROR: Sheet 2 stopped before writing comparison.json (stage exit %s).\n' "$HLOD_RC" >&2
    printf 'Stage 2 log: %s\n' "$SESSION_DIR/hlod/run.log" >&2
    sed -n '1,8p' "$SESSION_DIR/hlod/run.log" 2>/dev/null | sed 's/^/  /' >&2 || true
fi

if (( WITH_RELIGHTING == 1 )); then
    run_stage relighting "${RELIGHTING_CMD[@]}"
    RELIGHTING_RC=$STAGE_RC
    if [[ ! -f "$SESSION_DIR/relighting/comparison.json" ]]; then
        printf '\nERROR: Relighting stopped before writing comparison.json (exit %s).\n' "$RELIGHTING_RC" >&2
        RELIGHTING_RC=1
    fi
fi

printf '\n=== Build combined report ===\n'
set +e
build_combined_report
REPORT_RC=$?
set -e
REPORT_BUILT=1

EXIT_CODE=0
if [[ "$STAGE" != "hlod" && ! -f "$SESSION_DIR/dexshop3/comparison.json" ]]; then
    EXIT_CODE=1
fi
if [[ "$STAGE" != "dexshop3" && ! -f "$SESSION_DIR/hlod/comparison.json" ]]; then
    EXIT_CODE=1
fi
if (( REPORT_RC != 0 )); then
    EXIT_CODE=1
fi
if (( DEXSHOP_RC != 0 || HLOD_RC != 0 || RELIGHTING_RC != 0 )); then
    EXIT_CODE=1
fi

printf '\n=== Suite complete ===\n'
printf 'session : %s\n' "$SESSION_DIR"
printf 'report  : %s\n' "$SESSION_DIR/comparison.html"
printf 'stage 1 : exit %s\n' "$DEXSHOP_RC"
printf 'stage 2 : exit %s\n' "$HLOD_RC"
if (( WITH_RELIGHTING == 1 )); then printf 'relight : exit %s\n' "$RELIGHTING_RC"; fi
if (( EXIT_CODE != 0 )); then
    printf '\nSome cells or stages are incomplete. The combined report was built from whatever\n'
    printf 'saved JSON exists. Rebuild it without a GPU at any time with:\n  %s/build_report.sh --session-dir %s\n' \
        "$SCRIPT_DIR" "$SESSION_DIR"
fi
exit "$EXIT_CODE"
