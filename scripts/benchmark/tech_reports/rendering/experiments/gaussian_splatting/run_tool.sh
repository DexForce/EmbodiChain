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
# Run benchmark utilities while keeping data and defaults outside Python sources.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_paths.sh"
DEXSIM_PYTHON="${DEXSIM_PYTHON:-}"
if [[ -z "$DEXSIM_PYTHON" ]]; then
    DEXSIM_PYTHON="$(command -v python3 || true)"
fi

usage() {
    cat <<'EOF'
Run a benchmark asset, camera or report utility.

Usage:
  ./run_tool.sh [--asset-root DIR] [--asset-manifest PATH] TOOL [TOOL_OPTIONS...]

Tools:
  assets       Download, list or verify pinned assets with optional local overrides.
  cameras      Prepare near/far cameras; defaults to cameras_viewports.json and BENCH_OUTPUT_ROOT/hlod.
  merge        Merge reports; pass report paths and --output-dir.
  html         Rebuild one report; pass its comparison JSON and optional --output.

Use TOOL --help for tool-specific options. User options override wrapper defaults.
DEXSIM_PYTHON selects the interpreter. BENCH_ASSET_ROOT and BENCH_ASSET_MANIFEST
override the asset defaults; BENCH_CAMERA_FILE overrides the cameras source.
Explicit relative paths are resolved from the directory where you invoke this script.
EOF
}

fail() {
    printf 'ERROR: %s\n' "$*" >&2
    exit 2
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        --asset-root)
            [[ $# -ge 2 && -n "$2" ]] || fail "--asset-root needs a value"
            BENCH_ASSET_ROOT="$2"
            shift 2
            ;;
        --asset-manifest)
            [[ $# -ge 2 && -n "$2" ]] || fail "--asset-manifest needs a value"
            BENCH_ASSET_MANIFEST="$2"
            shift 2
            ;;
        --)
            shift
            break
            ;;
        -*)
            fail "unknown global option: $1 (see --help)"
            ;;
        *)
            break
            ;;
    esac
done

[[ $# -gt 0 ]] || { usage; exit 2; }
TOOL="$1"
shift
BENCH_ASSET_ROOT="$(realpath -m -- "$BENCH_ASSET_ROOT")"
BENCH_ASSET_MANIFEST="$(realpath -m -- "$BENCH_ASSET_MANIFEST")"
DEFAULT_ARGS=()
case "$TOOL" in
    assets)
        MODULE="$ASSET_MODULE.download_assets"
        DEFAULT_ARGS=(--manifest "$BENCH_ASSET_MANIFEST" --asset-root "$BENCH_ASSET_ROOT")
        ;;
    cameras)
        MODULE="$ASSET_MODULE.prepare_benchmark_cameras"
        DEFAULT_ARGS=(--source "$(realpath -m -- "${BENCH_CAMERA_FILE:-$ASSET_CONFIG_DIR/cameras_viewports.json}")"
                      --output-dir "$BENCH_OUTPUT_ROOT/hlod")
        ;;
    merge)
        MODULE="$EXPERIMENT_MODULE.merge_gaussian_reports"
        ;;
    html)
        MODULE="$EXPERIMENT_MODULE.gaussian_compare_html"
        ;;
    *)
        fail "unknown tool: $TOOL (see --help)"
        ;;
esac

[[ -n "$DEXSIM_PYTHON" ]] || fail "Python not found; set DEXSIM_PYTHON"
exec "$DEXSIM_PYTHON" -B -m "$MODULE" "${DEFAULT_ARGS[@]}" "$@"
