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

# Resolve checkout paths without changing the caller's working directory.
TECH_REPORT_DIR="$(cd -- "$SCRIPT_DIR/../../.." && pwd)"
CHECKOUT_DIR="$(cd -- "$TECH_REPORT_DIR/../../.." && pwd)"
ASSET_CONFIG_DIR="$TECH_REPORT_DIR/assets/rendering/gaussian_splatting"
EXPERIMENT_MODULE=scripts.benchmark.tech_reports.rendering.experiments.gaussian_splatting
PLATFORMS_MODULE=scripts.benchmark.tech_reports.rendering.platforms.gaussian_splatting
ASSET_MODULE=scripts.benchmark.tech_reports.assets.rendering.gaussian_splatting
export PYTHONPATH="$CHECKOUT_DIR${PYTHONPATH:+:$PYTHONPATH}"

BENCH_OUTPUT_ROOT="${BENCH_OUTPUT_ROOT:-$CHECKOUT_DIR/outputs/benchmarks/3dgs}"
BENCH_3DGS_CACHE_DIR="${BENCH_3DGS_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/embodichain/report-assets/3dgs}"
BENCH_ASSET_ROOT="${BENCH_ASSET_ROOT:-$BENCH_3DGS_CACHE_DIR/inputs}"
BENCH_ASSET_MANIFEST="${BENCH_ASSET_MANIFEST:-$ASSET_CONFIG_DIR/assets_manifest.json}"

bench_resolve_inputs() {
    local relighting_ply="$1"
    shift
    local options=()
    if [[ -n "$relighting_ply" ]]; then
        options+=(--relighting-ply "$relighting_ply")
    fi
    "$DEXSIM_PYTHON" -B -m "$ASSET_MODULE.download_assets" \
        --manifest "$BENCH_ASSET_MANIFEST" --asset-root "$BENCH_ASSET_ROOT" \
        "${options[@]}" --ensure-inputs "$@" --print-paths
}
