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
# Rebuild the complete multi-scene HTML report from saved comparison JSON files.
#
# This script is CPU-only: it never imports a renderer, starts a GPU process or
# needs NVIDIA terms. Use it after an Isaac Sim core dump, a desktop restart or
# any interrupted run: the comparison runner writes its JSON after every cell,
# so the data saved before the crash can still be turned into the full report.
#
# Typical recovery after a crash:
#   ./build_report.sh --session-dir results/suite_20261029_153000
#
# The default discovery picks the newest suite_* under BENCH_OUTPUT_ROOT session directory.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/_paths.sh"

DEXSIM_PYTHON="${DEXSIM_PYTHON:-}"
if [[ -z "$DEXSIM_PYTHON" ]]; then
    DEXSIM_PYTHON="$(command -v python3 || true)"
fi

SESSION_DIR=""
DEXSHOP_JSON=""
HLOD_JSON=""
SPLATTING_REPORTS=()
RELIGHTING_JSON=""
OUTPUT=""
TITLE="DexSim 3DGS benchmark"
PREVIEW_ROOT=""
LIST_SESSIONS=0

usage() {
    cat <<'EOF'
Rebuild the complete multi-scene 3DGS HTML report from saved JSON data (no GPU usage).

Usage:
  ./build_report.sh                          # newest suite_* under BENCH_OUTPUT_ROOT session
  ./build_report.sh --session-dir DIR        # explicit suite session
  ./build_report.sh --list                   # list suite sessions
  ./build_report.sh --dexshop-json PATH --hlod-json PATH --output PATH
  ./build_report.sh --dexshop-json PATH --output PATH   # single flat sheet

A suite session contains:
  dexshop3/comparison.json    DexShop3 and all supplied variants
  hlod/comparison.json        University of Opole flat/HLOD
  relighting/comparison.json  Combined batch/HD Garden comparison
  comparison.html             Combined report written by this script

Missing stage JSON files are reported and the remaining sheet is still rendered.
This is intentional: after an Isaac Sim core dump the flat and HLOD data saved
before the crash remain usable.

Options:
  --session-dir DIR    Suite session directory containing the two stage folders.
  --dexshop-json PATH  Override Sheet 1 comparison JSON.
  --hlod-json PATH     Override University of Opole comparison JSON.
  --splatting-json N=P Add another named asset/variant JSON; repeatable.
  --relighting-json P  Direct-only relighting JSON (hybrid-raytracing, raytrace, IsaacSim).
                      Auto-detected at SESSION_DIR/relighting/comparison.json.
                      Missing data is shown as unmeasured in the relighting sheet.
  --output PATH        Combined HTML path (default SESSION_DIR/comparison.html).
  --title TEXT         Document title.
  --preview-root DIR   Directory with dexsim-flat/dexsim-hlod 32-view wall NPYs.
                       Auto-detected from SESSION_DIR/university-views.
  --list               List available suite_* sessions and exit.
  -h, --help           Show this help.

Environment:
  DEXSIM_PYTHON        Interpreter for the HTML builder (no dexsim import needed).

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
        --session-dir)
            [[ $# -ge 2 ]] || fail "--session-dir needs a value"
            SESSION_DIR="$2"
            shift
            ;;
        --dexshop-json)
            [[ $# -ge 2 ]] || fail "--dexshop-json needs a value"
            DEXSHOP_JSON="$2"
            shift
            ;;
        --hlod-json)
            [[ $# -ge 2 ]] || fail "--hlod-json needs a value"
            HLOD_JSON="$2"
            shift
            ;;
        --splatting-json)
            [[ $# -ge 2 ]] || fail "--splatting-json needs NAME=PATH"
            SPLATTING_REPORTS+=("$2")
            shift
            ;;
        --relighting-json)
            [[ $# -ge 2 ]] || fail "--relighting-json needs a value"
            RELIGHTING_JSON="$2"
            shift
            ;;
        --output)
            [[ $# -ge 2 ]] || fail "--output needs a value"
            OUTPUT="$2"
            shift
            ;;
        --title)
            [[ $# -ge 2 ]] || fail "--title needs a value"
            TITLE="$2"
            shift
            ;;
        --preview-root)
            [[ $# -ge 2 ]] || fail "--preview-root needs a value"
            PREVIEW_ROOT="$2"
            shift
            ;;
        --list)
            LIST_SESSIONS=1
            ;;
        *)
            fail "unknown option: $1 (see --help)"
            ;;
    esac
    shift
done

[[ -z "$SESSION_DIR" ]] || SESSION_DIR="$(realpath -m -- "$SESSION_DIR")"
[[ -z "$DEXSHOP_JSON" ]] || DEXSHOP_JSON="$(realpath -m -- "$DEXSHOP_JSON")"
[[ -z "$HLOD_JSON" ]] || HLOD_JSON="$(realpath -m -- "$HLOD_JSON")"
[[ -z "$RELIGHTING_JSON" ]] || RELIGHTING_JSON="$(realpath -m -- "$RELIGHTING_JSON")"
[[ -z "$OUTPUT" ]] || OUTPUT="$(realpath -m -- "$OUTPUT")"
[[ -z "$PREVIEW_ROOT" ]] || PREVIEW_ROOT="$(realpath -m -- "$PREVIEW_ROOT")"
[[ "$DEXSIM_PYTHON" != */* ]] || DEXSIM_PYTHON="$(realpath -ms -- "$DEXSIM_PYTHON")"

list_sessions() {
    local found=0
    printf 'Suite sessions under %s:\n' "$BENCH_OUTPUT_ROOT"
    while IFS= read -r dir; do
        [[ -n "$dir" ]] || continue
        found=1
        local dex="$dir/dexshop3/comparison.json"
        local hlod="$dir/hlod/comparison.json"
        local dex_state="missing"
        local hlod_state="missing"
        [[ -f "$dex" ]] && dex_state="ok"
        [[ -f "$hlod" ]] && hlod_state="ok"
        printf '  %s  dexshop3=%-7s hlod=%-7s  %s\n' \
            "$(basename "$dir")" "$dex_state" "$hlod_state" \
            "$(date -r "$dir" '+%Y-%m-%d %H:%M:%S' 2>/dev/null || true)"
    done < <(find "$BENCH_OUTPUT_ROOT" -maxdepth 1 -type d -name 'suite_*' -print 2>/dev/null | sort -r)
    (( found == 1 )) || printf '  (none — run ./run_suite.sh first)\n'
}

if (( LIST_SESSIONS == 1 )); then
    list_sessions
    exit 0
fi

if [[ -n "$SESSION_DIR" || ( -z "$DEXSHOP_JSON" && -z "$HLOD_JSON" && -z "$RELIGHTING_JSON" && ${#SPLATTING_REPORTS[@]} == 0 ) ]]; then
    if [[ -z "$SESSION_DIR" ]]; then
        SESSION_DIR="$(find "$BENCH_OUTPUT_ROOT" -maxdepth 1 -type d -name 'suite_*' -print 2>/dev/null | sort -r | head -1)"
        [[ -n "$SESSION_DIR" ]] || fail "no suite_* session under $BENCH_OUTPUT_ROOT found; pass --session-dir or the two --*-json paths"
    fi
    SESSION_DIR="$(cd "$SESSION_DIR" && pwd)"
    [[ -n "$DEXSHOP_JSON" ]] || DEXSHOP_JSON="$SESSION_DIR/dexshop3/comparison.json"
    [[ -n "$HLOD_JSON" ]] || HLOD_JSON="$SESSION_DIR/hlod/comparison.json"
    for report in "$SESSION_DIR"/splatting/*/comparison.json; do
        [[ -f "$report" ]] || continue
        name="$(basename "$(dirname "$report")")"
        [[ "$name" != "library" ]] || continue
        found=0
        for supplied in "${SPLATTING_REPORTS[@]}"; do
            [[ "${supplied%%=*}" != "$name" ]] || found=1
        done
        (( found == 1 )) || SPLATTING_REPORTS+=("$name=$report")
    done
    if [[ -z "$RELIGHTING_JSON" && -f "$SESSION_DIR/relighting/comparison.json" ]]; then
        RELIGHTING_JSON="$SESSION_DIR/relighting/comparison.json"
    fi
fi

if [[ -z "$OUTPUT" ]]; then
    if [[ -n "$SESSION_DIR" ]]; then
        OUTPUT="$SESSION_DIR/comparison.html"
    else
        STAGE_JSON="${DEXSHOP_JSON:-${HLOD_JSON:-$RELIGHTING_JSON}}"
        [[ -n "$STAGE_JSON" || ${#SPLATTING_REPORTS[@]} == 0 ]] || STAGE_JSON="${SPLATTING_REPORTS[0]#*=}"
        STAGE_DIR="$(cd "$(dirname "$STAGE_JSON")" && pwd)"
        if [[ "$(basename "$STAGE_DIR")" == "dexshop3" || "$(basename "$STAGE_DIR")" == "hlod" || "$(basename "$STAGE_DIR")" == "relighting" ]]; then
            OUTPUT="$(dirname "$STAGE_DIR")/comparison.html"
        else
            OUTPUT="$STAGE_DIR/comparison.html"
        fi
    fi
fi

HAVE_DEXSHOP=0
HAVE_HLOD=0
[[ -n "$DEXSHOP_JSON" && -f "$DEXSHOP_JSON" ]] && HAVE_DEXSHOP=1
[[ -n "$HLOD_JSON" && -f "$HLOD_JSON" ]] && HAVE_HLOD=1
if (( HAVE_DEXSHOP == 0 && HAVE_HLOD == 0 )) && [[ -z "$RELIGHTING_JSON" && ${#SPLATTING_REPORTS[@]} == 0 ]]; then
    fail "no comparison JSON found:
  dexshop3: ${DEXSHOP_JSON:-<not set>}
  hlod:     ${HLOD_JSON:-<not set>}
If the run died before any report was written, nothing can be recovered."
fi
if (( HAVE_DEXSHOP == 0 )); then
    [[ -z "$DEXSHOP_JSON" ]] || printf 'WARNING: DexShop3 JSON missing (%s); using available inputs.\n' "$DEXSHOP_JSON" >&2
    DEXSHOP_JSON=""
fi
if (( HAVE_HLOD == 0 )); then
    [[ -z "$HLOD_JSON" ]] || printf 'WARNING: HLOD JSON missing (%s); using available inputs.\n' "$HLOD_JSON" >&2
    HLOD_JSON=""
fi

mkdir -p "$(dirname "$OUTPUT")"

BUILD_ARGS=(--output "$OUTPUT" --title "$TITLE")
if [[ -z "$PREVIEW_ROOT" && -n "$SESSION_DIR" ]]; then
    PREVIEW_ROOT="$SESSION_DIR/university-views"
elif [[ -z "$PREVIEW_ROOT" && -n "$HLOD_JSON" ]]; then
    PREVIEW_ROOT="$(dirname "$(dirname "$HLOD_JSON")")/university-views"
fi
if [[ -n "$PREVIEW_ROOT" ]]; then
    BUILD_ARGS+=(--preview-root "$PREVIEW_ROOT")
fi
[[ -n "$DEXSHOP_JSON" ]] && BUILD_ARGS+=(--dexshop-json "$DEXSHOP_JSON")
[[ -n "$HLOD_JSON" ]] && BUILD_ARGS+=(--hlod-json "$HLOD_JSON")
[[ -n "$RELIGHTING_JSON" ]] && BUILD_ARGS+=(--relighting-json "$RELIGHTING_JSON")
for report in "${SPLATTING_REPORTS[@]}"; do
    BUILD_ARGS+=(--splatting-json "$report")
done

printf 'Building report from saved data (no GPU):\n'
printf '  sheet 1 (DexShop3): %s\n' "${DEXSHOP_JSON:-<missing>}"
printf '  sheet 2 (HLOD):     %s\n' "${HLOD_JSON:-<missing>}"
printf '  relighting:        %s\n' "${RELIGHTING_JSON:-<not measured>}"
if ! "$DEXSIM_PYTHON" -B -m "$EXPERIMENT_MODULE.build_two_sheet_report" "${BUILD_ARGS[@]}"; then
    fail "report builder failed; neither input was modified"
fi

printf '\nReport: %s\n' "$OUTPUT"
printf 'Rebuild again at any time with:\n  %s/build_report.sh --session-dir %s\n' \
    "$SCRIPT_DIR" "${SESSION_DIR:-<stage dirs>}"
