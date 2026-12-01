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

"""Record complete rank-one grid pages with reusable page and case provenance."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from copy import copy
import json
import multiprocessing
from pathlib import Path
import shutil
import subprocess
from tempfile import mkdtemp
from uuid import uuid4

from filelock import FileLock, Timeout

from ._grid import _grid_cell, _grid_order, _run_page
from ._grid_video import FPS, TILE_SIZE, concatenate_grid_videos, grid_video_info
from .cli import _case_trials, _save

__all__ = []

_VIDEO_PROTOCOL = 1


def _cell_result(job, index: int, side: int, case: dict | None) -> dict:
    """Associate one physical cell with its first candidate and observation."""
    spec, algorithm, _ = job
    row, column = divmod(index, side)
    cell = {k: spec[k] for k in ("category", "object", "gripper", "placement", "seed")}
    cell.update(
        index=index,
        row=row,
        column=column,
        algorithm=algorithm,
        case_id=None,
        candidate=None,
        trial=None,
        status="page_error",
    )
    if case is None:
        return cell
    if "error" in case:
        cell.update(status="incomplete", error=case["error"])
        return cell
    cell["case_id"] = case["trial_id_prefix"]
    if case["poses"]:
        cell["candidate"] = dict(
            case["candidate_metadata"][0], T_object_tcp=case["poses"][0]
        )
    if case["trials"]:
        cell["trial"] = case["trials"][0]
    if not case.get("finished"):
        cell["status"] = "incomplete"
    elif cell["candidate"] is None:
        cell["status"] = "no_candidate"
    else:
        cell["status"] = "observed"
    return cell


def _counts(cells: list[dict]) -> dict[str, int]:
    """Count physical outcomes separately from missing observations and abstentions."""
    trials = [c["trial"] for c in cells if c["trial"] is not None]
    return dict(
        physical_trials=len(trials),
        observed_cases=sum(c["status"] == "observed" for c in cells),
        successful_grasps=sum(t["status"] == "ok" and t["success"] for t in trials),
        failed_grasps=sum(t["status"] == "ok" and not t["success"] for t in trials),
        no_candidate_cases=sum(c["status"] == "no_candidate" for c in cells),
        missing_cases=sum(c["status"] in {"page_error", "incomplete"} for c in cells),
    )


def _reusable_page(
    folder: Path, jobs: list, root: Path, args: argparse.Namespace
) -> dict | None:
    """Check the saved clip and ask the benchmark to resolve every current case ID."""
    try:
        page = json.loads((folder / "page.json").read_text())
        if (
            not page["complete"]
            or page["protocol"] != _VIDEO_PROTOCOL
            or len(jobs) != len(page["cells"])
        ):
            return None
        attempt = folder / page["attempt"]
        if page["video"] and grid_video_info(args.output / page["video"]) != (
            args.grid_side * TILE_SIZE,
            page["frames"],
        ):
            return None
        for i, (job, saved) in enumerate(zip(jobs, page["cells"], strict=True)):
            work = _case_trials(*job, root, attempt, args, cell=_grid_cell(i, args))
            try:
                next(work)
            except StopIteration as done:
                if (
                    not done.value["finished"]
                    or _cell_result(job, i, args.grid_side, done.value) != saved
                ):
                    return None
            else:
                # No finished checkpoint for this input/hand/placement/layout.
                return None
            finally:
                work.close()
        if bool(page["video"]) != any(c["trial"] is not None for c in page["cells"]):
            return None
        return page
    except (OSError, KeyError, IndexError, TypeError, ValueError):
        # An interrupted journal, missing clip, or invalid checkpoint needs a fresh page.
        return None


def _execute(jobs, root, args, clip):
    """Keep a native crash contained in the worker owning this scene."""
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        return pool.submit(_run_page, list(enumerate(jobs)), root, args, clip).result()


def _record_page(
    index: int, jobs: list, root: Path, args: argparse.Namespace, folder: Path
) -> dict:
    """Make a fresh simultaneous recording, retaining failed-page diagnostics."""
    folder.mkdir(parents=True, exist_ok=True)
    if args.resume:
        prior = _reusable_page(folder, jobs, root, args)
        if prior is not None:
            print(f"Reusing recorded grid page {index}", flush=True)
            return prior
    worker = copy(args)
    worker.output = Path(mkdtemp(prefix="attempt-", dir=folder))
    # Resuming isolated cases would leave their cells missing from the recording.
    worker.resume = False
    worker.headless = True
    clip = worker.output / "rank-1.mp4"
    error = None
    frames = 0
    cases = {}
    video = None
    print(f"Recording grid page {index}: {len(jobs)} cells", flush=True)
    try:
        cases = dict(
            zip(range(len(jobs)), _execute(jobs, root, worker, clip), strict=True)
        )
        if any(c["trials"] for c in cases.values()):
            size, frames = grid_video_info(clip)
            if size != args.grid_side * TILE_SIZE:
                raise ValueError(f"Unexpected grid clip size {size}")
            video = str(clip.relative_to(args.output))
        if not all(c["finished"] for c in cases.values()):
            error = "Incomplete physical observations"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        frames = 0
        # _case_trials publishes atomic candidate and trial checkpoints. They
        # still identify any individual results that preceded a worker crash.
        for path in worker.output.glob("*.json"):
            case = json.loads(path.read_text())
            cases[case["protocol"]["grid"]["index"]] = case
    if error is not None:
        print(f"Grid recording page {index}: {error}", flush=True)
    page = dict(
        page=index,
        protocol=_VIDEO_PROTOCOL,
        attempt=worker.output.name,
        complete=error is None,
        error=error,
        video=video,
        frames=frames,
        cells=[
            _cell_result(job, i, args.grid_side, cases.get(i))
            for i, job in enumerate(jobs)
        ],
    )
    page.update(_counts(page["cells"]))
    # The page pointer follows the latest attempt. Keep each previous mapping
    # beside its own clip, even when a less successful retry replaces the pointer.
    prior = folder / "page.json"
    if prior.is_file():
        try:
            previous = folder / json.loads(prior.read_text())["attempt"] / "page.json"
        except (KeyError, TypeError, ValueError):
            pass
        else:
            if previous.is_file():
                page["previous_attempt_manifest"] = str(
                    previous.relative_to(args.output)
                )
    _save(worker.output / "page.json", page)
    _save(folder / "page.json", page)
    return page


@contextmanager
def recording_output_lock(output: Path) -> Iterator[None]:
    """Exclusively own all recording artifacts, including the input inventory."""
    folder = output / "recording"
    folder.mkdir(parents=True, exist_ok=True)
    lock = FileLock(folder / "writer.lock")
    try:
        guard = lock.acquire(timeout=0)
    except Timeout as exc:
        raise RuntimeError(f"Another grid recorder is using {output}") from exc
    with guard:
        yield


def run_recorded_grid(jobs: list, root: Path, args: argparse.Namespace) -> dict:
    """Run selected intact grid pages and assemble their first-rank recordings.

    Successful observations include ordinary physical grasp failures. A page with
    unobserved trials or a native failure remains eligible for a whole-page retry.
    A page with no candidates contributes no movie frames.
    """
    for command in ("ffmpeg", "ffprobe"):
        if shutil.which(command) is None:
            raise RuntimeError(f"Grid video recording requires {command} on PATH")
    ordered = _grid_order(jobs)
    pages = [
        ordered[start : start + args.grid]
        for start in range(0, len(ordered), args.grid)
    ][: args.grid_pages]
    args = copy(args)
    args.output = args.output.resolve()
    output = args.output
    recording = output / "recording"
    recording.mkdir(parents=True, exist_ok=True)
    report = dict(
        protocol=_VIDEO_PROTOCOL,
        complete=False,
        dataset_cases=len(jobs),
        selected_cases=sum(map(len, pages)),
        grid=dict(
            capacity=args.grid,
            rows=args.grid_side,
            columns=args.grid_side,
            spacing_m=args.grid_spacing,
        ),
        fps=FPS,
        tile_size=TILE_SIZE,
        candidate_rank=1,
        pages=[],
        frames=0,
        video=None,
    )
    for index, page in enumerate(pages, 1):
        result = _record_page(index, page, root, args, recording / f"page-{index:04d}")
        report["pages"].append(result)
    records = report["pages"]
    cells = [cell for record in records for cell in record["cells"]]
    clips = [output / p["video"] for p in records if p["video"]]
    failed = [p["page"] for p in records if not p["complete"]]
    report.update(failed_pages=failed, **_counts(cells))
    if clips:
        try:
            concatenate_grid_videos(clips, output / "mosaic.mp4")
        except (
            OSError,
            RuntimeError,
            ValueError,
            subprocess.SubprocessError,
        ) as exc:
            report["error"] = f"Could not assemble the recording: {exc}"
            _save(output / "recording.json", report)
            return report
        report["video"] = "mosaic.mp4"
        report["frames"] = sum(p["frames"] for p in records if p["video"])
    elif (output / "recording.json").is_file() and (output / "mosaic.mp4").is_file():
        # Keep the last published film when this run produces no frames.
        # Only move footage owned by the previous recording manifest.
        old = json.loads((output / "recording.json").read_text())
        if old.get("video") == "mosaic.mp4":
            backup = recording / f"previous-mosaic-{uuid4().hex}.mp4"
            (output / "mosaic.mp4").replace(backup)
            report["previous_video"] = str(backup.relative_to(output))
    report["complete"] = not failed
    _save(output / "recording.json", report)
    return report
