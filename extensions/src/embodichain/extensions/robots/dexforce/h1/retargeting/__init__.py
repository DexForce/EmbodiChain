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

"""Offline retargeting of prepared Unitree G1 motion libraries to DexForce H1."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from functools import partial
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
import xml.etree.ElementTree as ET

import numpy as np

from ._archive import differentiate, load_clips, save_library, signed_turn_windows
from .._tracking import JOINT_V
from ._model import MAX_JOINT_SPEED, build_model

if TYPE_CHECKING:
    import mujoco as mj

__all__ = ["retarget_g1_library", "signed_turn_windows"]


def _convert(
    clip: tuple[str, np.ndarray],
    *,
    model: mj.MjModel,
    g1: ET.Element,
    names: tuple[str, ...],
) -> tuple[np.ndarray, dict[str, float]]:
    """Isolate per-clip pose fitting, collision scratch space and derivatives."""
    from ._kinematics import transfer
    from ._projection import Projector
    from ._trajectory import refine

    name, qpos = clip
    try:
        solver = Projector(model)
        goals = transfer(g1, qpos, names, solver.bounds, solver.pads)
        poses, metrics = refine(goals, solver)
        states = differentiate(poses)
        if (
            not np.isfinite(states).all()
            or abs(states[:, JOINT_V]).max() > MAX_JOINT_SPEED
        ):
            raise ValueError("Invalid H1 state or excessive joint velocity")
    except (ValueError, KeyError, np.linalg.LinAlgError) as exc:
        raise ValueError(f"Failed to retarget {name}: {exc}") from exc
    return states, metrics


def retarget_g1_library(
    source: str | Path,
    output: str | Path,
    *,
    clips: Sequence[str] | None = None,
    h1_urdf: str | Path | None = None,
    workers: int = 4,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Convert a prepared 50 Hz Unitree G1 library into H1 motion references.

    DexUni compiles one floating H1 with spherical soles. CPU workers fit and
    validate each clip independently. The output directory is published only
    after every selected clip passes the geometric checks and archive round trip.

    Args:
        source: Directory from ``prepare_lafan1.py`` with the G1 archive and URDF.
        output: New or empty destination directory.
        clips: Unique clip names, or all clips when omitted. Source order is kept.
        h1_urdf: Optional prepared H1 URDF beside its GLB directory.
        workers: Maximum CPU processes. Use one for in-process conversion.
            Guard a multiprocessing caller with ``if __name__ == "__main__"``.
        progress: Optional callback for clip progress and the final summary.

    Returns:
        Absolute path to the published ``motion.npz``.

    Raises:
        ValueError: Invalid input, incompatible model or no feasible trajectory.
    """
    from embodichain.extensions.robots.locomotion_profiles import (
        load_locomotion_robot_profile,
    )

    source = Path(source).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if workers < 1:
        raise ValueError("workers must be positive")
    if output.is_relative_to(source / "sources"):
        raise ValueError("Choose an output outside the G1 source notices")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError(f"Output must be empty: {output}")
    names = tuple(load_locomotion_robot_profile("UnitreeG1")["robot"]["joint_names"])
    try:
        selected = load_clips(source / "motion.npz", names, clips)
        g1 = ET.parse(source / "robot/g1_29dof_rev_1_0.urdf").getroot()
    except (KeyError, ValueError, OSError, ET.ParseError) as exc:
        raise ValueError(f"Invalid prepared G1 archive: {exc}") from exc

    model, joints = build_model(Path(h1_urdf) if h1_urdf is not None else None)
    convert = partial(_convert, model=model, g1=g1, names=names)
    states = {}
    quality = {}
    workers = min(workers, len(selected))
    executor = (
        ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        )
        if workers > 1
        else nullcontext()
    )
    with executor as pool:
        results = (
            map(convert, selected.items())
            if pool is None
            else pool.map(convert, selected.items())
        )
        for name, (x, stats) in zip(selected, results, strict=True):
            states[name] = x
            quality[name] = stats
            if progress is not None:
                progress(
                    f"[{len(states)}/{len(selected)}] {name} profile={stats['profile']} "
                    f"penetration={stats['penetration_m']*1000:.4f} mm"
                )

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch) / "library"
        stage.mkdir()
        summary = save_library(stage, source, states, quality, joints)
        stage.rename(output)
    if progress is not None:
        progress(summary)
    return output / "motion.npz"
