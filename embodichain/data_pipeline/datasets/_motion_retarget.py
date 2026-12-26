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

"""Run a robot's existing library converter on whole-clip batches."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

__all__: list[str] = []


def retarget_batches(
    source: Path, output: Path, convert: Callable[[Path, Path], Path], frame_budget: int
) -> Path:
    """Bound conversion scratch space while keeping source order and raw poses."""
    if output.exists():
        raise FileExistsError(output)
    if frame_budget < 1:
        raise ValueError("A retarget batch needs a positive frame budget")
    source = source.resolve()
    path = source / "motion.npz"
    with np.load(path, allow_pickle=False) as archive:
        meta = {
            key: archive[key]
            for key in ("names", "lengths", "joint_names", "fps", "quaternion_order")
        }
        names, lengths = meta["names"], meta["lengths"]
        ends = lengths.cumsum()
        if (
            len(names) == 0
            or len(set(names)) != len(names)
            or len(names) != len(lengths)
            or np.any(lengths < 2)
            or not np.array_equal(archive["starts"], ends - lengths)
        ):
            raise ValueError("Invalid source motion boundaries")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        tmp = Path(directory)
        # np.load on a zip member materializes the entire array, even for a slice.
        with ZipFile(path) as archive:
            for key in ("qpos", "qvel"):
                with (
                    archive.open(key + ".npy") as stream,
                    (tmp / key).open("wb") as dest,
                ):
                    shutil.copyfileobj(stream, dest, length=1 << 20)
        arrays = {k: np.load(tmp / k, mmap_mode="r") for k in ("qpos", "qvel")}
        if any(len(a) != ends[-1] for a in arrays.values()):
            raise ValueError("Source frame count differs from clip lengths")
        start = 0
        states = {}
        while start < len(names):
            lo = int(ends[start] - lengths[start])
            stop = max(
                start + 1, int(ends.searchsorted(lo + frame_budget, side="right"))
            )
            span = slice(lo, int(ends[stop - 1]))
            clips = slice(start, stop)
            with TemporaryDirectory(dir=tmp) as work:
                batch = Path(work)
                (batch / "robot").symlink_to(source / "robot", target_is_directory=True)
                np.savez(
                    batch / "motion.npz",
                    **dict(
                        meta,
                        names=names[clips],
                        lengths=lengths[clips],
                        starts=ends[clips] - lengths[clips] - lo,
                    ),
                    **{k: v[span] for k, v in arrays.items()},
                )
                with np.load(
                    convert(batch, batch / "converted"), allow_pickle=False
                ) as converted:
                    if not states:
                        joints = converted["joint_names"]
                        for key, offset in (("qpos", 7), ("qvel", 6)):
                            states[key] = np.memmap(
                                tmp / (key + ".out"),
                                mode="w+",
                                dtype=np.float32,
                                shape=(int(ends[-1]), len(joints) + offset),
                            )
                    for key, expected in (
                        ("names", names[clips]),
                        ("lengths", lengths[clips]),
                        ("starts", ends[clips] - lengths[clips] - lo),
                        ("joint_names", joints),
                        ("fps", meta["fps"]),
                        ("quaternion_order", meta["quaternion_order"]),
                    ):
                        if not np.array_equal(converted[key], expected):
                            raise ValueError(
                                f"Retargeting changed {key} at clip {start}"
                            )
                    for key, a in states.items():
                        block = converted[key]
                        if block.shape != a[span].shape:
                            raise ValueError(f"Invalid converted {key} shape")
                        a[span] = block
            start = stop
        stage = tmp / "library"
        stage.mkdir()
        np.savez(
            stage / "motion.npz",
            **dict(meta, joint_names=joints, starts=ends - lengths),
            **states,
        )
        if (source / "groups.json").is_file():
            shutil.copyfile(source / "groups.json", stage / "groups.json")
        stage.rename(output)
    return output / "motion.npz"
