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

"""Import BONES-SEED G1 CSVs in a fixed external selection order."""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import hashlib
import json
import io
import multiprocessing
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.csv as csv
import pyarrow.parquet as parquet
from scipy.spatial.transform import Rotation
import torch

from embodichain.compute.trajectory import resample_floating_trajectory
from ..archive import write_archive

__all__ = ["pack_bones"]


def _selection(catalog: dict[str, int], path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    entries = [s.strip() for s in lines if s.strip() and not s.startswith("#")]
    if not entries or len(entries) != len(set(entries)):
        raise ValueError("Expected a nonempty BONES-SEED selection without duplicates")
    if entries[0].isdecimal():
        names = sorted(catalog)
        digest = hashlib.sha256(("\n".join(names) + "\n").encode()).hexdigest()
        if f"# catalog-sha256 {digest}" not in lines:
            raise ValueError("BONES-SEED indices require a matching catalog-sha256")
        if any(not s.isdecimal() or int(s) >= len(names) for s in entries):
            raise ValueError("BONES-SEED index outside the catalog")
        entries = [names[int(s)] for s in entries]
    if len(set(entries)) != len(entries) or not set(entries) <= catalog.keys():
        raise ValueError("Unknown or duplicate BONES-SEED paths")
    return sorted(entries)


def _decode(
    payload: bytes, joints: tuple[str, ...], frames: int
) -> tuple[np.ndarray, np.ndarray]:
    data = csv.read_csv(
        io.BytesIO(payload), read_options=csv.ReadOptions(use_threads=False)
    )
    fields = [
        "Frame",
        *("root_translate" + a for a in "XYZ"),
        *("root_rotate" + a for a in "XYZ"),
        *(j + "_dof" for j in joints),
    ]
    if sorted(data.column_names) != sorted(fields) or data.num_rows != frames:
        raise ValueError("Unexpected BONES-SEED columns or frame count")
    values = np.column_stack([data[name].to_numpy() for name in fields])
    if not np.array_equal(values[:, 0], np.arange(frames)):
        raise ValueError("Nonconsecutive BONES-SEED frames")
    quat = Rotation.from_euler("xyz", values[:, 4:7], degrees=True).as_quat()
    pose = np.column_stack((values[:, 1:4] / 100, quat, np.deg2rad(values[:, 7:])))
    pos, vel = resample_floating_trajectory(
        torch.as_tensor(pose, dtype=torch.float32), 120, 50
    )
    return pos.numpy(), vel.numpy()


def pack_bones(
    root: Path, selection: Path, joints: tuple[str, ...], output: Path, workers: int
) -> None:
    """Stream selected clips into disk-backed arrays, independent of tar order."""
    if output.exists():
        raise FileExistsError(output)
    table = parquet.read_table(
        root / "metadata/seed_metadata_v004.parquet",
        columns=["move_g1_path", "move_duration_frames"],
    )
    catalog = dict(
        zip(
            table["move_g1_path"].to_pylist(),
            table["move_duration_frames"].to_pylist(),
            strict=True,
        )
    )
    if len(catalog) != table.num_rows:
        raise ValueError("Duplicate BONES-SEED catalog entries")
    paths = _selection(catalog, selection)
    names = [Path(p).stem for p in paths]
    if len(names) != len(set(names)):
        raise ValueError("Ambiguous BONES-SEED clip names")
    lengths = np.array([(catalog[p] - 1) * 50 // 120 + 1 for p in paths])
    starts = lengths.cumsum() - lengths
    wanted = {p: i for i, p in enumerate(paths)}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as directory:
        tmp = Path(directory)
        size = int(lengths.sum())
        pos = np.memmap(
            tmp / "pos", mode="w+", dtype=np.float32, shape=(size, 7 + len(joints))
        )
        vel = np.memmap(
            tmp / "vel", mode="w+", dtype=np.float32, shape=(size, 6 + len(joints))
        )
        pending = {}

        def collect() -> None:
            for job in wait(pending, return_when=FIRST_COMPLETED).done:
                i = pending.pop(job)
                span = slice(starts[i], starts[i] + lengths[i])
                pos[span], vel[span] = job.result()

        with (
            ProcessPoolExecutor(
                workers,
                mp_context=multiprocessing.get_context("spawn"),
                initializer=torch.set_num_threads,
                initargs=(1,),
            ) as pool,
            tarfile.open(root / "g1.tar.gz", "r|gz", bufsize=1 << 20) as archive,
        ):
            for member in archive:
                path = member.name.removeprefix("./")
                if path not in wanted:
                    continue
                if not member.isfile():
                    raise ValueError(f"Expected regular CSV file: {path}")
                data = archive.extractfile(member).read()
                pending[pool.submit(_decode, data, joints, catalog[path])] = wanted.pop(
                    path
                )
                if len(pending) >= workers * 3:
                    collect()
            while pending:
                collect()
        if wanted:
            raise ValueError(f"Missing {len(wanted)} selected BONES-SEED clips")
        stage = tmp / "source"
        stage.mkdir()
        write_archive(stage / "motion.npz", pos, vel, lengths, names, joints)
        # v004 mirror pairs share a recording even when only one side is selected.
        groups = {name: name.removesuffix("_M") for name in names}
        (stage / "groups.json").write_text(
            json.dumps(groups, ensure_ascii=False), encoding="utf-8"
        )
        stage.rename(output)
