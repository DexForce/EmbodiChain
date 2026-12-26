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

"""Stream one selection through a single calibrated converter, then publish atomically."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET
from zipfile import ZipFile

import numpy as np

from embodichain.data_pipeline.datasets._motion_corpus import (
    read_manifest,
    verify_split,
)
from embodichain.data_pipeline.datasets.motion import _motion_columns, _motion_digest
from ._converter import Converter, FittedClip
from ._rig import RetargetRig

__all__ = ["retarget"]


def _fingerprint(profile: RetargetRig | Path) -> str:
    if isinstance(profile, Path):
        return hashlib.sha256(profile.read_bytes()).hexdigest()
    data = asdict(profile)
    path = data.pop("asset")
    h = hashlib.sha256(json.dumps(data, sort_keys=True).encode())
    h.update(path.read_bytes())
    for mesh in ET.parse(path).iterfind("link/collision/geometry/mesh"):
        h.update((path.parent / mesh.attrib["filename"]).read_bytes())
    return h.hexdigest()


def _digest(
    pos: np.ndarray,
    vel: np.ndarray,
    names: list[str],
    lengths: list[int],
    joints: tuple[str, ...],
) -> str:
    return _motion_digest(
        _motion_columns(pos, vel, pos[:, 3:7]), names, joints, lengths, 50
    )


def _clips(
    root: Path, profile: RetargetRig | Path, work: Path, split: dict | None
) -> Iterator[tuple[str, np.ndarray | Path]]:
    if isinstance(profile, Path):
        files = sorted(root.glob("*.bvh")) if root.is_dir() else [root]
        if not files or any(f.suffix.lower() != ".bvh" for f in files):
            raise ValueError("Expected BVH file or directory")
        for path in files:
            yield path.stem, path
        return
    archive = root / "motion.npz"
    with np.load(archive, allow_pickle=False) as src:
        raw_names = src["names"]
        if raw_names.ndim != 1:
            raise ValueError("Expected a flat list of clip names")
        names = raw_names.astype(str).tolist()
        lengths = src["lengths"]
        ends = lengths.cumsum()
        if (
            not names
            or len(set(names)) != len(names)
            or lengths.shape != (len(names),)
            or lengths.dtype.kind not in "iu"
            or (lengths < 2).any()
            or not np.array_equal(src["starts"], ends - lengths)
        ):
            raise ValueError("Invalid source clip boundaries")
        if (
            tuple(src["joint_names"]) != profile.joints
            or str(src["quaternion_order"]) != "xyzw"
            or float(src["fps"]) != 50
        ):
            raise ValueError("Source must match the robot joint order at 50 Hz in XYZW")
    # NPZ members cannot be memory-mapped until decompressed.
    arrays = []
    with ZipFile(archive) as z:
        for key, size in (("qpos", 7), ("qvel", 6)):
            with z.open(key + ".npy") as stream, (work / key).open("wb") as out:
                shutil.copyfileobj(stream, out, length=1 << 20)
            a = np.load(work / key, mmap_mode="r", allow_pickle=False)
            if (
                a.dtype != np.float32
                or a.shape != (ends[-1], size + len(profile.joints))
                or any(
                    not np.isfinite(a[i : i + 65536]).all()
                    for i in range(0, len(a), 65536)
                )
            ):
                raise ValueError(f"Invalid source {key}")
            arrays.append(a)
    pos, vel = arrays
    if split is not None:
        verify_split(
            split,
            _digest(pos, vel, names, lengths.tolist(), profile.joints),
            tuple(names),
        )
    for i, (name, stop, n) in enumerate(zip(names, ends, lengths, strict=True)):
        x = pos[stop - n : stop]
        if split is not None:
            row = split["clips"][i]
            if n != row["frames"]:
                raise ValueError(f"Source manifest drift at {name}")
        yield name, x


def _cached(
    item: np.ndarray | Path, converter: Converter, cache: Path | None, key: str
) -> FittedClip:
    if cache is None:
        return converter.clip(item)
    path = cache / f"{key}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            return FittedClip(
                data["qpos"],
                data["qvel"],
                json.loads(str(data["quality"])),
                data["corrections"],
            )
    result = converter.clip(item)
    with TemporaryDirectory(dir=cache) as tmp:
        stage = Path(tmp) / "clip.npz"
        np.savez(
            stage,
            qpos=result.poses,
            qvel=result.velocities,
            quality=json.dumps(result.quality, allow_nan=False),
            corrections=result.corrections,
        )
        stage.replace(path)
    return result


def _convert_split(
    root: Path,
    dest: Path,
    work: Path,
    profile: RetargetRig | Path,
    converter: Converter,
    identity: str,
    split: dict | None,
    cache: Path | None,
    progress: Callable[[str], None] | None,
) -> None:
    names, lengths, quality = [], [], {}
    joints = converter.target.rig.joints
    dest.mkdir()
    with (
        (work / "pos").open("wb") as positions,
        (work / "vel").open("wb") as velocities,
        (work / "corrections").open("wb") as diagnostics,
    ):
        for name, item in _clips(root, profile, work, split):
            source_hash = hashlib.sha256(
                item.read_bytes()
                if isinstance(item, Path)
                else np.ascontiguousarray(item)
            ).hexdigest()
            key = hashlib.sha256((identity + source_hash).encode()).hexdigest()
            try:
                p, v, metrics, corrections = _cached(item, converter, cache, key)
            except (ValueError, RuntimeError) as exc:
                raise ValueError(f"Failed retargeting {name}: {exc}") from exc
            if (
                p.shape != (len(p), len(joints) + 7)
                or v.shape != (len(p), len(joints) + 6)
                or corrections.shape != (len(p), 2)
                or len(p) < 2
                or any(
                    a.dtype != np.float32 or not np.isfinite(a).all()
                    for a in (p, v, corrections)
                )
                or (not isinstance(item, Path) and len(item) != len(p))
            ):
                raise ValueError(f"Invalid conversion result for {name}")
            quality[name] = dict(metrics, source_sha256=source_hash)
            corrections.tofile(diagnostics)
            p.tofile(positions)
            v.tofile(velocities)
            if split is not None:
                split["clips"][len(names)]["pose_sha256"] = hashlib.sha256(
                    p
                ).hexdigest()
            names.append(name)
            lengths.append(len(p))
            if progress:
                progress(f"[{len(names)}] {name} ({len(p)} frames)")
    total = sum(lengths)
    pos = np.memmap(work / "pos", mode="r", dtype="f4", shape=(total, len(joints) + 7))
    vel = np.memmap(work / "vel", mode="r", dtype="f4", shape=(total, len(joints) + 6))
    digest = _digest(pos, vel, names, lengths, joints)
    if split is not None:
        split["source_digest"] = split["content_digest"]
        split["content_digest"] = digest
    np.savez(
        dest / "motion.npz",
        qpos=pos,
        qvel=vel,
        names=names,
        lengths=lengths,
        starts=np.cumsum(lengths) - lengths,
        joint_names=joints,
        quaternion_order="xyzw",
        fps=50.0,
    )
    trace = np.memmap(work / "corrections", mode="r", dtype="f4", shape=(len(pos), 2))
    np.savez_compressed(
        dest / "corrections.npz",
        content_digest=digest,
        floor_lift_m=trace[:, 0],
        max_joint_correction_rad=trace[:, 1],
    )
    (dest / "quality.json").write_text(
        json.dumps(
            dict(content_digest=digest, clips=quality), allow_nan=False, indent=2
        )
    )
    if (root / "groups.json").is_file():
        groups = json.loads((root / "groups.json").read_text())
        if set(groups) != set(names):
            raise ValueError("Recording groups must match the source clips")
        shutil.copyfile(root / "groups.json", dest / "groups.json")


def retarget(
    source: Path,
    output: Path,
    *,
    source_profile: RetargetRig | Path,
    target_profile: RetargetRig,
    device: str = "cuda:0",
    batch_frames: int = 1024,
    cache: Path | None = None,
    progress: Callable[[str], None] | None = None,
) -> Path:
    """Retarget a complete selected corpus, a raw motion library or BVH clips.

    Args:
        source: Directory containing a corpus manifest or motion.npz, or BVH file/directory.
        output: New directory published only after every clip passes.
        source_profile: Calibrated robot rig or human BVH mapping YAML path.
        target_profile: Destination rig in the training joint order.
        device: Newton IK and FK device.
        batch_frames: Maximum simultaneous IK frames. Filtering uses whole clips.
        cache: Optional reusable directory for validated per-clip conversions.
        progress: Optional progress callback.

    Returns:
        The published directory. Corpus inputs retain their split and recording IDs.
    """
    if output.exists():
        raise FileExistsError(output)
    if output.resolve().is_relative_to(source.resolve()) or (
        cache and cache.resolve().is_relative_to(output.resolve())
    ):
        raise ValueError("Keep output outside the source and cache outside the output")
    plan = (
        read_manifest(source)
        if isinstance(source_profile, RetargetRig)
        and (source / "manifest.json").is_file()
        else None
    )
    converter = Converter(source_profile, target_profile, device, batch_frames)
    meta = dict(
        version=6,
        source=_fingerprint(source_profile),
        target=_fingerprint(target_profile),
        device=str(converter.device),
        batch_frames=batch_frames,
    )
    identity = json.dumps(meta, sort_keys=True)
    if cache:
        cache.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        stage = Path(scratch) / "result"
        if plan:
            stage.mkdir()
        for split in plan["sources"] if plan else ("",):
            with TemporaryDirectory(dir=scratch) as work:
                _convert_split(
                    source / split,
                    stage / split,
                    Path(work),
                    source_profile,
                    converter,
                    identity,
                    plan[split] if plan else None,
                    cache,
                    progress,
                )
        if plan:
            plan["retargeting"] = meta
            (stage / "manifest.json").write_text(
                json.dumps(plan, indent=2, ensure_ascii=False)
            )
            read_manifest(stage)
        else:
            (stage / "retargeting.json").write_text(identity)
        for name in ("SOURCES.md", "preparation.json"):
            if (source / name).is_file():
                shutil.copyfile(source / name, stage / name)
        if (source / "sources/retargeting").is_dir():
            shutil.copytree(
                source / "sources/retargeting", stage / "sources/retargeting"
            )
        stage.rename(output)
    return output
