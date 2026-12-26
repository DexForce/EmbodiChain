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

"""Build split, robot-aligned reference libraries from named motion sources."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import torch

from embodichain.compute.trajectory.floating import resample_floating_trajectory
from ._motion_diversity import diverse_clips
from .motion import MotionLibrary

__all__: list[str] = []


def _benchmark_files(root: Path, joints: tuple[str, ...]) -> tuple[list[Path], float]:
    """Read any4hdmi references in the benchmark's published order."""
    info = json.loads((root / "manifest.json").read_text())
    root_fields = [
        "root_tx",
        "root_ty",
        "root_tz",
        "root_qw",
        "root_qx",
        "root_qy",
        "root_qz",
    ]
    if info["qpos_names"] != root_fields + list(joints):
        raise ValueError("Benchmark root or joint order differs from the profile")
    names = (root / "motion-list.txt").read_text().splitlines()
    if len(names) != info["num_motions"] or info["timestep"] <= 0:
        raise ValueError("Invalid benchmark motion count or timestep")
    checksums = root / "checksums.json"
    if checksums.exists():
        expected = json.loads(checksums.read_text())
        if not set(names) <= expected.keys():
            raise ValueError("Missing benchmark motion checksum")
        for name, digest in expected.items():
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"Benchmark checksum mismatch: {name}")
    return [root / name for name in names], 1.0 / info["timestep"]


def pack_party(
    source: list[Path] | Path,
    joints: tuple[str, ...],
    output: Path,
    *,
    qa: Path | None = None,
) -> None:
    """Pack PartyMimic clip paths or an any4hdmi benchmark directory at 50 Hz."""
    if isinstance(source, Path):
        paths, benchmark_fps = _benchmark_files(source, joints)
    else:
        paths, benchmark_fps = source, None
    positions, velocities = [], []
    if not paths:
        raise ValueError("No PartyMimic files matched")
    for path in paths:
        with np.load(path, allow_pickle=False) as raw:
            if benchmark_fps is not None:
                pose = raw["qpos"]
                fps = benchmark_fps
            else:
                pose = np.column_stack(
                    (
                        raw["body_pos_w"][:, 0],
                        raw["body_quat_w"][:, 0],
                        raw["joint_pos"],
                    )
                )
                fps = raw["fps"].item()
            if pose.ndim != 2 or pose.shape[1] != 7 + len(joints):
                raise ValueError(f"Unexpected joint count in {path}")
            pose[:, 3:7] = pose[:, [4, 5, 6, 3]]
            pos, vel = resample_floating_trajectory(
                torch.as_tensor(pose, dtype=torch.float32), fps, 50
            )
        positions.append(pos)
        velocities.append(vel)
    library = MotionLibrary(
        np.concatenate(positions),
        np.concatenate(velocities),
        list(map(len, positions)),
        [p.stem for p in paths],
        joints,
        50,
    )
    groups = {}
    if qa is not None:
        videos = {row["id"]: row["video"] for row in json.loads(qa.read_text())}
        for name in library.names:
            video = videos.get(_recording(name).rsplit("_", 1)[-1])
            if not video:
                raise ValueError(f"Missing KungfuAthlete source video for {name}")
            groups[name] = video
    output.mkdir(parents=True, exist_ok=False)
    library.save_npz(output / "motion.npz")
    if groups:
        (output / "groups.json").write_text(
            json.dumps(groups, ensure_ascii=False), encoding="utf-8"
        )


def _check_split(train: list[dict], heldout: list[dict]) -> None:
    for field in ("group", "pose_sha256", "name"):
        overlap = {x[field] for x in train}.intersection(x[field] for x in heldout)
        if overlap:
            raise ValueError(
                f"Training and held-out motions overlap by {field}: {min(overlap)}"
            )


def read_manifest(root: Path) -> dict:
    """Validate the split before using it for replay or evaluation."""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if "train" not in manifest["sources"] or ("heldout" in manifest) != (
        "heldout" in manifest["sources"]
    ):
        raise ValueError("Inconsistent held-out motion split")
    for key in manifest["sources"]:
        rows = manifest[key]["clips"]
        if not rows or len({r["name"] for r in rows}) != len(rows):
            raise ValueError(f"Invalid motion corpus split: {key}")
    if "heldout" in manifest:
        _check_split(manifest["train"]["clips"], manifest["heldout"]["clips"])
    return manifest


def _recording(name: str) -> str:
    # PartyMimic cuts a take into _p0, _p1, ... and uses _M for mirrors.
    return re.sub(r"(?:_p[0-9]+|_M|_mirror)+$", "", name, flags=re.IGNORECASE)


def _build_split(
    sources: dict,
    root: Path,
    destination: Path,
    joints: tuple[str, ...],
    plan: list[dict] | None,
    heldout: list[dict],
    *,
    train_only: bool,
) -> dict:
    positions, velocities, rows = [], [], []
    # An unfiltered train-only archive already has the required layout. Preserve
    # its exact states, clip IDs and digest, including the LAFAN1 scoring names.
    single = (
        train_only and len(sources) == 1 and "limit" not in next(iter(sources.values()))
    )
    for source, spec in sources.items():
        if not re.fullmatch(r"[\w.-]+", source) or set(spec) - {
            "path",
            "count",
            "frames",
            "names_sha256",
            "groups",
            "limit",
            "clusters",
        }:
            raise ValueError(f"Invalid motion source {source}")
        path = root / spec["path"]
        motion = MotionLibrary.from_npz(path, joints, quaternion_order="xyzw")
        if (
            spec.get("count", motion.num_clips) != motion.num_clips
            or spec.get("frames", motion.num_frames) != motion.num_frames
        ):
            raise ValueError(
                f"{source}: unexpected size ({motion.num_clips} clips, {motion.num_frames} frames)"
            )
        if "names_sha256" in spec:
            digest = hashlib.sha256(
                "".join(name + "\n" for name in sorted(motion.names)).encode()
            ).hexdigest()
            if digest != spec["names_sha256"]:
                raise ValueError(
                    f"{source}: clip names differ from the pinned selection"
                )
        if motion.fps != 50:
            raise ValueError(f"{source} must be retargeted to 50 Hz")
        groups = None
        if "groups" in spec:
            groups = json.loads((root / spec["groups"]).read_text(encoding="utf-8"))
            if set(groups) != set(motion.names):
                raise ValueError(f"Missing or unknown source recording for {source}")
        candidates = []
        for name, start, length in zip(
            motion.names, motion.starts.tolist(), motion.lengths.tolist(), strict=True
        ):
            group = _recording(name) if groups is None else groups[name]
            if not isinstance(group, str) or not group.strip():
                raise ValueError(f"Invalid recording group for {name}")
            pos = motion._packed_columns(
                slice(start, start + length), ("pos", "quat", "q")
            )
            candidates.append(
                dict(
                    name=name if single else f"{source}/{name}",
                    group=group,
                    frames=length,
                    pose_sha256=hashlib.sha256(pos).hexdigest(),
                )
            )
        # Even excluded candidates influence the fitted clusters.
        if heldout:
            _check_split(candidates, heldout)
        if single:
            rows = candidates
            break
        limit = spec.get("limit", motion.num_clips)
        if plan is None:
            indices = diverse_clips(motion, limit, spec.get("clusters", 128))
        else:
            wanted = {r["name"] for r in plan}
            indices = [
                i for i, name in enumerate(motion.names) if f"{source}/{name}" in wanted
            ]
            if len(indices) != limit:
                raise ValueError(
                    f"Source {source} does not match the reference selection"
                )
        for i in indices:
            start = int(motion.starts[i])
            length = int(motion.lengths[i])
            span = slice(start, start + length)
            positions.append(motion._packed_columns(span, ("pos", "quat", "q")))
            velocities.append(motion._packed_columns(span, ("v", "w", "qd")))
            rows.append(candidates[i])
    if plan is not None:
        for row, expected in zip(rows, plan, strict=True):
            if any(row[k] != expected[k] for k in ("name", "group", "frames")):
                raise ValueError(
                    f"Retargeted clips differ from reference selection at {row['name']}"
                )
    destination.mkdir()
    if single:
        shutil.copyfile(path, destination / "motion.npz")
        return dict(content_digest=motion.content_digest, clips=rows)
    lengths = [r["frames"] for r in rows]
    names = [r["name"] for r in rows]
    # Write the validated XYZW columns directly. The identity must describe the
    # bytes a training loader will read, before any further normalization.
    pos, vel = np.concatenate(positions), np.concatenate(velocities)
    motion = MotionLibrary(pos, vel, lengths, names, joints, 50)
    np.savez(
        destination / "motion.npz",
        qpos=pos,
        qvel=vel,
        lengths=lengths,
        starts=motion.starts.numpy(),
        names=names,
        joint_names=joints,
        fps=50.0,
        quaternion_order="xyzw",
    )
    return dict(content_digest=motion.content_digest, clips=rows)


def build_corpus(
    config: dict,
    root: Path,
    output: Path,
    joints: tuple[str, ...],
    *,
    selection: Path | None = None,
    preset: str = "custom",
) -> dict:
    """Select whole clips only on the training side and publish both splits together."""
    if output.exists():
        raise FileExistsError(output)
    if not isinstance(config, dict) or set(config) not in (
        {"train"},
        {"train", "heldout"},
    ):
        raise ValueError("Expected train and optional heldout sources")
    for key, sources in config.items():
        if not isinstance(sources, dict) or not sources:
            raise ValueError(f"Expected named sources in {key}")
        for name, spec in sources.items():
            if (
                not isinstance(name, str)
                or not isinstance(spec, dict)
                or not isinstance(spec.get("path"), str)
            ):
                raise ValueError(f"Expected a named source with a path in {key}")
            if key == "heldout" and set(spec) & {"limit", "clusters"}:
                raise ValueError("Selection is only allowed on training sources")
            if "clusters" in spec and "limit" not in spec:
                raise ValueError("Offline clustering requires a clip limit")
    plan = read_manifest(selection) if selection else None
    if plan and ("heldout" in config) != ("heldout" in plan):
        raise ValueError("Retargeted splits differ from reference selection")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "corpus"
        stage.mkdir()
        manifest = {"preset": preset}
        for key in ("heldout", "train"):
            if key not in config:
                continue
            manifest[key] = _build_split(
                config[key],
                root,
                stage / key,
                joints,
                plan[key]["clips"] if plan else None,
                manifest.get("heldout", {}).get("clips", []),
                train_only="heldout" not in config,
            )
        manifest["sources"] = config
        (stage / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        stage.rename(output)
    return manifest


def verify_split(split: dict, digest: str, names: tuple[str, ...]) -> None:
    """Bind the named source groups to the actual checkpoint or evaluation library."""
    if split["content_digest"] != digest or [r["name"] for r in split["clips"]] != list(
        names
    ):
        raise ValueError(
            "Motion corpus split does not match reference data or training checkpoint"
        )
