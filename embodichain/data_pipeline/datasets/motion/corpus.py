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
from ._diversity import diverse_clips
from .library import MotionLibrary
from .sampling import MotionStartSamplerCfg
from .archive import packed_digest, pose_digest, write_archive

__all__ = ["MotionCorpus", "MotionSplit", "build_corpus", "read_manifest"]


class MotionSplit:
    """Path and ordered reference identity for one side of a corpus."""

    def __init__(self, directory: Path, split: dict) -> None:
        self.path = directory / "motion.npz"
        self.content_digest = split["content_digest"]
        self.names = tuple(r["name"] for r in split["clips"])

    def verify(self, digest: str, names: tuple[str, ...]) -> None:
        """Reject a bank or checkpoint whose states or clip order differ."""
        if self.content_digest != digest or self.names != tuple(names):
            raise ValueError(
                "Motion corpus split does not match reference data or training checkpoint"
            )


def _settings(config: dict) -> tuple[dict, str]:
    sampling = config.get("sampling", {"clusters": 24, "failure_fraction": 0.3})
    evaluation = config.get("evaluation", "full_clip")
    if not isinstance(sampling, dict) or set(sampling) - {
        "clusters",
        "failure_fraction",
    }:
        raise ValueError("Expected clusters and failure_fraction in sampling")
    MotionStartSamplerCfg(**sampling).check_parameters()
    if evaluation not in ("full_clip", "deployment"):
        raise ValueError("Expected full_clip or deployment evaluation")
    return sampling, evaluation


class MotionCorpus:
    """Validated motion splits and defaults, independent of the training recipe."""

    def __init__(self, root: Path) -> None:
        root = root.expanduser().resolve()
        manifest = read_manifest(root)
        self.sampling, self.evaluation = _settings(manifest)
        self.train = MotionSplit(root / "train", manifest["train"])
        self.heldout = (
            MotionSplit(root / "heldout", manifest["heldout"])
            if "heldout" in manifest
            else None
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
    if not {"sampling", "evaluation"} <= manifest.keys():
        raise ValueError(
            "Rebuild the motion corpus with explicit sampling and evaluation settings"
        )
    expected = {"train", "heldout"} if "heldout" in manifest else {"train"}
    if set(manifest["sources"]) != expected:
        raise ValueError("Inconsistent held-out motion split")
    for key in manifest["sources"]:
        rows = manifest[key]["clips"]
        if not rows or len({r["name"] for r in rows}) != len(rows):
            raise ValueError(f"Invalid motion corpus split: {key}")
    if "heldout" in manifest:
        _check_split(manifest["train"]["clips"], manifest["heldout"]["clips"])
    return manifest


def recording_id(name: str) -> str:
    """Group separately stored cuts and mirrors of one take."""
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
        if (
            source in (".", "..")
            or not re.fullmatch(r"[\w.-]+", source)
            or set(spec)
            - {
                "path",
                "count",
                "frames",
                "names_sha256",
                "groups",
                "limit",
                "clusters",
            }
        ):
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
            group = recording_id(name) if groups is None else groups[name]
            if not isinstance(group, str) or not group.strip():
                raise ValueError(f"Invalid recording group for {name}")
            pos = motion.positions(slice(start, start + length))
            candidates.append(
                dict(
                    name=name if single else f"{source}/{name}",
                    group=group,
                    frames=length,
                    pose_sha256=pose_digest(pos),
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
            positions.append(motion.positions(span))
            velocities.append(motion.velocities(span))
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
    write_archive(destination / "motion.npz", pos, vel, lengths, names, joints)
    digest = packed_digest(pos, vel, names, lengths, joints)
    return dict(content_digest=digest, clips=rows)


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
    if not isinstance(config, dict) or set(config) - {"sampling", "evaluation"} not in (
        {"train"},
        {"train", "heldout"},
    ):
        raise ValueError("Expected train and optional heldout sources")
    sampling, evaluation = _settings(config)
    config = {k: v for k, v in config.items() if k in ("train", "heldout")}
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
        manifest = dict(preset=preset, sampling=sampling, evaluation=evaluation)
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
