# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Build split, robot-aligned reference libraries from named motion sources."""

from __future__ import annotations

from collections.abc import Iterator
import hashlib
import json
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
import torch
from ._diversity import diverse_clips
from .library import MotionLibrary
from .sampling import MotionStartSamplerCfg
from .archive import (
    packed_digest,
    pose_digest,
    write_archive,
    read_archive,
    validate_states,
)

__all__ = ["MotionCorpus", "MotionSplit", "build_corpus", "ConvertedSplit"]


class ConvertedSplit(NamedTuple):
    """Verified output identity in archive order, before corpus publication."""

    content_digest: str
    names: tuple[str, ...]
    frames: tuple[int, ...]
    pose_digests: tuple[str, ...]


class MotionSplit:
    """Path and ordered reference identity for one side of a corpus."""

    def __init__(self, directory: Path, split: dict) -> None:
        self.path = directory / "motion.npz"
        self.candidate_digest = split["candidate_digest"]
        self.content_digest = split["content_digest"]
        rows = split["clips"]
        self.names = tuple(r["name"] for r in rows)
        self.frames = tuple(r["frames"] for r in rows)
        self.sources = tuple(r["source"] for r in rows)
        self.groups = tuple(r["group"] for r in rows)

    def verify(self, digest: str, names: tuple[str, ...]) -> None:
        """Reject a bank or checkpoint whose states or clip order differ."""
        if self.content_digest != digest or self.names != tuple(names):
            raise ValueError(
                f"Motion corpus split does not match reference data or training checkpoint: {self.path}"
            )

    def verify_archive(self, joints: tuple[str, ...]) -> None:
        """Check the actual 50 Hz archive without allocating a training library."""
        with TemporaryDirectory() as work:
            pos, vel, lengths, names, fps = read_archive(
                self.path, joints, quaternion_order="xyzw", work=Path(work)
            )
            if fps != 50 or tuple(lengths) != self.frames:
                raise ValueError(f"Motion corpus layout differs in {self.path}")
            digest = packed_digest(pos, vel, names, lengths.tolist(), joints)
            del pos, vel
        self.verify(digest, tuple(names))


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
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        self.sampling, self.evaluation = _validate_manifest(manifest)
        # Do not retain one JSON dictionary per clip throughout training.
        self._metadata = {
            k: v for k, v in manifest.items() if k not in ("train", "heldout")
        }
        self.train = MotionSplit(root / "train", manifest["train"])
        self.heldout = (
            MotionSplit(root / "heldout", manifest["heldout"])
            if "heldout" in manifest
            else None
        )

        # Bind both halves, including the candidates used to choose the training
        # clips. The same selected tensors alone do not identify an experiment.
        identity = [
            (
                split.candidate_digest,
                split.content_digest,
                list(zip(split.names, split.sources, split.groups, strict=True)),
            )
            for _, split in self.splits()
        ]
        self.digest = hashlib.sha256(
            json.dumps(identity, ensure_ascii=False).encode()
        ).hexdigest()

    def splits(self) -> Iterator[tuple[str, MotionSplit]]:
        """Iterate the training split and any paired held-out split in order."""
        yield "train", self.train
        if self.heldout is not None:
            yield "heldout", self.heldout

    def write_retargeted(
        self, directory: Path, results: dict[str, ConvertedSplit], *, provenance: dict
    ) -> None:
        """Bind converted poses to the original selection without changing its labels."""
        if results.keys() != self._metadata["sources"].keys():
            raise ValueError("Retargeted splits differ from reference selection")
        manifest = dict(self._metadata, retargeting=provenance)
        for key, split in self.splits():
            result = results[key]
            if (result.names, result.frames) != (split.names, split.frames):
                raise ValueError(f"Retargeted clip layout differs in {key}")
            manifest[key] = dict(
                candidate_digest=split.candidate_digest,
                source_digest=split.content_digest,
                content_digest=result.content_digest,
                clips=[
                    dict(
                        name=name,
                        source=source,
                        group=group,
                        frames=length,
                        pose_sha256=digest,
                    )
                    for name, source, group, length, digest in zip(
                        split.names,
                        split.sources,
                        split.groups,
                        split.frames,
                        result.pose_digests,
                        strict=True,
                    )
                ],
            )
        _write_manifest(directory, manifest)
        root = self.train.path.parents[1]
        copy_source_records(root, directory)
        for split, pool in self._metadata["sources"].items():
            for folder in (root / "sources" / split).glob("*"):
                if folder.name in pool and folder.is_dir():
                    copy_source_records(folder, directory / folder.relative_to(root))

    def verify_pair(self, digest: str | None) -> None:
        """Require the candidate pool and held-out split bound at training time."""
        if self.digest != digest:
            raise ValueError("Generalization requires the paired training corpus")


def _check_split(train: list[dict], heldout: list[dict]) -> None:
    for field in ("group", "pose_sha256", "name"):
        overlap = {x[field] for x in train}.intersection(x[field] for x in heldout)
        if overlap:
            raise ValueError(
                f"Training and held-out motions overlap by {field}: {min(overlap)}"
            )


def _validate_manifest(manifest: dict) -> tuple[dict, str]:
    """Use the same split, leakage and sampling rules for readers and writers."""
    if (
        not isinstance(manifest, dict)
        or not {"sampling", "evaluation"} <= manifest.keys()
    ):
        raise ValueError(
            "Rebuild the motion corpus with explicit sampling and evaluation settings"
        )
    expected = {"train", "heldout"} if "heldout" in manifest else {"train"}
    sources = manifest.get("sources")
    if (
        not isinstance(sources, dict)
        or sources.keys() != expected
        or "train" not in manifest
    ):
        raise ValueError("Inconsistent held-out motion split")
    for key, pool in sources.items():
        split = manifest[key]
        if not isinstance(pool, dict) or not isinstance(split, dict):
            raise ValueError(f"Invalid motion corpus split: {key}")
        rows = split.get("clips")
        if (
            not isinstance(rows, list)
            or not rows
            or not split.get("content_digest")
            or not split.get("candidate_digest")
        ):
            raise ValueError(f"Invalid motion corpus split: {key}")
        names = set()
        for row in rows:
            if (
                not isinstance(row, dict)
                or not all(
                    isinstance(row.get(field), str) and row[field]
                    for field in ("name", "group", "source", "pose_sha256")
                )
                or type(row.get("frames")) is not int
                or row["frames"] < 2
                or row["source"] not in pool
                or row["name"] in names
            ):
                raise ValueError(f"Invalid motion corpus split: {key}")
            names.add(row["name"])
    if "heldout" in manifest:
        _check_split(manifest["train"]["clips"], manifest["heldout"]["clips"])
    return _settings(manifest)


def _write_manifest(root: Path, manifest: dict) -> None:
    _validate_manifest(manifest)
    (root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def copy_source_records(source: Path, destination: Path) -> None:
    """Preserve upstream records without treating source preparation as target metadata."""
    preparation = source / "preparation.json"
    if not preparation.is_file():
        preparation = source / "sources/preparation.json"
    for record, relative in (
        (source / "SOURCES.md", "SOURCES.md"),
        (preparation, "sources/preparation.json"),
    ):
        if record.is_file():
            target = destination / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(record, target)
    notices = source / "sources/retargeting"
    if notices.is_dir():
        shutil.copytree(notices, destination / "sources/retargeting")


def _positions(values: np.ndarray) -> np.ndarray:
    """Use the resident library's float32 quaternion convention one clip at a time."""
    pos = np.array(values, dtype=np.float32, order="C")
    q = torch.from_numpy(pos[:, 3:7])
    torch.nn.functional.normalize(q, dim=-1, out=q)
    return pos


def _build_split(
    sources: dict,
    root: Path,
    destination: Path,
    joints: tuple[str, ...],
    plan: MotionSplit | None,
    heldout: list[dict],
    *,
    work: Path,
    train_only: bool,
) -> dict:
    positions, velocities, rows = [], [], []
    candidates_hash = hashlib.sha256()
    wanted = set(plan.names) if plan is not None else set()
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
        if path.name == "motion.npz":
            # The standard archive owns its directory's preparation records.
            records = destination.parent
            if not train_only or len(sources) > 1:
                records = records / "sources" / destination.name / source
            copy_source_records(path.parent, records)
        if single:
            destination.mkdir()
            path = Path(shutil.copyfile(path, destination / "motion.npz"))
        # A large, unfiltered bank only needs a bounded validation pass. Stage
        # NPZ members outside the published directory, never build a tensor bank.
        pos, vel, lengths, names, fps = read_archive(
            path,
            joints,
            quaternion_order="xyzw",
            work=work if single else None,
        )
        if spec.get("count", len(names)) != len(names) or spec.get(
            "frames", len(pos)
        ) != len(pos):
            raise ValueError(
                f"{source}: unexpected size ({len(names)} clips, {len(pos)} frames)"
            )
        if "names_sha256" in spec:
            digest = hashlib.sha256(
                "".join(name + "\n" for name in sorted(names)).encode()
            ).hexdigest()
            if digest != spec["names_sha256"]:
                raise ValueError(
                    f"{source}: clip names differ from the pinned selection"
                )
        if fps != 50:
            raise ValueError(f"{source} must be retargeted to 50 Hz")
        groups = None
        if "groups" in spec:
            groups = json.loads((root / spec["groups"]).read_text(encoding="utf-8"))
            if set(groups) != set(names):
                raise ValueError(f"Missing or unknown source recording for {source}")
        limit = spec.get("limit", len(names))
        select = plan is None and "limit" in spec
        if select:
            motion = MotionLibrary(pos, vel, lengths, names, joints, fps)
            digest = motion.content_digest
        else:
            validate_states(pos, vel)
            digest = packed_digest(pos, vel, names, lengths.tolist(), joints)
        candidates_hash.update(digest.encode())
        candidates = []
        starts = lengths.cumsum() - lengths
        for name, start, length in zip(
            names, starts.tolist(), lengths.tolist(), strict=True
        ):
            group = name if groups is None else groups[name]
            if not isinstance(group, str) or not group.strip():
                raise ValueError(f"Invalid recording group for {name}")
            candidates_hash.update(json.dumps((source, group)).encode())
            candidates.append(
                dict(
                    name=name if single else f"{source}/{name}",
                    source=source,
                    group=group,
                    frames=length,
                    pose_sha256=pose_digest(_positions(pos[start : start + length])),
                )
            )
        # Even excluded candidates influence the fitted clusters.
        if heldout:
            _check_split(candidates, heldout)
        if single:
            rows = candidates
            break
        if select:
            indices = diverse_clips(motion, limit, spec.get("clusters", 128))
            del motion
        elif plan is None:
            indices = range(len(names))
        else:
            indices = [
                i for i, name in enumerate(names) if f"{source}/{name}" in wanted
            ]
            if len(indices) != limit:
                raise ValueError(
                    f"Source {source} does not match the reference selection"
                )
        for i in indices:
            start = int(starts[i])
            length = int(lengths[i])
            span = slice(start, start + length)
            positions.append(_positions(pos[span]))
            velocities.append(np.array(vel[span], dtype=np.float32))
            rows.append(candidates[i])
        del pos, vel
    if plan is not None:
        # Discarded reference candidates also influenced the reused selection.
        candidates_hash.update(plan.candidate_digest.encode())
        for row, name, group, length in zip(
            rows, plan.names, plan.groups, plan.frames, strict=True
        ):
            if (row["name"], row["group"], row["frames"]) != (name, group, length):
                raise ValueError(
                    f"Retargeted clips differ from reference selection at {row['name']}"
                )
    if not single:
        destination.mkdir()
        lengths = [r["frames"] for r in rows]
        names = [r["name"] for r in rows]
        # Write the validated XYZW columns directly. The identity must describe the
        # bytes a training loader will read, before any further normalization.
        pos, vel = np.concatenate(positions), np.concatenate(velocities)
        write_archive(destination / "motion.npz", pos, vel, lengths, names, joints)
        digest = packed_digest(pos, vel, names, lengths, joints)
    return dict(
        content_digest=digest, candidate_digest=candidates_hash.hexdigest(), clips=rows
    )


def build_corpus(
    config: dict,
    root: Path,
    output: Path,
    joints: tuple[str, ...],
    *,
    selection: Path | None = None,
    preset: str = "custom",
) -> MotionCorpus:
    """Select whole clips only on the training side and publish both splits together."""
    if output.exists():
        raise FileExistsError(output)
    if not isinstance(config, dict) or set(config) - {"sampling", "evaluation"} not in (
        {"train"},
        {"train", "heldout"},
    ):
        raise ValueError("Expected train and optional heldout sources")
    if not joints or len(set(joints)) != len(joints):
        raise ValueError("Motion joint names must be nonempty and unique")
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
    plan = dict(MotionCorpus(selection).splits()) if selection else {}
    if plan and config.keys() != plan.keys():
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
                plan.get(key),
                manifest.get("heldout", {}).get("clips", []),
                work=Path(tmp),
                train_only="heldout" not in config,
            )
        manifest["sources"] = config
        _write_manifest(stage, manifest)
        stage.rename(output)
    del manifest
    return MotionCorpus(output)
