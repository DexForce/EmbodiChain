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
from tempfile import TemporaryDirectory

import numpy as np
import torch

from embodichain.compute.trajectory.floating import resample_floating_trajectory
from ._motion_diversity import diverse_clips
from .motion import MotionLibrary

__all__: list[str] = []


def pack_party(paths: list[Path], joints: tuple[str, ...], output: Path) -> None:
    """Convert PartyMimic pelvis-first, WXYZ archives in the supplied joint order."""
    positions, velocities = [], []
    if not paths:
        raise ValueError("No PartyMimic files matched")
    for path in paths:
        with np.load(path, allow_pickle=False) as raw:
            q = raw["joint_pos"]
            if q.ndim != 2 or q.shape[1] != len(joints):
                raise ValueError(f"Unexpected joint count in {path}")
            pose = np.column_stack(
                (raw["body_pos_w"][:, 0], raw["body_quat_w"][:, 0, [1, 2, 3, 0]], q)
            )
            pos, vel = resample_floating_trajectory(
                torch.as_tensor(pose, dtype=torch.float32), raw["fps"].item(), 50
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
    output.mkdir(parents=True, exist_ok=False)
    library.save_npz(output / "motion.npz")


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
    for key in ("train", "heldout"):
        rows = manifest[key]["clips"]
        if not rows or len({r["name"] for r in rows}) != len(rows):
            raise ValueError(f"Invalid motion corpus split: {key}")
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
) -> dict:
    positions, velocities, rows = [], [], []
    if not isinstance(sources, dict) or not sources:
        raise ValueError("Each split requires named motion sources")
    for source, spec in sources.items():
        if not re.fullmatch(r"[\w.-]+", source) or set(spec) - {
            "path",
            "groups",
            "limit",
            "clusters",
        }:
            raise ValueError(f"Invalid motion source {source}")
        motion = MotionLibrary.from_npz(
            root / spec["path"], joints, quaternion_order="xyzw"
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
            state = motion.frame(torch.arange(start, start + length))
            pos = np.column_stack((state["pos"], state["quat"], state["q"]))
            candidates.append(
                dict(
                    name=f"{source}/{name}",
                    group=group,
                    frames=length,
                    pose_sha256=hashlib.sha256(pos).hexdigest(),
                )
            )
        # Even excluded candidates influence the fitted clusters.
        _check_split(candidates, heldout)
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
            state = motion.frame(torch.arange(start, start + length))
            positions.append(np.column_stack((state["pos"], state["quat"], state["q"])))
            velocities.append(np.column_stack((state["v"], state["w"], state["qd"])))
            rows.append(candidates[i])
    if plan is not None:
        for row, expected in zip(rows, plan, strict=True):
            if any(row[k] != expected[k] for k in ("name", "group", "frames")):
                raise ValueError(
                    f"Retargeted clips differ from reference selection at {row['name']}"
                )
    destination.mkdir()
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
) -> dict:
    """Select whole clips only on the training side and publish both splits together."""
    if output.exists():
        raise FileExistsError(output)
    if set(config) != {"train", "heldout"} or any(
        set(v) & {"limit", "clusters"} for v in config["heldout"].values()
    ):
        raise ValueError(
            "Expected train and heldout sources, with selection only on train"
        )
    plan = read_manifest(selection) if selection else None
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "corpus"
        stage.mkdir()
        manifest = {}
        for key in ("heldout", "train"):
            manifest[key] = _build_split(
                config[key],
                root,
                stage / key,
                joints,
                plan[key]["clips"] if plan else None,
                manifest["heldout"]["clips"] if key == "train" else [],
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
