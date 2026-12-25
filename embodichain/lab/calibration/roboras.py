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

"""Data-only importer for a Piper layered calibration package and main5 ablations."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from .profile import CalibrationProfile, _array, _name, _pose

__all__ = ["load_roboras_package"]


def load_roboras_package(
    directory: str | Path, binding: dict[str, Any], *, group: str = "G5"
) -> CalibrationProfile:
    """Read rigid calibration and randomization without importing upstream Python.

    Args:
        directory: Folder containing scene and config subdirectories.
        binding: Hardware ID, nominal-to-arena transform and explicit arm bindings.
            Each arm lists its six joints in source order. Legacy scene UIDs
            and control parts may be omitted when binding at deployment.
        group: Main5 variant G1 through G5.

    Returns:
        Profile with combined baseline zeros and calibrated geometry. The session
        checks URDF axes, origins, link topology and camera intrinsics before use.
    """
    root = Path(directory)
    hashes = {}

    def read(name: str) -> dict:
        data = (root / name).read_bytes()
        hashes[name] = hashlib.sha256(data).hexdigest()
        return json.loads(data)

    assembly = read("scene/assembly.json")
    model = read("scene/calibration/runtime_model.json")
    config = read("config/dr_main5_config.json")
    if model["schema"] != "ras/piper-layered-model/1" or model["units"] != {
        "length": "m",
        "angle": "rad",
    }:
        raise ValueError("Expected a metric Piper layered model in radians")
    if set(binding) - {"hardware_id", "to_world", "arms"}:
        raise ValueError("Unsupported Piper binding fields")
    alignment = _pose(binding["to_world"], "to_world") @ _pose(
        assembly["profile"]["to_nominal"], "to_nominal"
    )
    source = dict(
        schema="embodichain.piper-import/1",
        hardware_id=_name(binding["hardware_id"], "hardware_id"),
        files=hashes,
        group=group,
        revision=assembly["revision"],
        joints={},
        cameras={},
    )
    arms = []
    groups = {}
    unsupported = {}
    sides = set()
    for row in binding["arms"]:
        key = row["arm_id"]
        side = row["side"]
        if side in sides:
            raise ValueError("Duplicate source arm")
        sides.add(side)
        frozen = model["layer_frozen"]["arms"][side]
        baseline = model["baseline"]["arms"][side]
        layout = frozen["layout"]
        x = np.asarray(frozen["x"], dtype=float)
        if x.ndim != 1 or not np.isfinite(x).all():
            raise ValueError(f"{side}: invalid fit vector")
        for field in layout.keys() - {"zero", "mount", "base", "link"}:
            coeff = x[slice(*layout[field])]
            if np.any(coeff):
                unsupported[f"{side}.{field}"] = coeff.tolist()
        posture = _array(baseline["posture"], (2,), "posture")
        if posture.any():
            unsupported[f"{side}.posture"] = posture.tolist()
        zeros = _array(baseline["offset"], (6,), "offset")
        if zeros[[0, 5]].any() or model["zero_indices"][side] != [1, 2, 3, 4]:
            raise ValueError(f"{side}: unsupported non-J2..J5 offsets")
        zeros[1:5] += _array(x[slice(*layout["zero"])], (4,), "zero")
        joints = row["joint_names"]
        links = row["links"]
        if (
            len(joints) != 6
            or len(set(joints)) != 6
            or len(links) != 7
            or len(set(links)) != 7
        ):
            raise ValueError(
                "Expected six native joints and seven link names in chain order"
            )
        source["joints"][key] = {}
        for i, (name, joint, origin) in enumerate(
            zip(
                joints,
                model["baseline"]["joints"][side],
                model["candidate_origins"][side],
                strict=True,
            )
        ):
            source["joints"][key][name] = dict(
                kind=joint["kind"],
                axis=_array(joint["axis"], (3,), "axis").tolist(),
                origin=_pose(origin, "candidate_origin").tolist(),
                parent=links[i],
                child=links[i + 1],
            )
        intrinsic = model["layer_frozen"]["intrinsics"][side]
        matrix = _array(intrinsic["K"], (3, 3), "K")
        source["cameras"][key] = dict(
            intrinsics=[
                float(matrix[i, j]) for i, j in ((0, 0), (1, 1), (0, 2), (1, 2))
            ],
            width=intrinsic["width"],
            height=intrinsic["height"],
            distortion=intrinsic["D"],
        )
        arms.append(
            dict(
                arm_id=key,
                base_link=links[0],
                joint_names=joints[1:5],
                base=model["candidate_bases"][side],
                zero=zeros[1:5].tolist(),
                camera=dict(
                    parent=links[-1],
                    mount_cv=frozen["T_link_camera"],
                ),
            )
        )
        for field in ("robot_uid", "part", "eef"):
            if field in row:
                arms[-1][field] = row[field]
        if "camera_uid" in row:
            arms[-1]["camera"]["uid"] = row["camera_uid"]
        groups[key] = config["groups"][group][side]
    if unsupported:
        raise ValueError(
            f"Non-rigid compensation cannot be deployed as constant zeros: {unsupported}"
        )
    nominal = dict(
        schema="embodichain.calibration/1",
        units=["m", "rad"],
        to_world=alignment.tolist(),
        arms=arms,
        source=source,
    )
    return CalibrationProfile.from_roboras(
        nominal, {**config, "groups": {group: groups}}, group=group
    )
