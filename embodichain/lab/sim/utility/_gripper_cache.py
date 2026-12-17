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

"""Process-safe disk storage for an unloaded parallel-jaw calibration."""

from __future__ import annotations

from collections.abc import Callable
import fcntl
import hashlib
from importlib.metadata import version
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import TYPE_CHECKING
import xml.etree.ElementTree as ET

import torch

if TYPE_CHECKING:
    from embodichain.lab.sim.cfg.gripper import ParallelJawGripperCfg

__all__: list[str] = []

# Bump when changing the sampled stroke, pad measurement or stored data.
_REVISION = 8


def _serialize(value):
    """Encode typed physics settings, path overrides and array-valued inputs."""
    if isinstance(value, Path):
        return str(value)
    return value.to_dict() if hasattr(value, "to_dict") else value.tolist()


def _opening_key(cfg: ParallelJawGripperCfg, physics: str) -> str:
    """Hash physical inputs before FK, independent of the temporary mount path."""
    source = Path(cfg.fpath)
    identity = (
        _REVISION,
        version("dexsim-engine"),
        physics,
        cfg.root_link,
        cfg.pad_links,
        cfg.root_from_contact_frame,
        cfg.control_parts["eef"],
        cfg.joint_commands,
        cfg.qpos_limits,
        cfg.body_scale,
        cfg.attrs,
        cfg.link_attrs or {},
    )

    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, default=_serialize).encode()
    )
    # URDF bytes cover kinematics, joint limits, mimic ratios, primitive shapes
    # and local transforms. Mesh contents can change without a URDF edit.
    xml = source.read_bytes()
    digest.update(xml)
    for mesh in ET.fromstring(xml).iterfind(".//collision/geometry/mesh"):
        with (source.parent / mesh.attrib["filename"]).open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def _read_record(path: Path, key: str) -> dict | None:
    """A truncated file or a record copied under a different key is a miss."""
    if path.is_file():
        with path.open("rb") as stream:
            checksum, payload = stream.read(32), stream.read()
        if hashlib.sha256(key.encode() + payload).digest() == checksum:
            return torch.load(
                io.BytesIO(payload), map_location="cpu", weights_only=True
            )
    return None


def _opening_data(
    cfg: ParallelJawGripperCfg,
    physics: str,
    cache_dir: Path | None,
    build: Callable[[], dict],
    *,
    travel: tuple[list[list[float]], list[tuple[str, str, float, float]]] | None,
) -> dict:
    """Publish a complete record once, including when label workers race."""
    from embodichain.lab.sim import SIM_CACHE_DIR

    key = _opening_key(cfg, physics)
    directory = (
        Path(cache_dir) if cache_dir is not None else SIM_CACHE_DIR / "gripper_opening"
    )
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{key}.cache"
    with path.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = _read_record(path, key)
        if data is not None and (
            travel is None or travel == (data["stroke"].tolist(), data["followers"])
        ):
            return data
        if travel is not None:
            # A live hand can reuse a matching standalone table. Its runtime
            # limits must never replace the unloaded standalone calibration.
            key = hashlib.sha256(json.dumps([key, travel]).encode()).hexdigest()
            path = directory / f"{key}.cache"
            data = _read_record(path, key)
            if data is not None:
                return data
        data = build()
        stream = io.BytesIO()
        torch.save(data, stream)
        payload = stream.getvalue()
        with NamedTemporaryFile(dir=directory, delete=False) as temp:
            pending = Path(temp.name)
            try:
                temp.write(hashlib.sha256(key.encode() + payload).digest())
                temp.write(payload)
                temp.flush()
                pending.replace(path)
            finally:
                pending.unlink(missing_ok=True)
        return data


def _standalone_record(
    cfg: ParallelJawGripperCfg, physics: str, physics_config: dict | None
) -> dict:
    """Keep DexSim's process-wide renderer out of the calling application."""
    with TemporaryDirectory() as tmp:
        output = Path(tmp) / "calibration.pt"
        subprocess.run(
            [sys.executable, "-m", __name__, str(output)],
            input=json.dumps(
                [cfg.to_dict(), physics, physics_config], default=_serialize
            ).encode(),
            check=True,
        )
        record = torch.load(output, map_location="cpu", weights_only=True)
        if isinstance(record, str):
            raise ValueError(record)
        return record


if __name__ == "__main__":
    from embodichain.lab.sim.cfg.gripper import ParallelJawGripperCfg
    from embodichain.lab.sim.cfg.robot import RobotCfg
    from ._gripper_setup import _prepared_gripper
    from .gripper_geometry import GripperOpeningCalibration

    values, physics, options = json.load(sys.stdin)
    # The parent already resolved the catalog and mounted the URDF. Decode
    # the nested robot settings without assembling a second translation stage.
    robot = RobotCfg.from_dict(
        {k: values.pop(k) for k in tuple(values) if k in RobotCfg.__dataclass_fields__}
    )
    cfg = ParallelJawGripperCfg(**vars(robot), **values)
    try:
        with _prepared_gripper(cfg, physics, options) as hand:
            # The parent owns the cache lock. Never re-enter the cache here.
            record = GripperOpeningCalibration(hand, cfg)._record()
    except ValueError as error:
        # Keep geometry and input errors actionable in the caller.
        record = str(error)
    torch.save(record, sys.argv[1])
