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
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING
import xml.etree.ElementTree as ET

import torch

if TYPE_CHECKING:
    from embodichain.lab.sim.cfg.gripper import ParallelJawGripperCfg

__all__: list[str] = []

# Bump when changing the sampled stroke, pad measurement or stored data.
_REVISION = 1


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

    def serialize(value):
        return value.to_dict() if hasattr(value, "to_dict") else value.tolist()

    digest = hashlib.sha256(
        json.dumps(identity, sort_keys=True, default=serialize).encode()
    )
    # URDF bytes cover kinematics, joint limits, mimic ratios, primitive shapes
    # and local transforms. Mesh contents can change without a URDF edit.
    xml = source.read_bytes()
    digest.update(xml)
    for mesh in ET.fromstring(xml).iterfind(".//collision/geometry/mesh"):
        with (source.parent / mesh.attrib["filename"]).open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


def _opening_data(
    cfg: ParallelJawGripperCfg,
    physics: str,
    cache_dir: Path | None,
    build: Callable[[], dict],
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
        if path.is_file():
            # Check integrity and identity before deserialization. A truncated
            # file or a record copied under a different key is a cache miss.
            with path.open("rb") as stream:
                checksum, payload = stream.read(32), stream.read()
            if hashlib.sha256(key.encode() + payload).digest() == checksum:
                return torch.load(
                    io.BytesIO(payload), map_location="cpu", weights_only=True
                )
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
