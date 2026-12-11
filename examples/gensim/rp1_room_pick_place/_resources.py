# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------
"""Resolve pinned actor, robot, and room assets for the demo."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from huggingface_hub import hf_hub_download

from embodichain.data.dataset import _dataset_download_lock

from examples.learning.partymimic import prepare

ASSETS = prepare._CACHE / "room_pick_place"
MANIFEST = Path(__file__).with_name("asset_manifest.json")


def control_assets() -> tuple[Path, Path]:
    """Return the prepared PartyMimic deployment and RP1 MJCF."""
    upstream = prepare._CACHE / "upstream"
    model = upstream / prepare._ROBOT_DIR
    policy = ASSETS / "policy"
    policy.mkdir(parents=True, exist_ok=True)
    with _dataset_download_lock(str(prepare._CACHE), "partymimic"):
        prepare._upstream(upstream)
        prepare._robot(upstream)
        prepare._repair_torso(model)
        if any(
            not (policy / name).is_file() or prepare._sha256(policy / name) != digest
            for name, digest in prepare._DEMO_SHA256.items()
        ):
            prepare._download_policy(policy, upstream)
    return policy / f"{prepare._MODEL}.onnx", model / prepare._XML


def scene_assets(kind: str) -> Path:
    """Download and extract the selected room bundle into the shared cache."""
    manifest = json.loads(MANIFEST.read_text())
    bundle = manifest[kind]
    digest = bundle["sha256"]
    ASSETS.mkdir(parents=True, exist_ok=True)
    target = ASSETS / digest
    with _dataset_download_lock(str(ASSETS), digest):
        if target.is_dir():
            return target
        source = Path(
            hf_hub_download(
                repo_id=manifest["repo_id"],
                revision=manifest["revision"],
                filename=bundle["filename"],
                repo_type="dataset",
                token=False,
                endpoint="https://huggingface.co",
            )
        )
        if prepare._sha256(source) != digest:
            raise ValueError(f"Unexpected checksum for the RP1 {kind} bundle")
        with TemporaryDirectory(dir=ASSETS) as tmp:
            staging = Path(tmp) / "scene"
            with ZipFile(source) as archive:
                archive.extractall(staging)
            staging.rename(target)
    return target
