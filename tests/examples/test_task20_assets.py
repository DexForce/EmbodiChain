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

"""Offline checks for Task20 asset preparation."""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest

from examples.gensim.task20 import prepare_stock_cli as prepare

pytestmark = pytest.mark.no_sim


@pytest.mark.parametrize("mirror", ["https://mirror.example/dataset/", None])
def test_pinned_component_download_uses_selected_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mirror: str | None
) -> None:
    args = argparse.Namespace(
        dataset_root=tmp_path, offline=False, source_url=mirror, revision=None
    )
    store = prepare._Store(args, {"repository": "test/data", "revision": "a" * 40})
    payload = b"robot"
    spec = {
        "path": "robot_assets/arm.zip",
        "revision": "b" * 40,
        "size": len(payload),
        "sha256": sha256(payload).hexdigest(),
    }
    requests = []

    def download(url: str, *, timeout: int) -> BytesIO:
        requests.append(url)
        return BytesIO(payload)

    monkeypatch.setattr(prepare, "urlopen", download)
    assert store.get(spec).read_bytes() == payload
    base = (
        "https://mirror.example/dataset"
        if mirror
        else ("https://huggingface.co/datasets/test/data/resolve/" + spec["revision"])
    )
    assert requests == [base + "/robot_assets/arm.zip"]


def test_interrupted_shared_asset_write_can_be_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    target = tmp_path / "assets/mesh.glb"
    payload = b"complete mesh"
    digest = sha256(payload).hexdigest()
    original = Path.open

    def interrupt(path: Path, mode: str = "r", *args, **kwargs):
        stream = original(path, mode, *args, **kwargs)
        if mode in ("xb", "wb"):
            with stream:
                stream.write(payload[:2])
            raise OSError("disk full")
        return stream

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", interrupt)
        with pytest.raises(OSError, match="disk full"):
            prepare._write(target, payload, digest)
    assert not target.exists()
    prepare._write(target, payload, digest)
    assert target.read_bytes() == payload
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        prepare._write(target, b"other", sha256(b"other").hexdigest())
    assert target.read_bytes() == payload


@pytest.mark.parametrize("aliases", [[], ["Robotiq"]])
def test_restore_exposes_only_the_pinned_robotiq_140(
    tmp_path: Path, aliases: list[str]
) -> None:
    paths = {"Robotiq": tmp_path / "robot.zip", "frozen": tmp_path / "frozen.zip"}
    with ZipFile(paths["Robotiq"], "w") as archive:
        for name in ("robotiq_arg2f_140", "robotiq_arg2f_85"):
            archive.writestr(f"{name}/{name}.urdf", name)
    with ZipFile(paths["frozen"], "w"):
        pass
    row = {"registry": ["Robotiq"], "aliases": aliases, "collision": {}, "labels": {}}
    state = tmp_path / "state"
    prepare._restore(state, row, paths)
    root = state / "d/Robotiq"
    assert (root / "robotiq_arg2f_140").samefile(
        state / "d/extract/Robotiq/robotiq_arg2f_140"
    )
    assert not (root / "robotiq_arg2f_85").exists()


def test_frozen_grasp_labels_require_matching_task20_inputs(tmp_path: Path) -> None:
    import torch
    from embodichain.lab.sim.affordance.grasp import cache
    from embodichain.lab.sim.affordance.grasp.config import VALIDATION_REVISION

    hand = tmp_path / "hand.urdf"
    hand.write_bytes(b"hand")
    mesh = (torch.eye(3), torch.tensor([[0, 1, 2]]))
    config = {"physics": "default", "closing_mode": "fixed"}
    signature = {"schema": VALIDATION_REVISION, "engine": "0.7.1rc1", "config": config}
    frozen = cache._cache_key(
        hand, *mesh, signature | {"schema": 12, "engine": "0.7.0"}
    )
    stream = BytesIO()
    torch.save({"grasp_pose": torch.eye(4)[None]}, stream)
    payload = stream.getvalue()
    digest = sha256(payload).hexdigest()
    archive = tmp_path / "frozen.zip"
    with ZipFile(archive, "w") as output:
        output.writestr(f"blobs/{digest}", payload)
    row = {"registry": [], "collision": {}, "labels": {f"{frozen}.pt": digest}}
    state = tmp_path / "state"
    prepare._restore(state, row, {"frozen": archive})
    labels = state / "labels"

    def resolve(directory: Path, job: dict) -> tuple[str, Path]:
        key = cache._cache_key(hand, *mesh, job)
        return cache._resolve_label_key(
            key, cache._external_label_resolver([directory]), hand, *mesh, job, None
        )

    old = labels / f"{frozen}.pt"
    (tmp_path / old.name).write_bytes(payload)
    with pytest.raises(cache._MissingLabelKey):
        resolve(tmp_path, signature)
    with pytest.raises(cache._MissingLabelKey):
        resolve(labels, signature | {"engine": "0.8.0"})
    for change in ({"physics": "newton"}, {"closing_mode": "open_length"}):
        with pytest.raises(cache._MissingLabelKey):
            resolve(labels, signature | {"config": config | change})
    assert resolve(labels, signature) == (frozen, old)

    current = cache._cache_key(hand, *mesh, signature)
    with cache._external_grasp_label_files([labels]):
        key, loaded = cache._resolve_label_key(
            current, cache._EXTERNAL_LABELS.get(), hand, *mesh, signature, None
        )
        assert key == frozen
        torch.testing.assert_close(loaded["grasp_pose"], torch.eye(4)[None])

    exact = labels / f"{current}.pt"
    exact.write_bytes(b"new labels")
    assert resolve(labels, signature) == (current, exact)
    exact.unlink()
    old.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="SHA-256"):
        resolve(labels, signature)


def test_check_config_supports_concise_refs_and_migrated_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "tasks/task1171"
    for rel, content in {
        "envs/franka.yaml": b"physics: default\n",
        "embodiments/franka.yaml": b"robot: franka\n",
        "execution_policies/franka.yaml": b"policy_id: p\n",
        "task_program/program.franka.yaml": b"program_id: p\n",
        "task_program/integration.franka.yaml": b"program_id: p\n",
        "task.franka.yaml": (
            b"environment:\n  component: envs/franka.yaml\n"
            b"embodiment: embodiments/franka.yaml\n"
            b"task_program:\n"
            b"  program: task_program/program.franka.yaml\n"
            b"  integration: task_program/integration.franka.yaml\n"
            b"  execution_policy: execution_policies/franka.yaml\n"
        ),
    }.items():
        p = folder / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)

    monkeypatch.setattr(prepare, "SUITE", tmp_path)
    base_selector = sha256(b"legacy-selector").hexdigest()
    expected = {
        "selector": base_selector,
        "environment": sha256((folder / "envs/franka.yaml").read_bytes()).hexdigest(),
        "embodiment": sha256(
            (folder / "embodiments/franka.yaml").read_bytes()
        ).hexdigest(),
        "execution_policy": sha256(
            (folder / "execution_policies/franka.yaml").read_bytes()
        ).hexdigest(),
        "program": sha256(
            (folder / "task_program/program.franka.yaml").read_bytes()
        ).hexdigest(),
        "integration": sha256(
            (folder / "task_program/integration.franka.yaml").read_bytes()
        ).hexdigest(),
    }
    migrated = {
        "selector": {
            "base_sha256": base_selector,
            "sha256": sha256((folder / "task.franka.yaml").read_bytes()).hexdigest(),
        }
    }
    prepare._check_config("task1171", "franka", expected, migrated)

    # Fails closed if upstream manifest changes the base digest.
    with pytest.raises(ValueError, match="Stale migrated control digest"):
        prepare._check_config(
            "task1171", "franka", {**expected, "selector": "0" * 64}, migrated
        )

    # Fails closed if the local migrated file is modified.
    (folder / "task.franka.yaml").write_bytes(b"tampered: true\n")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        prepare._check_config("task1171", "franka", expected, migrated)
