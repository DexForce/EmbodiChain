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

"""No-sim verification of EmbodiChain NMG delegation to ``gs_world.motion.nmg``."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import types
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from embodichain.extensions.models.policy.nmg import (
    ModelBundle,
    NeuralMotionGenerator,
)
from embodichain.extensions.models.policy.nmg import pretrained as ec_pretrained
from embodichain.extensions.models.policy.nmg._waypoints import _tracking_window
from gs_world.motion.nmg import ModelBundle as GsModelBundle
from gs_world.motion.nmg import NeuralMotionGenerator as GsNeuralMotionGenerator
from gs_world.motion.nmg import pretrained as gs_pretrained

from embodichain.learning.inference import TensorGraphExecutor
from embodichain.learning.inference.neural_planning import (
    NeuralModelSpec,
    NeuralPlanOutput,
    NeuralPlanRequest,
)
from embodichain.planner_registry import create_neural_provider

pytestmark = pytest.mark.no_sim


class _ToyProportionalPolicy(torch.nn.Module):
    def __init__(self, dof: int = 2) -> None:
        super().__init__()
        proj = torch.zeros(3, dof, dtype=torch.float32)
        proj[0, 1] = 1.0
        self.register_buffer("pos_proj", proj)

    def forward(
        self,
        joint_position: torch.Tensor,
        joint_velocity: torch.Tensor,
        tcp_position: torch.Tensor,
        tcp_quaternion: torch.Tensor,
        previous_action: torch.Tensor,
        velocity_limit: torch.Tensor,
        acceleration_limit: torch.Tensor,
        target_position: torch.Tensor,
        target_quaternion: torch.Tensor,
        target_joint_position: torch.Tensor,
        valid: torch.Tensor,
        position_required: torch.Tensor,
        orientation_required: torch.Tensor,
        joint_required: torch.Tensor,
        stop_required: torch.Tensor,
    ) -> torch.Tensor:
        del (
            tcp_quaternion,
            previous_action,
            velocity_limit,
            acceleration_limit,
            target_quaternion,
            valid,
            orientation_required,
            stop_required,
        )
        q_err = target_joint_position[:, 0] - joint_position
        p_err = (target_position[:, 0] - tcp_position) @ self.pos_proj
        err = q_err * joint_required.to(q_err.dtype) + p_err * position_required.to(
            p_err.dtype
        )
        return (err * 4.0 - joint_velocity * 1.2).clamp(-1.0, 1.0)


def _write_pt2_bundle(root: Path, *, dof: int = 2) -> tuple[Path, str]:
    root.mkdir(parents=True, exist_ok=True)
    batch_dim = torch.export.Dim("batch", min=1, max=16)
    sample_args = (
        torch.zeros(2, dof),
        torch.zeros(2, dof),
        torch.zeros(2, 3),
        torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 2),
        torch.zeros(2, dof),
        torch.ones(2, dof) * 2.0,
        torch.ones(2, dof) * 4.0,
        torch.zeros(2, 1, 3),
        torch.tensor([[[0.0, 0.0, 0.0, 1.0]]] * 2),
        torch.zeros(2, 1, dof),
        torch.ones(2, 1, dtype=torch.bool),
        torch.zeros(2, 1, dtype=torch.bool),
        torch.zeros(2, 1, dtype=torch.bool),
        torch.ones(2, 1, dtype=torch.bool),
        torch.ones(2, 1, dtype=torch.bool),
    )
    ep = torch.export.export(
        _ToyProportionalPolicy(dof),
        sample_args,
        dynamic_shapes=tuple({0: batch_dim} for _ in sample_args),
    )
    pt2_path = root / "policy.pt2"
    torch.export.save(ep, pt2_path)
    pt2_sha = hashlib.sha256(pt2_path.read_bytes()).hexdigest()

    manifest = {
        "schema_version": 1,
        "input_contract": "nmg-physical-inputs",
        "model": {"parameters": {"window_capacity": 1}},
        "control": {
            "joint_names": [f"j{i}" for i in range(dof)],
            "lower": [-2.0] * dof,
            "upper": [2.0] * dof,
            "velocity_limit_rad_s": [2.0] * dof,
            "acceleration_limit_rad_s2": [4.0] * dof,
            "control_dt_s": 0.05,
            "tcp_link": "tool",
            "policy_reference_link": "base",
            "tcp_offset": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            "policy_reference_offset": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        },
        "artifacts": {
            "pt2": {
                "file": "policy.pt2",
                "sha256": pt2_sha,
                "supports_autograd": True,
                "batch_size_range": [1, 16],
            }
        },
    }
    manifest_bytes = json.dumps(manifest).encode("utf-8")
    (root / "manifest.json").write_bytes(manifest_bytes)
    return root, hashlib.sha256(manifest_bytes).hexdigest()


@pytest.fixture(scope="module")
def pt2_bundle(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str]:
    return _write_pt2_bundle(tmp_path_factory.mktemp("ec_nmg_pt2"))


def test_embodichain_nmg_delegates_to_gs_world_core_with_tensor_graph_executor(
    pt2_bundle: tuple[Path, str],
) -> None:
    bundle_dir, manifest_sha = pt2_bundle
    assert ec_pretrained is gs_pretrained
    assert issubclass(ModelBundle, GsModelBundle)
    assert issubclass(NeuralMotionGenerator, GsNeuralMotionGenerator)

    bundle = ModelBundle.load(bundle_dir, expected_manifest_sha256=manifest_sha)
    assert isinstance(bundle, ModelBundle)
    spec = bundle.to_model_spec(goal_capacity=8)
    assert isinstance(spec, NeuralModelSpec)
    assert spec.identity == manifest_sha

    with bundle.load_executor("pt2", device="cpu") as ex:
        assert isinstance(ex, TensorGraphExecutor)
        assert ex.capabilities.supports_autograd

    provider = create_neural_provider(
        "nmg",
        {
            "bundle_path": str(bundle_dir),
            "format": "pt2",
            "expected_manifest_sha256": manifest_sha,
            "enable_grad": True,
            "task_config": {"goal_capacity": 8, "steps_per_goal": 60},
            "trajectory": {"dt": 0.01},
        },
        device="cpu",
    )
    assert isinstance(provider, NeuralMotionGenerator)
    assert isinstance(provider.executor, TensorGraphExecutor)
    assert isinstance(provider.model_spec, NeuralModelSpec)

    try:
        q0 = torch.zeros(2, 2, dtype=torch.float32)
        goal_q = torch.tensor(
            [[[0.15, -0.10]], [[0.05, 0.20]]], dtype=torch.float32, requires_grad=True
        )
        goal_p = torch.zeros(2, 1, 3, dtype=torch.float32)
        goal_quat = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]] * 2, dtype=torch.float32)
        mask = torch.tensor([[[False, False, True]]] * 2, dtype=torch.bool)
        count = torch.tensor([1, 1], dtype=torch.int64)

        def fk(q: torch.Tensor) -> torch.Tensor:
            pose = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(len(q), 1, 1)
            pose[:, 0, 3] = q[:, 1]
            return pose

        out = provider.plan(
            NeuralPlanRequest(
                q0,
                goal_q,
                goal_p,
                goal_quat,
                mask,
                count,
                (("left", 0), ("right", 1)),
                ((0, 1),),
                fk,
            )
        )
        assert isinstance(out, NeuralPlanOutput)
        assert out.success.tolist() == [True, True]
        assert out.positions.requires_grad
        (grad,) = torch.autograd.grad(out.positions[:, -1, :].sum(), goal_q)
        assert torch.isfinite(grad).all() and (grad.abs() > 0).any()
        assert torch.equal(out.completion_indices[0], out.completion_indices[1])
    finally:
        provider.close()


def test_pretrained_monkeypatch_and_waypoints_shim(
    pt2_bundle: tuple[Path, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bundle_dir, manifest_sha = pt2_bundle
    bundle = ModelBundle.load(bundle_dir)
    spec = replace(
        ec_pretrained.PRETRAINED_BUNDLES["franka_v2"],
        joint_names=bundle.joint_names,
        manifest_sha256=manifest_sha,
        export_sha256={"pt2": bundle.artifacts["pt2"][1]},
    )
    monkeypatch.setattr(ec_pretrained, "PRETRAINED_BUNDLES", {"franka_v2": spec})
    fake_hub = types.ModuleType("huggingface_hub")
    fake_hub.hf_hub_download = lambda **_: pytest.fail("unexpected Hub call")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)

    directory = tmp_path / "pretrained" / "franka" / spec.revision[:12]
    shutil.copytree(bundle_dir, directory)
    assert (
        ec_pretrained.get_cached_bundle_path(
            "franka_v2", format="pt2", cache_dir=tmp_path
        )
        == directory
    )
    loaded = ModelBundle.from_pretrained(
        "franka_v2", format="pt2", cache_dir=tmp_path, local_files_only=True
    )
    assert isinstance(loaded, ModelBundle)
    assert loaded.root == directory

    packed = _tracking_window(
        {"target_position": torch.zeros(2, 1, 3)}, torch.zeros(2, 2), 2
    )
    assert packed["valid"].tolist() == [[True, False]] * 2


def test_delegated_provider_runs_without_private_nmg_package(
    pt2_bundle: tuple[Path, str],
) -> None:
    bundle_dir, manifest_sha = pt2_bundle
    script = """
import importlib.abc
import sys
import torch

blocked = ("nmg", "onnx", "onnxruntime")
orig_finders = list(sys.meta_path)

class HidePackages(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == b or fullname.startswith(b + ".") for b in blocked):
            return None
        for finder in orig_finders:
            find = getattr(finder, "find_spec", None)
            if find is not None:
                spec = find(fullname, path, target)
                if spec is not None:
                    return spec
        return None

    def find_distributions(self, *args, **kwargs):
        for finder in orig_finders:
            find_dist = getattr(finder, "find_distributions", None)
            if find_dist is not None:
                yield from find_dist(*args, **kwargs)

sys.meta_path[:] = [HidePackages()]

from embodichain.planner_registry import create_neural_provider, neural_provider_names
from embodichain.learning.inference import TensorGraphExecutor

assert "nmg" in neural_provider_names()
assert "embodichain.extensions.models.policy.nmg" not in sys.modules
provider = create_neural_provider(
    "nmg",
    {"bundle_path": sys.argv[1], "format": "pt2", "expected_manifest_sha256": sys.argv[2]},
    device="cpu",
)
try:
    assert isinstance(provider.executor, TensorGraphExecutor)
    q = torch.zeros(1, 2, dtype=torch.float32)
    obs = {
        "joint_position": q,
        "tcp_position": torch.zeros(1, 3, dtype=torch.float32),
        "tcp_quaternion": torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float32),
    }
    cmd, _ = provider.step(obs, {"target_joint_position": torch.tensor([[0.2, -0.1]])})
    assert cmd.joint_target.shape == (1, 2)
    assert not any(
        any(name == b or name.startswith(b + ".") for b in blocked)
        for name in sys.modules
    )
finally:
    provider.close()
"""
    res = subprocess.run(
        [sys.executable, "-c", script, str(bundle_dir), manifest_sha],
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stdout + res.stderr
