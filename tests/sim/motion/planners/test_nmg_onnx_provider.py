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

"""Official exported-graph (ONNX / PT2) NMG bundle provider and tracking contract tests."""

from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from embodichain.lab.sim.motion.motion_generator import (
    MotionGenCfg,
    MotionGenOptions,
    MotionGenerator,
)
from embodichain.lab.sim.motion.planners import (
    NeuralPlanOptions,
    NeuralPlanner,
    NeuralPlannerCfg,
    PlanState,
)
from embodichain.lab.sim.sim_manager import SimulationManager
from embodichain.extensions.models.policy.nmg import (
    ModelBundle,
    NeuralMotionGenerator,
    TaskConfig,
)
from embodichain.planner_registry import (
    create_neural_provider,
    register_neural_provider,
)

pytestmark = pytest.mark.no_sim


@pytest.mark.parametrize(
    ("name", "subfolder"),
    [
        ("franka", "v4/franka"),
        ("piper", "v4/piper"),
        ("ur5", "v4/ur5"),
        ("tianji_left", "v4/tianji_left"),
        ("w1_left", "v4/w1_left"),
        ("franka_v3", "v3/franka"),
        ("piper_v3", "v3/piper"),
        ("ur5_v3", "v3/ur5"),
        ("tianji_left_v3", "v3/tianji_left"),
        ("franka_v2", "v2/franka"),
        ("piper_v2", "v2/piper"),
    ],
)
def test_pretrained_download_rejects_corrupt_public_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, subfolder: str
) -> None:
    """A mismatched Hub response must never populate the verified cache."""
    import huggingface_hub

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_bytes(b"{}")

    def download(
        *, repo_id: str, revision: str, filename: str, **kwargs: object
    ) -> str:
        assert repo_id == "GS-World/nmg"
        assert len(revision) == 40
        assert filename == f"{subfolder}/manifest.json"
        return str(corrupt)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    cache = tmp_path / "cache"
    with pytest.raises(ValueError, match="SHA256 mismatch"):
        ModelBundle.from_pretrained(name, format="pt2", cache_dir=cache)
    assert not list(cache.rglob("manifest.json"))


class _Pt2ProportionalController(torch.nn.Module):
    """Proportional-damping controller matching _FakeDualRobot FK x = q[:, 1]."""

    def __init__(self, dof: int) -> None:
        super().__init__()
        proj = torch.zeros(3, dof, dtype=torch.float32)
        if dof >= 2:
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
        q_err = target_joint_position[:, 0] - joint_position
        p_err = (target_position[:, 0] - tcp_position) @ self.pos_proj
        err = q_err * joint_required.to(q_err.dtype) + p_err * position_required.to(
            p_err.dtype
        )
        return (err * 4.0 - joint_velocity * 1.2).clamp(-1.0, 1.0)


def _export_proportional_pt2(path: Path, *, dof: int) -> None:
    batch_dim = torch.export.Dim("batch", min=1, max=32)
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
    program = torch.export.export(
        _Pt2ProportionalController(dof),
        sample_args,
        dynamic_shapes=tuple({0: batch_dim} for _ in sample_args),
    )
    torch.export.save(program, path)


def _export_proportional_onnx(path: Path, *, dof: int) -> None:
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    helper = onnx.helper
    TensorProto = onnx.TensorProto

    float_inputs = [
        ("joint_position", [None, dof]),
        ("joint_velocity", [None, dof]),
        ("tcp_position", [None, 3]),
        ("tcp_quaternion", [None, 4]),
        ("previous_action", [None, dof]),
        ("velocity_limit", [None, dof]),
        ("acceleration_limit", [None, dof]),
        ("target_position", [None, 1, 3]),
        ("target_quaternion", [None, 1, 4]),
        ("target_joint_position", [None, 1, dof]),
    ]
    bool_inputs = [
        ("valid", [None, 1]),
        ("position_required", [None, 1]),
        ("orientation_required", [None, 1]),
        ("joint_required", [None, 1]),
        ("stop_required", [None, 1]),
    ]
    inputs = [
        helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
        for name, shape in float_inputs
    ] + [
        helper.make_tensor_value_info(name, TensorProto.BOOL, shape)
        for name, shape in bool_inputs
    ]
    outputs = [
        helper.make_tensor_value_info(
            "normalized_action", TensorProto.FLOAT, [None, dof]
        )
    ]

    axes_1 = helper.make_tensor("axes_1", TensorProto.INT64, [1], [1])
    gain_p = helper.make_tensor("gain_p", TensorProto.FLOAT, [], [4.0])
    gain_d = helper.make_tensor("gain_d", TensorProto.FLOAT, [], [1.2])
    clip_lo = helper.make_tensor("clip_lo", TensorProto.FLOAT, [], [-1.0])
    clip_hi = helper.make_tensor("clip_hi", TensorProto.FLOAT, [], [1.0])
    pos_proj = helper.make_tensor(
        "pos_proj",
        TensorProto.FLOAT,
        [3, dof],
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0][: 3 * dof],
    )

    nodes = [
        helper.make_node(
            "Squeeze", ["target_joint_position", "axes_1"], ["target_q_sq"]
        ),
        helper.make_node("Squeeze", ["target_position", "axes_1"], ["target_p_sq"]),
        helper.make_node("Sub", ["target_q_sq", "joint_position"], ["q_err"]),
        helper.make_node("Sub", ["target_p_sq", "tcp_position"], ["p_err"]),
        helper.make_node("MatMul", ["p_err", "pos_proj"], ["p_q_err"]),
        helper.make_node(
            "Cast", ["joint_required"], ["j_mask_f"], to=TensorProto.FLOAT
        ),
        helper.make_node(
            "Cast", ["position_required"], ["p_mask_f"], to=TensorProto.FLOAT
        ),
        helper.make_node("Mul", ["q_err", "j_mask_f"], ["masked_q_err"]),
        helper.make_node("Mul", ["p_q_err", "p_mask_f"], ["masked_p_err"]),
        helper.make_node("Add", ["masked_q_err", "masked_p_err"], ["err"]),
        helper.make_node("Mul", ["err", "gain_p"], ["p_term"]),
        helper.make_node("Mul", ["joint_velocity", "gain_d"], ["d_term"]),
        helper.make_node("Sub", ["p_term", "d_term"], ["raw_u"]),
        helper.make_node(
            "Clip", ["raw_u", "clip_lo", "clip_hi"], ["normalized_action"]
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "proportional_nmg_fixture",
        inputs,
        outputs,
        initializer=[axes_1, gain_p, gain_d, clip_lo, clip_hi, pos_proj],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=9
    )
    onnx.save(model, path)


def _write_proportional_bundle(
    root: Path, *, fmt: str, dof: int = 2
) -> tuple[Path, str]:
    """Write a valid 15-input proportional-PD PT2 or ONNX ModelBundle in ``root``."""
    root.mkdir(parents=True, exist_ok=True)
    art_filename = f"policy.{fmt}"
    art_path = root / art_filename
    if fmt == "onnx":
        _export_proportional_onnx(art_path, dof=dof)
    elif fmt == "pt2":
        _export_proportional_pt2(art_path, dof=dof)
    else:
        raise ValueError(f"Unsupported test fixture format {fmt!r}")
    art_sha = hashlib.sha256(art_path.read_bytes()).hexdigest()

    joint_names = [f"j{i}" for i in range(dof)]
    shapes = {
        "joint_position": ["batch", dof],
        "joint_velocity": ["batch", dof],
        "tcp_position": ["batch", 3],
        "tcp_quaternion": ["batch", 4],
        "previous_action": ["batch", dof],
        "velocity_limit": ["batch", dof],
        "acceleration_limit": ["batch", dof],
        "target_position": ["batch", 1, 3],
        "target_quaternion": ["batch", 1, 4],
        "target_joint_position": ["batch", 1, dof],
        "valid": ["batch", 1],
        "position_required": ["batch", 1],
        "orientation_required": ["batch", 1],
        "joint_required": ["batch", 1],
        "stop_required": ["batch", 1],
    }
    manifest = {
        "schema_version": 1,
        "input_contract": "nmg-physical-inputs",
        "model": {
            "type": "ConstraintPolicy",
            "parameters": {
                "future_mode": "current_only",
                "window_capacity": 1,
            },
        },
        "control": {
            "joint_names": joint_names,
            "lower": [-2.0] * dof,
            "upper": [2.0] * dof,
            "velocity_limit_rad_s": [2.0] * dof,
            "acceleration_limit_rad_s2": [4.0] * dof,
            "control_dt_s": 0.05,
            "workspace_scale_m": 1.0,
            "tcp_link": "tool",
            "policy_reference_link": "base",
            "tcp_offset": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            "policy_reference_offset": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        },
        "tensor_signature": {
            "inputs": {
                name: {
                    "dtype": (
                        "bool"
                        if name
                        in {
                            "valid",
                            "position_required",
                            "orientation_required",
                            "joint_required",
                            "stop_required",
                        }
                        else "float32"
                    ),
                    "shape": shape,
                }
                for name, shape in shapes.items()
            },
            "outputs": {
                "normalized_action": {"dtype": "float32", "shape": ["batch", dof]}
            },
        },
        "action": {
            "kind": "governed_second_order_joint_velocity",
            "normalized_range": [-1.0, 1.0],
            "bounds_source": "kinodynamics.feasible_velocity_bounds",
            "integration": "trapezoidal_constant_acceleration",
        },
        "units": {
            "position": "m",
            "joint_position": "rad",
            "joint_velocity": "rad/s",
            "joint_acceleration": "rad/s^2",
            "time": "s",
            "quaternion": "xyzw",
        },
        "supported_modalities": ["JOINT", "POSITION", "ORIENTATION", "FULL_POSE"],
        "artifacts": {
            fmt: {
                "file": art_filename,
                "sha256": art_sha,
                "supports_autograd": fmt == "pt2",
                "batch_size_range": [1, 32],
            }
        },
    }
    manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
    (root / "manifest.json").write_bytes(manifest_bytes)
    return root, hashlib.sha256(manifest_bytes).hexdigest()


@pytest.fixture(params=["pt2", "onnx"], scope="module")
def bundle_fixture(request, tmp_path_factory) -> tuple[Path, str, str]:
    fmt = request.param
    root = tmp_path_factory.mktemp(f"nmg_{fmt}_bundle")
    bundle_dir, manifest_sha = _write_proportional_bundle(root, fmt=fmt)
    return bundle_dir, manifest_sha, fmt


class _FakeDualRobot:
    device = torch.device("cpu")
    num_instances = 1
    joint_names = ["left_j0", "left_j1", "right_j0", "right_j1"]
    control_parts = {"left": [0, 1], "right": [2, 3]}
    mimic_ids = ()
    mimic_parents = ()
    mimic_multipliers = ()

    def get_joint_ids(self, name):
        return self.control_parts[name]

    def get_qpos(self, name=None):
        return torch.zeros(1, 4 if name is None else 2)

    def get_qpos_limits(self, name, env_ids):
        return torch.tensor([-2.0, 2.0]).repeat(len(env_ids), 2, 1)

    def get_solver(self, name):
        return SimpleNamespace(
            end_link_name=f"{name}_tool", get_tcp=lambda: torch.eye(4)
        )

    def get_link_pose(self, name, env_ids, to_matrix):
        return torch.eye(4).repeat(len(env_ids), 1, 1)

    def get_qvel_limits(self, *, joint_ids):
        return torch.full((self.num_instances, len(joint_ids)), 2.0)

    def compute_fk(self, qpos, name, env_ids, to_matrix):
        pose = torch.eye(4).repeat(len(env_ids), 1, 1)
        pose[:, 0, 3] = qpos[:, 1]
        return pose

    def compute_batch_fk(self, qpos, name, env_ids=None, to_matrix=True):
        rows = 1 if env_ids is None else len(env_ids)
        pose = torch.eye(4).view(1, 1, 4, 4).repeat(rows, qpos.shape[1], 1, 1)
        pose[:, :, 0, 3] = qpos[:, :, 1]
        return pose


def test_extension_provider_plans_single_and_synchronized_arms(
    bundle_fixture, monkeypatch
):
    import embodichain.planner_registry as registry

    bundle_dir, manifest_sha, fmt = bundle_fixture
    monkeypatch.setattr(registry, "_PROVIDERS", {})
    robot = _FakeDualRobot()
    monkeypatch.setattr(
        SimulationManager,
        "get_instance",
        lambda *_: SimpleNamespace(get_robot=lambda uid: robot),
    )
    bindings = {
        part: {
            "joint_names": [f"{part}_j0", f"{part}_j1"],
            "reference_link": f"{part}_base",
            "tcp_link": f"{part}_tool",
        }
        for part in ("left", "right")
    }
    gen = MotionGenerator(
        MotionGenCfg(
            planner_cfg=NeuralPlannerCfg(
                robot_uid="robot",
                provider="nmg",
                provider_config={
                    "bundle_path": str(bundle_dir),
                    "format": fmt,
                    "expected_manifest_sha256": manifest_sha,
                    "bindings": bindings,
                    "task_config": {"goal_capacity": 8, "steps_per_goal": 60},
                    "trajectory": {"dt": 0.01},
                },
            )
        )
    )
    try:
        pose_target = torch.eye(4).unsqueeze(0)
        pose_target[:, 0, 3] = 0.25
        result = gen.generate(
            [
                PlanState.from_qpos(torch.tensor([[0.15, -0.10]])),
                PlanState.from_xpos(pose_target),
            ],
            MotionGenOptions(
                control_part="left",
                plan_opts=NeuralPlanOptions(waypoint_modalities=["joint", "pose"]),
            ),
        )
        assert result.success.tolist() == [True]
        assert gen.planner.model_spec.identity == manifest_sha
        # 50 ms rollout upsampled by 5x onto dt=0.01 s.
        upsampled_len = int(result.policy_rollout_lengths[0].item())
        assert (upsampled_len - 1) % 5 == 0 and upsampled_len < 601
        assert result.policy_rollout_positions.shape[1] == 2 * 60 * 5 + 1
        # Model defaults apply only to the solved trajectory. Waypoint visits
        # remain exact rest boundaries even after policy upsampling.
        assert result.velocities.abs().max() <= 2.0 + 1e-6
        assert result.accelerations.abs().max() <= 4.0 + 1e-6
        visits = result.waypoint_indices[0]
        torch.testing.assert_close(
            result.positions[0, visits].float(),
            result.policy_rollout_positions[0, result.policy_waypoint_indices[0]],
        )
        torch.testing.assert_close(
            result.velocities[0, visits], torch.zeros_like(result.velocities[0, visits])
        )
        torch.testing.assert_close(
            result.positions[0, -1].float(),
            torch.tensor([0.15, 0.25]),
            atol=1.2e-2,
            rtol=0.0,
        )

        # Synchronized dual-arm barrier planning with unequal distances.
        paired = gen.planner.plan_multi_part(
            {
                "left": [PlanState.from_qpos(torch.tensor([[0.05, 0.0]]))],
                "right": [PlanState.from_qpos(torch.tensor([[0.35, -0.20]]))],
            },
            synchronize_waypoints=True,
        )
        assert paired["left"].success.tolist() == [True]
        assert paired["right"].success.tolist() == [True]
        assert torch.equal(
            paired["left"].waypoint_indices, paired["right"].waypoint_indices
        )

        # Identical timing constraints change the raw rollout only on opt-in.
        target = [PlanState.from_qpos(torch.tensor([[0.25, 0.0]]))]
        bounds = {"velocity": 0.5, "acceleration": 2.0}
        inputs = []
        gen.planner.provider.register_forward_pre_hook(
            lambda _, args: inputs.append(args[0])
        )
        for apply in (False, True):
            inputs.clear()
            plan = gen.planner.plan(
                target,
                NeuralPlanOptions(
                    control_part="left",
                    constraints=bounds,
                    apply_limits_to_policy=apply,
                ),
            )
            assert plan.is_all_success()
            assert plan.velocities.abs().max() <= bounds["velocity"] + 1e-6
            assert plan.accelerations.abs().max() <= bounds["acceleration"] + 1e-6
            speed, accel = (0.5, 2.0) if apply else (2.0, 4.0)
            assert (inputs[0]["velocity_limit"] == speed).all()
            assert (inputs[0]["acceleration_limit"] == accel).all()
            # The fixture saturates on joint 0. Check the first 50 ms tick
            # before retiming, allowing for the integration guard margin.
            first = plan.policy_rollout_positions[0, 5, 0]
            assert first.item() == pytest.approx(0.5 * accel * 0.05**2, rel=0.01)
    finally:
        gen.planner.close()


def test_extension_provider_runs_without_private_nmg_package(bundle_fixture):
    bundle_dir, manifest_sha, fmt = bundle_fixture
    script = """
import importlib.abc
import sys
import torch

fmt = sys.argv[3]
blocked = ("nmg", "onnx", "onnxruntime") if fmt == "pt2" else ("nmg",)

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
from embodichain.learning.inference.neural_planning import NeuralPlanRequest

assert "nmg" in neural_provider_names()
assert "embodichain.extensions.models.policy.nmg" not in sys.modules
provider = create_neural_provider(
    "nmg",
    {
        "bundle_path": sys.argv[1],
        "format": fmt,
        "expected_manifest_sha256": sys.argv[2],
        "trajectory": {"dt": 0.01},
    },
    device="cpu",
)
try:
    from embodichain.extensions.models.policy.nmg import NeuralMotionGenerator
    assert isinstance(provider, NeuralMotionGenerator)
    q0 = torch.zeros(1, 2, dtype=torch.float32)
    goal_q = torch.tensor([[[0.2, -0.15]]], dtype=torch.float32)
    goal_p = torch.zeros(1, 1, 3, dtype=torch.float32)
    goal_quat = torch.tensor([[[0.0, 0.0, 0.0, 1.0]]], dtype=torch.float32)
    mask = torch.tensor([[[False, False, True]]], dtype=torch.bool)
    count = torch.tensor([1], dtype=torch.int64)
    def fk(q):
        pose = torch.eye(4, dtype=torch.float32).unsqueeze(0).repeat(q.shape[0], 1, 1)
        pose[:, 0, 3] = q[:, 1]
        return pose
    out = provider.plan(
        NeuralPlanRequest(q0, goal_q, goal_p, goal_quat, mask, count, (("arm", 0),), ((0,),), fk)
    )
    assert out.success.tolist() == [True]
    assert not any(
        any(name == b or name.startswith(b + ".") for b in blocked)
        for name in sys.modules
    )
finally:
    provider.close()
"""
    res = subprocess.run(
        [sys.executable, "-c", script, str(bundle_dir), manifest_sha, fmt],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert res.returncode == 0, res.stdout + res.stderr


def test_extension_provider_selection_and_bundle_validation(
    bundle_fixture, monkeypatch, tmp_path
):
    import embodichain.planner_registry as registry

    bundle_dir, manifest_sha, fmt = bundle_fixture
    monkeypatch.setattr(registry, "_PROVIDERS", {})
    bundle = ModelBundle.load(bundle_dir, expected_manifest_sha256=manifest_sha)
    assert bundle.resolve_format() == fmt

    with pytest.raises(ValueError, match="Manifest SHA256 mismatch"):
        ModelBundle.load(bundle_dir, expected_manifest_sha256="0" * 64)
    with pytest.raises(ValueError, match="format='onnx' or 'pt2'"):
        create_neural_provider(
            "nmg",
            {"bundle_path": str(bundle_dir), "format": "weights"},
            device="cpu",
        )
    with pytest.raises(ValueError, match="exactly one"):
        create_neural_provider("nmg", {}, device="cpu")

    # Discovery does not reserve a name against an explicit application override.
    register_neural_provider("nmg", lambda cfg, *, device: ("custom", cfg, device))
    assert create_neural_provider("nmg", {"k": 1}, device="cpu") == (
        "custom",
        {"k": 1},
        "cpu",
    )

    # Tampering with policy.<fmt> fails SHA256 verification.
    tampered_dir = tmp_path / "tampered_bundle"
    shutil.copytree(bundle_dir, tampered_dir)
    (tampered_dir / f"policy.{fmt}").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="Artifact SHA256 mismatch"):
        ModelBundle.load(tampered_dir)


def test_tracking_uses_new_targets_and_explicit_history(bundle_fixture) -> None:
    """Mixed targets share a forward call, with independent per-row feedback."""
    bundle_dir, _, fmt = bundle_fixture
    q = torch.zeros(2, 2)
    observation = {
        "joint_position": q,
        "tcp_position": torch.zeros(2, 3),
        "tcp_quaternion": torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 2),
    }
    target = torch.full_like(q, 0.1, requires_grad=True)
    with NeuralMotionGenerator.from_bundle(
        bundle_dir, format=fmt, enable_grad=fmt == "pt2"
    ) as model:
        inputs = []
        model.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
        first, history = model.step(observation, {"target_joint_position": target})
        assert not inputs[0]["stop_required"].any()
        assert first.normalized_action.requires_grad == (fmt == "pt2")
        # Hold the measured configuration fixed. The first target can influence
        # the second command only through the returned state.
        updated = {
            "target_joint_position": -target.detach()[:, None],
            "target_position": torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]]),
            "joint_required": torch.tensor([True, False]),
            "position_required": torch.tensor([[False], [True]]),
            "stop_required": torch.tensor([False, True]),
        }
        second, _ = model.step(observation, updated, history)
        assert len(inputs) == 2
        assert inputs[1]["stop_required"].tolist() == [[False], [True]]
        torch.testing.assert_close(
            inputs[1]["previous_action"], first.normalized_action
        )
        torch.testing.assert_close(
            inputs[1]["joint_velocity"], first.joint_velocity_target
        )
        assert second.normalized_action[0, 0] < 0 < second.normalized_action[1, 1]
        if fmt == "pt2":
            (gradient,) = torch.autograd.grad(second.joint_target[0].sum(), target)
            assert torch.isfinite(gradient).all() and (gradient[0] != 0).all()
            assert torch.count_nonzero(gradient[1]) == 0

        # Branch from the same history with measured velocity. An invalid
        # reference brakes just that row, without applying policy acceleration.
        measured = torch.full_like(q, 0.4)
        with torch.no_grad():
            cmd, paused = model.step(
                {**observation, "joint_velocity": measured},
                {**updated, "valid": torch.tensor([False, True])},
                history,
            )
        assert not cmd.joint_target.requires_grad
        torch.testing.assert_close(inputs[-1]["joint_velocity"], measured)
        torch.testing.assert_close(
            inputs[-1]["previous_action"], first.normalized_action
        )
        assert (cmd.joint_velocity_target[0] < measured[0]).all()
        assert (cmd.joint_velocity_target[0] > 0).all()
        assert not paused.previous_action[0].any() and paused.previous_action[1].any()
        with pytest.raises(ValueError, match="window_capacity"):
            model.step(observation, {"target_position": torch.zeros(2, 2, 3)})
        with pytest.raises(ValueError, match="target_position"):
            model.step(observation, {"target_position": torch.zeros(2, 4)})
        with pytest.raises(ValueError, match="stop_required"):
            model.step(observation, {**updated, "stop_required": torch.ones(2)})


def test_tracking_limits_are_per_call_and_per_stream(bundle_fixture) -> None:
    """The same requested limits condition the graph and bound the next command."""
    path, _, fmt = bundle_fixture
    q = torch.zeros(2, 2)
    obs = {
        "joint_position": q,
        "tcp_position": torch.zeros(2, 3),
        "tcp_quaternion": torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 2),
    }
    target = {"target_joint_position": torch.ones_like(q)}
    with NeuralMotionGenerator.from_bundle(
        path, format=fmt, enable_grad=fmt == "pt2"
    ) as model:
        inputs = []
        model.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
        speed = torch.tensor([[0.01, 0.2], [0.2, 0.01]], requires_grad=True)
        accel = [0.5, 1.0]
        cmd, state = model.step(
            obs, target, velocity_limit=speed, acceleration_limit=accel
        )
        torch.testing.assert_close(inputs[-1]["velocity_limit"], speed)
        torch.testing.assert_close(
            inputs[-1]["acceleration_limit"], torch.tensor([accel] * 2)
        )
        # Full action from rest hits the tighter of speed and one step of acceleration.
        expected = torch.minimum(speed, torch.tensor(accel) * model.bundle.control_dt_s)
        torch.testing.assert_close(
            cmd.joint_velocity_target, expected, rtol=0.01, atol=0
        )
        if fmt == "pt2":
            (grad,) = torch.autograd.grad(cmd.joint_target.sum(), speed)
            assert torch.isfinite(grad).all() and grad[0, 0] > 0
        model.step(obs, target, state, velocity_limit=0.3)
        assert (inputs[-1]["velocity_limit"] == 0.3).all()
        assert (inputs[-1]["acceleration_limit"] == 4.0).all()
        model.step(obs, target)
        assert (inputs[-1]["velocity_limit"] == 2.0).all()
        for invalid in (0.0, float("nan"), [1.0, 2.0, 3.0]):
            with pytest.raises(ValueError, match="acceleration_limit"):
                model.step(obs, target, acceleration_limit=invalid)


def test_tracking_samples_join_drive_targets_across_feedback(bundle_fixture) -> None:
    """One 50 ms policy action supplies five distinct 10 ms drive targets."""
    path, _, fmt = bundle_fixture
    q = torch.zeros(2, 2)
    obs = {
        "joint_position": q,
        "tcp_position": torch.zeros(2, 3),
        "tcp_quaternion": torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 2),
    }
    goal = torch.tensor([[0.15, -0.1], [-0.1, 0.15]], requires_grad=True)
    target = {"target_joint_position": goal}
    with NeuralMotionGenerator.from_bundle(
        path, format=fmt, enable_grad=fmt == "pt2"
    ) as model:
        raw, _ = model.step(obs, target)
        assert raw.joint_position_samples is None and raw.joint_velocity_samples is None
        for invalid in (0.0, 0.02, 0.1, float("nan")):
            with pytest.raises(ValueError, match="sample_dt"):
                model.step(obs, target, sample_dt=invalid)

        first, history = model.step(obs, target, sample_dt=0.01)
        # From rest under constant acceleration, position grows quadratically.
        fraction = torch.arange(1, 6).view(1, 5, 1) / 5
        torch.testing.assert_close(
            first.joint_position_samples, raw.joint_target[:, None] * fraction.square()
        )
        torch.testing.assert_close(
            first.joint_velocity_samples, raw.joint_velocity_target[:, None] * fraction
        )
        assert torch.equal(first.joint_position_samples[:, -1], raw.joint_target)
        assert torch.equal(
            first.joint_velocity_samples[:, -1], raw.joint_velocity_target
        )

        # Even if the measured arm lags behind at q=0, interpolate from the
        # last sent endpoint. The policy still observes the measured position.
        second, _ = model.step(obs, target, history, sample_dt=0.01)
        direct, _ = model.step(obs, target, history)
        assert torch.equal(second.joint_position_samples[:, -1], direct.joint_target)
        assert torch.equal(
            second.joint_velocity_samples[:, -1], direct.joint_velocity_target
        )
        velocity = torch.cat(
            (raw.joint_velocity_target[:, None], second.joint_velocity_samples), dim=1
        )
        assert velocity.diff(dim=1).abs().max() <= 4.0 * 0.01
        displacement = (velocity[:, 1:] + velocity[:, :-1]) * 0.005
        positions = torch.cat(
            (raw.joint_target[:, None], second.joint_position_samples), dim=1
        )
        correction = positions.diff(dim=1) - displacement
        torch.testing.assert_close(correction, correction[:, :1].expand_as(correction))
        if fmt == "pt2":
            (grad,) = torch.autograd.grad(
                second.joint_position_samples[0, 0].sum(), goal
            )
            assert torch.isfinite(grad).all() and grad[0].abs().max() > 0
            assert torch.count_nonzero(grad[1]) == 0


def test_sampled_reversal_with_lagging_velocity(bundle_fixture) -> None:
    """The policy sees measured velocity while the drive ramps from its last target."""
    path, _, fmt = bundle_fixture
    q = torch.zeros(1, 2)
    obs = {
        # The second joint starts far enough from rest that the two velocity
        # constraints cannot overlap after feedback falls to zero.
        "joint_velocity": torch.tensor([[0.0, 0.4]]),
        "joint_position": q,
        "tcp_position": torch.zeros(1, 3),
        "tcp_quaternion": torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
    }
    limits = dict(velocity_limit=0.6, acceleration_limit=1.5, sample_dt=0.01)
    with NeuralMotionGenerator.from_bundle(path, format=fmt) as model:
        first, state = model.step(obs, {"target_joint_position": q + 1}, **limits)
        obs.update(joint_position=first.joint_target, joint_velocity=q)
        target = {"target_joint_position": q - 1}
        inputs = []
        model.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
        second, history = model.step(obs, target, state, **limits)
        torch.testing.assert_close(inputs[0]["joint_velocity"], q)
        references = torch.cat(
            (first.joint_velocity_target[:, None], second.joint_velocity_samples), dim=1
        )
        assert (references.diff(dim=1).abs() <= 1.5 * 0.01).all()
        assert (second.joint_velocity_target < first.joint_velocity_target).all()
        torch.testing.assert_close(references[:, -1], second.joint_velocity_target)
        torch.testing.assert_close(history.joint_velocity, second.joint_velocity_target)
        torch.testing.assert_close(
            second.joint_target,
            first.joint_target
            + 0.5 * model.bundle.control_dt_s * (q + history.joint_velocity),
        )


def test_tracking_brakes_within_acceleration_limit_at_joint_stops(
    bundle_fixture,
) -> None:
    """A feedback jump can leave too little room for a full stop in one tick."""
    path, _, fmt = bundle_fixture
    with NeuralMotionGenerator.from_bundle(path, format=fmt) as model:
        # The fixture's joint limits are ±2 rad. Approach both stops at once.
        v = torch.tensor([[0.4, -0.4]])
        obs = {
            "joint_position": torch.tensor([[1.999, -1.999]]),
            "joint_velocity": v,
            "tcp_position": torch.zeros(1, 3),
            "tcp_quaternion": torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
        }
        accel = 1.5
        cmd, _ = model.step(
            obs,
            {"target_joint_position": torch.zeros_like(v)},
            velocity_limit=0.6,
            acceleration_limit=accel,
            sample_dt=0.01,
        )
        assert (cmd.joint_target.abs() <= 2.0).all()
        assert (cmd.joint_position_samples.abs() <= 2.0).all()
        assert (cmd.joint_velocity_target.abs() < v.abs()).all()
        assert (
            cmd.joint_velocity_target - v
        ).abs().max() <= accel * model.bundle.control_dt_s


def test_tracking_and_waypoints_share_the_provider_graph(
    bundle_fixture, monkeypatch
) -> None:
    """A fixed rollout must not overwrite an independent stream or reload the graph."""
    path, _, fmt = bundle_fixture
    provider = create_neural_provider(
        "nmg", {"bundle_path": str(path), "format": fmt}, device="cpu"
    )
    assert isinstance(provider, NeuralMotionGenerator)
    with provider as model:
        monkeypatch.setattr(
            ModelBundle, "load_executor", lambda *a, **kw: pytest.fail("reloaded graph")
        )
        q = torch.zeros(1, 2)
        xyz = torch.zeros(1, 3)
        quat = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
        observation = dict(joint_position=q, tcp_position=xyz, tcp_quaternion=quat)
        _, state = model.step(
            observation, {"target_joint_position": q, "stop_required": True}
        )
        goal = torch.tensor([[0.16, -0.12]])
        rollout = model.rollout(
            initial_q=q,
            targets=[{"target_joint_position": goal}],
            forward_kinematics=lambda joints: torch.eye(4).unsqueeze(0),
        )
        assert rollout.success.all()
        assert rollout.forward_calls == rollout.steps.item()
        # Resume from the retained state and drive the same target one tick at
        # a time. The continuous path and the final tolerance must agree.
        for i in range(1, rollout.lengths.item()):
            cmd, state = model.step(
                observation,
                {"target_joint_position": goal, "stop_required": True},
                state,
            )
            torch.testing.assert_close(cmd.joint_target, rollout.positions[:, i])
            observation["joint_position"] = cmd.joint_target
        assert (
            cmd.joint_target - goal
        ).abs().max() <= model.task_config.joint_tolerance_rad
        assert (
            state.joint_velocity.abs().max()
            <= model.task_config.stop_velocity_tolerance_rad_s
        )
    with pytest.raises(RuntimeError, match="closed"):
        model.step(observation, {"target_joint_position": goal}, state)


def test_rollout_advances_groups_independently(bundle_fixture) -> None:
    """An early arrival waits for its partner while a third row advances."""
    path, _, fmt = bundle_fixture
    q = torch.zeros(3, 2)
    target = torch.tensor([[0.0, 0.0], [0.15, 0.0], [0.0, 0.0]], requires_grad=True)
    with NeuralMotionGenerator.from_bundle(
        path, format=fmt, enable_grad=fmt == "pt2"
    ) as model:
        result = model.rollout(
            initial_q=q,
            targets=[{"target_joint_position": target}, {"target_joint_position": q}],
            forward_kinematics=lambda joints: torch.eye(4).expand(len(joints), -1, -1),
            groups=((0, 1), (2,)),
        )
        assert result.success.all()
        assert result.arrival_indices[0, 0] == 1
        assert result.arrival_indices[1, 0] > 1
        assert result.completion_indices[0, 0] == result.arrival_indices[1, 0]
        assert torch.equal(result.completion_indices[0], result.completion_indices[1])
        assert result.completion_indices[2].tolist() == [1, 2]
        assert result.lengths[2] == 3
        assert result.positions.requires_grad == (fmt == "pt2")
        if fmt == "pt2":
            (grad,) = torch.autograd.grad(result.positions[1, 1, 0], target)
            assert torch.isfinite(grad).all() and grad[1, 0] > 0
            assert not grad[[0, 2]].any()


def test_rollout_rechecks_group_while_an_early_arm_brakes(bundle_fixture) -> None:
    """A first visit survives drift, but release requires both arms in tolerance."""
    path, _, fmt = bundle_fixture
    q = torch.zeros(2, 2)

    def run(budget, targets, speed, accel):
        with NeuralMotionGenerator.from_bundle(
            path, format=fmt, task_config=TaskConfig(steps_per_goal=budget)
        ) as model:
            return model.rollout(
                initial_q=q,
                targets=[{"target_joint_position": targets}],
                forward_kinematics=lambda joints: torch.eye(4).expand(
                    len(joints), -1, -1
                ),
                groups=((0, 1),),
                velocity_limit=speed,
                acceleration_limit=accel,
            )

    # Both arms visit the goal before the deadline, but never at the same time.
    expired = run(75, torch.tensor([[0.108, 0.0], [0.195, 0.0]]), 0.07, 0.08)
    assert (expired.arrival_indices >= 0).all()
    assert not expired.success.any()
    assert (expired.completion_indices == -1).all()

    # Here the first arm leaves tolerance and has time to track its goal again.
    goals = torch.tensor([[0.07, 0.0], [0.19, 0.0]])
    result = run(120, goals, 0.1, 0.2)
    assert result.success.all()
    first = result.arrival_indices[0, 0]
    end = result.completion_indices[0, 0]
    assert (result.completion_indices == end).all()
    errors = (result.positions - goals[:, None]).abs().amax(dim=2)
    assert errors[0, first] <= 0.01
    assert errors[0, first:end].max() > 0.01
    assert (errors[:, end] <= 0.01).all()


def test_rollout_fly_through_advances_on_returned_samples(
    bundle_fixture, monkeypatch
) -> None:
    """Two intermediate goals are crossed within the first 50 ms policy tick."""
    path, _, fmt = bundle_fixture
    config = TaskConfig(
        steps_per_goal=1,
        position_tolerance_m=1e-4,
        joint_tolerance_rad=1e-4,
    )

    def fk(q: torch.Tensor) -> torch.Tensor:
        pose = torch.eye(4).repeat(len(q), 1, 1)
        pose[:, 0, 3] = q[:, 0]
        return pose

    # Accelerate at ~4 rad/s² until both waypoints have been visited, then
    # brake to a stop. One row tracks TCP position, the other tracks joints.
    def action(inputs: dict[str, torch.Tensor]) -> torch.Tensor:
        return torch.where(inputs["stop_required"][:, :1], -1.0, 1.0).expand(-1, 2)

    goals = torch.tensor([0.0008, 0.0032, 0.01])
    xyz = torch.zeros(2, 3, 3)
    xyz[:, :, 0] = goals
    mask = torch.tensor([[True, False, False], [False, False, True]])
    with NeuralMotionGenerator.from_bundle(
        path, format=fmt, task_config=config
    ) as model:
        monkeypatch.setattr(model, "forward", action)
        result = model.rollout(
            initial_q=torch.zeros(2, 2),
            goal_position=xyz,
            goal_quaternion=torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(2, 3, 4),
            goal_joint_position=goals.view(1, 3, 1).expand(2, 3, 2),
            goal_mask=mask[:, None, :].expand(2, 3, 3),
            goal_count=torch.tensor([3, 3]),
            goal_stop_required=torch.tensor([[False, False, True]]).expand(2, 3),
            forward_kinematics=fk,
            sample_dt=0.01,
            groups=((0, 1),),
        )
    assert result.success.all()
    assert result.forward_calls == 2
    assert result.lengths.tolist() == [11, 11]
    assert result.arrival_indices.tolist() == [[2, 4, 10], [2, 4, 10]]
    assert torch.equal(result.completion_indices, result.arrival_indices)
    torch.testing.assert_close(
        result.positions[:, [2, 4, 10], 0], goals.expand(2, 3), atol=1e-4, rtol=0
    )


def test_rollout_preserves_per_row_timeouts_and_padding(bundle_fixture) -> None:
    """A timed-out row holds its last sample and never records a false arrival."""
    path, _, fmt = bundle_fixture
    goals = torch.zeros(2, 2, 2)
    goals[0, 0, 0] = 1.0
    with NeuralMotionGenerator.from_bundle(
        path,
        format=fmt,
        task_config=TaskConfig(steps_per_goal=1),
    ) as model:
        result = model.rollout(
            torch.zeros(2, 2),
            torch.zeros(2, 2, 3),
            torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(2, 2, 4),
            goals,
            torch.tensor([False, False, True]).expand(2, 2, 3),
            torch.tensor([1, 2]),
            lambda joints: torch.eye(4).expand(len(joints), -1, -1),
            sample_dt=model.bundle.control_dt_s / 2,
        )
        assert result.success.tolist() == [False, True]
        assert result.lengths.tolist() == [3, 5]
        assert result.arrival_indices.tolist() == [[-1, -1], [2, 4]]
        assert torch.equal(result.arrival_indices, result.completion_indices)
        torch.testing.assert_close(
            result.positions[0, 2:], result.positions[0, 2].expand(3, -1)
        )


@pytest.mark.parametrize("robot", ["franka", "piper"])
def test_v2_reuses_verified_legacy_cache(
    bundle_fixture, robot: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the pre-v3 verified directory is available on an offline machine."""
    import huggingface_hub
    from embodichain.extensions.models.policy.nmg import pretrained

    path, digest, fmt = bundle_fixture
    name = f"{robot}_v2"
    bundle = ModelBundle.load(path)
    spec = replace(
        pretrained.PRETRAINED_BUNDLES[name],
        joint_names=bundle.joint_names,
        manifest_sha256=digest,
        export_sha256={fmt: bundle.artifacts[fmt][1]},
    )
    monkeypatch.setattr(pretrained, "PRETRAINED_BUNDLES", {name: spec})
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda **_: pytest.fail("unexpected Hub call"),
    )
    directory = tmp_path / "pretrained" / robot / spec.revision[:12]
    shutil.copytree(path, directory)
    assert (
        pretrained.get_cached_bundle_path(name, format=fmt, cache_dir=tmp_path)
        == directory
    )
    loaded = ModelBundle.from_pretrained(
        name, format=fmt, cache_dir=tmp_path, local_files_only=True
    )
    assert loaded.root == directory


def test_pt2_pretrained_selection_and_action_gradients(tmp_path, monkeypatch):
    """A cached ONNX sibling must not replace an explicitly requested PT2 graph."""
    import huggingface_hub
    from embodichain.extensions.models.policy.nmg import pretrained

    root, _ = _write_proportional_bundle(tmp_path / "both", fmt="pt2")
    manifest = root / "manifest.json"
    data = json.loads(manifest.read_bytes())
    onnx = root / "policy.onnx"
    onnx.write_bytes(b"unused ONNX sibling")
    data["artifacts"]["onnx"] = {
        "file": onnx.name,
        "sha256": hashlib.sha256(onnx.read_bytes()).hexdigest(),
        "supports_autograd": False,
        "batch_size_range": [1, 32],
    }
    manifest.write_text(json.dumps(data))
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    spec = pretrained.PretrainedBundleSpec(
        repo_id="example/fixture",
        revision="d" * 40,
        subfolder="v2/fixture",
        joint_names=tuple(data["control"]["joint_names"]),
        manifest_sha256=digest,
        export_sha256={
            key: entry["sha256"] for key, entry in data["artifacts"].items()
        },
    )
    monkeypatch.setattr(pretrained, "PRETRAINED_BUNDLES", {"fixture": spec})
    downloads = []

    def download(*, repo_id, revision, filename, local_files_only, **kwargs):
        assert (repo_id, revision) == (spec.repo_id, spec.revision)
        assert local_files_only
        downloads.append(filename)
        return str(root / Path(filename).name)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    cache = tmp_path / "cache"
    for fmt in ("onnx", "pt2"):
        assert (
            pretrained.get_cached_bundle_path("fixture", format=fmt, cache_dir=cache)
            is None
        )
        directory = pretrained.download_pretrained_bundle(
            "fixture", format=fmt, cache_dir=cache, local_files_only=True
        )
        assert (
            pretrained.get_cached_bundle_path("fixture", format=fmt, cache_dir=cache)
            == directory
        )
    assert downloads == [
        "v2/fixture/manifest.json",
        "v2/fixture/policy.onnx",
        "v2/fixture/policy.pt2",
    ]
    (directory / "policy.pt2").write_bytes(b"damaged")
    assert (
        pretrained.get_cached_bundle_path("fixture", format="pt2", cache_dir=cache)
        is None
    )
    bundle = ModelBundle.from_pretrained(
        "fixture", format="pt2", cache_dir=cache, local_files_only=True
    )
    assert len(downloads) == 4 and downloads[-1] == "v2/fixture/policy.pt2"
    with bundle.load_executor() as policy:
        assert policy.capabilities.supports_autograd
        inputs = {
            name: torch.zeros(2, *spec.shape[1:], dtype=spec.dtype)
            for name, spec in policy.signature.inputs.items()
        }
        inputs["valid"].fill_(True)
        inputs["joint_required"].fill_(True)
        q = inputs["joint_position"].requires_grad_()
        target = inputs["target_joint_position"].requires_grad_()
        action = policy(inputs)["normalized_action"]
        with torch.no_grad():
            assert not policy(inputs)["normalized_action"].requires_grad
        dq, dtarget = torch.autograd.grad(action.sum(), (q, target))
        torch.testing.assert_close(dq, torch.full_like(q, -4.0))
        torch.testing.assert_close(dtarget, torch.full_like(target, 4.0))


def test_nmg_pt2_grad_mode_and_nominal_timing(bundle_fixture, monkeypatch):
    """Differentiate an unsaturated controller through the default time law."""
    bundle_dir, _, fmt = bundle_fixture
    config = {"bundle_path": str(bundle_dir), "enable_grad": True}
    if fmt == "onnx":
        with pytest.raises(ValueError, match="pt2"):
            create_neural_provider("nmg", {**config, "format": fmt}, device="cpu")
        return

    robot = _FakeDualRobot()
    monkeypatch.setattr(
        SimulationManager,
        "get_instance",
        lambda *_: SimpleNamespace(get_robot=lambda uid: robot),
    )
    config["bindings"] = {
        "left": {
            "joint_names": robot.joint_names[:2],
            "reference_link": "left_base",
            "tcp_link": "left_tool",
        }
    }
    target = torch.tensor([[0.16, -0.12]], requires_grad=True)

    def plan(planner, q):
        return planner.plan(
            [PlanState.from_qpos(q)], NeuralPlanOptions(control_part="left")
        )

    planner = NeuralPlanner(
        NeuralPlannerCfg(robot_uid="robot", provider="nmg", provider_config=config)
    )
    try:
        result = plan(planner, target)
        assert result.is_all_success()
        assert result.policy_rollout_positions.requires_grad
        assert result.positions.requires_grad
        loss = result.positions[0, result.waypoint_indices[0, 0], 0]
        (grad,) = torch.autograd.grad(loss, target)
        assert torch.isfinite(grad).all() and grad[0, 0].abs() > 0.1
        with torch.no_grad():
            eps = 1e-4
            offset = target.new_tensor([[eps, 0.0]])
            plus = plan(planner, target + offset)
            minus = plan(planner, target - offset)
            assert not plus.positions.requires_grad
            assert torch.equal(
                plus.policy_waypoint_indices, minus.policy_waypoint_indices
            )
            expected = (plus.positions[0, -1, 0] - minus.positions[0, -1, 0]) / (
                2 * eps
            )
            torch.testing.assert_close(
                grad[0, 0].double(), expected, rtol=0.01, atol=0.001
            )
    finally:
        planner.close()

    config.update(format=fmt, enable_grad=False, trajectory={"constraints": None})
    planner = NeuralPlanner(
        NeuralPlannerCfg(robot_uid="robot", provider="nmg", provider_config=config)
    )
    try:
        raw = plan(planner, target)
        assert not raw.positions.requires_grad
        torch.testing.assert_close(raw.positions, raw.policy_rollout_positions)
        torch.testing.assert_close(
            raw.positions, result.policy_rollout_positions.detach()
        )
    finally:
        planner.close()


def test_tracking_window_activates_only_supplied_slots() -> None:
    from embodichain.extensions.models.policy.nmg._waypoints import _tracking_window

    q = torch.zeros(2, 7)
    targets = {
        "target_position": torch.zeros(2, 2, 3),
        "target_quaternion": torch.tensor([[0.0, 0.0, 0.0, 1.0]]).repeat(2, 1),
    }
    packed = _tracking_window(targets, q, 3)
    assert packed["valid"].tolist() == [[True, True, False]] * 2
    assert packed["position_required"].tolist() == [[True, True, False]] * 2
    assert packed["orientation_required"].tolist() == [[True, False, False]] * 2
    assert packed["target_quaternion"][0, 2].tolist() == [0.0, 0.0, 0.0, 1.0]

    masked = _tracking_window(
        {
            **targets,
            "valid": torch.tensor([[True, True], [True, False]]),
            "stop_required": torch.tensor([True, False]),
        },
        q,
        2,
    )
    assert masked["valid"].tolist() == [[True, True], [True, False]]
    assert masked["position_required"].all()
    assert masked["stop_required"].tolist() == [[True, True], [False, False]]
