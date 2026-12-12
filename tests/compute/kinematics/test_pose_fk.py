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

"""Pose-only FK against an independent tree reference and rollout gradients."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
from threading import Barrier

import pytest
import torch

from embodichain.compute.kinematics import (
    BatchedPoseFK,
    FKWorkspace,
    FrameSelection,
    KinematicModel,
)
from embodichain.compute.kinematics.tree import TreeKinematics
from embodichain.utils.math import matrix_from_quat

URDF = """<robot name="branched">
<link name="base"/><link name="arm"/><link name="tip"/>
<link name="slider"><visual><geometry><mesh filename="/absent/never-load.obj"/></geometry></visual></link>
<joint name="hinge" type="revolute"><parent link="base"/><child link="arm"/>
<origin xyz="1 0 0" rpy="0.2 -0.3 0.4"/><axis xyz="0 0 2"/><limit lower="-3.14" upper="3.14"/></joint>
<joint name="fixed" type="fixed"><parent link="arm"/><child link="tip"/>
<origin xyz="1 0.2 0" rpy="0.1 0.2 -0.1"/></joint>
<joint name="slide" type="prismatic"><parent link="base"/><child link="slider"/>
<origin xyz="0 1 0"/><axis xyz="1 0 0"/><limit lower="-2" upper="2"/></joint></robot>"""
JOINTS = ("slide", "hinge")
FRAMES = FrameSelection(
    ("tip", "slider", "base"),
    (
        (0.2, -0.1, 0.3, math.sin(0.2), 0.0, 0.0, math.cos(0.2)),
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
    ),
)


def _reference(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    model = TreeKinematics(URDF, JOINTS, device=q.device, dtype=q.dtype)
    position = q.new_zeros((*q.shape[:-1], 3))
    rotation = torch.eye(3, device=q.device, dtype=q.dtype).expand(*q.shape[:-1], 3, 3)
    result = model.evaluate(
        position, rotation, q, position, position, torch.zeros_like(q)
    )
    indices = model.link_indices(FRAMES.link_names)
    positions, rotations = result.position.index_select(
        -2, indices
    ), result.rotation.index_select(-3, indices)
    offsets = q.new_tensor(FRAMES.offsets)
    return (
        positions + (rotations @ offsets[:, :3, None]).squeeze(-1),
        rotations @ matrix_from_quat(offsets[:, 3:]),
    )


def _pose_values(
    fk: BatchedPoseFK, q: torch.Tensor, workspace: FKWorkspace | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    poses = fk(q, workspace=workspace)
    return poses[..., :3], matrix_from_quat(poses[..., 3:])


def _objective(positions: torch.Tensor, rotations: torch.Tensor) -> torch.Tensor:
    return (positions * positions.new_tensor((0.7, -0.3, 0.2))).sum() + (
        rotations
        * rotations.new_tensor(((0.2, -0.1, 0.3), (0.4, 0.1, -0.2), (-0.3, 0.1, 0.5)))
    ).sum()


@pytest.mark.parametrize("backend", ["torch", "warp"])
def test_pose_fk_branched_geometry_vjp_and_stable_results(backend):
    q64 = torch.tensor(
        [[0.3, 0.8], [-0.2, 0.6]], dtype=torch.float64
    ).T.requires_grad_()
    p64, r64 = _reference(q64)
    (expected_grad,) = torch.autograd.grad(_objective(p64, r64), q64)
    dtype = torch.float64 if backend == "torch" else torch.float32
    q = q64.detach().to(dtype=dtype).requires_grad_()
    fk = BatchedPoseFK(
        KinematicModel.from_urdf(URDF, JOINTS), FRAMES, dtype=dtype, backend=backend
    )
    poses = fk(q)
    saved = poses.detach().clone()
    fk(q + 0.1)
    torch.testing.assert_close(poses, saved)
    p, r = poses[..., :3], matrix_from_quat(poses[..., 3:])
    (actual_grad,) = torch.autograd.grad(_objective(p, r), q)
    torch.testing.assert_close(p.double(), p64, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(r.double(), r64, atol=2e-6, rtol=2e-6)
    torch.testing.assert_close(
        actual_grad.double(), expected_grad, atol=4e-6, rtol=4e-6
    )


def test_pose_fk_gradcheck_shapes_and_fixed_root():
    fk = BatchedPoseFK(
        KinematicModel.from_urdf(URDF, JOINTS), FRAMES, dtype=torch.float64
    )
    q = torch.tensor(
        [[[0.3, 0.2], [0.8, -0.2]]], dtype=torch.float64, requires_grad=True
    )
    assert torch.autograd.gradcheck(fk, (q,))
    assert fk(q).shape == (1, 2, 3, 7)
    assert fk(q[0, 0]).shape == (3, 7)
    assert fk(q[:, :0]).shape == (1, 0, 3, 7)
    for backend in ("torch", "warp"):
        fixed = BatchedPoseFK(
            KinematicModel.from_urdf('<robot name="fixed"><link name="root"/></robot>'),
            FrameSelection(("root",)),
            backend=backend,
        )
        empty = torch.empty(2, 0, requires_grad=True)
        fixed(empty).sum().backward()
        assert empty.grad.shape == (2, 0)


def _rollout(
    fk: BatchedPoseFK, seed: torch.Tensor, workspace: FKWorkspace | None = None
) -> torch.Tensor:
    q, loss = seed, seed.new_zeros(())
    for _ in range(4):
        p, r = _pose_values(fk, q, workspace)
        loss = loss + _objective(p, r)
        q = q + 0.03 * p[..., 0, :2].tanh()
    return loss


@pytest.mark.parametrize("backend", ["torch", "warp"])
def test_workspace_full_rollout_gradients_reuse_and_abandoned_graph(backend):
    fk = BatchedPoseFK(KinematicModel.from_urdf(URDF, JOINTS), FRAMES, backend=backend)
    workspace = FKWorkspace(fk, 2, 4)
    for offset in (0.0, 0.2):
        q = (torch.tensor([[0.2, -0.4], [0.5, 0.7]]) + offset).requires_grad_()
        ordinary = _rollout(fk, q)
        (expected,) = torch.autograd.grad(ordinary, q)
        with workspace.rollout(4):
            actual = _rollout(fk, q, workspace)
            (actual_grad,) = torch.autograd.grad(actual, q, retain_graph=True)
            torch.testing.assert_close(actual, ordinary)
            torch.testing.assert_close(actual_grad, expected, atol=3e-6, rtol=3e-6)
            with pytest.raises(RuntimeError, match="one backward"):
                torch.autograd.grad(actual, q)
        torch.testing.assert_close(actual_grad, expected, atol=3e-6, rtol=3e-6)
    with pytest.raises(RuntimeError, match="Finish backward"):
        with workspace.rollout(1):
            stale = fk(q, workspace=workspace)
    with pytest.raises(RuntimeError, match="outlived"):
        stale.sum().backward()
    with pytest.raises(ValueError, match="abandon"):
        with workspace.rollout(1):
            stale = fk(q, workspace=workspace)
            raise ValueError("abandon this rollout")
    with pytest.raises(RuntimeError, match="outlived"):
        stale.sum().backward()
    with workspace.rollout(1):
        fk(q, workspace=workspace).sum().backward()


def test_workspace_capacity_ownership_and_no_grad_buffers():
    fk = BatchedPoseFK(KinematicModel.from_urdf(URDF, JOINTS), FRAMES, backend="warp")
    workspace = FKWorkspace(fk, 1, 4, differentiable=False)
    q = torch.tensor([[0.2, -0.4]])
    with pytest.raises(RuntimeError, match="inside"):
        fk(q, workspace=workspace)
    with torch.no_grad(), workspace.rollout(4):
        with pytest.raises(RuntimeError, match="live rollout"):
            with workspace.rollout(1):
                pass
        with pytest.raises(ValueError, match="batch shape"):
            fk(q.expand(2, -1), workspace=workspace)
        saved = fk(q, workspace=workspace).clone()
        for i in range(1, 4):
            actual = fk(q + i, workspace=workspace)
            torch.testing.assert_close(actual, fk(q + i))
        with pytest.raises(RuntimeError, match="remaining"):
            fk(q, workspace=workspace)
    torch.testing.assert_close(saved, fk(q))
    with workspace.rollout(1), pytest.raises(RuntimeError, match="no-grad"):
        fk(q.requires_grad_(), workspace=workspace)


def test_pose_fk_rejects_ambiguous_models_and_frame_offsets():
    with pytest.raises(ValueError, match="every movable"):
        KinematicModel.from_urdf(URDF, ("hinge",))
    with pytest.raises(ValueError, match="Mimic"):
        KinematicModel.from_urdf(
            URDF.replace(
                '<axis xyz="1 0 0"/>', '<axis xyz="1 0 0"/><mimic joint="hinge"/>'
            )
        )
    with pytest.raises(ValueError, match="unit norm"):
        FrameSelection(("tip",), ((0, 0, 0, 0, 0, 0, 0),))
    model = KinematicModel.from_urdf(URDF, JOINTS)
    with pytest.raises(ValueError, match="absent"):
        BatchedPoseFK(model, FrameSelection(("missing",)))
    fk = BatchedPoseFK(model, FRAMES)
    with pytest.raises(ValueError, match="joint dimension"):
        fk(torch.zeros(1, 1))
    with pytest.raises(ValueError, match="dtype"):
        fk(torch.zeros(1, 2, dtype=torch.float64))


def test_pose_fk_public_imports_do_not_load_warp_newton_or_simulation():
    code = """
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == name or fullname.startswith(name + '.') for name in ('warp', 'newton', 'embodichain.lab')):
            raise AssertionError(fullname)
sys.meta_path.insert(0, Block())
from embodichain.compute.kinematics import KinematicModel, FrameSelection, BatchedPoseFK, FKWorkspace
"""
    result = subprocess.run(
        [sys.executable, "-c", code], text=True, capture_output=True
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.gpu
def test_cuda_pose_fk_geometry_gradients_workspace_and_streams():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    fk = BatchedPoseFK(KinematicModel.from_urdf(URDF, JOINTS), FRAMES, device="cuda:0")
    workspace = FKWorkspace(fk, 2, 4)
    seed = torch.tensor([[0.2, -0.4], [0.5, 0.7]], device="cuda:0", requires_grad=True)
    reference = BatchedPoseFK(fk.model, FRAMES, dtype=torch.float64)
    ref_seed = seed.detach().cpu().double().requires_grad_()
    (ref_gradient,) = torch.autograd.grad(_rollout(reference, ref_seed), ref_seed)
    first_stream, second_stream = torch.cuda.Stream(), torch.cuda.Stream()
    first_stream.wait_stream(torch.cuda.current_stream())
    gradients = []
    for stream in (first_stream, second_stream):
        with torch.cuda.stream(stream), workspace.rollout(4):
            local_seed = seed.detach().clone().requires_grad_()
            other_stream = second_stream if stream == first_stream else first_stream
            with (
                torch.cuda.stream(other_stream),
                pytest.raises(RuntimeError, match="one Torch CUDA stream"),
            ):
                fk(local_seed, workspace=workspace)
            loss = _rollout(fk, local_seed, workspace)
            (gradient,) = torch.autograd.grad(loss, local_seed)
            gradients.append(gradient)
        if stream == first_stream:
            with pytest.raises(ValueError, match="abandon"):
                with torch.cuda.stream(stream), workspace.rollout(1):
                    abandoned = (
                        fk(local_seed + 0.3, workspace=workspace).detach().clone()
                    )
                    raise ValueError("abandon the asynchronous graph")
    second_stream.synchronize()
    torch.testing.assert_close(
        abandoned.cpu().double(),
        reference(ref_seed.detach() + 0.3),
        atol=2e-6,
        rtol=2e-6,
    )
    for gradient in gradients:
        torch.testing.assert_close(
            gradient.cpu().double(), ref_gradient, atol=1e-5, rtol=1e-5
        )


@pytest.mark.gpu
@pytest.mark.parametrize("shared_operator", [True, False])
def test_cuda_warmed_threaded_sampling_preserves_rollout_gradients(shared_operator):
    """Concurrent no-grad FK must neither change the stream nor enter another Tape."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    model = KinematicModel.from_urdf(URDF, JOINTS)
    training = BatchedPoseFK(model, FRAMES, device="cuda:0", backend="warp")
    sampling = (
        training
        if shared_operator
        else BatchedPoseFK(model, FRAMES, device="cuda:0", backend="warp")
    )
    reference = BatchedPoseFK(model, FRAMES, dtype=torch.float64, backend="torch")
    base = torch.tensor([[0.2, -0.4], [0.5, 0.7]], dtype=torch.float64)
    proposals = torch.linspace(-0.6, 0.8, 128, dtype=torch.float64).reshape(64, 2)
    gradients, poses = [], []
    for index in range(8):
        seed = (base + index * 0.001).requires_grad_()
        (gradient,) = torch.autograd.grad(_rollout(reference, seed), seed)
        gradients.append(gradient)
        poses.append(
            [reference(proposals + index * 0.001 + step * 0.002) for step in range(4)]
        )
    # Cold module loading can serialize threads and hide dispatch races.
    with torch.no_grad():
        training(base.float().cuda())
        sampling(proposals.float().cuda())
    torch.cuda.synchronize()
    training_storage = FKWorkspace(training, 2, 4)
    sampling_storage = FKWorkspace(sampling, 64, 4, differentiable=False)
    training_stream, sampling_stream = torch.cuda.Stream(), torch.cuda.Stream()
    for stream in (training_stream, sampling_stream):
        stream.wait_stream(torch.cuda.current_stream())
    start = Barrier(2)

    def sample(index):
        with torch.cuda.stream(sampling_stream), torch.no_grad():
            q = (proposals + index * 0.001).float().cuda()
            start.wait(timeout=30)
            with sampling_storage.rollout(4):
                result = [
                    sampling(q + step * 0.002, workspace=sampling_storage).clone()
                    for step in range(4)
                ]
            return [value.cpu().double() for value in result]

    with ThreadPoolExecutor(max_workers=1) as worker:
        for index in range(8):
            pending = worker.submit(sample, index)
            with torch.cuda.stream(training_stream):
                seed = (base + index * 0.001).float().cuda().requires_grad_()
                start.wait(timeout=30)
                with training_storage.rollout(4):
                    (gradient,) = torch.autograd.grad(
                        _rollout(training, seed, training_storage), seed
                    )
                actual = gradient.cpu().double()
            torch.testing.assert_close(actual, gradients[index], atol=1e-5, rtol=1e-5)
            for actual_pose, expected_pose in zip(
                pending.result(timeout=30), poses[index], strict=True
            ):
                torch.testing.assert_close(
                    actual_pose, expected_pose, atol=2e-6, rtol=2e-6
                )
