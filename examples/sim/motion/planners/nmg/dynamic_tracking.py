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

"""Track two phase-shifted targets with one NMG graph and differentiable FK."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import torch

from embodichain.compute.kinematics.serial_chain import SerialChainKinematics
from embodichain.data import get_data_path
from embodichain.extensions.models.policy.nmg import NeuralMotionGenerator
from embodichain.learning.layers.fk import DifferentiableFKLayer
from embodichain.utils.math import quat_from_matrix, xyz_quat_to_4x4_matrix

_ROBOTS = {
    "franka": ("Franka/Panda/Panda.urdf", [0.0, -0.785, 0.0, -2.35, 0.0, 1.57, 0.785]),
    "piper": (
        "CobotMagicArm/CobotMagicWithGripperV100.urdf",
        [0.0, 1.0, -1.2, 0.0, 0.6, 0.0],
    ),
    "ur5": (
        "UniversalRobots/UR5/UR5.urdf",
        [0.0, -1.57, 1.57, -1.57, -1.57, 0.0],
    ),
    "tianji_left": (
        "TianjiMarvin/robot_acd.urdf",
        [-1.59, 1.22, 1.08, -2.33, 0.51, 0.85, -1.37],
    ),
}
_PERIOD_S = 4.0
_HOLD_S = 2.0


def _track(
    model: NeuralMotionGenerator, robot: str, urdf: Path, modality: str
) -> dict[str, object]:
    spec = model.model_spec
    device = model.executor.capabilities.device
    # Strip the XML encoding declaration before passing Unicode to the parser.
    xml = ET.tostring(ET.parse(urdf).getroot(), encoding="unicode")
    chain = SerialChainKinematics.from_urdf(
        xml, spec.tcp_link, spec.reference_link, device=device
    )
    if chain.joint_names != spec.joint_names:
        raise ValueError("URDF chain must match the bundle joint order")
    tcp, reference = xyz_quat_to_4x4_matrix(
        torch.tensor([spec.tcp_offset, spec.reference_offset], device=device)
    )
    fk = DifferentiableFKLayer(chain, tcp)
    from_base = torch.linalg.inv(reference)
    home = torch.tensor(_ROBOTS[robot][1], device=device)
    dt = model.bundle.control_dt_s
    moving = round(_PERIOD_S / dt)
    total = moving + round(_HOLD_S / dt)
    # The second arm follows the first by half a second in its own frame.
    delays = home.new_tensor([0.0, 0.5])
    amplitude = home.new_tensor(0.16)

    def reference_q(t: float, scale: torch.Tensor, lag: torch.Tensor) -> torch.Tensor:
        angle = scale * torch.sin((t - lag) * (2 * torch.pi / _PERIOD_S))
        return torch.cat((angle[:, None], home[None, 1:].expand(2, -1)), dim=1)

    initial_q = reference_q(0, amplitude, delays)

    def follow(
        ticks: int, scale: torch.Tensor, lag: torch.Tensor, stop_while_moving: bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q = initial_q
        state = model.init_state(q)
        pose = from_base @ fk(q)
        poses, goals, speeds = [], [], [state.joint_velocity]
        for tick in range(1, ticks + 1):
            target_q = reference_q(min(tick, moving) * dt, scale, lag)
            goal = from_base @ fk(target_q)
            target: dict[str, torch.Tensor | bool] = {
                "stop_required": stop_while_moving or tick > moving,
            }
            if modality == "joint":
                target["target_joint_position"] = target_q
            else:
                target["target_position"] = goal[:, :3, 3]
                target["target_quaternion"] = quat_from_matrix(goal[:, :3, :3])
            command, state = model.step(
                observation={
                    "joint_position": q,
                    "tcp_position": pose[:, :3, 3],
                    "tcp_quaternion": quat_from_matrix(pose[:, :3, :3]),
                },
                target=target,
                state=state,
            )
            # Ideal command following. A robot would supply the next observation.
            q = command.joint_target
            pose = from_base @ fk(q)
            poses.append(pose)
            goals.append(goal)
            speeds.append(command.joint_velocity_target)
        return torch.stack(poses), torch.stack(goals), torch.stack(speeds)

    result: dict[str, object] = {
        "robot": robot,
        "modality": modality,
        "dt_s": dt,
        "moving_ticks": moving,
        "hold_ticks": total - moving,
        "delay_s": delays.tolist(),
    }
    with torch.no_grad():
        for stop in (False, True):
            actual, goals, speed = follow(total, amplitude, delays, stop)
            distance = (actual[..., :3, 3] - goals[..., :3, 3]).norm(dim=-1)
            rotation = actual[..., :3, :3].mT @ goals[..., :3, :3]
            angle = (
                ((rotation.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) * 0.5)
                .clamp(-1, 1)
                .acos()
            )
            result[f"moving_stop_{str(stop).lower()}"] = {
                "tcp_rmse_mm": 1000 * distance[:moving].square().mean().sqrt().item(),
                "orientation_rmse_rad": angle[:moving].square().mean().sqrt().item(),
                "peak_speed_rad_s": speed.abs().max().item(),
                "peak_acceleration_rad_s2": (speed.diff(dim=0) / dt).abs().max().item(),
                "final_tcp_error_mm": 1000 * distance[-1].max().item(),
                "final_speed_rad_s": speed[-1].abs().max().item(),
            }

    if model.enable_grad:
        # Keep a short graph. The loss depends only on the two executed poses.
        scale = amplitude.requires_grad_()
        lag = delays.requires_grad_()
        actual, _, _ = follow(8, scale, lag, False)
        offset_y = actual[-1, 0, 1, 3] - actual[-1, 1, 1, 3]
        dscale, dlag = torch.autograd.grad(offset_y, (scale, lag))
        result["pt2_offset_y_gradient"] = {
            "amplitude_rad": dscale.item(),
            "delays_s": dlag.tolist(),
        }
    return result


def main() -> None:
    """Compare moving-target stop flags, then request a stop at the last target."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot", choices=tuple(_ROBOTS), default="franka")
    parser.add_argument("--format", choices=("onnx", "pt2"), default="onnx")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--modality", choices=("pose", "joint"), default="pose")
    parser.add_argument("--bundle-path", type=Path)
    parser.add_argument("--urdf", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    urdf = args.urdf or Path(get_data_path(_ROBOTS[args.robot][0]))
    load = (
        NeuralMotionGenerator.from_bundle
        if args.bundle_path
        else NeuralMotionGenerator.from_pretrained
    )
    with load(
        args.bundle_path or args.robot,
        format=args.format,
        device=args.device,
        enable_grad=args.format == "pt2",
    ) as model:
        result = _track(model, args.robot, urdf, args.modality)
    report = json.dumps(result, indent=2, allow_nan=False)
    print(report)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
