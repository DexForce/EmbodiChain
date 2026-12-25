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

"""Universal pure-PyTorch batched differentiable MuJoCo forward kinematics."""

from __future__ import annotations

import mujoco
import numpy as np
import torch


def quat_wxyz_to_mat(q: torch.Tensor) -> torch.Tensor:
    """Convert normalized (..., 4) WXYZ quaternions to (..., 3, 3) rotation matrices."""
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(-1)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)
    return torch.stack(
        (
            torch.stack((r00, r01, r02), dim=-1),
            torch.stack((r10, r11, r12), dim=-1),
            torch.stack((r20, r21, r22), dim=-1),
        ),
        dim=-2,
    )


def axis_angle_to_mat(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues formula: axis (3,), angle (B,) -> (B, 3, 3)."""
    c = torch.cos(angle)
    s = torch.sin(angle)
    omc = 1.0 - c
    ux, uy, uz = axis[0], axis[1], axis[2]
    r00 = c + ux * ux * omc
    r01 = ux * uy * omc - uz * s
    r02 = ux * uz * omc + uy * s
    r10 = uy * ux * omc + uz * s
    r11 = c + uy * uy * omc
    r12 = uy * uz * omc - ux * s
    r20 = uz * ux * omc - uy * s
    r21 = uz * uy * omc + ux * s
    r22 = c + uz * uz * omc
    return torch.stack(
        (
            torch.stack((r00, r01, r02), dim=-1),
            torch.stack((r10, r11, r12), dim=-1),
            torch.stack((r20, r21, r22), dim=-1),
        ),
        dim=-2,
    )


class BatchedMuJoCoFK:
    """Differentiable GPU batched FK compiled directly from a MuJoCo MjModel.

    Supports arbitrary articulated forests with fixed, free, hinge, and slide
    joints (<= 1 joint per body, matching PureMuJoCoForestGPUAdjoint).
    """

    def __init__(self, mj_model: mujoco.MjModel, device: torch.device | str) -> None:
        self.device = torch.device(device)
        self.nbody = int(mj_model.nbody)
        self.nq = int(mj_model.nq)

        self.body_names: list[str] = [
            mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, b) or f"body_{b}"
            for b in range(self.nbody)
        ]
        self.body_id: dict[str, int] = {
            name: idx for idx, name in enumerate(self.body_names)
        }
        self.geom_names: list[str] = [
            mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g}"
            for g in range(int(mj_model.ngeom))
        ]
        self.geom_id: dict[str, int] = {
            name: idx for idx, name in enumerate(self.geom_names)
        }
        self.geom_bodyid: list[int] = [int(x) for x in mj_model.geom_bodyid]
        self.geom_pos = torch.as_tensor(
            mj_model.geom_pos, dtype=torch.float32, device=self.device
        )
        self.geom_mat = quat_wxyz_to_mat(
            torch.as_tensor(mj_model.geom_quat, dtype=torch.float32, device=self.device)
        )

        # Precompute per-body kinematic metadata in topological order (MuJoCo guarantees parent < b).
        self._specs: list[dict] = []
        for b in range(1, self.nbody):
            parent = int(mj_model.body_parentid[b])
            bpos = torch.as_tensor(
                mj_model.body_pos[b], dtype=torch.float32, device=self.device
            )
            bquat = torch.as_tensor(
                mj_model.body_quat[b], dtype=torch.float32, device=self.device
            )
            bmat = quat_wxyz_to_mat(bquat)
            jnum = int(mj_model.body_jntnum[b])
            if jnum == 0:
                self._specs.append(
                    {"b": b, "p": parent, "jtype": -1, "bpos": bpos, "bmat": bmat}
                )
            else:
                j = int(mj_model.body_jntadr[b])
                jt = int(mj_model.jnt_type[j])
                qadr = int(mj_model.jnt_qposadr[j])
                jpos = torch.as_tensor(
                    mj_model.jnt_pos[j], dtype=torch.float32, device=self.device
                )
                axis = np.asarray(mj_model.jnt_axis[j], dtype=np.float64)
                axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
                jaxis = torch.as_tensor(axis, dtype=torch.float32, device=self.device)
                qref = (
                    float(mj_model.qpos0[qadr])
                    if jt
                    in (
                        int(mujoco.mjtJoint.mjJNT_HINGE),
                        int(mujoco.mjtJoint.mjJNT_SLIDE),
                    )
                    else 0.0
                )
                self._specs.append(
                    {
                        "b": b,
                        "p": parent,
                        "jtype": jt,
                        "qadr": qadr,
                        "bpos": bpos,
                        "bmat": bmat,
                        "jpos": jpos,
                        "jaxis": jaxis,
                        "qref": qref,
                    }
                )

    def forward(self, qpos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute differentiable world body positions `(B, nbody, 3)` and mats `(B, nbody, 3, 3)`."""
        B = qpos.shape[0]
        xpos_list: list[torch.Tensor] = [
            torch.zeros((B, 3), dtype=qpos.dtype, device=qpos.device)
        ]
        xmat_list: list[torch.Tensor] = [
            torch.eye(3, dtype=qpos.dtype, device=qpos.device)
            .unsqueeze(0)
            .expand(B, 3, 3)
        ]

        J_FREE = int(mujoco.mjtJoint.mjJNT_FREE)
        J_SLIDE = int(mujoco.mjtJoint.mjJNT_SLIDE)
        J_HINGE = int(mujoco.mjtJoint.mjJNT_HINGE)

        for sp in self._specs:
            p = sp["p"]
            jt = sp["jtype"]
            if jt == J_FREE:
                qadr = sp["qadr"]
                pos = qpos[:, qadr : qadr + 3]
                mat = quat_wxyz_to_mat(qpos[:, qadr + 3 : qadr + 7])
            else:
                p_pos = xpos_list[p]
                p_mat = xmat_list[p]
                # Body frame before joint motion
                base_pos = p_pos + torch.einsum("bij,j->bi", p_mat, sp["bpos"])
                base_mat = torch.einsum("bij,jk->bik", p_mat, sp["bmat"])
                if jt == -1:
                    pos = base_pos
                    mat = base_mat
                elif jt == J_SLIDE:
                    dq = qpos[:, sp["qadr"]] - sp["qref"]
                    axis_w = torch.einsum("bij,j->bi", base_mat, sp["jaxis"])
                    pos = base_pos + dq.unsqueeze(-1) * axis_w
                    mat = base_mat
                elif jt == J_HINGE:
                    dq = qpos[:, sp["qadr"]] - sp["qref"]
                    anchor_w = base_pos + torch.einsum(
                        "bij,j->bi", base_mat, sp["jpos"]
                    )
                    r_loc = axis_angle_to_mat(sp["jaxis"], dq)
                    mat = torch.einsum("bij,bjk->bik", base_mat, r_loc)
                    pos = anchor_w - torch.einsum("bij,j->bi", mat, sp["jpos"])
                else:
                    raise ValueError(f"Unsupported joint type {jt}")
            xpos_list.append(pos)
            xmat_list.append(mat)

        return torch.stack(xpos_list, dim=1), torch.stack(xmat_list, dim=1)

    def geom_world_pos(
        self, xpos: torch.Tensor, xmat: torch.Tensor, geom_name: str
    ) -> torch.Tensor:
        """Compute differentiable world position `(B, 3)` of a named geom."""
        gid = self.geom_id[geom_name]
        bid = self.geom_bodyid[gid]
        return xpos[:, bid] + torch.einsum(
            "bij,j->bi", xmat[:, bid], self.geom_pos[gid]
        )
