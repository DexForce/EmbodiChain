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
"""Fuse reference frame vectors while retaining independently owned snapshots."""

from __future__ import annotations

import torch
import warp as wp

from embodichain.utils.device_utils import current_warp_stream

__all__: list[str] = []

wp.set_module_options({"enable_fp_fusion": False, "enable_backward": False})


@wp.func
def _inverse(q: wp.vec3, w: float, value: wp.vec3) -> wp.vec3:
    tangent = wp.cross(q, value) * 2.0
    return value - w * tangent + wp.cross(q, tangent)


@wp.kernel(enable_backward=False)
def _frame_vectors(
    quaternion: wp.array2d(dtype=float),
    linear: wp.array2d(dtype=float),
    angular: wp.array2d(dtype=float),
    output: wp.array3d(dtype=float),
):
    row = wp.tid()
    x, y, z, w = (
        quaternion[row, 0],
        quaternion[row, 1],
        quaternion[row, 2],
        quaternion[row, 3],
    )
    xyz = wp.vec3(x, y, z)
    velocity = wp.vec3(linear[row, 0], linear[row, 1], linear[row, 2])
    omega = wp.vec3(angular[row, 0], angular[row, 1], angular[row, 2])
    yaw = wp.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    v0 = _inverse(xyz, w, velocity)
    v1 = _inverse(xyz, w, omega)
    v2 = _inverse(xyz, w, wp.vec3(0.0, 0.0, -1.0))
    v3 = _inverse(wp.vec3(0.0, 0.0, wp.sin(yaw / 2.0)), wp.cos(yaw / 2.0), velocity)
    for column in range(3):
        output[row, 0, column] = v0[column]
        output[row, 1, column] = v1[column]
        output[row, 2, column] = v2[column]
        output[row, 3, column] = v3[column]


def _reference_frame_vectors(
    quaternion: torch.Tensor, linear: torch.Tensor, angular: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return fresh body-frame vectors and yaw-frame linear velocity."""
    output = linear.new_empty((linear.shape[0], 4, 3))
    wp.launch(
        _frame_vectors,
        dim=linear.shape[0],
        inputs=[
            wp.from_torch(quaternion),
            wp.from_torch(linear),
            wp.from_torch(angular),
            wp.from_torch(output),
        ],
        device=str(linear.device),
        stream=current_warp_stream(linear.device),
    )
    return tuple(output.unbind(dim=1))


@wp.kernel(enable_backward=False)
def _update_contact_history_and_times_kernel(
    force: wp.array3d(dtype=wp.float32),
    history: wp.array4d(dtype=wp.float32),
    elapsed: wp.float32,
    current_air: wp.array2d(dtype=wp.float32),
    current_contact: wp.array2d(dtype=wp.float32),
    last_air: wp.array2d(dtype=wp.float32),
    last_contact: wp.array2d(dtype=wp.float32),
):
    env, body = wp.tid()
    hist_len = history.shape[1]
    for step in range(hist_len - 1, 0, -1):
        history[env, step, body, 0] = history[env, step - 1, body, 0]
        history[env, step, body, 1] = history[env, step - 1, body, 1]
        history[env, step, body, 2] = history[env, step - 1, body, 2]
    fx = force[env, body, 0]
    fy = force[env, body, 1]
    fz = force[env, body, 2]
    history[env, 0, body, 0] = fx
    history[env, 0, body, 1] = fy
    history[env, 0, body, 2] = fz
    # Match PyTorch force.norm(dim=-1) > 0.0 bit-for-bit in float32.
    in_contact = wp.sqrt(fx * fx + fy * fy + fz * fz) > 0.0
    air = current_air[env, body]
    cont = current_contact[env, body]
    if in_contact:
        if air > 0.0:
            last_air[env, body] = air + elapsed
        current_air[env, body] = 0.0
        current_contact[env, body] = cont + elapsed
    else:
        if cont > 0.0:
            last_contact[env, body] = cont + elapsed
        current_air[env, body] = air + elapsed
        current_contact[env, body] = 0.0


def _update_reference_contact_history_and_times(
    force: torch.Tensor,
    history: torch.Tensor,
    elapsed: float,
    current_air: torch.Tensor,
    current_contact: torch.Tensor,
    last_air: torch.Tensor,
    last_contact: torch.Tensor,
    cache: dict[str, tuple[tuple[object, ...], object] | None] | None = None,
) -> None:
    """Fused CUDA shift of normal-force history and in-place contact timer update."""
    stream = current_warp_stream(force.device)
    elapsed_f = float(elapsed)
    cache_key = None
    if cache is not None and torch.is_inference_mode_enabled():
        cache_key = (
            force.shape,
            history.shape,
            force.data_ptr(),
            history.data_ptr(),
            current_air.data_ptr(),
            current_contact.data_ptr(),
            last_air.data_ptr(),
            last_contact.data_ptr(),
            elapsed_f,
            str(force.device),
        )
        prev = cache.get("contact")
        if prev is not None and prev[0] == cache_key:
            cmd = prev[1]
            if cmd is None:
                cmd = wp.launch(
                    _update_contact_history_and_times_kernel,
                    dim=(force.shape[0], force.shape[1]),
                    inputs=[
                        wp.from_torch(force),
                        wp.from_torch(history),
                        elapsed_f,
                        wp.from_torch(current_air),
                        wp.from_torch(current_contact),
                        wp.from_torch(last_air),
                        wp.from_torch(last_contact),
                    ],
                    device=str(force.device),
                    stream=stream,
                    record_cmd=True,
                )
                cache["contact"] = (cache_key, cmd)
            cmd.launch(stream=stream)
            return
    wp.launch(
        _update_contact_history_and_times_kernel,
        dim=(force.shape[0], force.shape[1]),
        inputs=[
            wp.from_torch(force),
            wp.from_torch(history),
            elapsed_f,
            wp.from_torch(current_air),
            wp.from_torch(current_contact),
            wp.from_torch(last_air),
            wp.from_torch(last_contact),
        ],
        device=str(force.device),
        stream=stream,
    )
    if cache is not None:
        cache["contact"] = (cache_key, None) if cache_key is not None else None
