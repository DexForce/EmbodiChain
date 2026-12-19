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

"""Adapt the NMG runtime to the simulator-independent planning protocol."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import torch

from embodichain.neural_planning import (
    NeuralPlanOutput,
    NeuralPlanRequest,
    NeuralSceneBinding,
    NeuralTrajectoryOptions,
)
from ._bundle import ModelBundle
from ._runtime import MotionRuntime, TaskConfig, _runtime_format

_ALLOWED_PROVIDER_FIELDS = frozenset(
    {
        "bundle_path",
        "enable_grad",
        "pretrained",
        "format",
        "expected_manifest_sha256",
        "task_config",
        "bindings",
        "trajectory",
        "cache_dir",
        "endpoint",
        "token",
        "local_files_only",
    }
)


class NmgProvider:
    """Built-in ``NeuralPlanner`` provider backed by ``MotionRuntime``."""

    def __init__(
        self, config: Mapping[str, object], *, device: str | torch.device
    ) -> None:
        if not isinstance(config, Mapping) or set(config) - _ALLOWED_PROVIDER_FIELDS:
            raise ValueError(
                f"NMG provider fields must be within {sorted(_ALLOWED_PROVIDER_FIELDS)}"
            )
        has_path = config.get("bundle_path") is not None
        has_pretrained = config.get("pretrained") is not None
        if has_path == has_pretrained:
            raise ValueError(
                "NMG provider requires exactly one of 'bundle_path' or 'pretrained'"
            )
        fmt = config.get("format")
        if fmt not in (None, "onnx", "pt2"):
            raise ValueError(
                f"Built-in NMG provider supports format='onnx' or 'pt2' (received {fmt!r})"
            )
        enable_grad = cast(bool, config.get("enable_grad", False))
        selected_fmt = _runtime_format(cast(str | None, fmt), enable_grad)
        digest = config.get("expected_manifest_sha256")
        if digest is not None and not isinstance(digest, str):
            raise TypeError("expected_manifest_sha256 must be a string")

        if has_path:
            path = config["bundle_path"]
            if not isinstance(path, (str, Path)):
                raise TypeError("bundle_path must be a path")
            bundle = ModelBundle.load(path, expected_manifest_sha256=digest)
        else:
            name = config["pretrained"]
            if not isinstance(name, str) or not name:
                raise TypeError("pretrained must be a nonempty bundle identifier")
            bundle = ModelBundle.from_pretrained(
                name,
                format=selected_fmt or "onnx",
                cache_dir=cast(str | Path | None, config.get("cache_dir")),
                endpoint=cast(str | None, config.get("endpoint")),
                token=cast(str | None, config.get("token")),
                local_files_only=bool(config.get("local_files_only", False)),
            )
            if digest is not None and bundle.manifest_sha256 != digest.lower():
                raise ValueError("Manifest SHA256 mismatch")

        task_values = config.get("task_config", {})
        if not isinstance(task_values, Mapping):
            raise TypeError("task_config must be a mapping")
        task = TaskConfig(**cast(Mapping[str, Any], task_values))

        bindings = config.get("bindings", {})
        if not isinstance(bindings, Mapping):
            raise TypeError("bindings must map control part names to scene bindings")
        self.scene_bindings = {
            part: NeuralSceneBinding(**cast(Mapping[str, Any], val))
            for part, val in bindings.items()
        }

        raw_traj = config.get("trajectory", {})
        if not isinstance(raw_traj, Mapping):
            raise TypeError("trajectory must be a mapping")
        traj_dict = dict(cast(Mapping[str, Any], raw_traj))
        traj_dict.setdefault("dt", bundle.control_dt_s)
        # Empty constraints select model defaults in the scene planner.
        # An explicit None requests nominal policy timing instead.
        traj_dict.setdefault("constraints", {})
        self.trajectory_options = NeuralTrajectoryOptions(**traj_dict)
        self.model_spec = bundle.to_model_spec(goal_capacity=task.goal_capacity)
        self.runtime = MotionRuntime(
            bundle,
            format=selected_fmt,
            device=device,
            task_config=task,
            enable_grad=enable_grad,
        )

    def plan(self, request: NeuralPlanRequest) -> NeuralPlanOutput:
        return self.runtime.rollout(
            request.initial_q,
            request.goal_position,
            request.goal_quaternion,
            request.goal_joint_position,
            request.goal_mask,
            request.goal_count,
            request.forward_kinematics,
            sample_dt=float(self.trajectory_options.dt),
            groups=request.groups,
        )

    def close(self) -> None:
        self.runtime.close()
