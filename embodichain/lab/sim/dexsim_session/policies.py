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

"""Attach a Motion Profile policy to one robot of a DexSim Runtime session.

A Motion Profile builds a DexSim Policy Spec and its Policy Adapter (see
:mod:`embodichain.learning.rl.policy_evaluation`). This module hands that Spec
to DexSim's ``ControlHub``, which runs the adapter as the exclusive controller
of one articulation while the rest of the scene stays under manual control.
"""

from __future__ import annotations

import importlib
import sys
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from embodichain.learning.rl.policy_evaluation import (
    MotionProfileRequest,
    build_motion_profile,
    motion_profile_names,
)

if TYPE_CHECKING:
    from dexsim.kit.motion_policy.controllers import ControlHub
    from dexsim.runtime import SessionContext

__all__ = ["attach_motion_profile", "run"]


def attach_motion_profile(
    hub: ControlHub,
    robot: str,
    profile: str,
    *,
    checkpoint: str | Path,
    resource_root: str | Path | None = None,
    configs: Mapping[str, str | Path] | None = None,
    device: str = "cpu",
    config: Mapping[str, Any] | None = None,
    apply_drive_control: bool = False,
    gpu_id: int = 0,
) -> dict[str, Any]:
    """Build a registered Motion Profile and attach it to ``robot``.

    Args:
        hub: Control hub of the World that holds ``robot``.
        robot: Articulation path in the hub's Scene.
        profile: Registered Motion Profile name.
        checkpoint: Policy checkpoint passed to the profile provider.
        resource_root: Optional provider resource checkout.
        configs: Optional named training configs for the provider.
        device: PyTorch inference device for the adapter.
        config: Adapter configuration overrides.
        apply_drive_control: Apply the Spec's joint drive settings to the robot;
            by default the host's drives are kept.
        gpu_id: GPU index for ONNX models opened by the adapter.

    Returns:
        The controller description returned by ``ControlHub.attach``.
    """
    built = build_motion_profile(
        profile,
        MotionProfileRequest(
            checkpoint=Path(checkpoint),
            device=torch.device(device),
            configs={name: Path(path) for name, path in (configs or {}).items()},
            resource_root=None if resource_root is None else Path(resource_root),
        ),
    )
    return hub.attach(
        robot,
        spec=built.policy_spec,
        config=dict(config or {}),
        apply_drive_control=apply_drive_control,
        gpu_id=gpu_id,
    )


def run(
    context: SessionContext,
    *,
    robot: str,
    profile: str,
    checkpoint: str,
    provider: str | None = None,
    provider_path: str | None = None,
    **options: Any,
) -> dict[str, Any]:
    """``Session.invoke`` entry: attach a Motion Profile in the session's hub.

    Args:
        context: DexSim host context supplied by ``Session.invoke``.
        robot: Articulation path in the session Scene.
        profile: Registered Motion Profile name.
        checkpoint: Policy checkpoint path on the host.
        provider: Module whose ``register()`` registers ``profile``, imported
            when the profile is not registered yet (e.g. ``"anymal_c"``).
        provider_path: Directory added to the host ``sys.path`` so that
            ``provider`` and the profile's adapter entrypoint are importable.
        **options: Keyword arguments of :func:`attach_motion_profile`.

    Returns:
        The controller description.
    """
    from dexsim.kit.motion_policy.session_control import control_hub

    if provider is not None or provider_path is not None:
        warnings.warn(
            "provider and provider_path are deprecated; install the profile "
            "as an embodichain.motion_profiles entry point",
            DeprecationWarning,
            stacklevel=2,
        )
    if provider_path is not None and provider_path not in sys.path:
        sys.path.insert(0, provider_path)
    if provider is not None and profile not in motion_profile_names():
        importlib.import_module(provider).register()
    return attach_motion_profile(
        control_hub(context), robot, profile, checkpoint=checkpoint, **options
    )
