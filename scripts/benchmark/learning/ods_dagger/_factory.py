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

"""Task/model factories for the preregistered two-task IL benchmark."""

from __future__ import annotations

from collections.abc import Mapping
import copy
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from embodichain.extensions.models.policy.act.dagger import (
    ACTDaggerEncoder,
    ACTDaggerObjective,
    ACTDaggerPolicy,
)
from embodichain.learning.il import (
    DaggerCollector,
    TaskProgramExpert,
    TaskProgramExpertCfg,
)
from embodichain.learning.sl import SupervisedBatch, SupervisedLearner

__all__ = [
    "make_environment",
    "ModelFactory",
    "make_collector",
    "worker_factory",
    "observations",
]

CONFIGS = {
    "stack": "stack_cube/task.panda.feedback.yaml",
    "push": "push_cube/task.franka.visual.feedback.yaml",
}
CAMERAS = {"stack": ("front", "wrist"), "push": ("cam_high",)}
_ENCODERS = {
    "absolute": "native-act-joint-H1-v1",
    "arm_current_q": "native-act-arm-current-q-H1-v1",
    "arm_current_q_delta": "native-act-arm-delta-H1-v2",
}
_RESIDUAL_REFERENCES = frozenset({"arm_current_q", "arm_current_q_delta"})


def _encoder_id(
    action_reference: str,
    *,
    include_tcp_fk: bool = False,
    two_view_mosaic: bool = False,
) -> str:
    """Identify a supported experiment target and observation interpretation."""
    if not isinstance(action_reference, str) or action_reference not in _ENCODERS:
        raise ValueError("Unsupported action_reference")
    if type(include_tcp_fk) is not bool or type(two_view_mosaic) is not bool:
        raise ValueError("Observation codec flags must be Booleans")
    identity = _ENCODERS[action_reference]
    if include_tcp_fk:
        identity += "+fk"
    if two_view_mosaic:
        identity += "+mosaic"
    return identity


def _rx(angle: float) -> torch.Tensor:
    c, s = math.cos(angle), math.sin(angle)
    return torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, c, -s, 0.0],
            [0.0, s, c, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )


def _rz_const(angle: float) -> torch.Tensor:
    c, s = math.cos(angle), math.sin(angle)
    return torch.tensor(
        [
            [c, -s, 0.0, 0.0],
            [s, c, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float64,
    )


def _trans(x: float, y: float, z: float) -> torch.Tensor:
    m = torch.eye(4, dtype=torch.float64)
    m[0, 3], m[1, 3], m[2, 3] = x, y, z
    return m


# Exact Franka Panda URDF chain from panda_link0 to panda_tcp (joint1..joint7 + flange/hand/tcp).
_PANDA_FIXED_TRANSFORMS = (
    _trans(0.0, 0.0, 0.333),
    _rx(-math.pi / 2),
    _trans(0.0, -0.316, 0.0) @ _rx(math.pi / 2),
    _trans(0.0825, 0.0, 0.0) @ _rx(math.pi / 2),
    _trans(-0.0825, 0.384, 0.0) @ _rx(-math.pi / 2),
    _rx(math.pi / 2),
    _trans(0.088, 0.0, 0.0) @ _rx(math.pi / 2),
    _trans(0.0, 0.0, 0.214) @ _rz_const(-math.pi / 4),
)


def panda_tcp_fk(q7: torch.Tensor) -> torch.Tensor:
    """Compute exact pure-proprioception Panda TCP 4x4 pose from 7 arm joint angles."""
    if q7.ndim != 2 or q7.shape[-1] != 7:
        raise ValueError("Panda TCP FK expects [B, 7] arm joint angles")
    batch = q7.shape[0]
    device, dtype = q7.device, q7.dtype
    transform = (
        torch.eye(4, device=device, dtype=dtype)
        .unsqueeze(0)
        .expand(batch, 4, 4)
        .clone()
    )
    cos_q, sin_q = torch.cos(q7), torch.sin(q7)
    eye = torch.eye(4, device=device, dtype=dtype).unsqueeze(0).repeat(batch, 1, 1)
    for idx in range(7):
        transform = transform @ _PANDA_FIXED_TRANSFORMS[idx].to(
            device=device, dtype=dtype
        )
        rot = eye.clone()
        rot[:, 0, 0] = cos_q[:, idx]
        rot[:, 0, 1] = -sin_q[:, idx]
        rot[:, 1, 0] = sin_q[:, idx]
        rot[:, 1, 1] = cos_q[:, idx]
        transform = transform @ rot
    return transform @ _PANDA_FIXED_TRANSFORMS[7].to(device=device, dtype=dtype)


class _TwoViewBackbone(nn.Module):
    """Run one shared visual backbone per view, then tile maps side-by-side.

    Preserves distinct 2D sinusoidal positional embeddings across front and wrist
    views instead of aliasing both cameras onto the same 7x7 coordinate grid.
    """

    def __init__(self, backbone: nn.Module, *, side: int = 224) -> None:
        super().__init__()
        self.shared = backbone
        self.side = side

    def forward(self, mosaic: torch.Tensor) -> dict[str, torch.Tensor]:
        front, wrist = mosaic.split(self.side, dim=-1)
        maps = self.shared(torch.cat((front, wrist), dim=0))["feature_map"]
        left, right = maps.chunk(2, dim=0)
        return {"feature_map": torch.cat((left, right), dim=-1)}


class _ArmCurrentQEncoder:
    """Convert an owned target copy while retaining the public H1 mask checks."""

    def __init__(self, inner: ACTDaggerEncoder, arms: tuple[int, ...]) -> None:
        self.inner, self.arms = inner, arms

    def __call__(self, record: Mapping[str, Any]) -> SupervisedBatch:
        source, qpos = record["targets"], record["obs"]["qpos"]
        if (
            source.ndim != 3
            or qpos.shape != (len(source), source.shape[-1])
            or not bool((record["target_kind"] == 0).all())
        ):
            raise ValueError(
                "Arm-current-q encoding requires current-step joint labels"
            )
        targets = source.clone()
        targets[..., self.arms] -= qpos.to(targets)[:, None, self.arms]
        return self.inner({**record, "targets": targets})


class _ArmCurrentQPolicy:
    """Decode fresh H1 predictions against this call's observation, without q caches."""

    def __init__(
        self,
        factory: ModelFactory,
        model: Any,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        if model.config.chunk_size != 1:
            raise ValueError("Arm-current-q policy requires H1 inference")
        self.factory, self.device, self.dtype = factory, device, dtype
        self.inner = ACTDaggerPolicy(
            model, factory.encode_observation, query_period=1, supervision="step"
        )
        self.model = self.inner.model

    def begin_collection(self, request: Any) -> None:
        self.inner.begin_collection(request)

    def reset(self, env_ids: torch.Tensor) -> None:
        self.inner.reset(env_ids)

    @torch.no_grad()
    def act(self, observation: Any, env_ids: torch.Tensor) -> torch.Tensor:
        normalized = self.inner.act(observation, env_ids)
        return self.factory.decode_action(normalized, qpos=observation["qpos"]).to(
            device=self.device, dtype=self.dtype
        )


def _declaration(task: str) -> tuple[dict[str, Any], Path]:
    """Bind external assets before RobotCfg resolves resource declarations."""
    from embodichain.utils.utility import load_config
    from ._protocol import write

    root = Path(__file__).resolve().parents[4]
    path = (
        root / "embodichain/extensions/tasks/configs/tasks/manipulation" / CONFIGS[task]
    )
    raw = load_config(path)
    if task == "stack":
        value = os.environ.get("STACKCUBE_PANDA_URDF")
        if not value:
            raise ValueError(
                "Declare STACKCUBE_PANDA_URDF with the frozen Panda asset path"
            )
        asset = Path(value).resolve(strict=True)
        embodiment = load_config(
            (path.parent / raw["embodiment"]["component"]).resolve()
        )
        embodiment["simulation"]["fpath"] = str(asset)
        identity = hashlib.sha256(
            json.dumps(embodiment, sort_keys=True).encode()
        ).hexdigest()
        bound = asset.parent.parent / "declarations" / f"panda-{identity}.yaml"
        if not bound.exists():
            write(bound, embodiment)
        raw["embodiment"]["component"] = str(bound)
    else:
        raw["embodiment"]["component"] = str(
            (path.parent / raw["embodiment"]["component"]).resolve()
        )
    raw["environment"]["component"] = str(
        (path.parent / raw["environment"]["component"]).resolve()
    )
    for field in ("program", "integration", "execution_policy"):
        raw["task_program"][field] = str(
            (path.parent / raw["task_program"][field]).resolve()
        )
    return raw, path


def make_environment(task: str, *, seed: int = 0) -> Any:
    """Construct the task's official deployment without replacing its physics."""
    import gymnasium as gym
    from embodichain.lab.gym.utils.gym_utils import config_to_cfg, get_manager_modules
    from embodichain.lab.gym.utils.registration import (
        discover_task_packages,
        execute_init_hooks,
    )

    # This source checkout can run alongside an older installed distribution.
    # Load its bundled task owners before reading the registered manager list.
    importlib.import_module("embodichain.extensions.tasks")
    discover_task_packages()
    execute_init_hooks()
    raw, path = _declaration(task)
    cfg = config_to_cfg(raw, source_path=path, manager_modules=get_manager_modules())
    cfg.num_envs = 1
    cfg.seed = seed
    cfg.enable_sensor = True
    cfg.headless = True
    cfg.max_episode_steps = 300
    cfg.ignore_terminations = True
    environment = gym.make(raw["id"], cfg=cfg).unwrapped
    environment._demo_no_auto_reset = True
    environment._replay_no_auto_reset = True
    return environment


def observations(task: str, env: Any, obs: Any) -> dict[str, Any]:
    """Select RGB, joint proprioception and declared elapsed time only."""
    images = {}
    for camera in CAMERAS[task]:
        rgb = obs["sensor"][camera]["color"][..., :3]
        if rgb.is_floating_point():
            rgb = rgb * 255 if float(rgb.max()) <= 1.0 else rgb
        images[camera] = rgb.clamp(0, 255).to(torch.uint8)
    return {
        "images": images,
        "qpos": env.robot.get_qpos().detach(),
        "tick": env.elapsed_steps.reshape(-1, 1).detach().to(torch.float32),
    }


class ModelFactory:
    """Share native ACT H1 encoders, frozen normalization and physical decoding.

    Args:
        task: Official study task identity.
        normalizer: Frozen raw absolute statistics and optional target reference.
        device: Network device, independent of the native controller device.
        action_reference: Optional protocol reference, checked against normalization.
    """

    def __init__(
        self,
        task: str,
        normalizer: Mapping[str, Any],
        *,
        device: str = "cuda:0",
        action_reference: str | None = None,
        include_tcp_fk: bool | None = None,
        two_view_mosaic: bool | None = None,
    ) -> None:
        self.task, self.normalizer, self.device = (
            task,
            copy.deepcopy(dict(normalizer)),
            device,
        )
        self.dof = len(normalizer["qpos_mean"])
        self.action_reference = self.normalizer.get("action_reference", "absolute")
        self.include_tcp_fk = bool(self.normalizer.get("include_tcp_fk", False))
        self.two_view_mosaic = bool(
            self.normalizer.get("two_view_mosaic", False)
            and len(CAMERAS[self.task]) == 2
        )
        if action_reference is not None and action_reference != self.action_reference:
            raise ValueError("Protocol and normalizer action references differ")
        if include_tcp_fk is not None and bool(include_tcp_fk) != self.include_tcp_fk:
            raise ValueError("Protocol and normalizer include_tcp_fk differ")
        expected_mosaic = (
            None
            if two_view_mosaic is None
            else bool(two_view_mosaic and len(CAMERAS[self.task]) == 2)
        )
        if expected_mosaic is not None and expected_mosaic != self.two_view_mosaic:
            raise ValueError("Protocol and normalizer two_view_mosaic differ")
        self.encoder_id = _encoder_id(
            self.action_reference,
            include_tcp_fk=self.include_tcp_fk,
            two_view_mosaic=self.two_view_mosaic,
        )
        self._arms = tuple(
            i for i in range(self.dof) if i not in self.normalizer["finger_indices"]
        )
        self._is_residual = self.action_reference in _RESIDUAL_REFERENCES
        if (self._is_residual or self.include_tcp_fk) and (
            self.dof != 9
            or len(self._arms) != 7
            or len(self.normalizer["finger_indices"]) != 2
            or len(set(self.normalizer["finger_indices"])) != 2
            or any(
                type(i) is not int or not 0 <= i < 9
                for i in self.normalizer["finger_indices"]
            )
        ):
            raise ValueError(
                "Residual/FK arm codec requires seven arm and two finger joints"
            )
        if self.action_reference == "arm_current_q_delta":
            scale = self.normalizer.get("action_delta_std")
            if not isinstance(scale, list) or len(scale) != self.dof:
                raise ValueError(
                    "arm_current_q_delta requires action_delta_std in normalizer"
                )
        if self.include_tcp_fk:
            for key in ("tcp_pos_mean", "tcp_pos_std"):
                val = self.normalizer.get(key)
                if not isinstance(val, list) or len(val) != 3:
                    raise ValueError(f"include_tcp_fk requires 3D {key} in normalizer")

    def _checkpoint_metadata(self) -> dict[str, Any]:
        """Keep legacy absolute artifacts unchanged; identify residual/FK/mosaic artifacts."""
        if (
            self.action_reference == "absolute"
            and not self.include_tcp_fk
            and not self.two_view_mosaic
        ):
            return {}
        meta: dict[str, Any] = dict(
            action_reference=self.action_reference, encoder_id=self.encoder_id
        )
        if self.include_tcp_fk:
            meta["include_tcp_fk"] = True
        if self.two_view_mosaic:
            meta["two_view_mosaic"] = True
        return meta

    def _validate_checkpoint(self, saved: Mapping[str, Any]) -> None:
        """Reject a learned checkpoint interpreted with another target or obs codec."""
        encoder = saved.get(
            "encoder_id",
            saved.get("contract", {}).get("encoder_id", _ENCODERS["absolute"]),
        )
        reference = saved.get(
            "action_reference",
            {v: k for k, v in _ENCODERS.items()}.get(encoder.split("+", 1)[0]),
        )
        if encoder != self.encoder_id or reference != self.action_reference:
            raise ValueError("Checkpoint codec/encoder differs from normalization")

    def model(self, *, pretrained: bool = True) -> Any:
        """Build cold ACT with an optional ImageNet visual initialization."""
        from lerobot.configs.types import FeatureType, PolicyFeature
        from lerobot.policies.act.configuration_act import ACTConfig
        from lerobot.policies.act.modeling_act import ACTPolicy

        fk_dim = 9 if self.include_tcp_fk else 0
        inputs = {
            "observation.state": PolicyFeature(
                FeatureType.STATE,
                (self.dof + fk_dim + 1 + 18 * len(CAMERAS[self.task]),),
            )
        }
        if self.two_view_mosaic:
            inputs["observation.images.front_wrist"] = PolicyFeature(
                FeatureType.VISUAL, (3, 224, 448)
            )
        else:
            inputs.update(
                {
                    f"observation.images.{camera}": PolicyFeature(
                        FeatureType.VISUAL, (3, 224, 224)
                    )
                    for camera in CAMERAS[self.task]
                }
            )
        cfg = ACTConfig(
            device=self.device,
            push_to_hub=False,
            input_features=inputs,
            output_features={"action": PolicyFeature(FeatureType.ACTION, (self.dof,))},
            chunk_size=1,
            n_action_steps=1,
            use_vae=False,
            dim_model=256,
            n_heads=8,
            dim_feedforward=1024,
            n_encoder_layers=4,
            n_decoder_layers=2,
            dropout=0.05,
            temporal_ensemble_coeff=None,
            optimizer_lr=2e-4,
            optimizer_lr_backbone=5e-5,
            optimizer_weight_decay=1e-4,
            pretrained_backbone_weights=(
                "ResNet18_Weights.IMAGENET1K_V1" if pretrained else None
            ),
        )
        policy = ACTPolicy(cfg)
        if self.two_view_mosaic:
            policy.model.backbone = _TwoViewBackbone(policy.model.backbone, side=224)
        return policy.to(self.device)

    def _value(self, key: str, reference: torch.Tensor) -> torch.Tensor:
        return torch.as_tensor(
            self.normalizer[key], device=reference.device, dtype=reference.dtype
        )

    def encode_observation(self, obs: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        """Apply the same frozen RGB/proprioception transform in fit and acting."""
        q = obs["qpos"].to(self.device, dtype=torch.float32)
        state_parts = [(q - self._value("qpos_mean", q)) / self._value("qpos_std", q)]
        if self.include_tcp_fk:
            tcp = panda_tcp_fk(q[:, list(self._arms)])
            tcp_pos = (tcp[:, :3, 3] - self._value("tcp_pos_mean", q)) / self._value(
                "tcp_pos_std", q
            )
            # Continuous 6D rotation representation (first two columns of R) in [-1, 1].
            tcp_rot6d = torch.cat((tcp[:, :3, 0], tcp[:, :3, 1]), dim=-1)
            state_parts.extend((tcp_pos, tcp_rot6d))
        descriptors = []
        views = []
        output = {}
        for camera in CAMERAS[self.task]:
            native = obs["images"][camera].to(self.device).permute(0, 3, 1, 2).float()
            descriptors.append(self._color_geometry(native))
            rgb = native / 255
            if rgb.shape[-2:] != (224, 224):
                rgb = F.interpolate(rgb, size=(224, 224), mode="area")
            mean = rgb.new_tensor([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)
            std = rgb.new_tensor([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
            norm_rgb = (rgb - mean) / std
            if self.two_view_mosaic:
                views.append(norm_rgb)
            else:
                output[f"observation.images.{camera}"] = norm_rgb
        if self.two_view_mosaic:
            output["observation.images.front_wrist"] = torch.cat(views, dim=-1)
        output["observation.state"] = torch.cat(
            (*state_parts, *descriptors, obs["tick"].to(q) / 300), dim=-1
        )
        return output

    @staticmethod
    def _color_geometry(rgb: torch.Tensor) -> torch.Tensor:
        """Retain the reference recipe's descriptors derived only from delivered RGB."""
        image = F.avg_pool2d(rgb, 2)
        r, g, b = image.unbind(1)
        other = torch.stack(
            (torch.maximum(g, b), torch.maximum(r, b), torch.maximum(r, g)), 1
        )
        weights = ((image - other > 38) & (image > 55)).float()
        mass = weights.sum((-2, -1))
        normal = mass.clamp_min(1)
        px, py = (
            weights.sum(-2) / normal[..., None],
            weights.sum(-1) / normal[..., None],
        )
        ax = torch.linspace(-1, 1, image.shape[-1], device=image.device)
        ay = torch.linspace(-1, 1, image.shape[-2], device=image.device)
        x, y = (px * ax).sum(-1), (py * ay).sum(-1)
        sx = (px * (ax - x[..., None]).square()).sum(-1).clamp_min(0).sqrt()
        sy = (py * (ay - y[..., None]).square()).sum(-1).clamp_min(0).sqrt()
        visible = mass >= 4
        values = torch.stack(
            (3 * x, 3 * y, 8 * sx, 8 * sy, torch.log1p(mass) / 5, visible.float()), -1
        )
        return torch.where(visible[..., None], values, 0).flatten(1)

    def encode_action(self, action: torch.Tensor) -> torch.Tensor:
        """Normalize codec targets; the residual record wrapper subtracts current q."""
        return (action - self._action_center(action)) / self._action_scale(action)

    def _action_center(self, action: torch.Tensor) -> torch.Tensor:
        center = self._value("action_mean", action)
        if self._is_residual:
            center = center.clone()
            center[list(self._arms)] = 0.0
            if self.action_reference == "arm_current_q_delta":
                center[list(self.normalizer["finger_indices"])] = 0.02
        return center

    def _action_scale(self, action: torch.Tensor) -> torch.Tensor:
        if self.action_reference == "arm_current_q_delta":
            return self._value("action_delta_std", action)
        return self._value("action_std", action)

    def decode_action(
        self, action: torch.Tensor, *, qpos: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Decode explicit full-joint targets within the calibrated joint bounds.

        Args:
            action: Normalized predictions; residual mode accepts [B,dof] or
                [B,1,dof] for its fixed H1 recipe.
            qpos: Unnormalized [B,dof] joint positions from the same pre-action
                observation. Required in residual mode; unused in absolute mode.

        Returns:
            Physical joint targets after joint bounds and finger projection.
        """
        target = action * self._action_scale(action) + self._action_center(action)
        if self._is_residual:
            if (
                qpos is None
                or qpos.shape != (len(target), self.dof)
                or target.ndim not in (2, 3)
            ):
                raise ValueError("Residual decoding requires the same pre-action qpos")
            current = qpos.to(target)
            if target.ndim == 3:
                if target.shape[1] != 1:
                    raise ValueError("Residual decoding supports only H1")
                current = current[:, None]
            target[..., self._arms] += current[..., self._arms]
        low, high = self._value("joint_low", target), self._value("joint_high", target)
        target = torch.maximum(low, torch.minimum(high, target))
        # The reference parallel jaw controller uses discrete close/open commands.
        # Projection is explicit in the new full-joint action contract for ALL arms.
        indices = self.normalizer["finger_indices"]
        opening = target[..., indices].mean(-1) >= 0.02
        target[..., indices] = torch.where(opening[..., None], 0.04, 0.0)
        return target

    def encoder(self) -> ACTDaggerEncoder | _ArmCurrentQEncoder:
        """Use the shared model-specific single-step supervision encoder."""
        inner = ACTDaggerEncoder(1, self.encode_observation, self.encode_action)
        return _ArmCurrentQEncoder(inner, self._arms) if self._is_residual else inner

    def policy(
        self,
        model: Any,
        *,
        controller_device: str | torch.device,
        controller_dtype: torch.dtype,
    ) -> ACTDaggerPolicy | _ArmCurrentQPolicy:
        """Decode GPU inference into the explicitly declared native controller schema.

        Default physics keeps controller tensors on CPU while rendering and ACT
        can use CUDA. Network placement must not redefine the action contract.
        """
        output_device = torch.device(controller_device)
        if (
            not isinstance(controller_dtype, torch.dtype)
            or not controller_dtype.is_floating_point
        ):
            raise TypeError("The native controller requires an explicit floating dtype")
        if self._is_residual:
            return _ArmCurrentQPolicy(self, model, output_device, controller_dtype)

        def decode(action: torch.Tensor) -> torch.Tensor:
            return self.decode_action(action).to(
                device=output_device, dtype=controller_dtype
            )

        return ACTDaggerPolicy(
            model,
            self.encode_observation,
            decode,
            query_period=1,
            supervision="step",
        )

    def learner(
        self, model: Any, *, stage_weights: Mapping[int, float] | None = None
    ) -> SupervisedLearner:
        """Build the shared native objective and optimizer, with no launcher loss."""
        main, vision = [], []
        for name, parameter in model.named_parameters():
            (vision if name.startswith("model.backbone") else main).append(parameter)
        optimizer = torch.optim.AdamW(
            [{"params": main, "lr": 2e-4}, {"params": vision, "lr": 5e-5}],
            weight_decay=1e-4,
        )
        return SupervisedLearner(
            model,
            ACTDaggerObjective(stage_weights=stage_weights),
            optimizer,
            max_grad_norm=10,
            amp_dtype=torch.bfloat16,
        )


def make_collector(
    task: str,
    env: Any,
    *,
    collection_manifest: str | Path | None = None,
    bootstrap_episodes: int = 10,
    scene_audit: Path | None = None,
) -> tuple[DaggerCollector, TaskProgramExpert]:
    """Bind collection to the common Task Program query/actual-action lifecycle."""
    env.cfg.ignore_terminations = True
    expert = TaskProgramExpert(
        env, TaskProgramExpertCfg(mode="feedback", truncate_on_unavailable=True)
    )

    def stage(obs: Any) -> torch.Tensor:
        from ._native import _measure

        measured = _measure(task, env)
        poses, tcp = measured["object_poses"], measured["tcp"]
        if task == "stack":
            from embodichain.lab.task_program.integrations.simulation.stack_cube_feedback import (
                _StackCubeFeedbackGeometry,
            )

            _, _, _, _, phase = _StackCubeFeedbackGeometry().compute(
                poses[:, 0].cpu().numpy(),
                poses[:, 1].cpu().numpy(),
                tcp.cpu().numpy(),
                measured["fingers"].cpu().numpy(),
            )
            return torch.as_tensor(phase, device=env.device, dtype=torch.long)
        from embodichain.lab.task_program.integrations.simulation.push_cube_feedback import (
            _PushCubeFeedbackGeometry,
        )

        return (
            _PushCubeFeedbackGeometry()
            .resolve(poses[:, 0], measured["goal_pose"], tcp)[3]["phase"]
            .long()
        )

    def outcome(info: Any, done: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if not bool(done.any()):
            return torch.zeros_like(done), torch.zeros_like(done)
        from ._native import _measure

        return _measure(task, env)["metric_baseline_success"].bool(), done.clone()

    def views(obs: Any) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        visible = observations(task, env, obs)
        # TaskProgramExpert resolves privileged geometry through its bound host;
        # its observation argument needs no copies of the full SDK sensor tree.
        return visible, {"qpos": visible["qpos"]}

    options = dict(
        max_episode_steps=300,
        auto_reset=False,
        observation_views=views,
        stage=stage,
        outcome=outcome,
    )
    if collection_manifest is None:
        collector = DaggerCollector(expert.environment, **options)
    else:
        from ._scenes import SceneRequestCollector
        from ._protocol import journal, read

        collector = SceneRequestCollector(
            task,
            expert.environment,
            env,
            read(Path(collection_manifest))["requests"],
            bootstrap_episodes,
            on_scene_reset=(
                None if scene_audit is None else lambda row: journal(scene_audit, row)
            ),
            **options,
        )
    return collector, expert


def worker_factory(
    env: Any, policy_state: Mapping[str, Any], options: Mapping[str, Any]
) -> tuple[Any, Any, Any]:
    """Install the same task/expert/ACT contract in the native ODS producer."""
    factory = ModelFactory(
        options["task"],
        options["normalizer"],
        action_reference=options.get("action_reference", "absolute"),
        include_tcp_fk=options.get("include_tcp_fk"),
        two_view_mosaic=options.get("two_view_mosaic"),
    )
    _encoder_id(
        options.get("action_reference", "absolute"),
        include_tcp_fk=factory.include_tcp_fk,
        two_view_mosaic=factory.two_view_mosaic,
    )
    if options.get("encoder_id", _ENCODERS["absolute"]) != factory.encoder_id:
        raise ValueError("ODS worker codec/encoder differs from the owner")
    model = factory.model(pretrained=False)
    model.load_state_dict(policy_state)
    from ._protocol import digest

    if (
        digest(Path(options["collection_manifest"]))
        != options["collection_manifest_sha256"]
    ):
        raise ValueError("The frozen collecting scene manifest changed")
    controller = dict(
        device=str(env.unwrapped.device),
        dtype=str(env.unwrapped.robot.get_qpos().dtype),
    )
    if options.get("controller") != controller:
        raise ValueError(
            "ODS native controller differs from the frozen bootstrap schema"
        )
    collector, expert = make_collector(
        options["task"],
        env.unwrapped,
        collection_manifest=options["collection_manifest"],
        bootstrap_episodes=options["bootstrap_episodes"],
        scene_audit=Path(options["scene_audit"]),
    )
    return (
        collector,
        factory.policy(
            model,
            controller_device=env.unwrapped.device,
            controller_dtype=env.unwrapped.robot.get_qpos().dtype,
        ),
        expert,
    )
