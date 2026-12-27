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

"""Reset event and packed encoder interface for calibrated workcells."""

from __future__ import annotations

import math
import secrets
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import torch
from tensordict import TensorDict

from embodichain.lab.calibration._binding import CalibrationBinding
from embodichain.lab.calibration.profile import CalibrationProfile
from embodichain.lab.calibration.session import CalibrationSession
from ..cfg import EventCfg, SceneEntityCfg
from ..manager_base import Functor

if TYPE_CHECKING:
    from ...embodied_env import EmbodiedEnv

__all__ = ["ApplyCalibratedRandomization"]


def _profile_for_env(
    env: EmbodiedEnv,
) -> tuple[CalibrationProfile, CalibrationBinding] | tuple[None, None]:
    """Preflight before filtering disabled sensors or declaring scene objects."""
    events = getattr(env.cfg, "events", None)
    terms = (
        (events.items() if isinstance(events, Mapping) else vars(events).items())
        if events
        else ()
    )
    selected = []
    writes = []
    for name, term in terms:
        if not isinstance(term, EventCfg):
            continue
        func = term.func
        if isinstance(func, str):
            func = env._configured_functor_callable(term)
        if func is ApplyCalibratedRandomization:
            selected.append(term)
        elif getattr(func, "__name__", "") in {
            "randomize_robot_qpos",
            "randomize_articulation_root_pose",
            "randomize_camera_extrinsics",
            "randomize_camera_intrinsics",
        }:
            writes.append((name, term))
    if not selected:
        if getattr(env.cfg, "additional_robots", None):
            raise ValueError("Multiple robots require a calibration reset event")
        return None, None
    if len(selected) != 1 or selected[0].mode != "reset":
        raise ValueError("Declare exactly one calibration event in reset mode")
    if (
        env.cfg.control_parts
        or env.cfg.active_joint_ids
        or getattr(env.cfg, "task_program_execution", "expert") != "expert"
        or getattr(env.cfg, "usd_scene", None)
    ):
        raise ValueError(
            "Calibrated control owns joint selection and requires joint-position control with expert execution"
        )
    if env.cfg.expert_trajectory.joint_command_mode != "position":
        raise ValueError("Calibrated expert trajectories require position mode")
    params = selected[0].params
    source = params["profile"]
    profile = (
        CalibrationProfile.load(source["fpath"], device=env.sim_cfg.device)
        if "fpath" in source
        else CalibrationProfile(source, device=env.sim_cfg.device)
    )
    binding = profile.bind(params.get("binding"))
    uids = binding.robot_uids
    entities = [cfg.uid for cfg in params["entity_cfgs"]]
    if len(set(entities)) != len(entities) or set(entities) != uids:
        raise ValueError(
            "Calibration entity_cfgs must identify all distinct robot UIDs"
        )
    if profile.residual_factors and not env.cfg.enable_sensor:
        raise ValueError("Calibration requires the configured wrist cameras")
    resources = uids.union(binding.cameras.values())
    for name, term in writes:
        targets = [term.params.get("entity_cfg"), *term.params.get("entity_cfgs", ())]
        if any(getattr(t, "uid", None) in resources for t in targets):
            raise ValueError(f"Calibration conflicts with event {name}")
    return profile, binding


class _EncoderData:
    def __init__(self, session: CalibrationSession) -> None:
        self._session = session

    @property
    def qpos_limits(self) -> torch.Tensor:
        return self._session.encoder_limits


class _EncoderRobot:
    """Gym joint view only. Native physical state stays on env.robots[uid]."""

    def __init__(self, session: CalibrationSession) -> None:
        self.session = session
        self.joint_names = session.joint_names
        self.dof = len(self.joint_names)
        self.active_joint_ids = list(range(self.dof))
        self.uid = "calibrated"
        # Observation capture caches physical state by asset UID.
        while self.uid in session.sim.asset_uids:
            self.uid = "_" + self.uid
        self.body_data = _EncoderData(session)

    def get_joint_ids(
        self, name: str | None = None, remove_mimic: bool = False
    ) -> list[int]:
        return self.active_joint_ids if name is None else self.session.parts[name]

    def get_proprioception(self) -> TensorDict:
        observations = {
            uid: r.get_proprioception() for uid, r in self.session.robots.items()
        }
        fields = {
            key: self.session.pack({uid: obs[key] for uid, obs in observations.items()})
            for key in ("qpos", "qvel", "qf")
        }
        fields["qpos"] = self.session.to_encoder(fields["qpos"])
        return TensorDict(
            fields, batch_size=[self.session.sim.num_envs], device=fields["qpos"].device
        )

    def get_qpos(self, *, target: bool = False) -> torch.Tensor:
        return self.session.to_encoder(
            self.session.pack(
                {
                    uid: r.get_qpos(target=target)
                    for uid, r in self.session.robots.items()
                }
            )
        )

    def set_qpos(
        self, qpos: torch.Tensor, joint_ids: Sequence[int] | None = None
    ) -> None:
        if joint_ids is not None and list(joint_ids) != self.active_joint_ids:
            raise ValueError("A calibrated command must cover the packed joint layout")
        self.session.command(qpos)


class ApplyCalibratedRandomization(Functor):
    """Apply one recorded or jointly sampled calibration to all requested rows."""

    def __init__(self, cfg: EventCfg, env: EmbodiedEnv) -> None:
        super().__init__(cfg, env)
        if not isinstance(getattr(env, "calibration", None), CalibrationSession):
            raise ValueError("Declare calibration before initializing the environment")
        self.revision = None
        self._default_seed = secrets.randbits(63)
        params = cfg.params
        distribution = params.get("distribution", "joint_gaussian")
        if (
            distribution not in ("off", "nominal", "calibrated")
            and distribution != env.calibration.profile.distribution
        ):
            raise ValueError("Calibration distribution requires a matching posterior")
        gamma = params.get("gamma", 1.0)
        if not math.isfinite(gamma) or gamma <= 0:
            raise ValueError("Expected finite positive gamma")
        if params.get("command_space", "encoder_absolute") != "encoder_absolute":
            raise ValueError("Only absolute encoder commands are supported")

    def __call__(
        self,
        env: EmbodiedEnv,
        env_ids: torch.Tensor | slice,
        entity_cfgs: list[SceneEntityCfg],
        profile: dict[str, Any],
        distribution: str = "joint_gaussian",
        gamma: float = 1.0,
        worker: int = 0,
        command_space: str = "encoder_absolute",
        verify_on_reset: bool = True,
        binding: dict[str, Any] | None = None,
    ) -> None:
        if isinstance(env_ids, slice):
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        manager = env.event_manager
        if self.revision != manager.seed_revision:
            env.calibration.reseed()
            self.revision = manager.seed_revision
        env._verify_calibration_on_reset = verify_on_reset
        with env.episode_context.check(f"events/{self.name}", env_ids) as finish:
            env.calibration.reset(
                env_ids,
                seed=self._default_seed if manager.seed is None else manager.seed,
                worker=worker,
                distribution=distribution,
                gamma=gamma,
                replay=getattr(env, "_calibration_replay", None),
            )
            finish(
                accepted=True,
                metadata={
                    i: {
                        "profile": env.calibration.profile.digest,
                        "sample_id": env.calibration.sample_id(i),
                    }
                    for i in env_ids.tolist()
                },
            )
