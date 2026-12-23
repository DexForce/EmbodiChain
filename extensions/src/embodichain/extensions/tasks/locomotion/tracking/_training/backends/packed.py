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

"""Packed physical rows, replay-backed imagination and exact cursor recovery."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import TYPE_CHECKING
import torch

from embodichain.extensions.models.policy.motion_tracking import MotionTrackingPolicy
from embodichain.lab.gym.utils.gym_utils import config_to_cfg
from embodichain.lab.gym.utils.registration import build_env
from embodichain.learning.rl.differentiable_trainer import DifferentiableTrainerCfg
from embodichain.utils.config_paths import resolve_config_path
from ..._packed import PackedTrackingEnv, _state
from ..learning.world import build_algorithm
from .rollout import _Imagined

if TYPE_CHECKING:
    from ..session import MotionTraining

__all__: list[str] = []

_CURSORS = ("x", "frame", "prev", "history", "bias", "first", "gain", "_elapsed_steps")


def make_env(gym: dict, seed: int, *, evaluation: bool = False) -> PackedTrackingEnv:
    """Build training and independent evaluation from the same resolved deployment."""
    if gym["num_envs"] < 1:
        raise ValueError("Expected a positive environment count")
    if evaluation:
        gym["env"]["extensions"]["motion_tracking"].update(
            reset_noise=False, observation_noise=False, adaptive_sampling=False
        )
    cfg = config_to_cfg(gym)
    cfg.seed = seed
    return build_env(gym["id"], base_env_cfg=cfg)


def anchors(e: PackedTrackingEnv) -> list[tuple[int, int]]:
    """Return applicable hard starts in local frame numbers for this clip layout."""
    if not e.profile.anchors:
        return []
    bank = json.loads(resolve_config_path(e.profile.anchors).read_text())
    return [
        (i, f)
        for i, (key, n) in enumerate(
            zip(e.motion.names, e.motion.lengths.tolist(), strict=True)
        )
        if key in bank and n == bank[key]["length"]
        for f in bank[key]["frames"]
    ]


def identity(e: PackedTrackingEnv) -> dict:
    """Bind artifacts to motion content, ordered joints, actuator and geometry arrays."""
    digest = hashlib.sha256()
    for field in (
        "geom_type",
        "geom_size",
        "geom_pos",
        "geom_quat",
        "geom_bodyid",
        "geom_contype",
        "geom_conaffinity",
        "geom_condim",
        "geom_friction",
        "geom_solref",
        "geom_solimp",
        "geom_margin",
        "geom_gap",
        "exclude_signature",
        "body_mass",
        "body_inertia",
        "body_ipos",
        "body_iquat",
        "body_pos",
        "body_quat",
        "jnt_range",
        "jnt_axis",
        "dof_armature",
        "dof_damping",
        "actuator_gainprm",
        "actuator_biasprm",
        "actuator_trnid",
        "jnt_actfrcrange",
    ):
        digest.update(getattr(e.model, field).tobytes())
    return dict(
        physics=digest.hexdigest(),
        motion=e.motion.content_digest,
        joints=e.names,
        rest=e.rest.tolist(),
        scale=e.scale.tolist(),
        step_dt=e.step_dt,
        solver_steps=e.solver_steps,
        observation=dict(
            reference_displacement=e.task.reference_displacement,
            future_offsets=e.task.cfg.future_offsets,
            align_body_velocity_heading=e.task.cfg.align_body_velocity_heading,
        ),
    )


class PackedBackend:
    """Use the packed simulator for both learning and in-process rollouts."""

    policy_boundary = True

    def __init__(self, gym: dict, flow: dict) -> None:
        self.env = make_env(gym, flow["seed"])
        self.sampler = self.env.sampler
        self.motion_path = self.env.path

    def setup(self, run: MotionTraining, policy: dict) -> None:
        """Initialize the actor before dynamics to preserve the seeded weights."""
        e, flow = self.env, run.workflow
        e.discount = run.config["algorithm"]["cfg"]["gamma"]
        run.policy = MotionTrackingPolicy.from_config(
            policy,
            obs_space=e.single_observation_space,
            action_space=e.single_action_space,
            device=e.device,
        )
        torch.nn.init.zeros_(run.policy.critic[-1].weight)
        run.algorithm = build_algorithm(run.config["algorithm"], run.policy, e.device)
        run.build_world(bias=(e.task.dof, torch.float32))
        imagined = _Imagined(e, run.model, run.replay, flow["horizon"])
        imagined.num_envs = min(flow["learning_batch"], e.num_envs)
        imagined.graph_enabled = bool(
            flow.get("mimic")
            and flow.get("mimic_cuda_graph")
            and e.device.type == "cuda"
        )
        run.bind(
            imagined,
            DifferentiableTrainerCfg(
                rollout_mode="complete",
                segment_length=flow["horizon"],
                deterministic_actions=True,
                action_adjoint_max_norm=flow["action_adjoint_max_norm"],
            ),
        )
        run.policy.train()

    def identity(self) -> dict:
        return identity(self.env)

    def capture(self, run: MotionTraining) -> dict:
        e = self.env
        return dict(
            replay=run.replay.state_dict(),
            env_rng=e.rng.get_state(),
            rows={name: getattr(e, name).detach() for name in _CURSORS},
        )

    def restore(self, run: MotionTraining, state: dict) -> None:
        e = self.env
        run.replay.load_state_dict(state["replay"])
        for name in _CURSORS:
            setattr(e, name, state["rows"][name].to(e.device))
        e.rng.set_state(state["env_rng"])
        e.obs = e.observe(_state(e.x), e.frame, e.history)

    def evaluate(self, run: MotionTraining, label: str, cap: int | None) -> dict:
        from ..evaluation.packed import evaluate

        return evaluate(self.env, run.evaluation_actor(), cap=cap)

    @staticmethod
    def evaluate_checkpoint(
        *,
        state: dict,
        trajectories: Path | None,
        max_steps: int | None,
        seed: int,
        mode: str,
        num_envs: int | None,
        quaternion_order: str | None,
        checkpoint: Path,
        output: Path,
    ) -> dict:
        """Verify the saved calibration before rolling out an independent actor."""
        from ..evaluation.rollout import load_policy
        from ..evaluation.packed import evaluate

        if quaternion_order not in (None, "xyzw") or mode != "quality":
            raise ValueError(
                "Packed evaluation expects XYZW references and quality mode"
            )
        gym = state["gym_config"]
        gym["num_envs"] = 64 if num_envs is None else num_envs
        env = make_env(gym, seed, evaluation=True)
        try:
            current = identity(env)
            if "reference_policy" in state:
                if state["physics"] != current["physics"]:
                    raise ValueError("Registered policy and deployment physics differ")
            elif any(
                state["identity"][k] != value
                for k, value in current.items()
                if k != "motion"
            ):
                raise ValueError("Checkpoint and deployment physics or controls differ")
            report = evaluate(
                env,
                load_policy(env, state["policy"]).actor,
                cap=max_steps + 1 if max_steps is not None else None,
                record=trajectories,
            )
        finally:
            env.close()
        report["full_horizon"] = max_steps is None
        return report

    def close(self) -> None:
        self.env.close()
