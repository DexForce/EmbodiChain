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
"""Native Isaac Lab tasks and evaluation settings shared by both runners."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from .robots import resolve_asset_path

__all__ = [
    "ISAACLAB_TASK_MAP",
    "build_env_and_agent_cfgs",
    "prepare_evaluation",
    "stratify_rough_terrain",
]

# Map benchmark task_id -> official Isaac Lab v3.0.0 task & local cached USD/ActuatorNet
ISAACLAB_TASK_MAP: dict[str, dict[str, Any]] = {
    "go2_flat_implicit": {
        "isaac_id": "Isaac-Velocity-Flat-UnitreeGo2",
        "usd": "IsaacLab/Robots/Unitree/Go2/go2.usd",
        "foot_regex": ".*_foot",
        "vel_yaw_th": 0.4,
        "yaw_frame": False,
        "world_w": False,
    },
    "go2_flat": {
        "isaac_id": "Isaac-Velocity-Flat-UnitreeGo2",
        "usd": "IsaacLab/Robots/Unitree/Go2/go2.usd",
        "foot_regex": ".*_foot",
        "vel_yaw_th": 0.4,
        "yaw_frame": False,
        "world_w": False,
    },
    "go2_rough_implicit": {
        "isaac_id": "Isaac-Velocity-Rough-UnitreeGo2",
        "usd": "IsaacLab/Robots/Unitree/Go2/go2.usd",
        "foot_regex": ".*_foot",
        "vel_yaw_th": 0.4,
        "yaw_frame": False,
        "world_w": False,
    },
    "go2_rough": {
        "isaac_id": "Isaac-Velocity-Rough-UnitreeGo2",
        "usd": "IsaacLab/Robots/Unitree/Go2/go2.usd",
        "foot_regex": ".*_foot",
        "vel_yaw_th": 0.4,
        "yaw_frame": False,
        "world_w": False,
    },
    "go1_flat_actnet": {
        "isaac_id": "IsaacContrib-Velocity-Flat-UnitreeGo1",
        "usd": "IsaacLab/Robots/Unitree/Go1/go1.usd",
        "actnet": "IsaacLab/ActuatorNets/Unitree/unitree_go1.pt",
        "foot_regex": ".*_foot",
        "vel_yaw_th": 0.4,
        "yaw_frame": False,
        "world_w": False,
    },
    "a1_flat": {
        "isaac_id": "IsaacContrib-Velocity-Flat-UnitreeA1",
        "usd": "IsaacLab/Robots/Unitree/A1/a1.usd",
        "foot_regex": ".*_foot",
        "vel_yaw_th": 0.4,
        "yaw_frame": False,
        "world_w": False,
    },
    "anymal_d_flat": {
        "isaac_id": "Isaac-Velocity-Flat-AnymalD",
        "usd": "IsaacLab/Robots/ANYbotics/ANYmal-D/anymal_d.usd",
        "actnet": "IsaacLab/ActuatorNets/ANYbotics/anydrive_3_lstm_jit.pt",
        "foot_regex": ".*_FOOT",
        "vel_yaw_th": 0.4,
        "yaw_frame": False,
        "world_w": False,
    },
    "anymal_b_flat": {
        "isaac_id": "IsaacContrib-Velocity-Flat-AnymalB",
        "usd": "IsaacLab/Robots/ANYbotics/ANYmal-B/anymal_b.usd",
        "actnet": "IsaacLab/ActuatorNets/ANYbotics/anydrive_3_lstm_jit.pt",
        "foot_regex": ".*_FOOT",
        "vel_yaw_th": 0.4,
        "yaw_frame": False,
        "world_w": False,
    },
    "spot_flat": {
        "isaac_id": "IsaacContrib-Velocity-Flat-Spot",
        "usd": "Robots/BostonDynamics/spot/spot.usd",
        "foot_regex": ".*_foot",
        "vel_yaw_th": 0.4,
        "yaw_frame": False,
        "world_w": False,
    },
    "cassie_flat": {
        "isaac_id": "Isaac-Velocity-Flat-Cassie",
        "usd": "IsaacLab/Robots/Agility/Cassie/cassie.usd",
        "foot_regex": ".*toe",
        "vel_yaw_th": 0.8,
        "yaw_frame": False,
        "world_w": False,
    },
    "h1_flat": {
        "isaac_id": "Isaac-Velocity-Flat-H1",
        "usd": "IsaacLab/Robots/Unitree/H1/h1_minimal.usd",
        "foot_regex": ".*ankle_link",
        "vel_yaw_th": 0.8,
        "yaw_frame": True,
        "world_w": True,
    },
    "h1_rough": {
        "isaac_id": "Isaac-Velocity-Rough-H1",
        "usd": "IsaacLab/Robots/Unitree/H1/h1_minimal.usd",
        "foot_regex": ".*ankle_link",
        "vel_yaw_th": 0.8,
        "yaw_frame": True,
        "world_w": True,
    },
    "g1_37dof_flat": {
        "isaac_id": "Isaac-Velocity-Flat-G1",
        "usd": "IsaacLab/Robots/Unitree/G1/g1_minimal.usd",
        "foot_regex": ".*_ankle_roll_link",
        "vel_yaw_th": 0.8,
        "yaw_frame": True,
        "world_w": True,
    },
    "g1_37dof_rough": {
        "isaac_id": "Isaac-Velocity-Rough-G1",
        "usd": "IsaacLab/Robots/Unitree/G1/g1_minimal.usd",
        "foot_regex": ".*_ankle_roll_link",
        "vel_yaw_th": 0.8,
        "yaw_frame": True,
        "world_w": True,
    },
    "g1_29dof_flat": {
        "isaac_id": "Isaac-Velocity-Flat-G1",
        "usd": "IsaacLab/Robots/Unitree/G1/g1_minimal.usd",
        "foot_regex": ".*_ankle_roll_link",
        "vel_yaw_th": 0.8,
        "yaw_frame": True,
        "world_w": True,
    },
    "g1_29dof_rough": {
        "isaac_id": "Isaac-Velocity-Rough-G1",
        "usd": "IsaacLab/Robots/Unitree/G1/g1_minimal.usd",
        "foot_regex": ".*_ankle_roll_link",
        "vel_yaw_th": 0.8,
        "yaw_frame": True,
        "world_w": True,
    },
}


def _resolve_local_asset(rel: str) -> str | None:
    path = Path(resolve_asset_path(rel))
    return str(path) if path.is_file() and path.stat().st_size > 0 else None


def build_env_and_agent_cfgs(
    args: argparse.Namespace,
    meta: dict[str, Any],
    *,
    num_envs: int,
    seed: int,
    clean_eval: bool = False,
) -> tuple[Any, Any, dict[str, Any], int]:
    """Resolve a native velocity task and the RSL-RL configuration.

    Args:
        args: Reference runner flags.
        meta: Entry from the benchmark task mapping.
        num_envs: Number of parallel environments.
        seed: Native task and trainer seed.
        clean_eval: Disable training perturbations and defer timeouts.

    Returns:
        Environment, original agent object, trainer dictionary and evaluation horizon.
    """
    from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg

    isaac_id = meta["isaac_id"]
    env_cfg = parse_env_cfg(
        isaac_id,
        device=args.device,
        num_envs=int(num_envs),
        overrides=["physics=newton_mjwarp"],
    )
    env_cfg.seed = int(seed)
    if hasattr(env_cfg.sim.physics, "deterministic_mode"):
        env_cfg.sim.physics.deterministic_mode = (
            "run_to_run" if args.deterministic else "not_guaranteed"
        )

    # Use local copies of the native USD and actuator assets when available.
    local_usd = _resolve_local_asset(meta["usd"])
    if local_usd is not None:
        env_cfg.scene.robot.spawn.usd_path = local_usd
    if "actnet" in meta:
        local_pt = _resolve_local_asset(meta["actnet"])
        if local_pt is not None:
            for act_cfg in env_cfg.scene.robot.actuators.values():
                if hasattr(act_cfg, "network_file"):
                    act_cfg.network_file = local_pt
    if hasattr(env_cfg.scene, "terrain") and env_cfg.scene.terrain is not None:
        env_cfg.scene.terrain.visual_material = None
    if hasattr(env_cfg.scene, "sky_light"):
        env_cfg.scene.sky_light = None

    orig_ep_len_s = float(getattr(env_cfg, "episode_length_s", 20.0))
    step_dt_est = float(env_cfg.sim.dt) * int(env_cfg.decimation)
    orig_max_ep_steps = int(round(orig_ep_len_s / step_dt_est))

    if clean_eval:
        prepare_evaluation(env_cfg, orig_ep_len_s)

    agent_cfg = load_cfg_from_registry(isaac_id, "rsl_rl_cfg_entry_point")
    try:
        import importlib.metadata as _imeta

        from isaaclab_rl.rsl_rl.utils import handle_deprecated_rsl_rl_cfg

        agent_cfg = handle_deprecated_rsl_rl_cfg(
            agent_cfg, _imeta.version("rsl-rl-lib")
        )
    except ImportError:
        pass
    agent_cfg.seed = int(seed)
    agent_dict = agent_cfg.to_dict()
    if not isinstance(agent_dict.get("obs_groups"), dict):
        agent_dict["obs_groups"] = {"actor": ["policy"], "critic": ["policy"]}
    for m_key in ("actor", "critic", "policy"):
        if isinstance(agent_dict.get(m_key), dict):
            for dep_k in (
                "stochastic",
                "init_noise_std",
                "noise_std_type",
                "state_dependent_std",
            ):
                agent_dict[m_key].pop(dep_k, None)
    return env_cfg, agent_cfg, agent_dict, orig_max_ep_steps


def stratify_rough_terrain(
    raw_env: Any, num_scenes: int
) -> tuple[Any, int, int] | None:
    """Cycle through levels and terrain types before evaluation.

    Args:
        raw_env: Unwrapped Isaac Lab environment.
        num_scenes: Number of initial states to place.

    Returns:
        Level indices, number of levels and number of terrain types on rough tasks.
    """
    import torch

    terrain = getattr(raw_env.scene, "terrain", None)
    if terrain is None or getattr(terrain, "terrain_origins", None) is None:
        return None
    origins = terrain.terrain_origins  # (num_rows, num_cols, 3)
    n_rows, n_cols = int(origins.shape[0]), int(origins.shape[1])
    N = min(int(num_scenes), int(raw_env.num_envs))
    idx = torch.arange(N, dtype=torch.long, device=raw_env.device)
    levels = idx % n_rows
    types = (idx // n_rows) % n_cols
    terrain.terrain_levels[:N] = levels
    terrain.terrain_types[:N] = types
    terrain.env_origins[:N] = origins[levels, types]
    return levels.detach().clone(), n_rows, n_cols


def prepare_evaluation(env_cfg: Any, orig_ep_len_s: float) -> None:
    """Apply the same held-out settings for reference and transferred policies.

    Args:
        env_cfg: Native Isaac Lab task configuration to update.
        orig_ep_len_s: Original episode duration in seconds.
    """
    # Clean held-out eval protocol:
    # 1. Disable obs noise corruption
    if hasattr(env_cfg, "observations") and hasattr(env_cfg.observations, "policy"):
        env_cfg.observations.policy.enable_corruption = False
    # 2. Disable pushes & startup/runtime physical DR
    if hasattr(env_cfg, "events"):
        for ev_name in (
            "push_robot",
            "add_base_mass",
            "base_com",
            "physics_material",
            "base_external_force_torque",
        ):
            if hasattr(env_cfg.events, ev_name):
                setattr(env_cfg.events, ev_name, None)
    # 3. Disable rough-terrain curriculum mutations during eval
    if hasattr(env_cfg, "curriculum") and env_cfg.curriculum is not None:
        if hasattr(env_cfg.curriculum, "terrain_levels"):
            env_cfg.curriculum.terrain_levels = None
    # 4. Prevent timeout auto-reset at step H-1 so final step state is strictly pre-reset
    env_cfg.episode_length_s = max(orig_ep_len_s * 5.0, 100.0)
