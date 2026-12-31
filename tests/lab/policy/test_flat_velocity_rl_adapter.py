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

"""Numerical parity and lifecycle tests for FlatVelocityRLSessionAdapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml
from scipy.spatial.transform import Rotation

from dexsim.kit.motion_policy import (
    AdapterRequest,
    EvaluationFrame,
    PolicyContext,
    RobotDescription,
    RobotState,
)

from embodichain.extensions.models.policy.flat_velocity_rl import (
    FlatVelocityRLSessionAdapter,
)
from embodichain.extensions.tasks.locomotion.velocity.contracts.anymal_c.config import (
    load_config as load_anymal_cfg,
)
from embodichain.extensions.tasks.locomotion.velocity.contracts.anymal_c.mdp import (
    ANYmalCState,
    build_observations as build_anymal_obs,
)
from embodichain.extensions.tasks.locomotion.velocity.contracts.g1.config import (
    load_config as load_g1_cfg,
)
from embodichain.extensions.tasks.locomotion.velocity.contracts.g1.mdp import (
    G1State,
    build_observations as build_g1_obs,
)
from embodichain.extensions.tasks.locomotion.velocity.contracts.go1.config import (
    load_config as load_go1_cfg,
)
from embodichain.extensions.tasks.locomotion.velocity.contracts.go1.mdp import (
    Go1State,
    build_observations as build_go1_obs,
)
from embodichain.learning.rl.policies import build_policy

pytestmark = pytest.mark.no_sim


def _write_synthetic_bundle(
    root: Path,
    *,
    env_id: str,
    actor_dim: int,
    critic_dim: int,
    action_dim: int,
    legacy_action: bool = False,
) -> tuple[Path, Path, Path]:
    policy_block = {
        "name": "actor_critic",
        "actor_obs_normalization": True,
        "critic_obs_normalization": True,
        "obs_groups": {"actor": ["policy"], "critic": ["critic"]},
        "actor": {
            "type": "mlp",
            "network_cfg": {"hidden_sizes": [32, 16], "activation": "elu"},
        },
        "critic": {
            "type": "mlp",
            "network_cfg": {"hidden_sizes": [32, 16], "activation": "elu"},
        },
    }
    policy = build_policy(
        policy_block,
        actor_dim,
        action_dim,
        torch.device("cpu"),
        critic_obs_space=critic_dim,
    )
    checkpoint = root / "checkpoint.pt"
    torch.save({"policy": policy.state_dict()}, checkpoint)
    train_yaml = root / "train.yaml"
    train_yaml.write_text(
        yaml.safe_dump({"trainer": {}, "policy": policy_block}), encoding="utf-8"
    )
    env_yaml = root / "env.yaml"
    joint_position = (
        {"func": "DefaultJointPositionTerm", "params": {}}
        if legacy_action
        else {"params": {"clip": None}}
    )
    env_yaml.write_text(
        yaml.safe_dump(
            {
                "id": env_id,
                "env": {"actions": {"joint_position": joint_position}},
            }
        ),
        encoding="utf-8",
    )
    return checkpoint, train_yaml, env_yaml


def _make_frame(
    joint_names: tuple[str, ...],
    qpos: np.ndarray,
    qvel: np.ndarray,
    rot_mat: np.ndarray,
    lin_vel_w: np.ndarray,
    ang_vel_w: np.ndarray,
    command: np.ndarray,
    root_z: float = 0.75,
) -> EvaluationFrame:
    root_pose = np.eye(4, dtype=np.float32)
    root_pose[:3, :3] = rot_mat.astype(np.float32)
    root_pose[2, 3] = root_z
    root_vel = np.concatenate((lin_vel_w, ang_vel_w)).astype(np.float32)
    state = RobotState(
        joint_names=joint_names,
        qpos=qpos.astype(np.float32),
        qvel=qvel.astype(np.float32),
        target_qpos=qpos.astype(np.float32),
        target_qvel=qvel.astype(np.float32),
        joint_effort=np.zeros_like(qpos, dtype=np.float32),
        root_name="pelvis",
        root_pose=root_pose,
        root_velocity=root_vel,
        link_names=(),
        link_poses=np.zeros((0, 4, 4), dtype=np.float32),
        link_velocities=np.zeros((0, 6), dtype=np.float32),
    )
    return EvaluationFrame(
        control_step=0,
        policy_time=0.0,
        simulation_time=0.0,
        simulation_step=0,
        robot_state=state,
        controls={"command": command.astype(np.float32)},
    )


def test_g1_flat_session_adapter_matches_contract_observations_and_infers(
    tmp_path: Path,
) -> None:
    """FlatVelocityRLSessionAdapter matches contracts/g1/mdp.py bit-for-bit on shuffled joints."""
    cfg = load_g1_cfg()
    ckpt, train_yaml, env_yaml = _write_synthetic_bundle(
        tmp_path,
        env_id="UnitreeG1FlatRL-v1",
        actor_dim=cfg.actor_observation_dim,
        critic_dim=cfg.critic_observation_dim,
        action_dim=cfg.action_dim,
        legacy_action=True,
    )
    adapter = FlatVelocityRLSessionAdapter(
        AdapterRequest(
            asset_path=ckpt,
            models={"checkpoint": ckpt},
            resources={"train_config": train_yaml, "env_config": env_yaml},
            config={"device": "cpu"},
        )
    )
    # Released PPO snapshots predate the default +/-1 action bounds.
    assert adapter.action_clip is None
    # Reverse joint order in the simulated robot to exercise JointMap remapping.
    sim_joints = tuple(reversed(cfg.joint_names))
    adapter.setup(
        PolicyContext(
            robot=RobotDescription(sim_joints, ("pelvis",), "pelvis"),
            physics_dt=cfg.physics_dt,
            sim_steps_per_control=4,
            policy_dt=cfg.control_dt,
        )
    )

    rng = np.random.default_rng(7)
    policy_qpos = rng.uniform(-0.5, 0.5, size=cfg.action_dim).astype(np.float32)
    policy_qvel = rng.uniform(-1.0, 1.0, size=cfg.action_dim).astype(np.float32)
    prev_action = rng.uniform(-0.3, 0.3, size=cfg.action_dim).astype(np.float32)
    rot = Rotation.from_euler("xyz", [0.08, -0.12, 0.45]).as_matrix().astype(np.float32)
    lin_vel_w = np.array([0.4, -0.1, 0.02], dtype=np.float32)
    ang_vel_w = np.array([0.05, -0.04, 0.25], dtype=np.float32)
    cmd = np.array([0.6, -0.15, 0.2], dtype=np.float32)

    adapter.previous_action = prev_action.copy()
    adapter.episode_step = 13

    frame = _make_frame(
        sim_joints,
        policy_qpos[::-1],
        policy_qvel[::-1],
        rot,
        lin_vel_w,
        ang_vel_w,
        cmd,
    )
    adapter_obs = adapter.build_actor_observation(frame)

    zeros_f = torch.zeros((1, 2), dtype=torch.float32)
    zeros_f3 = torch.zeros((1, 2, 3), dtype=torch.float32)
    g1_state = G1State(
        base_lin_vel_b=torch.from_numpy((rot.T @ lin_vel_w)[None]),
        base_ang_vel_b=torch.from_numpy((rot.T @ ang_vel_w)[None]),
        projected_gravity_b=torch.from_numpy(
            (rot.T @ np.array([0.0, 0.0, -1.0], np.float32))[None]
        ),
        command=torch.from_numpy(cmd[None]),
        joint_pos=torch.from_numpy(policy_qpos[None]),
        joint_vel=torch.from_numpy(policy_qvel[None]),
        joint_acc=torch.zeros((1, cfg.action_dim)),
        action=torch.from_numpy(prev_action[None]),
        last_action=torch.zeros((1, cfg.action_dim)),
        episode_step=torch.tensor([13], dtype=torch.float32),
        root_height=torch.tensor([0.75]),
        foot_height=zeros_f,
        foot_vel_w=zeros_f3,
        foot_contact=zeros_f.bool(),
        foot_force_w=zeros_f3,
        foot_air_time=zeros_f,
        first_foot_contact=zeros_f.bool(),
        soft_joint_lower=torch.zeros((1, cfg.action_dim)),
        soft_joint_upper=torch.zeros((1, cfg.action_dim)),
        reward_body_ang_vel_w=torch.zeros((1, 3)),
        angular_momentum_w=torch.zeros((1, 3)),
        self_collision_count=torch.zeros((1,)),
    )
    expected_actor, _ = build_g1_obs(cfg, g1_state)
    np.testing.assert_allclose(
        adapter_obs, expected_actor[0].numpy(), rtol=1e-6, atol=1e-6
    )

    adapter.reset(frame)
    out = adapter.infer(frame)
    assert out.termination_reason is None
    assert out.action is not None
    assert out.action.joint_names == cfg.joint_names
    assert out.action.position.shape == (cfg.action_dim,)
    assert np.isfinite(out.action.position).all()
    assert adapter.metrics()["root_height_m"] == pytest.approx(0.75)

    # Upside-down root triggers bad_orientation termination.
    flipped = Rotation.from_euler("x", np.pi).as_matrix().astype(np.float32)
    fallen_frame = _make_frame(
        sim_joints,
        policy_qpos[::-1],
        policy_qvel[::-1],
        flipped,
        lin_vel_w,
        ang_vel_w,
        cmd,
    )
    fallen_out = adapter.infer(fallen_frame)
    assert fallen_out.termination_reason is not None
    assert "bad_orientation" in fallen_out.termination_reason
    adapter.close()


@pytest.mark.parametrize(
    ("env_id", "loader", "state_cls", "obs_fn"),
    [
        ("ANYmalCFlatRL-v1", load_anymal_cfg, ANYmalCState, build_anymal_obs),
        ("UnitreeGo1FlatRL-v1", load_go1_cfg, Go1State, build_go1_obs),
    ],
)
def test_anymal_and_go1_observation_layouts_match_contracts(
    tmp_path: Path, env_id: str, loader: Any, state_cls: Any, obs_fn: Any
) -> None:
    """Non-phase velocity tasks (ANYmal-C and Go1) preserve their distinct obs ordering."""
    cfg = loader()
    ckpt, train_yaml, env_yaml = _write_synthetic_bundle(
        tmp_path,
        env_id=env_id,
        actor_dim=cfg.actor_observation_dim,
        critic_dim=cfg.critic_observation_dim,
        action_dim=cfg.action_dim,
    )
    adapter = FlatVelocityRLSessionAdapter(
        AdapterRequest(
            asset_path=ckpt,
            models={"checkpoint": ckpt},
            resources={"train_config": train_yaml, "env_config": env_yaml},
            config={"device": "cpu"},
        )
    )
    adapter.setup(
        PolicyContext(
            robot=RobotDescription(cfg.joint_names, ("base",), "base"),
            physics_dt=cfg.physics_dt,
            sim_steps_per_control=4,
            policy_dt=cfg.control_dt,
        )
    )
    rng = np.random.default_rng(11)
    qpos = rng.uniform(-0.3, 0.3, size=cfg.action_dim).astype(np.float32)
    qvel = rng.uniform(-0.5, 0.5, size=cfg.action_dim).astype(np.float32)
    prev = rng.uniform(-0.2, 0.2, size=cfg.action_dim).astype(np.float32)
    rot = Rotation.from_euler("xyz", [0.03, 0.05, -0.2]).as_matrix().astype(np.float32)
    lin_w = np.array([0.3, 0.1, -0.02], dtype=np.float32)
    ang_w = np.array([0.01, -0.02, 0.15], dtype=np.float32)
    cmd = np.array([0.4, 0.05, -0.1], dtype=np.float32)
    adapter.previous_action = prev.copy()
    frame = _make_frame(cfg.joint_names, qpos, qvel, rot, lin_w, ang_w, cmd)
    got = adapter.build_actor_observation(frame)

    base_lin = torch.from_numpy((rot.T @ lin_w)[None])
    base_ang = torch.from_numpy((rot.T @ ang_w)[None])
    proj_g = torch.from_numpy((rot.T @ np.array([0.0, 0.0, -1.0], np.float32))[None])
    if env_id == "ANYmalCFlatRL-v1":
        st = ANYmalCState(
            base_lin_vel_b=base_lin,
            base_ang_vel_b=base_ang,
            projected_gravity_b=proj_g,
            command=torch.from_numpy(cmd[None]),
            joint_pos=torch.from_numpy(qpos[None]),
            joint_vel=torch.from_numpy(qvel[None]),
            joint_acc=torch.zeros((1, cfg.action_dim)),
            joint_torque=torch.zeros((1, cfg.action_dim)),
            action=torch.from_numpy(prev[None]),
            last_action=torch.zeros((1, cfg.action_dim)),
            foot_air_time=torch.zeros((1, 4)),
            last_foot_air_time=torch.zeros((1, 4)),
            first_foot_contact=torch.zeros((1, 4), dtype=torch.bool),
            illegal_contact_force_by_body=torch.zeros((1, 5)),
            episode_step=torch.zeros((1,)),
            root_height=torch.tensor([0.55]),
        )
    else:
        st = Go1State(
            base_lin_vel_b=base_lin,
            base_ang_vel_b=base_ang,
            projected_gravity_b=proj_g,
            command=torch.from_numpy(cmd[None]),
            joint_pos=torch.from_numpy(qpos[None]),
            encoder_bias=torch.zeros((1, cfg.action_dim)),
            joint_vel=torch.from_numpy(qvel[None]),
            action=torch.from_numpy(prev[None]),
            last_action=torch.zeros((1, cfg.action_dim)),
            episode_step=torch.zeros((1,)),
            root_height=torch.tensor([0.35]),
            foot_height=torch.zeros((1, 4)),
            foot_vel_w=torch.zeros((1, 4, 3)),
            foot_contact=torch.zeros((1, 4), dtype=torch.bool),
            foot_force_w=torch.zeros((1, 4, 3)),
            foot_air_time=torch.zeros((1, 4)),
            first_foot_contact=torch.zeros((1, 4), dtype=torch.bool),
            foot_swing_height_cost=torch.zeros((1, 4)),
            soft_joint_lower=torch.zeros((1, cfg.action_dim)),
            soft_joint_upper=torch.zeros((1, cfg.action_dim)),
            illegal_contact_force=torch.zeros((1,)),
            illegal_contact_force_by_body=torch.zeros((1, 5)),
        )
    expected, _ = obs_fn(cfg, st)
    np.testing.assert_allclose(got, expected[0].numpy(), rtol=1e-6, atol=1e-6)
    adapter.close()


def test_g1_flat_command_bounds_read_twist_ranges_and_preserve_high_velocity(
    tmp_path: Path,
) -> None:
    """G1 velocity adapter reads commands.twist.ranges and preserves (1.75, 0.8, 0.0)."""
    cfg = load_g1_cfg()
    ckpt, train_yaml, env_yaml = _write_synthetic_bundle(
        tmp_path,
        env_id="UnitreeG1FlatRL-v1",
        actor_dim=cfg.actor_observation_dim,
        critic_dim=cfg.critic_observation_dim,
        action_dim=cfg.action_dim,
    )
    adapter = FlatVelocityRLSessionAdapter(
        AdapterRequest(
            asset_path=ckpt,
            models={"checkpoint": ckpt},
            resources={"train_config": train_yaml, "env_config": env_yaml},
            config={"device": "cpu"},
        )
    )
    np.testing.assert_allclose(adapter.command_low, [-1.0, -1.0, -1.0])
    np.testing.assert_allclose(adapter.command_high, [2.0, 1.0, 1.0])

    adapter.setup(
        PolicyContext(
            robot=RobotDescription(cfg.joint_names, ("pelvis",), "pelvis"),
            physics_dt=cfg.physics_dt,
            sim_steps_per_control=4,
            policy_dt=cfg.control_dt,
        )
    )
    high_cmd = np.array([1.75, 0.8, 0.0], dtype=np.float32)
    frame = _make_frame(
        cfg.joint_names,
        np.zeros(cfg.action_dim, dtype=np.float32),
        np.zeros(cfg.action_dim, dtype=np.float32),
        np.eye(3, dtype=np.float32),
        np.zeros(3, dtype=np.float32),
        np.zeros(3, dtype=np.float32),
        high_cmd,
    )
    obs = adapter.build_actor_observation(frame)
    # G1 actor observation layout: base_ang_vel_b (3), projected_gravity_b (3), command (3), ...
    np.testing.assert_allclose(obs[6:9], high_cmd, rtol=1e-6, atol=1e-6)
    adapter.close()
