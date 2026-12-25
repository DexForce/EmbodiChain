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
"""Isaac Lab v3.0.0-aligned Differentiable Velocity Locomotion Environment.

Loads real EmbodiChain / Isaac Lab robot assets via DexSim's ``SimulationManager``
and ``PureMuJoCoFunctionalDynamics`` (native C++/CUDA analytic adjoint), and
satisfies every contract required by:

- ``SyncCollector`` + ``PPO`` (model-free RL)
- ``DifferentiableTrainer`` + ``APG`` / ``APGActorCritic`` (``complete``,
  ``checkpointed_bptt``, ``truncated_bptt`` / SHAC, ``adaptive_truncated_bptt`` / AHAC)
- ``CUDAGraphTruncatedBPTTStrategy`` (CUDA-Graph captured SHAC)
- ``SuperMimic`` (learned residual world model + analytic FK/obs/reward + imagined APG)
"""

from __future__ import annotations

import math
import re
import warnings
from collections.abc import Mapping
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
import torch
import torch.nn.functional as F

from dexsim.engine.newton_physics import DexUniSolverCfg, MuJoCoAdjointCfg

try:
    from embodichain.learning.rl.env import DifferentiationSpec
except ImportError:
    from embodichain.lab.differentiation import DifferentiationSpec
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import NewtonPhysicsCfg, RenderCfg, RobotCfg

from .fk import BatchedMuJoCoFK

# Always use scripts.benchmark.rl.diff_locomotion.actuators so P0-04 state_meta() / float32-only state_tensors()
# fixes are guaranteed active regardless of upstream EmbodiChain actuator module versions.
from .actuators import DiffActuator, build_diff_actuator
from .rewards_v2 import compute_diff_smooth_v2_terms, resolve_quad_diagonal_pairs

from .robots import (
    LocoTaskSpec,
    find_matching_indices,
    get_task_spec,
    match_regex_map,
)
from .terrain import (
    TERRAIN_NUM_LEVELS,
    TERRAIN_RES,
    TERRAIN_ZONE_CENTERS_X,
    MuJoCoHeightfieldMap,
    ensure_curriculum_hfield_obj,
)


def _wrap_to_pi(angle: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def _quat_from_yaw_wxyz(yaw: torch.Tensor) -> torch.Tensor:
    half = 0.5 * yaw
    zeros = torch.zeros_like(half)
    return torch.stack((torch.cos(half), zeros, zeros, torch.sin(half)), dim=-1)


class IsaacVelocityDiffEnv:
    """Vectorized Isaac Lab v3.0.0 velocity-tracking environment on DexSim adjoint."""

    def __init__(
        self,
        task_id: str,
        *,
        num_envs: int = 256,
        precision_mode: str = "fp32_refined",
        device: str | torch.device = "cuda:0",
        seed: int = 0,
        enable_dr: bool = True,
        enable_obs_noise: bool = True,
        enable_push: bool = True,
        enable_physics_dr: bool = False,
        mass_scale_override: float | None = None,
        friction_scale_override: float | None = None,
        max_episode_steps: int | None = None,
        mesh_contact_mode: str = "manifold",
        hfield_contact_mode: str = "manifold",
        unsupported_pair_policy: str = "warn",
        solver_iterations: int | None = None,
        use_forward_cuda_graph: bool = True,
        deterministic: bool = False,
        enable_multiccd: bool = False,
        check_residual: bool = False,
        reward_mode: str = "diff_smooth",
        eval_mode: bool = False,
        vel_shaping_weight: float = 0.0,
        force_branchless_step: bool = False,
    ) -> None:
        self.spec: LocoTaskSpec = get_task_spec(task_id)
        self.task_id = self.spec.task_id
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.dt = float(self.spec.physics_dt)
        self.control_substeps = int(self.spec.decimation)
        self.step_dt = float(self.dt * self.control_substeps)
        self.max_episode_steps = int(
            self.spec.max_episode_steps
            if max_episode_steps is None
            else max_episode_steps
        )
        self.precision_mode = str(precision_mode)
        self._seed = int(seed)
        self.enable_dr = bool(enable_dr)
        self.enable_obs_noise = bool(enable_obs_noise)
        self.enable_push = bool(enable_push)
        self.enable_physics_dr = bool(enable_physics_dr)
        self._mass_scale_override = mass_scale_override
        self._friction_scale_override = friction_scale_override
        self.deterministic = bool(deterministic)
        self.enable_multiccd = bool(enable_multiccd)
        if reward_mode not in ("diff_smooth", "diff_smooth_v2", "isaac_raw"):
            raise ValueError(f"Unsupported reward_mode={reward_mode!r}")
        self.reward_mode = str(reward_mode)
        self.eval_mode = bool(eval_mode)
        self.vel_shaping_weight = float(vel_shaping_weight)
        self.force_branchless_step = bool(force_branchless_step)
        self.is_rough = self.spec.terrain_mode == "rough_hfield"
        self.graph_capture_mode: bool = False

        # Build DexSim SimulationManager with native pure_mujoco analytic adjoint.
        asset_path = self.spec.resolved_asset_path()
        robot_cfg = self._build_robot_cfg(asset_path)
        iters = int(
            self.spec.solver_iterations
            if solver_iterations is None
            else solver_iterations
        )
        want_params = (
            self.enable_physics_dr
            or (self._mass_scale_override is not None)
            or (self._friction_scale_override is not None)
        )
        trainable_params = ("body_mass", "geom_friction") if want_params else ()
        adjoint_kwargs: dict[str, Any] = {
            "precision": self.precision_mode,
            "trainable_params": trainable_params,
            "params_batched": True,
            "mesh_contact_mode": mesh_contact_mode,
            "unsupported_pair_policy": unsupported_pair_policy,
            "use_forward_cuda_graph": use_forward_cuda_graph,
            "deterministic": self.deterministic,
            "check_residual": check_residual,
        }
        import inspect

        if (
            "hfield_contact_mode"
            in inspect.signature(MuJoCoAdjointCfg.for_rl).parameters
        ):
            adjoint_kwargs["hfield_contact_mode"] = hfield_contact_mode
        adjoint_cfg = MuJoCoAdjointCfg.for_rl(**adjoint_kwargs)

        mujoco_opts: dict[str, Any] = {
            "solver": "newton",
            "integrator": "implicitfast",
            "iterations": iters,
            "tolerance": 1e-8,
            "use_mujoco_contacts": True,
            "nconmax": int(self.spec.nconmax),
            "njmax": int(self.spec.njmax),
            "cone": str(self.spec.solver_cone),
            "impratio": float(self.spec.solver_impratio),
        }
        if self.enable_multiccd:
            mujoco_opts["enable_multiccd"] = True

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", category=UserWarning, module=r"dexsim\.kit\.usd"
            )
            warnings.filterwarnings(
                "ignore",
                category=UserWarning,
                module=r"dexsim\.spawn\.adapters\.newton_rigid_adapter",
            )
            self.sim = SimulationManager(
                SimulationManagerCfg(
                    headless=True,
                    render_cfg=RenderCfg(renderer="no-render"),
                    enable_ground_plane=not self.is_rough,
                    arena_space=0.0,
                    num_envs=self.num_envs,
                    physics_cfg=NewtonPhysicsCfg(
                        device=str(self.device),
                        physics_dt=self.dt,
                        num_substeps=1,
                        requires_grad=True,
                        use_cuda_graph=False,
                        sync_to_renderer=False,
                        solver_cfg=DexUniSolverCfg(
                            request_body_acceleration=False,
                            mujoco_options=mujoco_opts,
                            adjoint=adjoint_cfg,
                        ),
                    ),
                )
            )
            if self.is_rough:
                from dexsim.spawn import (
                    CollisionApproximation,
                    CollisionDesc,
                    GeometryType,
                    NewtonCollisionDesc,
                    ObjectDesc,
                    RigidBodyPhysicsDesc,
                )
                from dexsim.types import ActorType

                hf_obj = ensure_curriculum_hfield_obj()
                hf_desc = ObjectDesc(
                    name="rough_curriculum_hfield",
                    per_env=False,
                    collisions=[
                        CollisionDesc(
                            geometry_type=GeometryType.MESH,
                            file_path=str(hf_obj),
                            approximation=CollisionApproximation.NONE,
                            newton=NewtonCollisionDesc(
                                convert_to_heightfield=True,
                                heightfield_resolution=TERRAIN_RES,
                                mu=1.0,
                            ),
                        )
                    ],
                    physics=RigidBodyPhysicsDesc(actor_type=ActorType.STATIC),
                )
                self.sim._spawn_scene.builder.add_object(hf_desc)
            self.sim.add_robot(robot_cfg)
            self.sim.prepare()

        self.functional_dynamics = self.sim.spawn_result.functional_dynamics
        self.adjoint = self.functional_dynamics.adjoint
        self.mj_model: mujoco.MjModel = self.adjoint._model
        self.terrain_map: MuJoCoHeightfieldMap | None = (
            MuJoCoHeightfieldMap.from_mj_model(self.mj_model, self.device)
            if self.is_rough
            else None
        )
        if self.is_rough:
            gx, gy = self.spec.height_scan_grid
            ex, ey = self.spec.height_scan_extent
            ox = torch.linspace(-0.5 * ex, 0.5 * ex, gx, device=self.device)
            oy = torch.linspace(-0.5 * ey, 0.5 * ey, gy, device=self.device)
            mx, my = torch.meshgrid(ox, oy, indexing="ij")
            self._scan_offsets = torch.stack((mx.reshape(-1), my.reshape(-1)), dim=-1)
            self.height_scan_dim = int(gx * gy)
            self._zone_centers_x = torch.tensor(
                TERRAIN_ZONE_CENTERS_X, dtype=torch.float32, device=self.device
            )
            self._terrain_level = (
                torch.arange(self.num_envs, dtype=torch.long, device=self.device)
                % TERRAIN_NUM_LEVELS
            )
        else:
            self._scan_offsets = None
            self.height_scan_dim = 0
            self._zone_centers_x = None
            self._terrain_level = torch.zeros(
                self.num_envs, dtype=torch.long, device=self.device
            )
        self.nq = int(self.mj_model.nq)
        self.nv = int(self.mj_model.nv)
        self.nu = int(self.mj_model.nu)
        self.nb_mov = int(self.mj_model.nbody - 1)
        self.unsupported_collider_pairs = (
            self.functional_dynamics.unsupported_collider_pairs
        )
        self.fk = BatchedMuJoCoFK(self.mj_model, self.device)
        self._warp_fk_meta = None

        self._rng = torch.Generator(device=self.device)
        self._rng.manual_seed(self._seed)
        self._cmd_rng = torch.Generator(device=self.device)
        self._cmd_rng.manual_seed(self._seed + 10_007)
        self._obs_noise_rng = torch.Generator(device=self.device)
        self._obs_noise_rng.manual_seed(self._seed + 20_011)

        self._discover_model_structure()
        self._diff_actuator: DiffActuator | None = (
            build_diff_actuator(
                self.spec.actuator_cfg,
                joint_names=self.joint_names,
                num_envs=self.num_envs,
                device=self.device,
                q_default=self._q_default,
            )
            if self.spec.actuator_cfg is not None
            else None
        )
        self._init_physics_params()
        self._init_runtime_buffers()

        self.single_observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(self.obs_dim,), dtype=np.float32
        )
        self.single_action_space = gym.spaces.Box(
            low=-float(self.spec.action_clip),
            high=float(self.spec.action_clip),
            shape=(self.action_dim,),
            dtype=np.float32,
        )

    def _build_robot_cfg(self, asset_path: str) -> RobotCfg:
        if self.spec.actuator_cfg is not None:
            # Explicit differentiable actuator mode: configure MuJoCo with a unit-gain
            # position actuator (gain=1, bias_q=-1, bias_qd=0) and pass ctrl = q + tau
            # at every physics substep so applied torque equals tau exactly in forward
            # and analytic backward (the +1/-1 q terms cancel identically).
            drive_props: dict[str, Any] = {
                "drive_type": "force",
                "target_mode": "position",
                "stiffness": {".*": 1.0},
                "damping": {".*": 0.0},
                "armature": dict(self.spec.armature),
                "max_effort": {".*": 250.0},
            }
        else:
            drive_props = {
                "drive_type": "force",
                "stiffness": dict(self.spec.stiffness),
                "damping": dict(self.spec.damping),
                "armature": dict(self.spec.armature),
                "max_effort": dict(self.spec.effort_limit),
            }
        return RobotCfg.from_dict(
            {
                "uid": self.spec.task_id,
                "fpath": asset_path,
                "build_pk_chain": False,
                "init_pos": list(self.spec.init_root_pos),
                "init_qpos": None,
                "root_props": {
                    "fixed_base": False,
                    "self_collision_enabled": False,
                },
                "joint_drive_props": drive_props,
            }
        )

    def _discover_model_structure(self) -> None:
        m = self.mj_model
        # 1. Freejoint (floating base)
        root_jids = [
            j
            for j in range(m.njnt)
            if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
        ]
        if len(root_jids) != 1:
            raise RuntimeError(
                f"{self.task_id}: expected 1 freejoint, got {len(root_jids)}"
            )
        self._root_jid = root_jids[0]
        self._root_qadr = int(m.jnt_qposadr[self._root_jid])
        self._root_dadr = int(m.jnt_dofadr[self._root_jid])
        self._root_bid = int(m.jnt_bodyid[self._root_jid])

        # 2. Actuated joints & Newton split pos/vel actuator mapping
        joint_order: list[int] = []
        joint_pos_act: dict[int, int] = {}
        joint_vel_act: dict[int, int] = {}
        for a in range(self.nu):
            jid = int(m.actuator_trnid[a, 0])
            if jid < 0 or jid >= m.njnt:
                continue
            if jid not in joint_order:
                joint_order.append(jid)
            bias_q = float(m.actuator_biasprm[a, 1])
            bias_qd = float(m.actuator_biasprm[a, 2])
            if abs(bias_q) > 0.0:
                joint_pos_act[jid] = a
            elif abs(bias_qd) > 0.0:
                joint_vel_act[jid] = a
            elif jid not in joint_pos_act:
                joint_pos_act[jid] = a

        self.joint_ids = joint_order
        self.joint_names = [
            re.sub(
                r"^arena_\d+_",
                "",
                mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or f"joint_{j}",
            )
            for j in joint_order
        ]
        self.num_joints = len(joint_order)
        if self.num_joints == 0:
            raise RuntimeError(f"{self.task_id}: no actuated joints discovered!")

        self._act_qadr = torch.tensor(
            [int(m.jnt_qposadr[j]) for j in joint_order],
            dtype=torch.long,
            device=self.device,
        )
        self._act_dadr = torch.tensor(
            [int(m.jnt_dofadr[j]) for j in joint_order],
            dtype=torch.long,
            device=self.device,
        )
        self._pos_act_idx = torch.tensor(
            [joint_pos_act[j] for j in joint_order],
            dtype=torch.long,
            device=self.device,
        )
        self._vel_act_idx = torch.tensor(
            [joint_vel_act[j] for j in joint_order if j in joint_vel_act],
            dtype=torch.long,
            device=self.device,
        )
        # Precompute scatter matrix (num_joints -> nu) for zero-copy differentiable action->ctrl
        scatter = torch.zeros(
            (self.num_joints, self.nu), dtype=torch.float32, device=self.device
        )
        for k, a_idx in enumerate([joint_pos_act[j] for j in joint_order]):
            scatter[k, a_idx] = 1.0
        self._act_to_ctrl_mat = scatter

        # Default pose, gains, limits
        q_def_list = match_regex_map(
            self.joint_names, self.spec.default_joint_pos, default=0.0
        )
        kp_list = match_regex_map(self.joint_names, self.spec.stiffness, default=25.0)
        kd_list = match_regex_map(self.joint_names, self.spec.damping, default=1.0)
        eff_list = match_regex_map(
            self.joint_names, self.spec.effort_limit, default=100.0
        )
        self._q_default = torch.tensor(
            q_def_list, dtype=torch.float32, device=self.device
        )
        self._kp = torch.tensor(kp_list, dtype=torch.float32, device=self.device)
        self._kd = torch.tensor(kd_list, dtype=torch.float32, device=self.device)
        self._effort_limit = torch.tensor(
            eff_list, dtype=torch.float32, device=self.device
        )

        # Joint limits & soft limits
        j_lo = np.array(
            [float(m.jnt_range[j, 0]) for j in joint_order], dtype=np.float32
        )
        j_hi = np.array(
            [float(m.jnt_range[j, 1]) for j in joint_order], dtype=np.float32
        )
        j_lim = np.array([bool(m.jnt_limited[j]) for j in joint_order], dtype=bool)
        j_lo = np.where(j_lim, j_lo, -1e4)
        j_hi = np.where(j_lim, j_hi, 1e4)
        mid = 0.5 * (j_lo + j_hi)
        half = (
            0.5 * (j_hi - j_lo) * float(self.spec.rewards.soft_joint_pos_limit_factor)
        )
        self._jnt_low = torch.tensor(j_lo, dtype=torch.float32, device=self.device)
        self._jnt_high = torch.tensor(j_hi, dtype=torch.float32, device=self.device)
        self._soft_jnt_low = torch.tensor(
            mid - half, dtype=torch.float32, device=self.device
        )
        self._soft_jnt_high = torch.tensor(
            mid + half, dtype=torch.float32, device=self.device
        )

        # Base nominal qpos
        q0_np = np.array(m.qpos0, dtype=np.float32, copy=True)
        q0_np[self._root_qadr : self._root_qadr + 3] = list(self.spec.init_root_pos)
        q0_np[self._root_qadr + 3 : self._root_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        for k, j in enumerate(joint_order):
            q0_np[int(m.jnt_qposadr[j])] = q_def_list[k]
        self._base_qpos = torch.tensor(q0_np, dtype=torch.float32, device=self.device)

        # 3. Body discovery (feet, termination bodies, mass DR body)
        self.body_names = [
            re.sub(
                r"^arena_\d+_",
                "",
                mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or f"body_{b}",
            )
            for b in range(m.nbody)
        ]
        foot_bids = find_matching_indices(self.body_names, self.spec.foot_body_patterns)
        if not foot_bids:
            raise RuntimeError(
                f"{self.task_id}: no foot bodies matched {self.spec.foot_body_patterns} in {self.body_names}"
            )
        self._foot_bids = torch.tensor(foot_bids, dtype=torch.long, device=self.device)
        self.num_feet = len(foot_bids)
        self._foot_offset = torch.tensor(
            self.spec.foot_local_offset, dtype=torch.float32, device=self.device
        )
        sole_pts = (
            self.spec.foot_sole_points_local
            if len(self.spec.foot_sole_points_local) > 0
            else (self.spec.foot_local_offset,)
        )
        self._foot_sole_offsets = torch.tensor(
            sole_pts, dtype=torch.float32, device=self.device
        )  # (K, 3)

        term_bids = find_matching_indices(
            self.body_names, self.spec.termination_body_patterns
        )
        if not term_bids:
            term_bids = [self._root_bid]
        self._term_bids = torch.tensor(term_bids, dtype=torch.long, device=self.device)

        undesired_bids = find_matching_indices(
            self.body_names, self.spec.rewards.undesired_contacts_bodies
        )
        self._undesired_bids = torch.tensor(
            undesired_bids, dtype=torch.long, device=self.device
        )

        mass_bids = find_matching_indices(
            self.body_names, (self.spec.mass_dr_body_pattern,)
        )
        self._mass_dr_bid = mass_bids[0] if mass_bids else self._root_bid

        # 4. Non-world robot geoms for CUDA-Graph-safe contact-to-body attribution
        g_ids = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) != 0]
        self._robot_geom_bids = torch.tensor(
            [int(m.geom_bodyid[g]) for g in g_ids], dtype=torch.long, device=self.device
        )
        self._robot_geom_pos = torch.tensor(
            np.array([m.geom_pos[g] for g in g_ids], dtype=np.float32),
            dtype=torch.float32,
            device=self.device,
        )
        self._robot_geom_rbound = torch.tensor(
            np.array(
                [max(float(m.geom_rbound[g]), 0.01) for g in g_ids], dtype=np.float32
            ),
            dtype=torch.float32,
            device=self.device,
        )
        # Subset of geoms belonging to termination bodies (fast path for diff_smooth training)
        term_bid_set = set(term_bids)
        tg_ids = [g for g in g_ids if int(m.geom_bodyid[g]) in term_bid_set]
        self._term_geom_bids = torch.tensor(
            [int(m.geom_bodyid[g]) for g in tg_ids],
            dtype=torch.long,
            device=self.device,
        )
        self._term_geom_pos = torch.tensor(
            np.array([m.geom_pos[g] for g in tg_ids], dtype=np.float32).reshape(-1, 3),
            dtype=torch.float32,
            device=self.device,
        )
        self._term_geom_rbound = torch.tensor(
            np.array(
                [max(float(m.geom_rbound[g]), 0.01) for g in tg_ids], dtype=np.float32
            ),
            dtype=torch.float32,
            device=self.device,
        )

        # 5. Reward joint subsets
        rew = self.spec.rewards
        self._torque_j_idx = torch.tensor(
            find_matching_indices(self.joint_names, rew.dof_torques_joints)
            or list(range(self.num_joints)),
            dtype=torch.long,
            device=self.device,
        )
        self._acc_j_idx = torch.tensor(
            find_matching_indices(self.joint_names, rew.dof_acc_joints)
            or list(range(self.num_joints)),
            dtype=torch.long,
            device=self.device,
        )
        self._pos_lim_j_idx = torch.tensor(
            find_matching_indices(self.joint_names, rew.dof_pos_limits_joints),
            dtype=torch.long,
            device=self.device,
        )
        self._dev_groups: list[tuple[float, torch.Tensor]] = []
        for weight, pats in rew.joint_deviation_groups:
            idxs = find_matching_indices(self.joint_names, pats)
            if idxs and weight != 0.0:
                self._dev_groups.append(
                    (
                        float(weight),
                        torch.tensor(idxs, dtype=torch.long, device=self.device),
                    )
                )

        # Spot-specific hip indices & synced diagonal foot pairs
        self._spot_hip_idx = torch.tensor(
            find_matching_indices(self.joint_names, (".*_h[xy]",))
            or list(range(self.num_joints)),
            dtype=torch.long,
            device=self.device,
        )
        foot_names = [self.body_names[b] for b in foot_bids]
        self._quad_diag_pairs = resolve_quad_diagonal_pairs(foot_names)
        self._spot_sync_pairs = self._quad_diag_pairs

    def _init_physics_params(self) -> None:
        self._base_body_mass: torch.Tensor | None = None
        self._base_geom_friction: torch.Tensor | None = None
        self._physics_params: dict[str, torch.Tensor] | None = None

        need_params = (
            self.enable_physics_dr
            or (self._mass_scale_override is not None)
            or (self._friction_scale_override is not None)
        )
        if not need_params:
            return
        defaults = self.adjoint.default_params(
            ("body_mass", "geom_friction"), batched=True
        )
        self._base_body_mass = defaults["body_mass"].detach().clone()
        self._base_geom_friction = defaults["geom_friction"].detach().clone()
        self._resample_physics_params(self._rng)

    def _resample_physics_params(self, gen: torch.Generator) -> None:
        if self._base_body_mass is None or self._base_geom_friction is None:
            return
        mass = self._base_body_mass.clone()
        fric = self._base_geom_friction.clone()

        # body_mass has shape (B, nb_mov) where index b - 1 corresponds to body b >= 1
        mov_idx = self._mass_dr_bid - 1
        if self._mass_scale_override is not None:
            m_scale = torch.full(
                (self.num_envs,), float(self._mass_scale_override), device=self.device
            )
        elif self.enable_dr and self.enable_physics_dr:
            lo, hi = self.spec.dr.base_mass_scale_range
            u = torch.rand((self.num_envs,), generator=gen, device=self.device)
            m_scale = torch.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))
        else:
            m_scale = torch.ones((self.num_envs,), device=self.device)
        if 0 <= mov_idx < mass.shape[1]:
            mass[:, mov_idx] = mass[:, mov_idx] * m_scale

        if self._friction_scale_override is not None:
            f_scale = torch.full(
                (self.num_envs, 1),
                float(self._friction_scale_override),
                device=self.device,
            )
            fric = fric * f_scale
        elif self.enable_dr and self.enable_physics_dr:
            flo, fhi = self.spec.dr.friction_range
            u = torch.rand((self.num_envs, 1), generator=gen, device=self.device)
            f_val = flo + u * (fhi - flo)
            # Apply uniform sampled sliding friction to all robot geoms (keep plane at default)
            if fric.shape[1] > 1:
                fric[:, 1:] = f_val

        self._physics_params = {
            "body_mass": mass.detach(),
            "geom_friction": fric.detach(),
        }

    def set_robustness_scales(
        self,
        *,
        mass_scale: float | None = None,
        friction_scale: float | None = None,
    ) -> None:
        """Override physics mass/friction multipliers for zero-shot robustness evaluation."""
        self._mass_scale_override = mass_scale
        self._friction_scale_override = friction_scale
        if self._base_body_mass is None:
            defaults = self.adjoint.default_params(
                ("body_mass", "geom_friction"), batched=True
            )
            self._base_body_mass = defaults["body_mass"].detach().clone()
            self._base_geom_friction = defaults["geom_friction"].detach().clone()
        self._resample_physics_params(self._rng)

    def _init_runtime_buffers(self) -> None:
        B = self.num_envs
        dev = self.device
        self._phys_state = torch.zeros(
            (B, self.nq + self.nv), dtype=torch.float32, device=dev
        )
        self._step_count = torch.zeros(B, dtype=torch.int64, device=dev)
        self._prev_action = torch.zeros(
            (B, self.num_joints), dtype=torch.float32, device=dev
        )
        self._last_con_out = torch.zeros(
            (B, self.adjoint.max_contacts, 17), dtype=torch.float32, device=dev
        )
        self._cached_xpos: torch.Tensor | None = None
        self._cached_xmat: torch.Tensor | None = None
        # Task / command / gait buffers (all float32 tensors for checkpoint/CUDA-Graph parity)
        self._vel_cmd = torch.zeros((B, 3), dtype=torch.float32, device=dev)
        self._heading_target = torch.zeros(B, dtype=torch.float32, device=dev)
        self._is_standing = torch.zeros(B, dtype=torch.float32, device=dev)
        self._is_heading_env = torch.ones(B, dtype=torch.float32, device=dev)
        self._cmd_timer = torch.full(
            (B,),
            float(self.spec.commands.resampling_time_s),
            dtype=torch.float32,
            device=dev,
        )
        self._push_timer = torch.full(
            (B,),
            float(self.spec.dr.push_interval_s[1]),
            dtype=torch.float32,
            device=dev,
        )
        self._feet_air_time = torch.zeros(
            (B, self.num_feet), dtype=torch.float32, device=dev
        )
        self._feet_contact_time = torch.zeros(
            (B, self.num_feet), dtype=torch.float32, device=dev
        )
        self._feet_last_air_time = torch.zeros(
            (B, self.num_feet), dtype=torch.float32, device=dev
        )
        self._feet_last_contact_time = torch.zeros(
            (B, self.num_feet), dtype=torch.float32, device=dev
        )
        self._feet_prev_contact = torch.zeros(
            (B, self.num_feet), dtype=torch.float32, device=dev
        )
        # Rough-terrain distance curriculum trackers (training only; eval stays fixed uniform L0..L4)
        self._ep_start_xy = torch.zeros((B, 2), dtype=torch.float32, device=dev)
        self._ep_cmd_dist = torch.zeros((B,), dtype=torch.float32, device=dev)
        # Exact additive noise tensor cached for bit-exact CheckpointedBPTT Pass-2 replay (P0-03)
        self._last_obs_noise = torch.zeros(
            (B, self.obs_dim), dtype=torch.float32, device=dev
        )

    # ------------------------------------------------------------------
    # Properties & Protocol Contracts
    # ------------------------------------------------------------------

    @property
    def obs_dim(self) -> int:
        # base_lin_vel(3) + base_ang_vel(3) + proj_grav(3) + vel_cmd(3)
        # + joint_pos_rel(N) + joint_vel(N) + last_action(N) [+ height_scan(P)]
        return 12 + 3 * self.num_joints + self.height_scan_dim

    @property
    def action_dim(self) -> int:
        return self.num_joints

    @property
    def differentiation_spec(self) -> DifferentiationSpec:
        return DifferentiationSpec(
            mode="dynamics",
            lifecycle="same_step",
            step_dt=self.step_dt,
            recurrent_grad=True,
            terminal_batch=True,
            checkpoint_replay=True,
            physics_params=self._physics_params is not None,
            signals={"contact_impulse"},
        )

    def _extra_checkpoint_tensors(self) -> tuple[torch.Tensor, ...]:
        base = (
            self._vel_cmd,
            self._heading_target,
            self._is_standing,
            self._is_heading_env,
            self._cmd_timer,
            self._push_timer,
            self._feet_air_time,
            self._feet_contact_time,
            self._feet_last_air_time,
            self._feet_last_contact_time,
            self._feet_prev_contact,
        )
        if self._diff_actuator is not None:
            return base + self._diff_actuator.state_tensors()
        return base

    def _restore_extra_checkpoint_tensors(
        self, extra: tuple[torch.Tensor, ...]
    ) -> None:
        (
            self._vel_cmd,
            self._heading_target,
            self._is_standing,
            self._is_heading_env,
            self._cmd_timer,
            self._push_timer,
            self._feet_air_time,
            self._feet_contact_time,
            self._feet_last_air_time,
            self._feet_last_contact_time,
            self._feet_prev_contact,
        ) = extra[:11]
        if self._diff_actuator is not None and len(extra) > 11:
            self._diff_actuator.restore_state_tensors(extra[11:])

    def capture_checkpoint_state(
        self,
    ) -> tuple[tuple[torch.Tensor, ...], dict[str, Any]]:
        tensors = (
            self._phys_state,
            self._prev_action,
            self._last_con_out,
            *self._extra_checkpoint_tensors(),
        )
        meta: dict[str, Any] = {
            "step_count": self._step_count.detach().clone(),
            "rng_state": self._rng.get_state().clone(),
            "cmd_rng_state": self._cmd_rng.get_state().clone(),
            "obs_noise_rng_state": self._obs_noise_rng.get_state().clone(),
            "last_obs_noise": self._last_obs_noise.detach().clone(),
            "terrain_level": self._terrain_level.detach().clone(),
            "ep_start_xy": self._ep_start_xy.detach().clone(),
            "ep_cmd_dist": self._ep_cmd_dist.detach().clone(),
        }
        if self._diff_actuator is not None:
            meta["actuator_meta"] = self._diff_actuator.state_meta()
        return tensors, meta

    def _run_fk(self, qpos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pure-PyTorch CUDA-Graph-safe batched MuJoCo FK."""
        return self.fk.forward(qpos)

    def restore_checkpoint_state(
        self,
        tensors: tuple[torch.Tensor, ...],
        meta: Mapping[str, Any],
    ) -> torch.Tensor:
        self._phys_state = tensors[0]
        self._prev_action = tensors[1]
        self._last_con_out = tensors[2]
        if len(tensors) > 3:
            self._restore_extra_checkpoint_tensors(tensors[3:])
        self._step_count = meta["step_count"].to(self.device).clone()
        if "rng_state" in meta:
            self._rng.set_state(meta["rng_state"].clone())
        if "cmd_rng_state" in meta:
            self._cmd_rng.set_state(meta["cmd_rng_state"].clone())
        if "obs_noise_rng_state" in meta:
            self._obs_noise_rng.set_state(meta["obs_noise_rng_state"].clone())
        if "terrain_level" in meta:
            self._terrain_level = meta["terrain_level"].to(self.device).clone()
        if "ep_start_xy" in meta:
            self._ep_start_xy = meta["ep_start_xy"].to(self.device).clone()
        if "ep_cmd_dist" in meta:
            self._ep_cmd_dist = meta["ep_cmd_dist"].to(self.device).clone()
        if self._diff_actuator is not None and "actuator_meta" in meta:
            self._diff_actuator.restore_state_meta(meta["actuator_meta"])
        self._cached_xpos = None
        self._cached_xmat = None
        xpos, xmat = self._run_fk(self._phys_state[:, : self.nq])
        override_noise = (
            meta["last_obs_noise"].to(self.device) if "last_obs_noise" in meta else None
        )
        return self._compute_obs(
            self._phys_state,
            xpos,
            xmat,
            self._prev_action,
            override_noise=override_noise,
        )

    def detach_state(self) -> torch.Tensor:
        self._phys_state = self._phys_state.detach()
        self._prev_action = self._prev_action.detach()
        self._last_con_out = self._last_con_out.detach()
        self._cached_xpos = None
        self._cached_xmat = None
        self._vel_cmd = self._vel_cmd.detach()
        self._heading_target = self._heading_target.detach()
        self._is_standing = self._is_standing.detach()
        self._is_heading_env = self._is_heading_env.detach()
        self._cmd_timer = self._cmd_timer.detach()
        self._push_timer = self._push_timer.detach()
        self._feet_air_time = self._feet_air_time.detach()
        self._feet_contact_time = self._feet_contact_time.detach()
        self._feet_last_air_time = self._feet_last_air_time.detach()
        self._feet_last_contact_time = self._feet_last_contact_time.detach()
        self._feet_prev_contact = self._feet_prev_contact.detach()
        if self._diff_actuator is not None:
            self._diff_actuator.detach_state()
        xpos, xmat = self._run_fk(self._phys_state[:, : self.nq])
        return self._compute_obs(self._phys_state, xpos, xmat, self._prev_action)

    # ------------------------------------------------------------------
    # Initial State, Commands, Contacts, Observations, Rewards
    # ------------------------------------------------------------------

    def _sample_commands(
        self, count: int, gen: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        c = self.spec.commands
        u = torch.rand((count, 4), generator=gen, device=self.device)
        vx = c.lin_vel_x[0] + u[:, 0] * (c.lin_vel_x[1] - c.lin_vel_x[0])
        vy = c.lin_vel_y[0] + u[:, 1] * (c.lin_vel_y[1] - c.lin_vel_y[0])
        wz = c.ang_vel_z[0] + u[:, 2] * (c.ang_vel_z[1] - c.ang_vel_z[0])
        heading = c.heading[0] + u[:, 3] * (c.heading[1] - c.heading[0])
        cmd = torch.stack((vx, vy, wz), dim=-1)

        p_stand = torch.rand((count,), generator=gen, device=self.device)
        is_stand = (p_stand < c.rel_standing_envs).float()
        p_head = torch.rand((count,), generator=gen, device=self.device)
        is_head = ((p_head < c.rel_heading_envs) & bool(c.heading_command)).float()
        cmd = torch.where(is_stand.unsqueeze(-1) > 0.5, torch.zeros_like(cmd), cmd)
        return cmd, heading, is_stand, is_head

    def _sample_initial_state(
        self,
        count: int,
        generator: torch.Generator | None = None,
        env_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        g = self._rng if generator is None else generator
        qpos = self._base_qpos.unsqueeze(0).expand(count, -1).clone()
        qvel = torch.zeros((count, self.nv), dtype=torch.float32, device=self.device)

        if (
            self.is_rough
            and self.terrain_map is not None
            and self._zone_centers_x is not None
        ):
            # Place each env in its assigned difficulty level zone (L0..L4)
            lvl_idx = (
                self._terrain_level[env_ids]
                if env_ids is not None
                else self._terrain_level[:count]
            )
            cx = self._zone_centers_x[lvl_idx]
            if self.enable_dr:
                u_xy = torch.rand((count, 2), generator=g, device=self.device)
                dx = -3.0 + 6.0 * u_xy[:, 0]
                dy = -3.0 + 6.0 * u_xy[:, 1]
            else:
                dx = torch.zeros(count, dtype=torch.float32, device=self.device)
                dy = torch.zeros(count, dtype=torch.float32, device=self.device)
            qpos[:, self._root_qadr] = cx + dx
            qpos[:, self._root_qadr + 1] = dy
            ground_z = self.terrain_map.query_height(
                qpos[:, self._root_qadr : self._root_qadr + 2]
            )
            qpos[:, self._root_qadr + 2] = (
                ground_z + float(self.spec.init_root_pos[2]) + 0.02
            )

        if self.enable_dr:
            dr = self.spec.dr
            if not self.is_rough:
                u_xy = torch.rand((count, 2), generator=g, device=self.device)
                qpos[:, self._root_qadr] += dr.reset_pos_xy[0] + u_xy[:, 0] * (
                    dr.reset_pos_xy[1] - dr.reset_pos_xy[0]
                )
                qpos[:, self._root_qadr + 1] += dr.reset_pos_xy[0] + u_xy[:, 1] * (
                    dr.reset_pos_xy[1] - dr.reset_pos_xy[0]
                )
            u_yaw = torch.rand((count,), generator=g, device=self.device)
            yaw = dr.reset_yaw[0] + u_yaw * (dr.reset_yaw[1] - dr.reset_yaw[0])
            qpos[:, self._root_qadr + 3 : self._root_qadr + 7] = _quat_from_yaw_wxyz(
                yaw
            )

            u_v = torch.rand((count, 6), generator=g, device=self.device)
            qvel[:, self._root_dadr : self._root_dadr + 6] = dr.reset_vel_range[
                0
            ] + u_v * (dr.reset_vel_range[1] - dr.reset_vel_range[0])

            s_lo, s_hi = dr.reset_joint_pos_scale
            if s_hi > s_lo:
                u_s = torch.rand(
                    (count, self.num_joints), generator=g, device=self.device
                )
                scale = s_lo + u_s * (s_hi - s_lo)
                q_j = torch.clamp(
                    self._q_default.unsqueeze(0) * scale,
                    self._jnt_low.unsqueeze(0) + 0.02,
                    self._jnt_high.unsqueeze(0) - 0.02,
                )
                qpos[:, self._act_qadr] = q_j

        return torch.cat((qpos, qvel), dim=-1)

    def _action_to_ctrl(self, action: torch.Tensor) -> torch.Tensor:
        q_target = self._q_default.unsqueeze(0) + float(self.spec.action_scale) * action
        return torch.matmul(q_target, self._act_to_ctrl_mat)

    def _compute_obs(
        self,
        phys_state: torch.Tensor,
        xpos: torch.Tensor,
        xmat: torch.Tensor,
        last_action: torch.Tensor,
        *,
        vel_cmd: torch.Tensor | None = None,
        add_noise: bool | None = None,
        override_noise: torch.Tensor | None = None,
        record_noise: bool = True,
    ) -> torch.Tensor:
        del xpos
        qpos = phys_state[:, : self.nq]
        qvel = phys_state[:, self.nq :]

        r_root = xmat[:, self._root_bid]  # (B, 3, 3) body -> world
        v_lin_w = qvel[:, self._root_dadr : self._root_dadr + 3]
        v_lin_b = torch.einsum("bji,bj->bi", r_root, v_lin_w)
        omega_b = qvel[:, self._root_dadr + 3 : self._root_dadr + 6]
        proj_grav = -r_root[:, 2, :]

        q_rel = qpos[:, self._act_qadr] - self._q_default.unsqueeze(0)
        qd = qvel[:, self._act_dadr]
        cmd = self._vel_cmd if vel_cmd is None else vel_cmd

        obs = torch.cat(
            (v_lin_b, omega_b, proj_grav, cmd, q_rel, qd, last_action), dim=-1
        )
        if (
            self.is_rough
            and self.terrain_map is not None
            and self._scan_offsets is not None
        ):
            base_pos = qpos[:, self._root_qadr : self._root_qadr + 3]
            yaw = torch.atan2(r_root[:, 1, 0], r_root[:, 0, 0])
            hscan = self.terrain_map.height_scan(base_pos, yaw, self._scan_offsets)
            obs = torch.cat((obs, hscan), dim=-1)

        if override_noise is not None:
            if record_noise and override_noise.shape == self._last_obs_noise.shape:
                self._last_obs_noise = override_noise.detach()
            return obs + override_noise

        use_noise = self.enable_obs_noise if add_noise is None else bool(add_noise)
        if use_noise:
            dr = self.spec.dr
            B = obs.shape[0]
            N = self.num_joints
            u = (
                2.0
                * torch.rand(
                    obs.shape,
                    generator=self._obs_noise_rng,
                    device=obs.device,
                    dtype=obs.dtype,
                )
                - 1.0
            )
            scale = torch.zeros((1, obs.shape[1]), device=obs.device, dtype=obs.dtype)
            scale[0, 0:3] = float(dr.noise_lin_vel)
            scale[0, 3:6] = float(dr.noise_ang_vel)
            scale[0, 6:9] = float(dr.noise_gravity)
            scale[0, 12 : 12 + N] = float(dr.noise_joint_pos)
            scale[0, 12 + N : 12 + 2 * N] = float(dr.noise_joint_vel)
            if self.height_scan_dim > 0 and self.spec.noise_height_scan > 0.0:
                scale[0, 12 + 3 * N :] = float(self.spec.noise_height_scan)
            noise = u * scale
            if record_noise and B == self.num_envs:
                self._last_obs_noise = noise.detach()
            obs = obs + noise
        elif record_noise and obs.shape[0] == self.num_envs:
            self._last_obs_noise = torch.zeros_like(obs).detach()
        return obs

    def _compute_foot_positions(
        self, xpos: torch.Tensor, xmat: torch.Tensor
    ) -> torch.Tensor:
        f_pos = xpos[:, self._foot_bids]  # (B, F, 3)
        f_mat = xmat[:, self._foot_bids]  # (B, F, 3, 3)
        return f_pos + torch.einsum("bfij,j->bfi", f_mat, self._foot_offset)

    def _compute_foot_sole_points(
        self, xpos: torch.Tensor, xmat: torch.Tensor
    ) -> torch.Tensor:
        """Return world positions of all ``K`` sole points per foot: shape ``(B, F, K, 3)``."""
        f_pos = xpos[:, self._foot_bids]  # (B, F, 3)
        f_mat = xmat[:, self._foot_bids]  # (B, F, 3, 3)
        return f_pos.unsqueeze(2) + torch.einsum(
            "bfij,kj->bfki", f_mat, self._foot_sole_offsets
        )

    def _attribute_contacts(
        self,
        xpos: torch.Tensor,
        xmat: torch.Tensor,
        con_out: torch.Tensor | None,
        *,
        term_only: bool = False,
    ) -> tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None
    ]:
        """Return ``(foot_in_contact (B,F), term_body_contact (B,), undesired_count (B,), stumbling (B,), foot_match (B,F,C)|None)``."""
        del term_only  # Unified nearest-geom attribution across all training & eval modes (P0-05)
        B = xpos.shape[0]
        if con_out is None:
            # Kinematic fallback for SuperMimic imagined rollouts (no MuJoCo contact buffer)
            sole_w = self._compute_foot_sole_points(xpos, xmat)  # (B, F, K, 3)
            if self.terrain_map is not None:
                sole_gz = self.terrain_map.query_height(sole_w[..., :2])
                term_gz = self.terrain_map.query_height(xpos[:, self._term_bids, :2])
            else:
                sole_gz = torch.zeros_like(sole_w[..., 2])
                term_gz = torch.zeros_like(xpos[:, self._term_bids, 2])
            sole_z_min = (sole_w[..., 2] - sole_gz).min(dim=-1).values
            foot_in_contact = sole_z_min <= (self.spec.foot_radius_approx + 0.02)
            term_z = (xpos[:, self._term_bids, 2] - term_gz).min(dim=-1).values
            term_contact = term_z < self.spec.termination_min_z
            undesired_cnt = torch.zeros(B, dtype=torch.float32, device=xpos.device)
            stumbling = torch.zeros(B, dtype=torch.float32, device=xpos.device)
            return foot_in_contact, term_contact, undesired_cnt, stumbling, None

        con_fn = con_out[:, :, 16].detach()  # (B, C)
        active = con_fn > 1.0
        con_pos = con_out[:, :, 1:4].detach()  # (B, C, 3)
        con_fw = con_out[:, :, 13:16].detach()  # (B, C, 3) world contact force

        # World centers of all robot geoms: (B, G, 3)
        g_pos_w = xpos[:, self._robot_geom_bids].detach() + torch.einsum(
            "bgij,gj->bgi",
            xmat[:, self._robot_geom_bids].detach(),
            self._robot_geom_pos,
        )
        # Signed distance proxy to geom bounding spheres: (B, C, G)
        diff = con_pos.unsqueeze(2) - g_pos_w.unsqueeze(1)
        dist = torch.linalg.norm(diff, dim=-1) - self._robot_geom_rbound.view(1, 1, -1)
        nearest_g = torch.argmin(dist, dim=-1)  # (B, C)
        nearest_bid = self._robot_geom_bids[nearest_g]  # (B, C)

        # Foot contacts: (B, F, C) -> (B, F)
        foot_match = (
            nearest_bid.unsqueeze(1) == self._foot_bids.view(1, -1, 1)
        ) & active.unsqueeze(1)
        foot_in_contact = foot_match.any(dim=-1)

        # Isaac Lab stumbling: horizontal foot impact force > 4 * vertical foot contact force
        is_foot_con = foot_match.any(dim=1)  # (B, C)
        f_xy = torch.linalg.norm(con_fw[:, :, :2], dim=-1)
        f_z = torch.abs(con_fw[:, :, 2])
        stumbling = (
            (is_foot_con & (f_xy > 1.0) & (f_xy > 4.0 * f_z)).any(dim=-1).float()
        )

        # Termination body contacts: (B,)
        term_match = (
            nearest_bid.unsqueeze(1) == self._term_bids.view(1, -1, 1)
        ) & active.unsqueeze(1)
        term_contact = term_match.any(dim=-1).any(dim=-1)

        # Undesired body contacts: (B,)
        if self._undesired_bids.numel() > 0:
            und_match = (
                nearest_bid.unsqueeze(1) == self._undesired_bids.view(1, -1, 1)
            ) & active.unsqueeze(1)
            undesired_cnt = und_match.any(dim=-1).float().sum(dim=-1)
        else:
            undesired_cnt = torch.zeros(B, dtype=torch.float32, device=xpos.device)

        return foot_in_contact, term_contact, undesired_cnt, stumbling, foot_match

    def _compute_reward_and_done(
        self,
        prev_state: torch.Tensor,
        next_state: torch.Tensor,
        prev_xpos: torch.Tensor,
        prev_xmat: torch.Tensor,
        xpos: torch.Tensor,
        xmat: torch.Tensor,
        action: torch.Tensor,
        prev_action: torch.Tensor,
        con_out: torch.Tensor | None,
        *,
        vel_cmd: torch.Tensor | None = None,
        update_gait_buffers: bool = True,
        applied_tau: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
        rew_cfg = self.spec.rewards
        cmd = self._vel_cmd if vel_cmd is None else vel_cmd

        qpos = next_state[:, : self.nq]
        qvel = next_state[:, self.nq :]
        prev_qvel = prev_state[:, self.nq :]

        r_root = xmat[:, self._root_bid]  # (B, 3, 3)
        v_lin_w = qvel[:, self._root_dadr : self._root_dadr + 3]
        v_lin_b = torch.einsum("bji,bj->bi", r_root, v_lin_w)
        omega_b = qvel[:, self._root_dadr + 3 : self._root_dadr + 6]
        omega_w = torch.einsum("bij,bj->bi", r_root, omega_b)
        proj_grav = -r_root[:, 2, :]

        # Yaw-aligned frame velocity (for G1/H1)
        yaw = torch.atan2(r_root[:, 1, 0], r_root[:, 0, 0])
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        v_yaw_x = cy * v_lin_w[:, 0] + sy * v_lin_w[:, 1]
        v_yaw_y = -sy * v_lin_w[:, 0] + cy * v_lin_w[:, 1]
        v_yaw_xy = torch.stack((v_yaw_x, v_yaw_y), dim=-1)

        v_track_xy = v_yaw_xy if rew_cfg.track_lin_vel_yaw_frame else v_lin_b[:, :2]
        w_track_z = (
            omega_w[:, 2] if rew_cfg.track_ang_vel_world_frame else omega_b[:, 2]
        )

        # 1. Velocity tracking rewards (Isaac Lab v3.0.0 exponential terms)
        lin_err_sq = torch.sum(torch.square(cmd[:, :2] - v_track_xy), dim=-1)
        ang_err_sq = torch.square(cmd[:, 2] - w_track_z)
        r_lin = rew_cfg.track_lin_vel_xy_weight * torch.exp(
            -lin_err_sq / (rew_cfg.track_lin_vel_xy_std**2)
        )
        r_ang = rew_cfg.track_ang_vel_z_weight * torch.exp(
            -ang_err_sq / (rew_cfg.track_ang_vel_z_std**2)
        )

        # Root clearance above terrain (differentiable via qpos z and bilinear heightfield)
        root_z = qpos[:, self._root_qadr + 2]
        if self.terrain_map is not None:
            ground_z = self.terrain_map.query_height(
                qpos[:, self._root_qadr : self._root_qadr + 2].detach()
            )
            root_clearance = root_z - ground_z
        else:
            root_clearance = root_z

        # 2. Posture & smoothness penalties (shared continuous terms)
        r_shared_cont = r_lin + r_ang
        if rew_cfg.lin_vel_z_l2 != 0.0:
            r_shared_cont = r_shared_cont + rew_cfg.lin_vel_z_l2 * torch.square(
                v_lin_b[:, 2]
            )
        if rew_cfg.ang_vel_xy_l2 != 0.0:
            r_shared_cont = r_shared_cont + rew_cfg.ang_vel_xy_l2 * torch.sum(
                torch.square(omega_b[:, :2]), dim=-1
            )
        if rew_cfg.flat_orientation_l2 != 0.0:
            r_shared_cont = r_shared_cont + rew_cfg.flat_orientation_l2 * torch.sum(
                torch.square(proj_grav[:, :2]), dim=-1
            )
        if rew_cfg.base_height_l2 != 0.0:
            r_shared_cont = r_shared_cont + rew_cfg.base_height_l2 * torch.square(
                root_clearance - float(rew_cfg.base_height_target)
            )

        # 3. Joint torque, acceleration, action rate, limits, deviation
        q_j = qpos[:, self._act_qadr]
        qd_j = qvel[:, self._act_dadr]
        prev_qd_j = prev_qvel[:, self._act_dadr]
        if applied_tau is not None:
            tau = applied_tau
        else:
            q_target = (
                self._q_default.unsqueeze(0) + float(self.spec.action_scale) * action
            )
            tau = torch.clamp(
                self._kp.unsqueeze(0) * (q_target - q_j) - self._kd.unsqueeze(0) * qd_j,
                -self._effort_limit.unsqueeze(0),
                self._effort_limit.unsqueeze(0),
            )
        qacc = (qd_j - prev_qd_j) / self.step_dt

        # 4. Contacts, gait air time, foot kinematics, termination (unified across all modes, P0-05)
        need_gait_buffers = self.eval_mode or (self.reward_mode == "isaac_raw")
        foot_in_contact, term_body_contact, undesired_cnt, stumbling, foot_match = (
            self._attribute_contacts(xpos, xmat, con_out)
        )
        foot_pos_w = self._compute_foot_positions(xpos, xmat)
        prev_foot_pos_w = self._compute_foot_positions(prev_xpos, prev_xmat)
        foot_vel_xy = (foot_pos_w[:, :, :2] - prev_foot_pos_w[:, :, :2]) / self.step_dt
        foot_speed_xy = torch.sqrt(torch.sum(torch.square(foot_vel_xy), dim=-1) + 1e-8)

        # Multi-point sole kinematics (for flat-sole bipeds H1/G1 prevents 31-deg tiptoe reward hacking)
        if self._foot_sole_offsets.shape[0] > 1:
            sole_w = self._compute_foot_sole_points(xpos, xmat)  # (B, F, K, 3)
            prev_sole_w = self._compute_foot_sole_points(prev_xpos, prev_xmat)
            sole_vel_xy = (sole_w[..., :2] - prev_sole_w[..., :2]) / self.step_dt
            sole_speed_xy = torch.sqrt(
                torch.sum(torch.square(sole_vel_xy), dim=-1) + 1e-8
            )  # (B, F, K)
            if self.terrain_map is not None:
                sole_gnd_z = self.terrain_map.query_height(sole_w[..., :2].detach())
                sole_z_rel = sole_w[..., 2] - sole_gnd_z
            else:
                sole_z_rel = sole_w[..., 2]
            # Smooth minimum sole clearance (if toe is on ground, sole_z_rel ~ 0 regardless of ankle pitch)
            foot_z_rel = -0.005 * torch.logsumexp(-sole_z_rel / 0.005, dim=-1)  # (B, F)
            sole_weights = torch.softmax(
                -sole_z_rel / 0.015, dim=-1
            )  # lowest sole point gets ~99% weight
            foot_contact_speed_xy = torch.sum(sole_weights * sole_speed_xy, dim=-1)
            foot_swing_speed_xy = torch.mean(sole_speed_xy, dim=-1)
        else:
            if self.terrain_map is not None:
                foot_gnd_z = self.terrain_map.query_height(
                    foot_pos_w[:, :, :2].detach()
                )
                foot_z_rel = foot_pos_w[:, :, 2] - foot_gnd_z
            else:
                foot_z_rel = foot_pos_w[:, :, 2]
            foot_contact_speed_xy = foot_speed_xy
            foot_swing_speed_xy = foot_speed_xy

        if update_gait_buffers and need_gait_buffers:
            prev_c = self._feet_prev_contact > 0.5
            first_contact = (~prev_c) & foot_in_contact
            first_release = prev_c & (~foot_in_contact)
            last_air = torch.where(
                first_contact, self._feet_air_time, self._feet_last_air_time
            )
            last_con = torch.where(
                first_release, self._feet_contact_time, self._feet_last_contact_time
            )
            new_contact_t = torch.where(
                foot_in_contact,
                self._feet_contact_time + self.step_dt,
                torch.zeros_like(self._feet_contact_time),
            )
            new_air_t = torch.where(
                foot_in_contact,
                torch.zeros_like(self._feet_air_time),
                self._feet_air_time + self.step_dt,
            )
            self._feet_last_air_time = last_air.detach()
            self._feet_last_contact_time = last_con.detach()
            self._feet_contact_time = new_contact_t.detach()
            self._feet_air_time = new_air_t.detach()
            self._feet_prev_contact = foot_in_contact.float().detach()
        else:
            last_air = self._feet_last_air_time
            last_con = self._feet_last_contact_time
            new_contact_t = self._feet_contact_time
            new_air_t = self._feet_air_time
            first_contact = torch.zeros_like(foot_in_contact)

        # Termination condition (base/torso contact, collapse height, extreme tilt, or non-finite)
        nonfinite = ~torch.isfinite(next_state).all(dim=-1)
        fallen_height = root_clearance < self.spec.termination_min_z
        fallen_tilt = (-proj_grav[:, 2]) < self.spec.termination_max_tilt_cos
        terminated = term_body_contact | fallen_height | fallen_tilt | nonfinite

        # Compute standard continuous joint regularization shared by raw & smooth tracks
        if self.spec.reward_preset == "spot":
            lin_err = torch.sqrt(lin_err_sq + 1e-8)
            cmd_xy_mag = torch.sqrt(torch.sum(torch.square(cmd[:, :2]), dim=-1) + 1e-8)
            vel_scale = torch.clamp(1.0 + 0.5 * (cmd_xy_mag - 1.0), min=1.0)
            r_spot_lin = 5.0 * torch.exp(-lin_err / 1.0) * vel_scale
            ang_err = torch.sqrt(ang_err_sq + 1e-8)
            r_spot_ang = 5.0 * torch.exp(-ang_err / 2.0)

            # Exact Spot standing check: avoid +1e-8 inside sqrt making (cmd_mag > 0.0) always True (P0-04)
            cmd_all_sq = torch.sum(torch.square(cmd), dim=-1)
            body_xy_mag = torch.sqrt(
                torch.sum(torch.square(v_lin_b[:, :2]), dim=-1) + 1e-8
            )
            spot_moving = (cmd_all_sq > 1e-8) | (body_xy_mag > 0.5)

            foot_z_err = torch.square(foot_z_rel - 0.1)
            r_spot_clear = 0.5 * torch.exp(
                -torch.sum(foot_z_err * torch.tanh(2.0 * foot_speed_xy), dim=-1) / 0.05
            )
            p_act_smooth = -1.0 * torch.sqrt(
                torch.sum(torch.square(action - prev_action), dim=-1) + 1e-8
            )
            p_base_mot = -2.0 * (
                0.8 * torch.square(v_lin_b[:, 2])
                + 0.2
                * torch.sum(torch.sqrt(torch.square(omega_b[:, :2]) + 1e-8), dim=-1)
            )
            p_base_ori = -3.0 * torch.sqrt(
                torch.sum(torch.square(proj_grav[:, :2]), dim=-1) + 1e-8
            )
            p_jacc = -1.0e-4 * torch.sqrt(
                torch.sum(torch.square(qacc[:, self._spot_hip_idx]), dim=-1) + 1e-8
            )
            jpos_norm = torch.sqrt(
                torch.sum(torch.square(q_j - self._q_default.unsqueeze(0)), dim=-1)
                + 1e-8
            )
            p_jpos = -0.7 * torch.where(spot_moving, jpos_norm, 5.0 * jpos_norm)
            p_jtau = -5.0e-4 * torch.sqrt(torch.sum(torch.square(tau), dim=-1) + 1e-8)
            p_jvel = -1.0e-2 * torch.sqrt(
                torch.sum(torch.square(qd_j[:, self._spot_hip_idx]), dim=-1) + 1e-8
            )
            r_cont_base = (
                r_spot_lin
                + r_spot_ang
                + r_spot_clear
                + p_act_smooth
                + p_base_mot
                + p_base_ori
                + p_jacc
                + p_jpos
                + p_jtau
                + p_jvel
            )
            r_raw_discrete = torch.zeros_like(r_cont_base)
            if need_gait_buffers:
                t_max = torch.maximum(new_air_t, new_contact_t)
                t_min = torch.clamp(t_max, max=0.3)
                stance_cmd = torch.clamp(new_contact_t - new_air_t, min=-0.3, max=0.3)
                r_air_term = torch.where(
                    spot_moving.unsqueeze(-1),
                    torch.where(t_max < 0.3, t_min, torch.zeros_like(t_min)),
                    stance_cmd,
                )
                r_spot_air = 5.0 * torch.sum(r_air_term, dim=-1)
                p0, p1 = self._spot_sync_pairs

                def _sync(f0: int, f1: int) -> torch.Tensor:
                    se_a = torch.clamp(
                        torch.square(new_air_t[:, f0] - new_air_t[:, f1]), max=0.04
                    )
                    se_c = torch.clamp(
                        torch.square(new_contact_t[:, f0] - new_contact_t[:, f1]),
                        max=0.04,
                    )
                    return torch.exp(-(se_a + se_c) / 0.1)

                def _async(f0: int, f1: int) -> torch.Tensor:
                    se_0 = torch.clamp(
                        torch.square(new_air_t[:, f0] - new_contact_t[:, f1]), max=0.04
                    )
                    se_1 = torch.clamp(
                        torch.square(new_contact_t[:, f0] - new_air_t[:, f1]), max=0.04
                    )
                    return torch.exp(-(se_0 + se_1) / 0.1)

                gait_val = (
                    _sync(p0[0], p0[1])
                    * _sync(p1[0], p1[1])
                    * _async(p0[0], p1[0])
                    * _async(p0[1], p1[1])
                    * _async(p0[0], p1[1])
                    * _async(p1[0], p0[1])
                )
                r_spot_gait = 10.0 * torch.where(
                    spot_moving, gait_val, torch.zeros_like(gait_val)
                )
                p_air_var = -1.0 * (
                    torch.var(torch.clamp(last_air, max=0.5), dim=-1)
                    + torch.var(torch.clamp(last_con, max=0.5), dim=-1)
                )
                p_foot_slip_raw = -0.5 * torch.sum(
                    foot_speed_xy * foot_in_contact.float(), dim=-1
                )
                r_raw_discrete = r_spot_air + r_spot_gait + p_air_var + p_foot_slip_raw
        else:
            r_cont_base = r_shared_cont
            if rew_cfg.dof_torques_l2 != 0.0:
                r_cont_base = r_cont_base + rew_cfg.dof_torques_l2 * torch.sum(
                    torch.square(tau[:, self._torque_j_idx]), dim=-1
                )
            if rew_cfg.dof_acc_l2 != 0.0:
                r_cont_base = r_cont_base + rew_cfg.dof_acc_l2 * torch.sum(
                    torch.square(qacc[:, self._acc_j_idx]), dim=-1
                )
            if rew_cfg.action_rate_l2 != 0.0:
                r_cont_base = r_cont_base + rew_cfg.action_rate_l2 * torch.sum(
                    torch.square(action - prev_action), dim=-1
                )
            if rew_cfg.dof_pos_limits != 0.0 and self._pos_lim_j_idx.numel() > 0:
                qj_sub = q_j[:, self._pos_lim_j_idx]
                lo_sub = self._soft_jnt_low[self._pos_lim_j_idx].unsqueeze(0)
                hi_sub = self._soft_jnt_high[self._pos_lim_j_idx].unsqueeze(0)
                out_lim = -(qj_sub - lo_sub).clamp(max=0.0) + (qj_sub - hi_sub).clamp(
                    min=0.0
                )
                r_cont_base = r_cont_base + rew_cfg.dof_pos_limits * torch.sum(
                    out_lim, dim=-1
                )

            for w_dev, idx_dev in self._dev_groups:
                dev = torch.abs(q_j[:, idx_dev] - self._q_default[idx_dev].unsqueeze(0))
                r_cont_base = r_cont_base + w_dev * torch.sum(dev, dim=-1)

            r_raw_discrete = torch.zeros_like(r_cont_base)
            if need_gait_buffers:
                if update_gait_buffers:
                    moving_mask = (torch.linalg.norm(cmd[:, :2], dim=-1) > 0.1).float()
                    if rew_cfg.feet_air_time_weight != 0.0:
                        if rew_cfg.feet_air_time_mode == "biped":
                            in_mode = torch.where(
                                foot_in_contact, new_contact_t, new_air_t
                            )
                            single_stance = (
                                foot_in_contact.sum(dim=-1) == 1
                            ).unsqueeze(-1)
                            air_rew = (
                                torch.where(
                                    single_stance, in_mode, torch.zeros_like(in_mode)
                                )
                                .min(dim=-1)
                                .values
                            )
                            air_rew = (
                                air_rew.clamp(max=rew_cfg.feet_air_time_threshold)
                                * moving_mask
                            )
                        else:
                            air_rew = (
                                torch.sum(
                                    (last_air - rew_cfg.feet_air_time_threshold)
                                    * first_contact.float(),
                                    dim=-1,
                                )
                                * moving_mask
                            )
                        r_raw_discrete = (
                            r_raw_discrete + rew_cfg.feet_air_time_weight * air_rew
                        )
                    if rew_cfg.air_time_variance_weight != 0.0:
                        air_var = (
                            torch.var(torch.clamp(last_air, max=0.5), dim=-1)
                            + torch.var(torch.clamp(last_con, max=0.5), dim=-1)
                        ) * moving_mask
                        r_raw_discrete = (
                            r_raw_discrete + rew_cfg.air_time_variance_weight * air_var
                        )

                if rew_cfg.feet_slide_weight != 0.0:
                    slide = torch.sum(foot_speed_xy * foot_in_contact.float(), dim=-1)
                    r_raw_discrete = r_raw_discrete + rew_cfg.feet_slide_weight * slide

                if rew_cfg.undesired_contacts_weight != 0.0:
                    r_raw_discrete = (
                        r_raw_discrete
                        + rew_cfg.undesired_contacts_weight * undesired_cnt
                    )

                if rew_cfg.termination_penalty != 0.0:
                    r_raw_discrete = (
                        r_raw_discrete
                        + rew_cfg.termination_penalty * terminated.float()
                    )

        r_isaac_raw_total = r_cont_base + r_raw_discrete

        if self.reward_mode == "diff_smooth":
            # Unified smooth differentiable reward (Spec v1.0 §4.1):
            # 1. Moderate positive alive baseline (+0.25/s = +5/ep) + shifted Charbonnier-Softplus
            #    velocity potential (c0=1.0, delta=0.1, tau=0.2): strictly positive at standing
            #    (eliminating terminal-value suicide) while providing a ~3x margin & strong
            #    non-vanishing gradient (-2.1/m/s at e=0.74) for active locomotion.
            r_smooth = r_cont_base + 0.25
            w_lp = float(self.spec.smooth_lin_vel_pot_weight)
            w_ap = float(self.spec.smooth_ang_vel_pot_weight)
            if w_lp > 0.0:
                lin_err_charb = torch.sqrt(lin_err_sq + 0.01) - 0.1
                r_smooth = r_smooth + w_lp * (
                    0.2 * F.softplus((1.0 - lin_err_charb) / 0.2)
                )
            if w_ap > 0.0:
                ang_err_charb = torch.sqrt(ang_err_sq + 0.01) - 0.1
                r_smooth = r_smooth + w_ap * (
                    0.2 * F.softplus((1.0 - ang_err_charb) / 0.2)
                )

            # 2. True positive differentiable swing-foot clearance (0 when standing still v_f=0;
            #    uses smooth-min sole clearance & biped single-stance coupling to prevent tiptoe/hopping).
            h_gate = float(self.spec.smooth_foot_slide_gate_h)
            soft_con = torch.sigmoid((h_gate - foot_z_rel) / 0.015)
            if (
                self.spec.reward_preset != "spot"
                and self.spec.smooth_foot_clearance_weight > 0.0
            ):
                moving_f = torch.sigmoid(
                    (
                        torch.sqrt(torch.sum(torch.square(cmd[:, :2]), dim=-1) + 1e-8)
                        - 0.1
                    )
                    / 0.05
                )
                z_tgt = float(self.spec.smooth_foot_clearance_target)
                fz_err = torch.square(foot_z_rel - z_tgt)
                swing_clr = torch.tanh(2.0 * foot_swing_speed_xy) * torch.exp(
                    -fz_err / 0.0025
                )
                if rew_cfg.feet_air_time_mode == "biped" and self.num_feet == 2:
                    # Smooth single-stance coupling: foot i earns clearance only while foot 1-i is in stance
                    other_stance = torch.stack((soft_con[:, 1], soft_con[:, 0]), dim=-1)
                    swing_clr = swing_clr * other_stance
                r_clr = (
                    float(self.spec.smooth_foot_clearance_weight)
                    * torch.mean(swing_clr, dim=-1)
                    * moving_f
                )
                r_smooth = r_smooth + r_clr

            # 3. Soft-height gated differentiable foot slide penalty (penalizes actual lowest sole point)
            if self.spec.smooth_foot_slide_weight != 0.0:
                p_slide_s = float(self.spec.smooth_foot_slide_weight) * torch.sum(
                    foot_contact_speed_xy * soft_con, dim=-1
                )
                r_smooth = r_smooth + p_slide_s

            # 4. Smooth root-clearance & tilt safety barrier (replaces step termination penalty)
            if self.spec.smooth_safe_barrier_weight > 0.0:
                z_safe = (
                    float(self.spec.smooth_safe_root_z)
                    if self.spec.smooth_safe_root_z > 0.0
                    else 0.72 * float(self.spec.init_root_pos[2])
                )
                h_pen = F.softplus((z_safe - root_clearance) / 0.04) * 0.04
                t_pen = (
                    F.softplus(
                        (float(self.spec.smooth_safe_tilt_cos) - (-proj_grav[:, 2]))
                        / 0.05
                    )
                    * 0.05
                )
                r_smooth = r_smooth - float(self.spec.smooth_safe_barrier_weight) * (
                    torch.square(h_pen) + torch.square(t_pen)
                )

            # 5. Smooth undesired-body clearance barrier (for rough terrain thigh/hip avoidance)
            if (
                self._undesired_bids.numel() > 0
                and rew_cfg.undesired_contacts_weight != 0.0
            ):
                u_pos = xpos[:, self._undesired_bids]  # (B, U, 3)
                if self.terrain_map is not None:
                    u_gz = self.terrain_map.query_height(u_pos[:, :, :2].detach())
                    u_z = u_pos[:, :, 2] - u_gz
                else:
                    u_z = u_pos[:, :, 2]
                u_pen = (
                    F.softplus(
                        (float(self.spec.smooth_undesired_clearance_h) - u_z) / 0.03
                    )
                    * 0.03
                )
                r_smooth = r_smooth - abs(
                    float(rew_cfg.undesired_contacts_weight)
                ) * 10.0 * torch.sum(u_pen, dim=-1)

            r_total = r_smooth
        elif self.reward_mode == "diff_smooth_v2":
            z_safe = (
                float(self.spec.smooth_safe_root_z)
                if self.spec.smooth_safe_root_z > 0.0
                else 0.72 * float(self.spec.init_root_pos[2])
            )
            undesired_z_rel: torch.Tensor | None = None
            if (
                self._undesired_bids.numel() > 0
                and rew_cfg.undesired_contacts_weight != 0.0
            ):
                u_pos = xpos[:, self._undesired_bids]
                if self.terrain_map is not None:
                    u_gz = self.terrain_map.query_height(u_pos[:, :, :2].detach())
                    undesired_z_rel = u_pos[:, :, 2] - u_gz
                else:
                    undesired_z_rel = u_pos[:, :, 2]
            r_total = compute_diff_smooth_v2_terms(
                r_cont_base=r_cont_base,
                lin_err_sq=lin_err_sq,
                ang_err_sq=ang_err_sq,
                cmd_xy=cmd[:, :2],
                foot_z_rel=foot_z_rel,
                foot_swing_speed_xy=foot_swing_speed_xy,
                foot_contact_speed_xy=foot_contact_speed_xy,
                root_clearance=root_clearance,
                proj_grav_z=proj_grav[:, 2],
                alive_bonus=float(self.spec.smooth_v2_alive_bonus),
                w_lin_pot=float(self.spec.smooth_v2_lin_vel_weight),
                w_ang_pot=float(self.spec.smooth_v2_ang_vel_weight),
                charb_delta=float(self.spec.smooth_v2_charb_delta),
                w_clearance=float(self.spec.smooth_foot_clearance_weight),
                z_tgt=float(self.spec.smooth_foot_clearance_target),
                h_gate=float(self.spec.smooth_foot_slide_gate_h),
                w_slide=float(self.spec.smooth_foot_slide_weight),
                w_safe_barrier=float(self.spec.smooth_safe_barrier_weight),
                z_safe=z_safe,
                tilt_safe_cos=float(self.spec.smooth_safe_tilt_cos),
                is_biped=(rew_cfg.feet_air_time_mode == "biped"),
                undesired_z_rel=undesired_z_rel,
                w_undesired_raw=float(rew_cfg.undesired_contacts_weight),
                h_undesired=float(self.spec.smooth_undesired_clearance_h),
            )
        else:
            r_total = r_isaac_raw_total
            if self.vel_shaping_weight > 0.0:
                r_total = r_total - self.vel_shaping_weight * torch.sqrt(
                    lin_err_sq + 0.04
                )

        # Isaac Lab RewardManager scales every term by step_dt = 0.02
        reward = r_total * self.step_dt
        # Sanitize any non-finite reward on diverging rows so backward stays safe
        reward = torch.where(nonfinite, torch.zeros_like(reward), reward)

        metrics: dict[str, Any] = {}
        if self.eval_mode and not self.graph_capture_mode:
            raw_reward = torch.where(
                nonfinite,
                torch.zeros_like(r_isaac_raw_total),
                r_isaac_raw_total * self.step_dt,
            )
            contact_cnt = foot_in_contact.float().sum(dim=-1).clamp_min(1.0)
            slip_mean = (
                torch.sum(foot_speed_xy.detach() * foot_in_contact.float(), dim=-1)
                / contact_cnt
            )
            # True contact-point tangential velocity v_con = v_body + omega_body x (p_con - x_body),
            # projected onto contact tangent plane (immune to ankle-pivoting marker artifacts).
            if con_out is not None and foot_match is not None:
                fb_pos = xpos[:, self._foot_bids].detach()  # (B, F, 3)
                fb_prev_pos = prev_xpos[:, self._foot_bids].detach()
                fb_mat = xmat[:, self._foot_bids].detach()  # (B, F, 3, 3)
                fb_prev_mat = prev_xmat[:, self._foot_bids].detach()
                v_fb = (fb_pos - fb_prev_pos) / self.step_dt
                r_rel = torch.matmul(fb_mat, fb_prev_mat.transpose(-1, -2))
                skew = 0.5 * (r_rel - r_rel.transpose(-1, -2))
                s_vec = torch.stack(
                    (skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]), dim=-1
                )
                sin_th = torch.linalg.norm(s_vec, dim=-1, keepdim=True)
                trace = r_rel[..., 0, 0] + r_rel[..., 1, 1] + r_rel[..., 2, 2]
                cos_th = ((trace - 1.0) * 0.5).clamp(-1.0, 1.0).unsqueeze(-1)
                theta = torch.atan2(sin_th, cos_th)
                omega_fb = (
                    s_vec * (theta / sin_th.clamp_min(1e-7)) / self.step_dt
                )  # (B, F, 3)

                con_pos = con_out[:, :, 1:4].detach()  # (B, C, 3)
                con_n = con_out[:, :, 4:7].detach()  # (B, C, 3) unit contact normal
                r_arm = con_pos.unsqueeze(1) - fb_pos.unsqueeze(2)  # (B, F, C, 3)
                v_con = v_fb.unsqueeze(2) + torch.cross(
                    omega_fb.unsqueeze(2).expand_as(r_arm), r_arm, dim=-1
                )
                n_exp = con_n.unsqueeze(1)
                v_tan = v_con - (v_con * n_exp).sum(dim=-1, keepdim=True) * n_exp
                v_tan_mag = torch.linalg.norm(v_tan, dim=-1)  # (B, F, C)
                fm_f = foot_match.float()  # (B, F, C)
                foot_c_slip = (v_tan_mag * fm_f).sum(dim=-1) / fm_f.sum(
                    dim=-1
                ).clamp_min(1.0)
                contact_slip_mean = (
                    torch.sum(foot_c_slip * foot_in_contact.float(), dim=-1)
                    / contact_cnt
                )
            else:
                contact_slip_mean = slip_mean

            mech_power = torch.sum(torch.abs(tau.detach() * qd_j.detach()), dim=-1)
            step_dist = (
                torch.linalg.norm(v_lin_w[:, :2].detach(), dim=-1) * self.step_dt
            )
            metrics = {
                "isaac_raw_reward": raw_reward.detach(),
                "error_vel_xy": torch.sqrt(lin_err_sq.detach() + 1e-12),
                "error_vel_yaw": torch.abs(cmd[:, 2] - w_track_z.detach()),
                "foot_slip_speed": slip_mean,
                "contact_slip_speed": contact_slip_mean,
                "mech_power": mech_power,
                "step_dist": step_dist,
                "stumbling": stumbling.detach(),
                "terrain_level": self._terrain_level,
            }

        return reward, terminated, metrics

    # ------------------------------------------------------------------
    # Gym Reset & Step
    # ------------------------------------------------------------------

    def reset(
        self,
        *,
        seed: int | None = None,
        options: Mapping[str, Any] | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        del options
        gen = self._rng
        if seed is not None:
            gen = torch.Generator(device=self.device)
            gen.manual_seed(int(seed))
            self._rng.manual_seed(int(seed) + 1)
            self._cmd_rng.manual_seed(int(seed) + 10_007)
            self._obs_noise_rng.manual_seed(int(seed) + 20_011)
        if self.is_rough:
            # Uniform L0..L4 initial placement (fixed during eval_mode; updated by distance curriculum in training)
            self._terrain_level = (
                torch.arange(self.num_envs, dtype=torch.long, device=self.device)
                % TERRAIN_NUM_LEVELS
            )
        self._resample_physics_params(gen)
        self._phys_state = self._sample_initial_state(self.num_envs, gen).detach()
        self._ep_start_xy = (
            self._phys_state[:, self._root_qadr : self._root_qadr + 2].detach().clone()
        )
        self._ep_cmd_dist.zero_()
        self._step_count.zero_()
        self._prev_action = torch.zeros(
            (self.num_envs, self.num_joints), dtype=torch.float32, device=self.device
        )
        self._last_con_out.zero_()

        cmd, head, stand, is_head = self._sample_commands(self.num_envs, self._cmd_rng)
        self._vel_cmd = cmd.detach()
        self._heading_target = head.detach()
        self._is_standing = stand.detach()
        self._is_heading_env = is_head.detach()
        self._cmd_timer = torch.full(
            (self.num_envs,),
            float(self.spec.commands.resampling_time_s),
            dtype=torch.float32,
            device=self.device,
        )
        p_lo, p_hi = self.spec.dr.push_interval_s
        u_p = torch.rand((self.num_envs,), generator=gen, device=self.device)
        self._push_timer = (p_lo + u_p * (p_hi - p_lo)).detach()

        self._feet_air_time.zero_()
        self._feet_contact_time.zero_()
        self._feet_last_air_time.zero_()
        self._feet_last_contact_time.zero_()
        self._feet_prev_contact.zero_()
        if self._diff_actuator is not None:
            self._diff_actuator.reset_all(gen, enable_dr=self.enable_dr)

        xpos, xmat = self._run_fk(self._phys_state[:, : self.nq])
        self._cached_xpos = xpos.detach()
        self._cached_xmat = xmat.detach()
        self._update_heading_command(xmat)
        obs = self._compute_obs(self._phys_state, xpos, xmat, self._prev_action)
        return obs, {}

    def _update_heading_command(self, xmat: torch.Tensor) -> None:
        if not self.spec.commands.heading_command:
            return
        r_root = xmat[:, self._root_bid].detach()
        heading_w = torch.atan2(r_root[:, 1, 0], r_root[:, 0, 0])
        err = _wrap_to_pi(self._heading_target - heading_w)
        wz_lo, wz_hi = self.spec.commands.ang_vel_z
        wz_head = torch.clamp(self.spec.commands.heading_stiffness * err, wz_lo, wz_hi)
        wz = torch.where(self._is_heading_env > 0.5, wz_head, self._vel_cmd[:, 2])
        wz = torch.where(self._is_standing > 0.5, torch.zeros_like(wz), wz)
        self._vel_cmd = torch.stack(
            (self._vel_cmd[:, 0], self._vel_cmd[:, 1], wz), dim=-1
        ).detach()

    def step(
        self, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, Any]]:
        action = action.to(device=self.device, dtype=torch.float32)
        action = torch.clamp(
            action, -float(self.spec.action_clip), float(self.spec.action_clip)
        )
        prev_state = self._phys_state
        if (
            not self.graph_capture_mode
            and not torch.is_grad_enabled()
            and self._cached_xpos is not None
            and self._cached_xmat is not None
        ):
            prev_xpos, prev_xmat = self._cached_xpos, self._cached_xmat
        else:
            prev_xpos, prev_xmat = self._run_fk(prev_state[:, : self.nq])
        st = prev_state
        con_last: torch.Tensor | None = None
        con_fn_sum: torch.Tensor | None = None
        valid_all: torch.Tensor | None = None
        applied_tau: torch.Tensor | None = None
        if self._diff_actuator is not None:
            q_target = (
                self._q_default.unsqueeze(0) + float(self.spec.action_scale) * action
            )
            for _ in range(self.control_substeps):
                q_j = st[:, self._act_qadr]
                qd_j = st[:, self.nq + self._act_dadr]
                tau_sub = self._diff_actuator.compute(q_target, q_j, qd_j)
                ctrl_sub = torch.matmul(q_j + tau_sub, self._act_to_ctrl_mat)
                st, con_view = self.functional_dynamics.step_mujoco(
                    st, ctrl_sub, params=self._physics_params
                )
                applied_tau = tau_sub
                con_last = con_view.raw
                fn_step = con_view.normal_force.abs().sum(dim=-1)
                con_fn_sum = fn_step if con_fn_sum is None else (con_fn_sum + fn_step)
                v = con_view.adjoint_valid
                valid_all = v if valid_all is None else (valid_all & v)
        else:
            ctrl = self._action_to_ctrl(action)
            for _ in range(self.control_substeps):
                st, con_view = self.functional_dynamics.step_mujoco(
                    st, ctrl, params=self._physics_params
                )
                con_last = con_view.raw
                fn_step = con_view.normal_force.abs().sum(dim=-1)
                con_fn_sum = fn_step if con_fn_sum is None else (con_fn_sum + fn_step)
                v = con_view.adjoint_valid
                valid_all = v if valid_all is None else (valid_all & v)
        assert con_last is not None and con_fn_sum is not None and valid_all is not None
        con_fn_avg = con_fn_sum / float(self.control_substeps)

        # Optional interval velocity push (branchless to avoid GPU->CPU sync stalls)
        if self.enable_dr and self.enable_push:
            next_push_timer = self._push_timer - self.step_dt
            do_push = next_push_timer <= 0.0
            p_lo, p_hi = self.spec.dr.push_interval_s
            u_pt = torch.rand((self.num_envs,), generator=self._rng, device=self.device)
            fresh_pt = p_lo + u_pt * (p_hi - p_lo)
            self._push_timer = torch.where(do_push, fresh_pt, next_push_timer).detach()
            v_lo, v_hi = self.spec.dr.push_vel_xy
            u_pv = torch.rand(
                (self.num_envs, 2), generator=self._rng, device=self.device
            )
            dv_xy = v_lo + u_pv * (v_hi - v_lo)
            pushed = st.detach().clone()
            pushed[
                :, self.nq + self._root_dadr : self.nq + self._root_dadr + 2
            ] += dv_xy
            st = torch.where(do_push.unsqueeze(-1), pushed, st)

        next_step_count = self._step_count + 1
        xpos, xmat = self._run_fk(st[:, : self.nq])

        # Accumulate commanded travel distance for rough-terrain curriculum (training only)
        if self.is_rough and not self.eval_mode:
            self._ep_cmd_dist = (
                self._ep_cmd_dist
                + torch.linalg.norm(self._vel_cmd[:, :2], dim=-1) * self.step_dt
            ).detach()

        # Compute reward, termination, and pre-reset observation using current step's command
        reward, terminated, task_metrics = self._compute_reward_and_done(
            prev_state=prev_state,
            next_state=st,
            prev_xpos=prev_xpos,
            prev_xmat=prev_xmat,
            xpos=xpos,
            xmat=xmat,
            action=action,
            prev_action=self._prev_action,
            con_out=con_last,
            applied_tau=applied_tau,
        )
        truncated = next_step_count >= self.max_episode_steps
        done = terminated | truncated

        # 5-level distance-based rough terrain curriculum (training only; eval keeps fixed uniform L0..L4)
        if self.is_rough and not self.eval_mode:
            cur_xy = torch.nan_to_num(
                st[:, self._root_qadr : self._root_qadr + 2].detach(),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            dist_traveled = torch.linalg.norm(cur_xy - self._ep_start_xy, dim=-1)
            move_up = done & (~terminated) & (dist_traveled > 4.0)
            move_down = (
                done
                & (~move_up)
                & (
                    terminated
                    | (dist_traveled < 0.5 * self._ep_cmd_dist.clamp_min(1.0))
                )
            )
            lvl_next = self._terrain_level + move_up.long() - move_down.long()
            rand_lvl = torch.randint(
                0,
                TERRAIN_NUM_LEVELS,
                (self.num_envs,),
                generator=self._rng,
                device=self.device,
            )
            lvl_next = torch.where(
                lvl_next >= TERRAIN_NUM_LEVELS, rand_lvl, lvl_next.clamp(min=0)
            )
            self._terrain_level = torch.where(
                done, lvl_next, self._terrain_level
            ).detach()

        # Update velocity command (uses dedicated _cmd_rng decoupled from reset fall counts, P0-02/P0-03)
        eager_nograd = (
            (not self.graph_capture_mode)
            and (not self.force_branchless_step)
            and (not torch.is_grad_enabled())
        )
        next_cmd_timer = self._cmd_timer - self.step_dt
        resample_cmd = next_cmd_timer <= 0.0
        if (not eager_nograd) or bool(resample_cmd.any()):
            n_cmd, n_head, n_stand, n_is_head = self._sample_commands(
                self.num_envs, self._cmd_rng
            )
            self._vel_cmd = torch.where(
                resample_cmd.unsqueeze(-1), n_cmd, self._vel_cmd
            ).detach()
            self._heading_target = torch.where(
                resample_cmd, n_head, self._heading_target
            ).detach()
            self._is_standing = torch.where(
                resample_cmd, n_stand, self._is_standing
            ).detach()
            self._is_heading_env = torch.where(
                resample_cmd, n_is_head, self._is_heading_env
            ).detach()
            self._cmd_timer = torch.where(
                resample_cmd,
                torch.full_like(
                    next_cmd_timer, float(self.spec.commands.resampling_time_s)
                ),
                next_cmd_timer,
            ).detach()
        else:
            self._cmd_timer = next_cmd_timer.detach()
        self._update_heading_command(xmat)

        # Pre-reset observation (uses action as last_action for terminal bootstrap)
        pre_reset_obs = self._compute_obs(st, xpos, xmat, action)
        pre_reset_noise = self._last_obs_noise

        info: dict[str, Any] = {
            "terminal_observation": pre_reset_obs,
            "adjoint_valid": valid_all,
            **task_metrics,
        }
        if not self.graph_capture_mode and torch.is_grad_enabled():
            info["contact_impulse"] = torch.quantile(con_fn_avg.detach(), 0.95)

        if eager_nograd:
            # Sparse reset fast path for eager no_grad rollouts (PPO / eval):
            # avoids 4,096-env redundant FK & obs recomputation when few envs terminate.
            self._step_count = torch.where(
                done, torch.zeros_like(next_step_count), next_step_count
            )
            done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
            if done_ids.numel() > 0:
                cnt = int(done_ids.numel())
                fresh_sub = self._sample_initial_state(cnt, env_ids=done_ids).detach()
                self._ep_start_xy[done_ids] = fresh_sub[
                    :, self._root_qadr : self._root_qadr + 2
                ]
                self._ep_cmd_dist[done_ids] = 0.0
                next_st_live = st.clone()
                next_st_live[done_ids] = fresh_sub
                next_prev_act = action.clone()
                next_prev_act[done_ids] = 0.0
                next_con_live = con_last.clone()
                next_con_live[done_ids] = 0.0
                r_cmd, r_head, r_stand, r_is_head = self._sample_commands(
                    cnt, self._rng
                )
                self._vel_cmd[done_ids] = r_cmd
                self._heading_target[done_ids] = r_head
                self._is_standing[done_ids] = r_stand
                self._is_heading_env[done_ids] = r_is_head
                self._cmd_timer[done_ids] = float(self.spec.commands.resampling_time_s)
                self._feet_air_time[done_ids] = 0.0
                self._feet_contact_time[done_ids] = 0.0
                self._feet_last_air_time[done_ids] = 0.0
                self._feet_last_contact_time[done_ids] = 0.0
                self._feet_prev_contact[done_ids] = 0.0
                if self._diff_actuator is not None:
                    self._diff_actuator.reset_done(
                        done, self._rng, enable_dr=self.enable_dr
                    )

                xpos_sub, xmat_sub = self._run_fk(fresh_sub[:, : self.nq])
                if self.spec.commands.heading_command:
                    r_root_s = xmat_sub[:, self._root_bid].detach()
                    head_s = torch.atan2(r_root_s[:, 1, 0], r_root_s[:, 0, 0])
                    err_s = _wrap_to_pi(self._heading_target[done_ids] - head_s)
                    wz_lo, wz_hi = self.spec.commands.ang_vel_z
                    wz_s = torch.clamp(
                        self.spec.commands.heading_stiffness * err_s, wz_lo, wz_hi
                    )
                    wz_s = torch.where(
                        self._is_heading_env[done_ids] > 0.5,
                        wz_s,
                        self._vel_cmd[done_ids, 2],
                    )
                    wz_s = torch.where(
                        self._is_standing[done_ids] > 0.5, torch.zeros_like(wz_s), wz_s
                    )
                    self._vel_cmd[done_ids, 2] = wz_s
                fresh_obs_sub = self._compute_obs(
                    fresh_sub,
                    xpos_sub,
                    xmat_sub,
                    torch.zeros(
                        (cnt, self.num_joints), dtype=torch.float32, device=self.device
                    ),
                    vel_cmd=self._vel_cmd[done_ids],
                    record_noise=False,
                ).detach()
                obs = pre_reset_obs.clone()
                obs[done_ids] = fresh_obs_sub
                cached_xpos = xpos.detach().clone()
                cached_xmat = xmat.detach().clone()
                cached_xpos[done_ids] = xpos_sub.detach()
                cached_xmat[done_ids] = xmat_sub.detach()
                self._cached_xpos = cached_xpos
                self._cached_xmat = cached_xmat
            else:
                next_st_live = st
                next_prev_act = action
                next_con_live = con_last
                obs = pre_reset_obs
                self._cached_xpos = xpos.detach()
                self._cached_xmat = xmat.detach()
        else:
            # Branchless per-env auto-reset with explicit gradient detach boundary (CUDA-Graph & CheckpointedBPTT safe)
            fresh_st = self._sample_initial_state(self.num_envs).detach()
            done_f = done.unsqueeze(-1)
            self._ep_start_xy = torch.where(
                done_f,
                fresh_st[:, self._root_qadr : self._root_qadr + 2],
                self._ep_start_xy,
            ).detach()
            self._ep_cmd_dist = torch.where(
                done, torch.zeros_like(self._ep_cmd_dist), self._ep_cmd_dist
            ).detach()
            next_st_live = torch.where(done_f, fresh_st, st)
            next_prev_act = torch.where(done_f, torch.zeros_like(action), action)
            next_con_live = torch.where(
                done[:, None, None], torch.zeros_like(con_last), con_last
            )
            self._step_count = torch.where(
                done, torch.zeros_like(next_step_count), next_step_count
            )
            # Reset commands & gait buffers for done envs
            r_cmd, r_head, r_stand, r_is_head = self._sample_commands(
                self.num_envs, self._rng
            )
            self._vel_cmd = torch.where(done_f, r_cmd, self._vel_cmd).detach()
            self._heading_target = torch.where(
                done, r_head, self._heading_target
            ).detach()
            self._is_standing = torch.where(done, r_stand, self._is_standing).detach()
            self._is_heading_env = torch.where(
                done, r_is_head, self._is_heading_env
            ).detach()
            self._cmd_timer = torch.where(
                done,
                torch.full_like(
                    self._cmd_timer, float(self.spec.commands.resampling_time_s)
                ),
                self._cmd_timer,
            ).detach()
            self._feet_air_time = torch.where(
                done_f, torch.zeros_like(self._feet_air_time), self._feet_air_time
            ).detach()
            self._feet_contact_time = torch.where(
                done_f,
                torch.zeros_like(self._feet_contact_time),
                self._feet_contact_time,
            ).detach()
            self._feet_last_air_time = torch.where(
                done_f,
                torch.zeros_like(self._feet_last_air_time),
                self._feet_last_air_time,
            ).detach()
            self._feet_last_contact_time = torch.where(
                done_f,
                torch.zeros_like(self._feet_last_contact_time),
                self._feet_last_contact_time,
            ).detach()
            self._feet_prev_contact = torch.where(
                done_f,
                torch.zeros_like(self._feet_prev_contact),
                self._feet_prev_contact,
            ).detach()
            if self._diff_actuator is not None:
                self._diff_actuator.reset_done(
                    done, self._rng, enable_dr=self.enable_dr
                )

            xpos_r, xmat_r = self._run_fk(fresh_st[:, : self.nq])
            # Apply heading steering for freshly reset envs
            r_root_r = xmat_r[:, self._root_bid].detach()
            head_r = torch.atan2(r_root_r[:, 1, 0], r_root_r[:, 0, 0])
            err_r = _wrap_to_pi(self._heading_target - head_r)
            wz_lo, wz_hi = self.spec.commands.ang_vel_z
            wz_r = torch.clamp(
                self.spec.commands.heading_stiffness * err_r, wz_lo, wz_hi
            )
            wz_r = torch.where(self._is_heading_env > 0.5, wz_r, self._vel_cmd[:, 2])
            wz_r = torch.where(self._is_standing > 0.5, torch.zeros_like(wz_r), wz_r)
            self._vel_cmd = torch.where(
                done_f,
                torch.stack((self._vel_cmd[:, 0], self._vel_cmd[:, 1], wz_r), dim=-1),
                self._vel_cmd,
            ).detach()

            fresh_obs = self._compute_obs(
                fresh_st, xpos_r, xmat_r, torch.zeros_like(action)
            ).detach()
            fresh_noise = self._last_obs_noise
            self._last_obs_noise = torch.where(
                done_f, fresh_noise, pre_reset_noise
            ).detach()
            obs = torch.where(done_f, fresh_obs, pre_reset_obs)
            self._cached_xpos = None
            self._cached_xmat = None

        self._phys_state = next_st_live
        self._prev_action = next_prev_act
        self._last_con_out = next_con_live
        return obs, reward, terminated, truncated, info

    def close(self) -> None:
        if hasattr(self, "sim") and self.sim is not None:
            self.sim.destroy(exit_process=False)
            self.sim = None
            SimulationManager.flush_cleanup_queue()
