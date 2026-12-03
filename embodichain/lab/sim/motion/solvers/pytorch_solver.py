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

from __future__ import annotations

import numpy as np
import torch

from typing import Union, Tuple, TYPE_CHECKING
from copy import deepcopy

from embodichain.utils import configclass, logger
from embodichain.utils.math import inv_transform
from embodichain.lab.sim.motion.solvers import SolverCfg, BaseSolver
from embodichain.compute.kinematics import yoshikawa_manipulability
from embodichain.lab.sim.motion.solvers.qpos_seed_sampler import QposSeedSampler
from embodichain.lab.sim.motion.solvers.qpos_seed_sel_sampler import (
    QposSeedSelSampler,
)
from embodichain.lab.sim.utility.solver_utils import validate_iteration_params

if TYPE_CHECKING:
    import pytorch_kinematics as pk

    from typing import Self

from embodichain.lab.sim.utility.import_utils import (
    lazy_import_pytorch_kinematics,
)

__all__ = ["PytorchSolverCfg", "PytorchSolver"]


@configclass
class PytorchSolverCfg(SolverCfg):
    """Configuration for the pytorch kinematics solver used in the robot simulation.

    This configuration includes properties related to the solver setup, such as the URDF path,
    the end link name, and the root link name, along with the Tool Center Point (TCP).
    """

    class_type: str = "PytorchSolver"

    # Solver iteration parameters
    pos_eps: float = 5e-4
    """Tolerance for convergence for position"""

    rot_eps: float = 5e-4
    """Tolerance for convergence for rotation"""

    max_iterations: int = 500
    """Maximum number of iterations for the solver"""

    dt: float = 0.1
    """Time step for numerical integration"""

    damp: float = 1e-6
    """Diagonal DLS regularization; zero retains the PK numerical floor of 1e-9."""

    is_only_position_constraint: bool = False
    """Constrain TCP position only, ignoring target orientation in DLS and convergence."""

    num_samples: int = 30
    """Number of samples to generate different joint seeds for IK iterations.

    A higher number of samples increases the chances of finding a valid solution
    """

    ik_nearest_weight: list[float] | None = None
    """Weights for the inverse kinematics nearest calculation.

    The weights influence how the solver prioritizes closeness to the seed position
    when multiple solutions are available.
    """

    ik_solution_selection: str = "nearest"
    """How to collapse multi-seed IK candidates into one solution.

    ``"nearest"`` (default) keeps the successful candidate closest to the
    caller seed under ``ik_nearest_weight``. ``"manipulability"`` re-ranks
    the successful candidates by their Yoshikawa manipulability
    (:func:`embodichain.compute.kinematics.yoshikawa_manipulability`) and
    returns the best-conditioned posture instead of the first/nearest one.
    """

    ik_wrap_to_seed: bool = False
    """Compare IK candidates at the whole-turn equivalent angles nearest the seed.

    Candidates are folded into ``[-pi, pi]`` before the ``"nearest"`` comparison. On a
    joint whose limits allow more than one turn, a candidate that differs from the seed by
    a small motion across ``+-pi`` then looks almost a full turn away, and a different IK
    branch (for example a wrist flip with several joints each moving about ``pi``) can be
    selected for nearly the same pose. When enabled, each candidate is shifted by whole
    turns to the equivalent angle nearest the seed (nearest the previous waypoint in
    continuous path selection) before the distance is measured, and that equivalent is
    returned. Joints whose limit range is at most one turn and shifts that would leave the
    limits are unchanged. ``False`` (default) keeps the folded comparison.
    """

    enable_seed_selection: bool = False
    """Retrieve multi-start seeds from a precomputed FK database.

    When enabled, the random slots of the multi-start seed batch are replaced
    by database configurations whose flange poses are nearest to each target
    (re-ranked by the predicted joint-space correction). Slot ``0`` still
    holds the caller-provided seed. The database is built lazily on the first
    ``get_ik`` call and rebuilt automatically when joint limits change.
    """

    seed_db_size: int = 20000
    """Number of joint configurations stored in the seed-selection database."""

    seed_rot_scale: float = 0.2
    """Metres-per-radian weight of the rotation block in the seed-retrieval
    pose metric."""

    def init_solver(
        self, device: torch.device = torch.device("cpu"), **kwargs
    ) -> "PytorchSolver":
        """Initialize the solver with the configuration.

        Args:
            device (torch.device): The device to use for the solver. Defaults to CPU.
            **kwargs: Additional keyword arguments that may be used for solver initialization.

        Returns:
            PytorchSolver: An initialized solver instance.
        """

        solver = PytorchSolver(cfg=self, device=device, **kwargs)

        # Set the Tool Center Point (TCP) for the solver
        solver.set_tcp(self._get_tcp_as_numpy())

        return solver


def ensure_pose_shape(func):
    """
    Decorator to ensure the input target_pose is of shape (n, 4, 4).
    If input is (4, 4), it will be converted to (1, 4, 4).
    Raises ValueError if shape is invalid.
    """

    def wrapper(self, target_xpos, *args, **kwargs):
        target_xpos = torch.as_tensor(
            target_xpos, device=self.device, dtype=torch.float32
        )
        if target_xpos.dim() == 2:
            if target_xpos.shape != (4, 4):
                raise ValueError("target_xpos must be of shape (4, 4) or (n, 4, 4).")
            target_xpos = target_xpos.unsqueeze(0)
        elif target_xpos.dim() == 3:
            if target_xpos.shape[1:] != (4, 4):
                raise ValueError("target_xpos must be of shape (4, 4) or (n, 4, 4).")
        else:
            raise ValueError(
                "target_xpos must be a tensor of shape (4, 4) or (n, 4, 4)."
            )
        return func(self, target_xpos, *args, **kwargs)

    return wrapper


class PytorchSolver(BaseSolver):
    _wrap_to_seed: bool = False
    """Set from ``PytorchSolverCfg.ik_wrap_to_seed``."""

    def __init__(
        self,
        cfg: PytorchSolverCfg,
        device: str = None,
        **kwargs,
    ):
        r"""Initializes the PyTorch kinematics solver.

            This constructor sets up the kinematics solver using PyTorch,
            allowing for efficient computation of robot kinematics based on
            the specified URDF model.

        Args:
            cfg: The configuration for the solver.
            device (str, optional): The device to use for the solver (e.g., "cpu" or "cuda").
            **kwargs: Additional keyword arguments passed to the base solver.

        """
        super().__init__(cfg=cfg, device=device, **kwargs)

        self.pk = lazy_import_pytorch_kinematics()

        # Initialize solver parameters from configuration
        self._pos_eps = cfg.pos_eps
        self._rot_eps = cfg.rot_eps
        self._max_iterations = cfg.max_iterations
        self._dt = cfg.dt
        self._damp = cfg.damp
        self._is_only_position_constraint = cfg.is_only_position_constraint
        self._num_samples = cfg.num_samples
        if cfg.ik_solution_selection not in ("nearest", "manipulability"):
            raise ValueError(
                "ik_solution_selection must be 'nearest' or 'manipulability'; "
                f"got {cfg.ik_solution_selection!r}."
            )
        self._solution_selection = cfg.ik_solution_selection
        self._wrap_to_seed = bool(cfg.ik_wrap_to_seed)

        # Get agent joint limits.
        self.lim = torch.tensor(
            self.pk_serial_chain.get_joint_limits(), device=self.device
        )

        self.pik = self._build_ik_backend()

        self.dof = self.pk_serial_chain.n_joints

        # Optional database-driven seed selection. The database stores flange
        # poses (no TCP), so runtime ``set_tcp`` calls never invalidate it.
        self._seed_sampler: QposSeedSelSampler | None = None
        if cfg.enable_seed_selection:
            self._seed_sampler = QposSeedSelSampler(
                num_samples=self._num_samples,
                dof=self.dof,
                device=self.device,
                fk_fn=self._compute_flange_fk,
                jacobian_fn=self.get_jacobian,
                db_size=cfg.seed_db_size,
                rot_scale=cfg.seed_rot_scale,
            )

    def _build_ik_backend(self) -> pk.PseudoInverseIK:
        """Build DLS for the flange pose or the unconstrained TCP position."""
        chain = self.pk_serial_chain
        position_only = self._is_only_position_constraint
        if position_only and not np.array_equal(self.tcp_xpos, np.eye(4)):
            # Removing TCP with the target rotation is invalid when orientation
            # is free. A fixed terminal frame gives PK the actual TCP position
            # and its translational Jacobian, without changing the public chain.
            # PK constructs some index tensors on CPU, even with device="cuda".
            # Build on CPU first, then move the completed chain to the solver.
            chain = deepcopy(chain).to(device="cpu")
            end_frame = chain.find_frame(chain.get_frame_names(False)[-1])
            tcp_name = end_frame.name + "_embodichain_tcp"
            end_frame.add_child(
                self.pk.Frame(
                    name=tcp_name,
                    link=self.pk.Link(name=tcp_name),
                    joint=self.pk.Joint(
                        offset=self.pk.Transform3d(
                            matrix=torch.as_tensor(
                                self.tcp_xpos, dtype=chain.dtype, device=chain.device
                            )
                        )
                    ),
                )
            )
            chain = self.pk.SerialChain(chain, tcp_name, dtype=chain.dtype).to(
                device=self.device
            )
        return self.pk.PseudoInverseIK(
            chain,
            pos_tolerance=self._pos_eps,
            rot_tolerance=float("inf") if position_only else self._rot_eps,
            orientation_weight=0.0 if position_only else 1.0,
            regularlization=max(self._damp, 1e-9),
            # PK's stagnation metric includes the unweighted rotation error.
            early_stopping_no_improvement=None if position_only else "any",
            joint_limits=self.lim.T,
            early_stopping_any_converged=True,
            max_iterations=self._max_iterations,
            lr=self._dt,
            num_retries=1,
            use_compile=True,
        )

    def set_tcp(self, xpos: np.ndarray) -> None:
        """Set the TCP and refresh the position-only IK task frame.

        Args:
            xpos: Finite 4x4 SE(3) transform from the end link to the TCP.
        """
        super().set_tcp(xpos)
        if getattr(self, "_is_only_position_constraint", False):
            self.pik = self._build_ik_backend()

    def _compute_flange_fk(self, qpos: torch.Tensor) -> torch.Tensor:
        """Compute end-link poses without the TCP transform.

        Args:
            qpos (torch.Tensor): Joint positions with shape (N, dof).

        Returns:
            torch.Tensor: Flange poses with shape (N, 4, 4).
        """
        qpos = torch.as_tensor(qpos, dtype=torch.float32, device=self.device)
        return self.compiled_fk(qpos)[-1, :, :, :]

    def get_iteration_params(self) -> dict:
        r"""Returns the current iteration parameters.

        Returns:
            dict: A dictionary containing the current values of:
                - pos_eps (float): Pos convergence threshold
                - rot_eps (float): Rot convergence threshold
                - max_iterations (int): Maximum number of iterations.
                - dt (float): Time step size.
                - damp (float): Damping factor.
                - num_samples (int): Number of samples.
                - is_only_position_constraint (bool): Flag to indicate whether the solver should only consider position constraints.
        """
        return {
            "pos_eps": self._pos_eps,
            "rot_eps": self._rot_eps,
            "max_iterations": self._max_iterations,
            "dt": self._dt,
            "damp": self._damp,
            "num_samples": self._num_samples,
            "is_only_position_constraint": self._is_only_position_constraint,
        }

    def set_iteration_params(
        self,
        pos_eps: float = 5e-4,
        rot_eps: float = 5e-4,
        max_iterations: int = 1000,
        dt: float = 0.1,
        damp: float = 1e-6,
        num_samples: int = 30,
        is_only_position_constraint: bool = False,
    ) -> bool:
        r"""Sets the iteration parameters for the kinematics solver.

        Args:
            pos_eps (float): Pos convergence threshold, must be positive.
            rot_eps (float): Rot convergence threshold, must be positive.
            max_iterations (int): Maximum number of iterations, must be positive.
            dt (float): Time step size, must be positive.
            damp (float): Damping factor, must be non-negative.
            num_samples (int): Number of samples, must be positive.
            is_only_position_constraint (bool): Flag to indicate whether the solver should only consider position constraints.

        Returns:
            bool: True if all parameters are valid and set, False otherwise.
        """
        # Validate parameters
        if not validate_iteration_params(
            pos_eps, rot_eps, max_iterations, dt, damp, num_samples
        ):
            return False

        # Set parameters if all are valid
        self._pos_eps = pos_eps
        self._rot_eps = rot_eps
        self._max_iterations = max_iterations
        self._dt = dt
        self._damp = damp
        self._num_samples = num_samples
        self._is_only_position_constraint = is_only_position_constraint

        self.pik = self._build_ik_backend()

        return True

    def _compute_inverse_kinematics(
        self, target_pose: torch.Tensor, joint_seed: torch.Tensor
    ) -> Tuple[Union[bool, torch.Tensor], torch.Tensor]:
        r"""Computes the inverse kinematics solutions for the given target poses and joint seeds.

        Args:
            target_pose (torch.Tensor): Targets of shape (batch_size, 4, 4)
                relative to the chain root, at the TCP for position-only IK
                and at the flange otherwise.
            joint_seed (torch.Tensor): The initial joint positions used as a seed. It can be either a 1D tensor of shape (dof,) or a 2D tensor of shape (batch_size, dof).

        Returns:
            Tuple[Union[bool, torch.Tensor], torch.Tensor]:
                - First element:
                    - If solutions exist: torch.BoolTensor of shape (batch_size,) indicating convergence per pose
                    - If no solutions: Python False
                - Second element:
                    - If solutions exist: torch.Tensor of shape (batch_size, dof) containing joint solutions
                    - If no solutions: Empty torch.Tensor
        """
        target_pose = target_pose.to(self.device).float()
        joint_seed = joint_seed.to(self.device).float()

        # Extract translation and rotation parts
        pos = target_pose[:, :3, 3]
        rot = target_pose[:, :3, :3]

        tf = self.pk.Transform3d(
            pos=pos,
            rot=rot,
            device=self.device,
        )
        self.pik.initial_config = joint_seed

        result = self.pik.solve(tf)
        return result.converged_any, result.solutions[:, 0, :]

    def _qpos_map_to_limits(
        self, qpos: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Maps a batch of joint positions to fit within joint limits and computes the distance to the seed position.

        Args:
            qpos (torch.Tensor): Batch of candidate joint positions, shape (N, dof).
        Returns:
            tuple[torch.Tensor, torch.Tensor]: A tuple containing:
                - torch.Tensor: whether qpos exactly within joint limit, shape (N).
                - torch.Tensor: qpos that roughly mapped into joint limit, shape (N, dof).
        """
        two_pi = 2.0 * torch.pi
        k = torch.ceil((self.lower_qpos_limits - qpos) / two_pi)
        qpos_mapped = qpos + k * two_pi
        is_within_limits = (qpos_mapped >= self.lower_qpos_limits) & (
            qpos_mapped <= self.upper_qpos_limits
        )

        # if qpos_mapped is valid near zero, use it
        k_zero = torch.ceil(
            (-torch.pi - qpos) / two_pi
        )  # [-pi, pi] is the valid range near zero
        qpos_mapped_near_zero = qpos + k_zero * two_pi
        is_within_limits_near_zero = (
            qpos_mapped_near_zero >= self.lower_qpos_limits
        ) & (qpos_mapped_near_zero <= self.upper_qpos_limits)
        qpos_mapped[is_within_limits_near_zero] = qpos_mapped_near_zero[
            is_within_limits_near_zero
        ]

        return is_within_limits.all(dim=1), qpos_mapped

    def _wrap_candidates_to_reference(
        self, candidates: torch.Tensor, reference: torch.Tensor
    ) -> torch.Tensor:
        """Shift IK candidates by whole turns to the equivalent angles nearest a reference posture.

        Used when ``ik_wrap_to_seed`` is enabled (see :class:`PytorchSolverCfg`).

        Args:
            candidates: Candidate joint positions ``(..., dof)``.
            reference: Reference joint positions broadcastable to ``candidates``.

        Returns:
            Candidates with the same end-effector poses, shifted by whole turns per joint.
        """
        if not self._wrap_to_seed:
            return candidates
        lower = self.lower_qpos_limits.to(candidates.device, candidates.dtype)
        upper = self.upper_qpos_limits.to(candidates.device, candidates.dtype)
        turn = 2.0 * torch.pi
        reference = reference.to(candidates.device, candidates.dtype)
        shifted = candidates + torch.round((reference - candidates) / turn) * turn
        shifted = torch.where(shifted > upper, shifted - turn, shifted)
        shifted = torch.where(shifted < lower, shifted + turn, shifted)
        keep = ((upper - lower) > turn + 1e-6) & (shifted >= lower) & (shifted <= upper)
        keep = keep & torch.isfinite(shifted)
        return torch.where(keep, shifted, candidates)

    @ensure_pose_shape
    def get_ik(
        self,
        target_xpos: torch.Tensor,
        qpos_seed: torch.Tensor | None = None,
        num_samples: int | None = None,
        return_all_solutions: bool = False,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Computes the inverse kinematics for given target poses.

        This function generates random joint configurations within the specified limits,
        including the provided joint_seed, and attempts to find valid inverse kinematics solutions.
        It then identifies the joint positions that are closest to the joint_seed.
        With ``is_only_position_constraint=True``, only the TCP translation is
        constrained; target rotation does not affect the solve or acceptance.

        Args:
            target_xpos (torch.Tensor): Root-relative TCP poses of shape
                (batch_size, 4, 4) or (4, 4) for a single target.
            qpos_seed (torch.Tensor | None): Initial joint positions used as seed for IK solving.
                                            Can be:
                                            - 1D tensor of shape (dof,): Single seed for all target positions
                                            - 2D tensor of shape (batch_size, dof): Individual seed per position
                                            If None, defaults to the joint-range midpoint. Defaults to None.
            num_samples (int | None): The number of random samples to generate. Must be positive.
                                     Defaults to None.
            return_all_solutions (bool, optional): If True, returns all valid solutions found.
            **kwargs: Additional arguments for future extensions.

        Returns:
            A success tensor and selected joint positions. By default their
            shapes are ``(batch_size,)`` and ``(batch_size, 1, dof)``. With
            ``return_all_solutions=True``, per-candidate validity and positions
            have shapes ``(batch_size, num_samples)`` and
            ``(batch_size, num_samples, dof)``.
        """
        # Convert target_pose to tensor and ensure correct device and dtype
        target_xpos = torch.as_tensor(
            target_xpos, device=self.device, dtype=torch.float32
        )
        if num_samples is not None:
            self._num_samples = num_samples

        # Prepare qpos_seed
        if qpos_seed is None:
            qpos_seed = self.get_default_qpos_seed()
        else:
            qpos_seed = torch.as_tensor(qpos_seed, device=self.device)

        # Check qpos_seed dimensions
        n_batch = target_xpos.shape[0]
        if qpos_seed.shape == (n_batch, self.dof):
            qpos_seed = qpos_seed
        elif qpos_seed.shape == (self.dof,):
            qpos_seed = qpos_seed.unsqueeze(0).repeat(n_batch, 1)
        else:
            logger.log_error(
                f"Invalid qpos_seed shape {qpos_seed.shape} for batch_size {n_batch} and dof {self.dof}",
                ValueError,
            )
        # output qpos_seed shape: (batch_size, dof)

        # Full-pose goals can remove TCP using their specified orientation.
        # Position-only IK solves directly at the TCP, whose orientation is free.
        tcp_xpos = torch.as_tensor(
            self.tcp_xpos, device=self.device, dtype=torch.float32
        )
        tcp_xpos_inv = inv_transform(tcp_xpos)
        if not self._is_only_position_constraint:
            target_xpos = target_xpos @ tcp_xpos_inv

        # Get joint limits and ensure shape matches dof

        batch_size = target_xpos.shape[0]

        if self._seed_sampler is not None:
            # The database stores flange poses. For a position-only goal use
            # the caller seed's orientation to estimate the flange translation,
            # so the arbitrary target rotation cannot influence seed retrieval.
            seed_target = target_xpos
            if self._is_only_position_constraint:
                seed_target = self._compute_flange_fk(qpos_seed).clone()
                seed_target[:, :3, 3] = target_xpos[:, :3, 3] - (
                    seed_target[:, :3, :3] @ tcp_xpos[:3, 3]
                )
            sampler = self._seed_sampler
            sampler.num_samples = self._num_samples
            random_qpos_seeds = sampler.sample(
                qpos_seed,
                self.lower_qpos_limits,
                self.upper_qpos_limits,
                batch_size,
                target_xpos=seed_target,
            )
        else:
            sampler = QposSeedSampler(
                num_samples=self._num_samples, dof=self.dof, device=self.device
            )
            random_qpos_seeds = sampler.sample(
                qpos_seed,
                self.lower_qpos_limits,
                self.upper_qpos_limits,
                batch_size,
            )
        target_xpos_repeated = sampler.repeat_target_xpos(
            target_xpos, self._num_samples
        )

        # Compute IK solutions for all samples
        is_ik_success, ik_qpos = self._compute_inverse_kinematics(
            target_xpos_repeated, random_qpos_seeds
        )
        if is_ik_success.any().item() is False:
            logger.log_warning("No IK solutions found for any of the target poses.")
            failed_state = is_ik_success.reshape(batch_size, self._num_samples)
            failed_qpos = ik_qpos.reshape(batch_size, self._num_samples, self.dof)
            if return_all_solutions:
                return failed_state, failed_qpos
            return failed_state[:, 0], failed_qpos[:, 0]
        # map ik_qpos to within limits and check validity
        is_mask_valid, ik_qpos_mapped = self._qpos_map_to_limits(ik_qpos)
        is_success = torch.logical_and(is_ik_success, is_mask_valid)

        all_is_success = is_success.reshape(batch_size, self._num_samples)
        all_results = ik_qpos_mapped.reshape(batch_size, self._num_samples, self.dof)

        if return_all_solutions:
            return all_is_success, all_results

        if self._solution_selection == "manipulability":
            # Re-rank successful candidates by Yoshikawa manipulability via
            # the shared compute helper; the best-conditioned posture wins.
            flat_results = all_results.reshape(-1, self.dof)
            scores = yoshikawa_manipulability(self.get_jacobian(flat_results))
            scores = scores.reshape(batch_size, self._num_samples)
            scores[~all_is_success] = float("-inf")
            best_indices = torch.argmax(scores, dim=1)
            best_qpos = all_results[torch.arange(batch_size), best_indices]
            return all_is_success.any(dim=1), best_qpos[:, None, :]

        qpos_seed_repeat = qpos_seed.unsqueeze(1).repeat(1, self._num_samples, 1)
        all_results = self._wrap_candidates_to_reference(all_results, qpos_seed_repeat)
        weighed_diff = self.ik_nearest_weight * (all_results - qpos_seed_repeat)
        qpos_seed_dis = torch.norm(weighed_diff, dim=2)
        # Tricky: mask out invalid solutions by setting distance to inf, so they won't be selected as closest
        qpos_seed_dis[~all_is_success] = float("inf")
        closest_indices = torch.argmin(qpos_seed_dis, dim=1)
        closest_qpos = all_results[torch.arange(batch_size), closest_indices]
        return all_is_success.any(dim=1), closest_qpos[:, None, :]

    @property
    def supports_continuous_batch_ik(self) -> bool:
        """Return whether batched candidates support continuous path selection."""
        return True

    def _select_continuous_ik_path(
        self,
        candidate_qpos: torch.Tensor,
        candidate_valid: torch.Tensor,
        qpos_seed: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Select each IK sample nearest to the preceding selected posture."""
        if candidate_qpos.ndim != 4:
            raise ValueError("candidate_qpos must have shape (B, N, K, DOF).")
        batch_size, sample_count, candidate_count, dof = candidate_qpos.shape
        if dof != self.dof:
            raise ValueError(f"candidate_qpos must have {self.dof} joints, got {dof}.")
        if candidate_valid.shape != (batch_size, sample_count, candidate_count):
            raise ValueError(
                "candidate_valid must match the first three candidate_qpos "
                "dimensions."
            )
        if qpos_seed.shape != (batch_size, dof):
            raise ValueError(f"qpos_seed must have shape ({batch_size}, {dof}).")

        candidates = candidate_qpos.to(device=self.device, dtype=torch.float32)
        valid_candidates = candidate_valid.to(device=self.device, dtype=torch.bool)
        previous = qpos_seed.to(device=self.device, dtype=torch.float32)
        weights = self.ik_nearest_weight.to(
            device=self.device, dtype=torch.float32
        ).view(1, 1, dof)
        batch_indices = torch.arange(batch_size, device=self.device)
        path_valid: list[torch.Tensor] = []
        path_qpos: list[torch.Tensor] = []

        for sample_index in range(sample_count):
            sample_candidates = self._wrap_candidates_to_reference(
                candidates[:, sample_index], previous[:, None]
            )
            sample_valid = valid_candidates[:, sample_index] & torch.isfinite(
                sample_candidates
            ).all(dim=-1)
            weighted_delta = (sample_candidates - previous[:, None]) * weights
            distances = torch.linalg.vector_norm(weighted_delta, dim=-1)
            distances = distances.masked_fill(~sample_valid, float("inf"))
            best_indices = torch.argmin(distances, dim=1)
            has_solution = sample_valid.any(dim=1)
            selected = sample_candidates[batch_indices, best_indices]
            selected = torch.where(has_solution[:, None], selected, previous)
            path_valid.append(has_solution)
            path_qpos.append(selected)
            previous = selected

        return torch.stack(path_valid, dim=1), torch.stack(path_qpos, dim=1)

    def get_all_fk(self, qpos: torch.tensor) -> torch.tensor:
        r"""Get the forward kinematics for all links from root to end link.

        Args:
            qpos (torch.Tensor): The joint positions.

        Returns:
            list: A list of 4x4 homogeneous transformation matrices representing the poses of all links from root to end link.
        """
        qpos = torch.as_tensor(qpos)
        qpos = qpos.to(self.device)

        ret = self.pk_serial_chain.forward_kinematics(qpos, end_only=False)
        link_names = list(ret.keys())

        if self.root_link_name is not None:
            try:
                start_index = link_names.index(self.root_link_name)
            except ValueError:
                raise KeyError(
                    f"Root link name '{self.root_link_name}' not found in the kinematic chain"
                )
        else:
            start_index = 0

        if self.end_link_name is not None:
            try:
                end_index = link_names.index(self.end_link_name) + 1
            except ValueError:
                raise KeyError(
                    f"End link name '{self.end_link_name}' not found in the kinematic chain"
                )
        else:
            end_index = len(link_names)

        poses = []
        for link_name in link_names[start_index:end_index]:
            xpos = ret[link_name]
            if not hasattr(xpos, "get_matrix"):
                raise AttributeError(
                    f"The result for link '{link_name}' must have 'get_matrix' attributes."
                )
            xpos_t = torch.eye(4, device=xpos.get_matrix().device)
            m = xpos.get_matrix()
            xpos_t[:3, 3] = m[:, :3, 3]
            xpos_t[:3, :3] = m[:, :3, :3]
            poses.append(xpos_t)

        return poses
