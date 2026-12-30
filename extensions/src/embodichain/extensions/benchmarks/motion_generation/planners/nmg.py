# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Unified NMG Offline Planning and Online Reactive benchmark adapters."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import time
from typing import Any

import torch

from embodichain.compute.trajectory.toppra import (
    retime_joint_paths,
    retime_joint_paths_at_arrivals,
)
from embodichain.extensions.models.policy.nmg import (
    ModelBundle as EcModelBundle,
    NeuralMotionGenerator as EcNeuralMotionGenerator,
    TaskConfig as EcTaskConfig,
)
from embodichain.extensions.models.policy.nmg.pretrained import (
    PRETRAINED_BUNDLES,
    get_cached_bundle_path,
)

from ..config import default_steps_per_goal_for_robot
from ..contracts import (
    MotionCase,
    MotionLimitSpec,
    OfflinePlanOutput,
    OnlineStepCommand,
    OnlineTarget,
)
from .base import OfflinePlanner, OnlineController

__all__ = [
    "NmgOfflinePlanner",
    "NmgOnlineController",
]


def _check_nmg_availability(params: dict[str, Any]) -> tuple[bool, str | None]:
    bundle_path = params.get("bundle_path")
    pretrained = params.get("pretrained")
    if not bundle_path and not pretrained:
        return (
            False,
            "No pretrained NMG bundle or --bundle-path configured for this robot.",
        )
    if pretrained and not bundle_path and str(pretrained) not in PRETRAINED_BUNDLES:
        return (
            False,
            f"Robot {pretrained!r} has no published entry in PRETRAINED_BUNDLES.",
        )
    fmt = params.get("format")
    use_compile = bool(params.get("compile", False))
    if fmt in (None, "onnx") and not use_compile and not bundle_path:
        if importlib.util.find_spec("onnxruntime") is None:
            return False, "onnxruntime is not installed."
    return True, None


def _needs_nmg_research_runtime(params: dict[str, Any]) -> bool:
    """Use NMG's research runtime when format='weights' or external self-shield is needed."""
    if params.get("format") == "weights":
        return True
    if bool(params.get("use_research_runtime", False)):
        return True
    bundle_path = params.get("bundle_path")
    if bundle_path and importlib.util.find_spec("nmg") is not None:
        if bool(params.get("compile", False)) and params.get("format") is None:
            b_dir = Path(str(bundle_path))
            if (b_dir / "policy.pt").is_file() or (b_dir / "weights.pt").is_file():
                return True
        from nmg.integrations.embodichain.planner import (
            provider_requires_research_adapter,
        )

        probe: dict[str, Any] = {"bundle_path": str(bundle_path)}
        if params.get("format") is not None:
            probe["format"] = params["format"]
        return provider_requires_research_adapter(probe)
    return False


def _resolve_compiled_format_and_flag(
    params: dict[str, Any], *, use_compile: bool, is_research: bool
) -> tuple[str | None, bool]:
    """Select a compilable format ('weights'/'pt2') when compile=True, or fall back cleanly if single-format ONNX."""
    fmt = params.get("format")
    if not use_compile:
        return fmt, False
    if fmt == "onnx":
        raise ValueError("torch.compile requires format='pt2' or 'weights', not 'onnx'")
    bundle_path = params.get("bundle_path")
    pretrained = params.get("pretrained")
    local_only = bool(params.get("local_files_only", False))

    if bundle_path:
        b_root = Path(str(bundle_path))
        if is_research:
            from nmg.deployment import ModelBundle as NmgModelBundle

            loaded = NmgModelBundle.load(b_root)
            candidates = (fmt,) if fmt is not None else ("weights", "pt2")
            for cand in candidates:
                if (
                    cand in loaded.artifacts
                    and (loaded.root / loaded.artifacts[cand].file).is_file()
                ):
                    return cand, True
            if fmt is None and "onnx" in loaded.artifacts:
                return "onnx", False
        else:
            ec_loaded = EcModelBundle.load(b_root)
            if (
                "pt2" in ec_loaded.artifacts
                and (ec_loaded.root / ec_loaded.artifacts["pt2"][0]).is_file()
            ):
                return "pt2", True
            if fmt is None and "onnx" in ec_loaded.artifacts:
                return "onnx", False
    elif pretrained:
        name = str(pretrained)
        if local_only and get_cached_bundle_path(name, format="pt2") is None:
            if fmt is None and get_cached_bundle_path(name, format="onnx") is not None:
                return "onnx", False
        return (fmt or "pt2"), True

    return fmt, True


def _warmup_compiled_model(
    model: Any,
    *,
    dof: int,
    device: torch.device,
    sample_dt: float | None,
) -> None:
    """Pre-warm TorchInductor kernels during build() so compile latency never pollutes trial metrics."""
    b_range = getattr(
        getattr(model, "bundle", None), "batch_size_range", None
    ) or getattr(model, "batch_size_range", None)
    b_low = int(b_range[0]) if b_range is not None and b_range[0] is not None else 1
    b_high = int(b_range[1]) if b_range is not None and b_range[1] is not None else 64
    warm_batches = sorted({min(max(b, b_low), b_high) for b in (4, 16)})
    with torch.no_grad():
        for b_warm in warm_batches:
            q = torch.zeros((b_warm, dof), dtype=torch.float32, device=device)
            quat = (
                torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float32, device=device)
                .expand(b_warm, 4)
                .clone()
            )
            st = model.init_state(q)
            obs = {
                "joint_position": q,
                "joint_velocity": torch.zeros_like(q),
                "tcp_position": torch.zeros(
                    (b_warm, 3), dtype=torch.float32, device=device
                ),
                "tcp_quaternion": quat,
            }
            # step() pads the active pose to the model's window capacity.
            tgt = {
                "target_position": obs["tcp_position"],
                "target_quaternion": quat,
                "stop_required": True,
            }
            _ = model.step(obs, tgt, st, sample_dt=sample_dt)
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _extract_model_control_dt_s(model: Any) -> float | None:
    ctrl = getattr(model, "control", None)
    if ctrl is not None and hasattr(ctrl, "control_dt_s"):
        return float(ctrl.control_dt_s)
    bundle = getattr(model, "bundle", None)
    if bundle is not None and hasattr(bundle, "control_dt_s"):
        return float(bundle.control_dt_s)
    return None


def _extract_model_backend_format(model: Any, fallback_fmt: str | None) -> str:
    executor = getattr(model, "executor", None)
    caps = getattr(executor, "capabilities", None)
    if caps is not None and getattr(caps, "backend", None):
        return str(caps.backend)
    inner = getattr(model, "_executor", None)
    if isinstance(inner, torch.nn.Module):
        return "weights"
    inner_caps = getattr(inner, "capabilities", None)
    if inner_caps is not None and getattr(inner_caps, "backend", None):
        return str(inner_caps.backend)
    return str(fallback_fmt or "onnx")


def _load_nmg_runtime(
    params: dict[str, Any],
    *,
    device: torch.device,
    dof: int,
    expected_control_dt_s: float | None = None,
    use_compile: bool = False,
    sample_dt: float | None = None,
    steps_per_goal: int = 75,
    goal_capacity: int = 32,
    tolerances: Any = None,
) -> tuple[Any, bool, dict[str, Any]]:
    """Instantiate ``(NeuralMotionGenerator, is_research_runtime, runtime_info)`` cleanly in-process."""
    bundle_path = params.get("bundle_path")
    pretrained = params.get("pretrained")
    local_only = bool(params.get("local_files_only", False))
    probe_params = {**params, "compile": use_compile}
    is_research = _needs_nmg_research_runtime(probe_params)
    fmt, do_compile = _resolve_compiled_format_and_flag(
        probe_params, use_compile=use_compile, is_research=is_research
    )

    tol_kwargs: dict[str, Any] = {}
    if tolerances is not None:
        tol_kwargs = {
            "position_tolerance_m": float(tolerances.position_m),
            "orientation_tolerance_rad": float(tolerances.orientation_rad),
            "joint_tolerance_rad": float(tolerances.joint_rad),
            "stop_velocity_tolerance_rad_s": float(tolerances.stop_velocity_rad_s),
            "pass_through_position_tolerance_m": float(
                tolerances.pass_through_position_m
            ),
            "pass_through_orientation_tolerance_rad": float(
                tolerances.pass_through_orientation_rad
            ),
            "pass_through_joint_tolerance_rad": float(
                tolerances.pass_through_joint_rad
            ),
        }

    if is_research:
        from nmg.configuration import TaskConfig as NmgTaskConfig
        from nmg.deployment import NeuralMotionGenerator as ResearchNMG

        task = NmgTaskConfig(
            goal_capacity=max(goal_capacity, 32),
            steps_per_goal=steps_per_goal,
            **tol_kwargs,
        )
        if bundle_path:
            model = ResearchNMG.from_bundle(
                Path(str(bundle_path)),
                format=fmt,  # type: ignore[arg-type]
                device=device,
                compile=do_compile,
                task_config=task,
            )
        else:
            model = ResearchNMG.from_pretrained(
                str(pretrained),
                format=fmt,  # type: ignore[arg-type]
                device=device,
                compile=do_compile,
                task_config=task,
                local_files_only=local_only,
            )
    else:
        ec_task = EcTaskConfig(
            goal_capacity=max(goal_capacity, 32),
            steps_per_goal=steps_per_goal,
            **tol_kwargs,
        )
        if bundle_path:
            model = EcNeuralMotionGenerator.from_bundle(
                Path(str(bundle_path)),
                format=fmt,
                device=device,
                compile=do_compile,
                task_config=ec_task,
            )
        else:
            model = EcNeuralMotionGenerator.from_pretrained(
                str(pretrained),
                format=fmt,
                device=device,
                compile=do_compile,
                task_config=ec_task,
                local_files_only=local_only,
            )

    model_dt_s = _extract_model_control_dt_s(model)
    if (
        expected_control_dt_s is not None
        and model_dt_s is not None
        and not math.isclose(
            model_dt_s, float(expected_control_dt_s), rel_tol=0.0, abs_tol=1e-6
        )
    ):
        if hasattr(model, "close"):
            model.close()
        raise ValueError(
            f"NMG model control_dt_s={model_dt_s:.6f}s does not match benchmark "
            f"robot control_dt_s={float(expected_control_dt_s):.6f}s"
        )

    if do_compile:
        _warmup_compiled_model(model, dof=dof, device=device, sample_dt=sample_dt)

    actual_fmt = _extract_model_backend_format(model, fmt)
    runtime_info: dict[str, Any] = {
        "resolved_format": actual_fmt,
        "compiled": bool(do_compile),
    }
    if use_compile and not do_compile:
        runtime_info["compile_fallback"] = True
    return model, is_research, runtime_info


def _goal_mask_for_case(case: MotionCase, device: torch.device) -> torch.Tensor:
    """Build ``(B, K, 3)`` boolean ``[position_req, orientation_req, joint_req]`` mask."""
    mask = torch.zeros(
        (case.batch_size, case.num_goals, 3), dtype=torch.bool, device=device
    )
    for k, mod in enumerate(case.goal_modalities):
        if mod in ("position", "pose"):
            mask[:, k, 0] = True
        if mod in ("orientation", "pose"):
            mask[:, k, 1] = True
        if mod == "joint":
            mask[:, k, 2] = True
    return mask


class NmgOfflinePlanner(OfflinePlanner):
    """Offline Planning branch: NMG rollout + arrival-preserving differentiable TOPPRA."""

    def __init__(self, spec: Any, context: Any) -> None:
        super().__init__(spec, context)
        self._model: Any = None
        self._is_research = False
        self.runtime_info: dict[str, Any] = {}

    def availability(self) -> tuple[bool, str | None]:
        return _check_nmg_availability(self.spec.params)

    def build(self) -> None:
        steps_per_goal = int(
            self.spec.params.get(
                "steps_per_goal",
                default_steps_per_goal_for_robot(self.context.robot.robot_id),
            )
        )
        use_compile = bool(
            self.spec.params.get("compile", False) or self.context.compile
        )
        self._model, self._is_research, self.runtime_info = _load_nmg_runtime(
            self.spec.params,
            device=self.context.device,
            dof=self.context.robot.dof,
            expected_control_dt_s=self.context.control_dt_s,
            use_compile=use_compile,
            sample_dt=None,
            steps_per_goal=steps_per_goal,
            tolerances=self.context.tolerances,
        )

    def plan(self, case: MotionCase) -> OfflinePlanOutput:
        if self._model is None:
            raise RuntimeError("NmgOfflinePlanner.build() must be called before plan()")
        dev = self.context.device
        kin = self.context.kinematics
        c = case.to(device=dev, dtype=torch.float32)

        default_retime = "none" if self.spec.adapter == "nmg_nominal" else "diff_toppra"
        retime_mode = str(self.spec.params.get("retime", default_retime))
        sample_dt = float(self.spec.params.get("sample_dt", 0.01))
        condition_limits = bool(
            self.spec.params.get("condition_rollout_on_limits", False)
        )

        v_lim = torch.tensor(c.limits.velocity_rad_s, dtype=torch.float32, device=dev)
        a_lim = torch.tensor(
            c.limits.acceleration_rad_s2, dtype=torch.float32, device=dev
        )
        roll_v = v_lim if condition_limits else None
        roll_a = a_lim if condition_limits else None

        goal_mask = _goal_mask_for_case(c, dev)
        goal_count = torch.full(
            (c.batch_size,), c.num_goals, dtype=torch.int64, device=dev
        )
        safe_goal_q = torch.nan_to_num(c.goal_qpos, nan=0.0)
        goal_stop_req = (
            torch.tensor(c.goal_stop_required, dtype=torch.bool, device=dev)
            .unsqueeze(0)
            .expand(c.batch_size, -1)
            .contiguous()
        )

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()

        # A fly-through can occur between control ticks. Detect it before
        # advancing the policy, even when the path is retimed afterwards.
        ctrl_dt = float(self.context.control_dt_s)
        rollout_dt = None
        if not all(c.goal_stop_required) and sample_dt < ctrl_dt:
            if sample_dt <= 0:
                raise ValueError("sample_dt must be positive")
            # A retiming bound need not divide the model period exactly.
            rollout_dt = ctrl_dt / math.ceil(ctrl_dt / sample_dt - 1e-9)
        ro = self._model.rollout(
            c.start_qpos,
            goal_position=c.goal_position,
            goal_quaternion=c.goal_quaternion,
            goal_joint_position=safe_goal_q,
            goal_mask=goal_mask,
            goal_count=goal_count,
            goal_stop_required=goal_stop_req,
            forward_kinematics=kin.forward_tcp_matrix,
            velocity_limit=roll_v,
            acceleration_limit=roll_a,
            sample_dt=rollout_dt,
            **({"retime": "none"} if self._is_research else {}),
        )
        raw_pos = ro.positions
        raw_len = ro.lengths
        raw_arr = ro.arrival_indices
        raw_ok = ro.success

        if retime_mode == "none":
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            wall_ms = (time.perf_counter() - t0) * 1e3
            b, t_max, _ = raw_pos.shape
            dt = torch.zeros((b, t_max), dtype=torch.float32, device=dev)
            step_cols = torch.arange(t_max, dtype=torch.int64, device=dev).unsqueeze(0)
            dt.masked_fill_(
                (step_cols >= 1) & (step_cols < raw_len.to(torch.int64).unsqueeze(1)),
                rollout_dt if rollout_dt is not None else ctrl_dt,
            )
            return OfflinePlanOutput(
                positions=raw_pos,
                time_deltas=dt,
                valid_steps=raw_len.to(torch.int64),
                reported_success=raw_ok.to(torch.bool),
                plan_wall_time_ms=wall_ms,
                timing_is_solved=False,
            )

        ok_indices = raw_ok.nonzero(as_tuple=False).squeeze(-1)
        if ok_indices.numel() == 0:
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            wall_ms = (time.perf_counter() - t0) * 1e3
            hold_pos = c.start_qpos.unsqueeze(1)
            hold_dt = torch.zeros((c.batch_size, 1), dtype=torch.float32, device=dev)
            hold_vel = torch.zeros_like(hold_pos)
            return OfflinePlanOutput(
                positions=hold_pos,
                velocities=hold_vel,
                time_deltas=hold_dt,
                valid_steps=torch.ones((c.batch_size,), dtype=torch.int64, device=dev),
                reported_success=torch.zeros(
                    (c.batch_size,), dtype=torch.bool, device=dev
                ),
                plan_wall_time_ms=wall_ms,
                timing_is_solved=True,
            )

        sub_pos = raw_pos.index_select(0, ok_indices)
        sub_len = raw_len.index_select(0, ok_indices).clamp_min(2)
        sub_arr = raw_arr.index_select(0, ok_indices)

        stop_cols = [k for k, req in enumerate(c.goal_stop_required) if req] or [
            c.num_goals - 1
        ]
        rest_visits = sub_arr[:, stop_cols]
        use_arrival_retime = bool((rest_visits >= 0).all().item())
        if use_arrival_retime and rest_visits.shape[1] > 1:
            use_arrival_retime = bool((rest_visits.diff(dim=1) > 0).all().item())

        if use_arrival_retime:
            q_rt, qd_rt, qdd_rt, dt_rt, top_ok, len_rt, _ = (
                retime_joint_paths_at_arrivals(
                    sub_pos,
                    v_lim,
                    a_lim,
                    rest_visits,
                    sample_dt=sample_dt,
                    path_lengths=sub_len,
                    output_dtype=torch.float32,
                )
            )
        else:
            q_rt, qd_rt, qdd_rt, dt_rt, top_ok, len_rt = retime_joint_paths(
                sub_pos,
                v_lim,
                a_lim,
                path_lengths=sub_len,
                sample_dt=sample_dt,
                output_dtype=torch.float32,
            )

        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        wall_ms = (time.perf_counter() - t0) * 1e3

        m_max = max(int(q_rt.shape[1]), 1)
        out_pos = c.start_qpos.unsqueeze(1).expand(c.batch_size, m_max, c.dof).clone()
        out_vel = torch.zeros_like(out_pos)
        out_acc = torch.zeros_like(out_pos)
        out_dt = torch.zeros((c.batch_size, m_max), dtype=torch.float32, device=dev)
        out_len = torch.ones((c.batch_size,), dtype=torch.int64, device=dev)
        out_ok = torch.zeros((c.batch_size,), dtype=torch.bool, device=dev)

        ok_rows = [int(v) for v in ok_indices.detach().cpu().tolist()]
        top_ok_list = [bool(v) for v in top_ok.detach().cpu().tolist()]
        len_rt_list = [int(v) for v in len_rt.detach().cpu().tolist()]
        for local_i, r in enumerate(ok_rows):
            ln = len_rt_list[local_i]
            if top_ok_list[local_i] and ln >= 1:
                out_pos[r, :ln] = q_rt[local_i, :ln]
                out_vel[r, :ln] = qd_rt[local_i, :ln]
                out_acc[r, :ln] = qdd_rt[local_i, :ln]
                out_dt[r, :ln] = dt_rt[local_i, :ln]
                out_len[r] = ln
                out_ok[r] = True

        return OfflinePlanOutput(
            positions=out_pos,
            velocities=out_vel,
            accelerations=out_acc,
            time_deltas=out_dt,
            valid_steps=out_len,
            reported_success=out_ok,
            plan_wall_time_ms=wall_ms,
            timing_is_solved=True,
        )

    def close(self) -> None:
        if self._model is not None and hasattr(self._model, "close"):
            self._model.close()
        self._model = None


class NmgOnlineController(OnlineController):
    """Online Reactive branch: closed-loop streaming ``NeuralMotionGenerator.step()``."""

    def __init__(self, spec: Any, context: Any) -> None:
        super().__init__(spec, context)
        self._model: Any = None
        self._is_research = False
        self.runtime_info: dict[str, Any] = {}
        self._cached_limits_key: tuple[tuple[float, ...], tuple[float, ...]] | None = (
            None
        )
        self._cached_v_lim: torch.Tensor | None = None
        self._cached_a_lim: torch.Tensor | None = None

    def availability(self) -> tuple[bool, str | None]:
        return _check_nmg_availability(self.spec.params)

    def build(self) -> None:
        steps_per_goal = int(
            self.spec.params.get(
                "steps_per_goal",
                default_steps_per_goal_for_robot(self.context.robot.robot_id),
            )
        )
        use_compile = bool(
            self.spec.params.get("compile", False) or self.context.compile
        )
        self._model, self._is_research, self.runtime_info = _load_nmg_runtime(
            self.spec.params,
            device=self.context.device,
            dof=self.context.robot.dof,
            expected_control_dt_s=self.context.control_dt_s,
            use_compile=use_compile,
            sample_dt=self.context.online_sample_dt_s,
            steps_per_goal=steps_per_goal,
            tolerances=self.context.tolerances,
        )

    def reset(self, case: MotionCase) -> Any:
        if self._model is None:
            raise RuntimeError(
                "NmgOnlineController.build() must be called before reset()"
            )
        dev = self.context.device
        self._cached_limits_key = (
            case.limits.velocity_rad_s,
            case.limits.acceleration_rad_s2,
        )
        self._cached_v_lim = torch.tensor(
            case.limits.velocity_rad_s, dtype=torch.float32, device=dev
        )
        self._cached_a_lim = torch.tensor(
            case.limits.acceleration_rad_s2, dtype=torch.float32, device=dev
        )
        return self._model.init_state(
            case.start_qpos.to(device=dev, dtype=torch.float32),
            case.start_qvel.to(device=dev, dtype=torch.float32),
        )

    def step(
        self,
        q: torch.Tensor,
        dq: torch.Tensor,
        tcp_pos: torch.Tensor,
        tcp_quat: torch.Tensor,
        target: OnlineTarget,
        limits: MotionLimitSpec,
        state: Any,
    ) -> tuple[OnlineStepCommand, Any]:
        dev = self.context.device
        obs = {
            "joint_position": q,
            "joint_velocity": dq,
            "tcp_position": tcp_pos,
            "tcp_quaternion": tcp_quat,
        }
        kin = self.context.kinematics
        pos_tol = float(self.context.tolerances.position_m)
        joint_tol = float(self.context.tolerances.joint_rad)
        safe_position = torch.nan_to_num(target.target_position, nan=0.0)
        pos_norm = torch.linalg.vector_norm(safe_position, dim=-1)
        cart_unreach = (
            target.valid
            & target.modality_position_required
            & (
                (~torch.isfinite(target.target_position).all(dim=-1))
                | (pos_norm > self.context.robot.reach_radius_bound_m + pos_tol + 1e-4)
            )
        )
        safe_q_tgt = torch.nan_to_num(target.target_qpos, nan=0.0)
        joint_unreach = (
            target.valid
            & target.modality_joint_required
            & (
                (~torch.isfinite(target.target_qpos))
                | (safe_q_tgt < kin.lower.unsqueeze(0) - joint_tol)
                | (safe_q_tgt > kin.upper.unsqueeze(0) + joint_tol)
            ).any(dim=-1)
        )
        pre_unreach = cart_unreach | joint_unreach

        w_cap = int(
            getattr(getattr(self._model, "bundle", None), "window_capacity", 0)
            or getattr(self._model, "window_capacity", 1)
        )
        cur_valid = target.valid & (~pre_unreach)
        # The benchmark exposes at most one future goal. Let the runtime
        # pad the remaining capacity exactly as it does for direct callers.
        tgt_map: dict[str, torch.Tensor] = {
            "target_position": safe_position,
            "target_quaternion": target.target_quaternion,
            "target_joint_position": safe_q_tgt,
            "position_required": target.modality_position_required,
            "orientation_required": target.modality_orientation_required,
            "joint_required": target.modality_joint_required,
            "stop_required": target.stop_required,
            "valid": cur_valid,
        }
        if (
            w_cap > 1
            and target.next_valid is not None
            and any(
                item is not None
                for item in (
                    target.next_target_position,
                    target.next_target_quaternion,
                    target.next_target_qpos,
                )
            )
        ):
            valid = torch.stack((cur_valid, target.next_valid & cur_valid), dim=1)
            tgt_map["valid"] = valid
            for key, future in (
                ("target_position", target.next_target_position),
                ("target_quaternion", target.next_target_quaternion),
                ("target_joint_position", target.next_target_qpos),
            ):
                if future is not None:
                    if key != "target_quaternion":
                        future = torch.nan_to_num(future, nan=0.0)
                    tgt_map[key] = torch.stack((tgt_map[key], future), dim=1)
            for key, future in (
                ("position_required", target.next_modality_position_required),
                ("orientation_required", target.next_modality_orientation_required),
                ("joint_required", target.next_modality_joint_required),
                ("stop_required", target.next_stop_required),
            ):
                flag = torch.zeros_like(cur_valid) if future is None else future
                tgt_map[key] = torch.stack((tgt_map[key], flag), dim=1) & valid
        l_key = (limits.velocity_rad_s, limits.acceleration_rad_s2)
        if (
            self._cached_limits_key == l_key
            and self._cached_v_lim is not None
            and self._cached_a_lim is not None
        ):
            v_lim = self._cached_v_lim
            a_lim = self._cached_a_lim
        else:
            v_lim = torch.tensor(limits.velocity_rad_s, dtype=torch.float32, device=dev)
            a_lim = torch.tensor(
                limits.acceleration_rad_s2, dtype=torch.float32, device=dev
            )

        cmd, next_state = self._model.step(
            obs,
            tgt_map,
            state,
            velocity_limit=v_lim,
            acceleration_limit=a_lim,
            sample_dt=self.context.online_sample_dt_s,
        )
        pos_out = (
            cmd.joint_position_samples
            if cmd.joint_position_samples is not None
            else cmd.joint_target
        )
        vel_out = (
            cmd.joint_velocity_samples
            if cmd.joint_velocity_samples is not None
            else cmd.joint_velocity_target
        )
        cmd_unreach = getattr(cmd, "unreachable", None)
        unreachable = (
            pre_unreach | cmd_unreach.to(device=dev, dtype=torch.bool)
            if cmd_unreach is not None
            else pre_unreach
        )
        feasible = getattr(cmd, "kinodynamically_feasible", None)
        return (
            OnlineStepCommand(
                position=pos_out,
                velocity=vel_out,
                kinodynamically_feasible=feasible,
                unreachable=unreachable,
            ),
            next_state,
        )

    def close(self) -> None:
        if self._model is not None and hasattr(self._model, "close"):
            self._model.close()
        self._model = None
