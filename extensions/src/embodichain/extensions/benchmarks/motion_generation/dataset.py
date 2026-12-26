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

"""Deterministic Tier-1 static dataset generator and .safetensors corpus I/O."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from typing import Any

from safetensors.torch import load_file, save_file
import torch

from .collision import evaluate_config_clearances
from .config import SuiteSpec, TrackSpec, parse_scene_spec, stable_config_sha256
from .contracts import (
    GoalModality,
    MotionCase,
    MotionLimitSpec,
    SceneSpec,
    ToleranceSpec,
)
from .robots import BenchmarkRobot, BenchmarkRobotKinematics, resolve_benchmark_robot

__all__ = [
    "ensure_suite_corpus",
    "generate_suite_cases",
    "load_corpus",
    "save_corpus",
]

_CLEARANCE_MARGIN_M = 0.01  # 10 mm clearance margin for sampled starts and witnesses


def _derived_seed(base_seed: int, *parts: object) -> int:
    tag = ":".join([str(base_seed), *(str(p) for p in parts)]).encode("utf-8")
    digest = hashlib.sha256(tag).digest()
    return int.from_bytes(digest[:8], "little") & 0x7FFF_FFFF_FFFF_FFFF


def _sample_collision_free_qpos(
    kin: BenchmarkRobotKinematics,
    count: int,
    gen: torch.Generator,
    *,
    stratum: str = "interior",
    scene: SceneSpec | None = None,
    min_clearance_m: float = _CLEARANCE_MARGIN_M,
) -> torch.Tensor:
    """Sample ``(count, D)`` joint configurations certified free of self & scene collision."""
    dof = kin.robot.dof
    low = kin.lower.cpu()
    high = kin.upper.cpu()
    span = high - low

    accepted: list[torch.Tensor] = []
    collected = 0
    chunk = max(64, count * 8)

    for attempt in range(64):
        u = torch.rand((chunk, dof), generator=gen, dtype=torch.float32)
        if stratum == "near_limit":
            # middle 80% on peer joints, 1%..4% from either limit on one chosen joint
            q = low + (0.10 + 0.80 * u) * span
            j_choice = torch.randint(0, dof, (chunk,), generator=gen)
            side = torch.randint(0, 2, (chunk,), generator=gen)
            margin_frac = 0.01 + 0.03 * torch.rand((chunk,), generator=gen)
            for idx in range(chunk):
                j = int(j_choice[idx].item())
                frac = float(margin_frac[idx].item())
                if int(side[idx].item()) == 0:
                    q[idx, j] = low[j] + frac * span[j]
                else:
                    q[idx, j] = high[j] - frac * span[j]
        else:
            # interior middle 84% (8% margin on each side)
            q = low + (0.08 + 0.84 * u) * span

        self_c, env_c = evaluate_config_clearances(kin, q, scene=scene)
        ok = self_c >= min_clearance_m
        if env_c is not None:
            ok &= env_c >= min_clearance_m
        if bool(ok.any().item()):
            good = q[ok]
            accepted.append(good)
            collected += good.shape[0]
            if collected >= count:
                return torch.cat(accepted, dim=0)[:count].contiguous()

    raise RuntimeError(
        f"Could not sample {count} collision-free configurations for {kin.robot.robot_id} "
        f"(stratum={stratum!r}, collected={collected})"
    )


def _sample_short_approach_waypoints(
    kin: BenchmarkRobotKinematics,
    batch_size: int,
    num_goals: int,
    gen: torch.Generator,
    *,
    scene: SceneSpec | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample collision-free short fine-motion sequences (absorbs pick/place approach geometry)."""
    dof = kin.robot.dof
    low = kin.lower.cpu()
    high = kin.upper.cpu()
    anchor = _sample_collision_free_qpos(
        kin, batch_size, gen, stratum="interior", scene=scene
    )
    waypoints_q = [anchor]
    cur = anchor
    for _ in range(num_goals - 1):
        # Small bounded joint perturbation (~0.10..0.25 rad) checked for clearance
        best_next = cur.clone()
        found = torch.zeros((batch_size,), dtype=torch.bool)
        for _ in range(32):
            delta = (torch.rand((batch_size, dof), generator=gen) - 0.5) * 0.36
            cand = (cur + delta).clamp(
                low + 0.03 * (high - low), high - 0.03 * (high - low)
            )
            sc, ec = evaluate_config_clearances(kin, cand, scene=scene)
            ok = sc >= _CLEARANCE_MARGIN_M
            if ec is not None:
                ok &= ec >= _CLEARANCE_MARGIN_M
            take = (~found) & ok
            if bool(take.any().item()):
                best_next = torch.where(take.unsqueeze(-1), cand, best_next)
                found |= take
            if bool(found.all().item()):
                break
        waypoints_q.append(best_next)
        cur = best_next

    goal_q = torch.stack(waypoints_q, dim=1)  # (B, K, D)
    fk = kin.forward(goal_q)
    return goal_q, fk.tcp_position.contiguous(), fk.tcp_quaternion.contiguous()


def _segment_sweep_clear(
    kin: BenchmarkRobotKinematics,
    q_from: torch.Tensor,  # (N, D)
    q_to: torch.Tensor,  # (N, D)
    *,
    scene: SceneSpec | None,
    num_probes: int = 12,
    min_path_clearance_m: float = 0.005,
) -> torch.Tensor:
    """Verify connected C-space witness segment ``q_from -> q_to`` is collision-free."""
    n, dof = q_from.shape
    alphas = torch.linspace(
        0.0, 1.0, num_probes, dtype=torch.float32, device=q_from.device
    ).view(1, num_probes, 1)
    sweep = (q_from.unsqueeze(1) + alphas * (q_to - q_from).unsqueeze(1)).reshape(
        -1, dof
    )
    sc, ec = evaluate_config_clearances(kin, sweep, scene=scene)
    ok = sc.reshape(n, num_probes).amin(dim=-1) >= min_path_clearance_m
    if ec is not None:
        ok &= ec.reshape(n, num_probes).amin(dim=-1) >= min_path_clearance_m
    return ok


def _sample_connected_next_qpos(
    kin: BenchmarkRobotKinematics,
    prev_q: torch.Tensor,  # (B, D)
    gen: torch.Generator,
    *,
    max_step_rad: float | None = None,
    scene: SceneSpec | None = None,
) -> torch.Tensor:
    """Sample collision-free target configurations connected to ``prev_q`` in C-space."""
    b, dof = prev_q.shape
    low = kin.lower.cpu()
    high = kin.upper.cpu()
    span = high - low
    chosen = prev_q.clone()
    found = torch.zeros((b,), dtype=torch.bool)

    for _ in range(64):
        need_idx = (~found).nonzero(as_tuple=False).squeeze(-1)
        if need_idx.numel() == 0:
            break
        m = int(need_idx.numel())
        anchor = prev_q.index_select(0, need_idx)
        if max_step_rad is not None:
            delta = (torch.rand((m, dof), generator=gen) - 0.5) * (2.0 * max_step_rad)
            cand = (anchor + delta).clamp(low + 0.04 * span, high - 0.04 * span)
        else:
            cand = _sample_collision_free_qpos(
                kin, m, gen, stratum="interior", scene=scene
            )
            # For multi-revolution joints (span > 2*pi, e.g. UR5 [-2pi, 2pi]), keep
            # witness displacement within pi rad of anchor so witness stays in the
            # same topological C-space component!
            wide = span > (2.0 * 3.14159265 + 0.1)
            if bool(wide.any().item()):
                diff = (cand - anchor).clamp(-2.6, 2.6)
                cand_bounded = (anchor + diff).clamp(
                    low + 0.05 * span, high - 0.05 * span
                )
                cand = torch.where(wide.unsqueeze(0), cand_bounded, cand)

        ok = _segment_sweep_clear(kin, anchor, cand, scene=scene)
        if bool(ok.any().item()):
            good_rows = need_idx[ok]
            chosen.index_copy_(0, good_rows, cand[ok])
            found.index_fill_(0, good_rows, True)

    if not bool(found.all().item()):
        # Fallback: short local collision-free perturbation from prev_q
        need_idx = (~found).nonzero(as_tuple=False).squeeze(-1)
        for _ in range(32):
            if need_idx.numel() == 0:
                break
            m = int(need_idx.numel())
            anchor = prev_q.index_select(0, need_idx)
            delta = (torch.rand((m, dof), generator=gen) - 0.5) * 0.5
            cand = (anchor + delta).clamp(low + 0.04 * span, high - 0.04 * span)
            ok = _segment_sweep_clear(kin, anchor, cand, scene=scene)
            if bool(ok.any().item()):
                chosen.index_copy_(0, need_idx[ok], cand[ok])
                found.index_fill_(0, need_idx[ok], True)
                need_idx = (~found).nonzero(as_tuple=False).squeeze(-1)

    return chosen


def _sample_goal_bundle(
    kin: BenchmarkRobotKinematics,
    start_q: torch.Tensor,
    num_goals: int,
    gen: torch.Generator,
    *,
    stratum: str,
    scene: SceneSpec | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    step_cap = 0.22 if (stratum == "short_approach" and num_goals >= 2) else None
    waypoints: list[torch.Tensor] = []
    cur = start_q
    for _ in range(num_goals):
        nxt = _sample_connected_next_qpos(
            kin, cur, gen, max_step_rad=step_cap, scene=scene
        )
        waypoints.append(nxt)
        cur = nxt
    goal_q = torch.stack(waypoints, dim=1)  # (B, K, D)
    fk = kin.forward(goal_q)
    return goal_q, fk.tcp_position.contiguous(), fk.tcp_quaternion.contiguous()


def _generate_track_cases(
    suite: SuiteSpec,
    track: TrackSpec,
    robot: BenchmarkRobot,
    kin: BenchmarkRobotKinematics,
    nominal_limits: MotionLimitSpec,
) -> list[MotionCase]:
    cases: list[MotionCase] = []
    b = track.batch_size
    dof = robot.dof

    if track.kind in ("reaching", "multi_waypoint"):
        for k in track.goal_counts:
            for modality in track.modalities:
                for stratum in track.strata:
                    for b_idx in range(track.batches_per_stratum):
                        seed = _derived_seed(
                            suite.seed, track.id, k, modality, stratum, b_idx
                        )
                        gen = torch.Generator(device="cpu").manual_seed(seed)
                        start_stratum = (
                            "near_limit" if stratum == "near_limit" else "interior"
                        )
                        start_q = _sample_collision_free_qpos(
                            kin, b, gen, stratum=start_stratum, scene=track.scene
                        )
                        goal_q, goal_p, goal_quat = _sample_goal_bundle(
                            kin, start_q, k, gen, stratum=stratum, scene=track.scene
                        )
                        stop_flags = (
                            (True,) * k
                            if (track.stop_at_waypoints or k == 1)
                            else (*((False,) * (k - 1)), True)
                        )
                        cid = f"{track.id}:{modality}:k{k}:{stratum}:b{b_idx}"
                        cases.append(
                            MotionCase(
                                case_id=cid,
                                robot_id=robot.robot_id,
                                track=track.id,
                                stratum=stratum,
                                seed=seed,
                                batch_size=b,
                                num_goals=k,
                                start_qpos=start_q,
                                start_qvel=torch.zeros_like(start_q),
                                goal_modalities=(modality,) * k,
                                goal_qpos=goal_q,
                                goal_position=goal_p,
                                goal_quaternion=goal_quat,
                                goal_stop_required=stop_flags,
                                reachable=torch.ones((b,), dtype=torch.bool),
                                limits=nominal_limits,
                                tolerances=suite.tolerances,
                                scene=track.scene,
                            )
                        )
        return cases

    if track.kind == "tight_limits":
        # Paired evaluation: reuse identical (start_q, goals) across every limit budget!
        for k in track.goal_counts:
            for modality in track.modalities:
                for b_idx in range(track.batches_per_stratum):
                    seed = _derived_seed(suite.seed, track.id, k, modality, b_idx)
                    gen = torch.Generator(device="cpu").manual_seed(seed)
                    start_q = _sample_collision_free_qpos(
                        kin, b, gen, stratum="interior", scene=track.scene
                    )
                    goal_q, goal_p, goal_quat = _sample_goal_bundle(
                        kin, start_q, k, gen, stratum="interior", scene=track.scene
                    )
                    stop_flags = (*((False,) * (k - 1)), True)
                    limit_variants: list[MotionLimitSpec] = [
                        nominal_limits.scaled(
                            scale,
                            tag=(
                                "nominal"
                                if abs(scale - 1.0) < 1e-9
                                else f"tight_{scale:g}x"
                            ),
                        )
                        for scale in track.limit_scales
                    ]
                    if track.include_single_joint_tight:
                        bottleneck_j = b_idx % dof
                        limit_variants.append(
                            nominal_limits.scaled(
                                min(track.limit_scales),
                                tag=f"single_joint_j{bottleneck_j}_{min(track.limit_scales):g}x",
                                joint_index=bottleneck_j,
                            )
                        )
                    for lim in limit_variants:
                        cid = f"{track.id}:{modality}:k{k}:{lim.scale_tag}:b{b_idx}"
                        cases.append(
                            MotionCase(
                                case_id=cid,
                                robot_id=robot.robot_id,
                                track=track.id,
                                stratum=lim.scale_tag,
                                seed=seed,
                                batch_size=b,
                                num_goals=k,
                                start_qpos=start_q.clone(),
                                start_qvel=torch.zeros_like(start_q),
                                goal_modalities=(modality,) * k,
                                goal_qpos=goal_q.clone(),
                                goal_position=goal_p.clone(),
                                goal_quaternion=goal_quat.clone(),
                                goal_stop_required=stop_flags,
                                reachable=torch.ones((b,), dtype=torch.bool),
                                limits=lim,
                                tolerances=suite.tolerances,
                                scene=track.scene,
                            )
                        )
        return cases

    if track.kind == "hold_stability":
        hold_s = track.hold_duration_s if track.hold_duration_s > 0.0 else 2.0
        for modality in track.modalities:
            for stratum in track.strata:
                for b_idx in range(track.batches_per_stratum):
                    seed = _derived_seed(suite.seed, track.id, modality, stratum, b_idx)
                    gen = torch.Generator(device="cpu").manual_seed(seed)
                    start_q = _sample_collision_free_qpos(
                        kin, b, gen, stratum="interior", scene=track.scene
                    )
                    if stratum == "start_at_goal":
                        goal_q = start_q.unsqueeze(1).clone()
                        fk = kin.forward(goal_q)
                        goal_p = fk.tcp_position.contiguous()
                        goal_quat = fk.tcp_quaternion.contiguous()
                    else:
                        goal_q, goal_p, goal_quat = _sample_goal_bundle(
                            kin, start_q, 1, gen, stratum="interior", scene=track.scene
                        )
                    cid = f"{track.id}:{modality}:{stratum}:b{b_idx}"
                    cases.append(
                        MotionCase(
                            case_id=cid,
                            robot_id=robot.robot_id,
                            track=track.id,
                            stratum=stratum,
                            seed=seed,
                            batch_size=b,
                            num_goals=1,
                            start_qpos=start_q,
                            start_qvel=torch.zeros_like(start_q),
                            goal_modalities=(modality,),
                            goal_qpos=goal_q,
                            goal_position=goal_p,
                            goal_quaternion=goal_quat,
                            goal_stop_required=(True,),
                            reachable=torch.ones((b,), dtype=torch.bool),
                            limits=nominal_limits,
                            tolerances=suite.tolerances,
                            hold_duration_s=hold_s,
                            scene=track.scene,
                        )
                    )
        return cases

    if track.kind == "dynamic_switch":
        sw_step = track.switch_step if track.switch_step is not None else 8
        for modality in track.modalities:
            for b_idx in range(track.batches_per_stratum):
                seed = _derived_seed(suite.seed, track.id, modality, b_idx)
                gen = torch.Generator(device="cpu").manual_seed(seed)
                start_q = _sample_collision_free_qpos(
                    kin, b, gen, stratum="interior", scene=track.scene
                )
                goal_q, goal_p, goal_quat = _sample_goal_bundle(
                    kin, start_q, 2, gen, stratum="interior", scene=track.scene
                )
                cid = f"{track.id}:{modality}:sw{sw_step}:b{b_idx}"
                cases.append(
                    MotionCase(
                        case_id=cid,
                        robot_id=robot.robot_id,
                        track=track.id,
                        stratum=f"switch_step_{sw_step}",
                        seed=seed,
                        batch_size=b,
                        num_goals=2,
                        start_qpos=start_q,
                        start_qvel=torch.zeros_like(start_q),
                        goal_modalities=(modality, modality),
                        goal_qpos=goal_q,
                        goal_position=goal_p,
                        goal_quaternion=goal_quat,
                        goal_stop_required=(False, True),
                        reachable=torch.ones((b,), dtype=torch.bool),
                        limits=nominal_limits,
                        tolerances=suite.tolerances,
                        switch_step=sw_step,
                        scene=track.scene,
                    )
                )
        return cases

    if track.kind == "unreachable":
        # Geometrically certified out-of-envelope Cartesian positions
        for modality in track.modalities:
            if modality == "joint":
                continue
            for b_idx in range(track.batches_per_stratum):
                seed = _derived_seed(suite.seed, track.id, modality, b_idx)
                gen = torch.Generator(device="cpu").manual_seed(seed)
                start_q = _sample_collision_free_qpos(
                    kin, b, gen, stratum="interior", scene=track.scene
                )
                fk_start = kin.forward(start_q)
                # Random unit 3D directions scaled strictly beyond triangle-inequality reach bound
                dirs = torch.randn((b, 3), generator=gen, dtype=torch.float32)
                dirs[:, 2] = dirs[:, 2].abs() + 0.25  # keep above base horizon
                dirs = dirs / dirs.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                out_radius = robot.reach_radius_bound_m + 0.30
                goal_p = (dirs * out_radius).unsqueeze(1)
                goal_quat = fk_start.tcp_quaternion.unsqueeze(1).clone()
                goal_q = torch.full((b, 1, dof), float("nan"), dtype=torch.float32)
                use_mod: GoalModality = (
                    "pose" if modality == "orientation" else modality
                )
                cid = f"{track.id}:{use_mod}:out_of_reach:b{b_idx}"
                cases.append(
                    MotionCase(
                        case_id=cid,
                        robot_id=robot.robot_id,
                        track=track.id,
                        stratum="out_of_reach",
                        seed=seed,
                        batch_size=b,
                        num_goals=1,
                        start_qpos=start_q,
                        start_qvel=torch.zeros_like(start_q),
                        goal_modalities=(use_mod,),
                        goal_qpos=goal_q,
                        goal_position=goal_p,
                        goal_quaternion=goal_quat,
                        goal_stop_required=(True,),
                        reachable=torch.zeros((b,), dtype=torch.bool),
                        limits=nominal_limits,
                        tolerances=suite.tolerances,
                        scene=track.scene,
                    )
                )
        return cases

    raise ValueError(f"Unsupported track kind: {track.kind!r}")


def generate_suite_cases(suite: SuiteSpec) -> list[MotionCase]:
    """Deterministically generate all static ``MotionCase`` batches for ``suite``."""
    robot = resolve_benchmark_robot(suite.robot_id)
    kin = robot.kinematics(device="cpu", dtype=torch.float32)
    nominal_limits = MotionLimitSpec(
        velocity_rad_s=robot.velocity_limit_rad_s,
        acceleration_rad_s2=robot.acceleration_limit_rad_s2,
        scale_tag="nominal",
    )
    all_cases: list[MotionCase] = []
    for track in suite.tracks:
        all_cases.extend(
            _generate_track_cases(suite, track, robot, kin, nominal_limits)
        )
    return all_cases


def _sha256_bytes(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def save_corpus(
    cases: Sequence[MotionCase],
    directory: Path,
    *,
    suite: SuiteSpec,
) -> dict[str, Any]:
    """Persist ``cases`` as an immutable ``cases.safetensors`` + ``manifest.json`` pair."""
    directory.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, torch.Tensor] = {}
    records: list[dict[str, Any]] = []

    for idx, case in enumerate(cases):
        prefix = f"c{idx:05d}"
        tensors[f"{prefix}.start_qpos"] = case.start_qpos.detach().cpu().contiguous()
        tensors[f"{prefix}.start_qvel"] = case.start_qvel.detach().cpu().contiguous()
        tensors[f"{prefix}.goal_qpos"] = case.goal_qpos.detach().cpu().contiguous()
        tensors[f"{prefix}.goal_position"] = (
            case.goal_position.detach().cpu().contiguous()
        )
        tensors[f"{prefix}.goal_quaternion"] = (
            case.goal_quaternion.detach().cpu().contiguous()
        )
        tensors[f"{prefix}.reachable"] = case.reachable.detach().cpu().contiguous()
        records.append(
            {
                "prefix": prefix,
                "case_id": case.case_id,
                "robot_id": case.robot_id,
                "track": case.track,
                "stratum": case.stratum,
                "seed": case.seed,
                "batch_size": case.batch_size,
                "num_goals": case.num_goals,
                "goal_modalities": list(case.goal_modalities),
                "goal_stop_required": list(case.goal_stop_required),
                "limits": asdict(case.limits),
                "tolerances": asdict(case.tolerances),
                "hold_duration_s": case.hold_duration_s,
                "switch_step": case.switch_step,
                "scene": asdict(case.scene) if case.scene is not None else None,
            }
        )

    tensor_path = directory / "cases.safetensors"
    save_file(tensors, str(tensor_path))
    safetensors_sha = _sha256_bytes(tensor_path)

    manifest = {
        "schema_version": 1,
        "suite_name": suite.name,
        "robot_id": suite.robot_id,
        "suite_corpus_sha256": suite.corpus_sha256,
        "safetensors_sha256": safetensors_sha,
        "num_cases": len(cases),
        "total_rows": sum(c.batch_size for c in cases),
        "cases": records,
    }
    manifest["corpus_sha256"] = stable_config_sha256(
        {
            "suite_corpus_sha256": suite.corpus_sha256,
            "safetensors_sha256": safetensors_sha,
            "records": records,
        }
    )
    (directory / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def load_corpus(directory: Path) -> tuple[list[MotionCase], dict[str, Any]]:
    """Read and verify a persisted ``cases.safetensors`` + ``manifest.json`` corpus."""
    manifest_path = directory / "manifest.json"
    tensor_path = directory / "cases.safetensors"
    if not manifest_path.is_file() or not tensor_path.is_file():
        raise FileNotFoundError(
            f"Corpus missing manifest.json or cases.safetensors in {directory}"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError(
            f"Unsupported corpus schema_version: {manifest.get('schema_version')!r}"
        )
    actual_sha = _sha256_bytes(tensor_path)
    if actual_sha != manifest.get("safetensors_sha256"):
        raise ValueError(f"Corpus cases.safetensors SHA-256 mismatch in {directory}")

    tensors = load_file(str(tensor_path), device="cpu")
    cases: list[MotionCase] = []
    for rec in manifest["cases"]:
        p = rec["prefix"]
        cases.append(
            MotionCase(
                case_id=str(rec["case_id"]),
                robot_id=str(rec["robot_id"]),
                track=str(rec["track"]),
                stratum=str(rec["stratum"]),
                seed=int(rec["seed"]),
                batch_size=int(rec["batch_size"]),
                num_goals=int(rec["num_goals"]),
                start_qpos=tensors[f"{p}.start_qpos"],
                start_qvel=tensors[f"{p}.start_qvel"],
                goal_modalities=tuple(rec["goal_modalities"]),
                goal_qpos=tensors[f"{p}.goal_qpos"],
                goal_position=tensors[f"{p}.goal_position"],
                goal_quaternion=tensors[f"{p}.goal_quaternion"],
                goal_stop_required=tuple(bool(v) for v in rec["goal_stop_required"]),
                reachable=tensors[f"{p}.reachable"],
                limits=MotionLimitSpec(
                    velocity_rad_s=tuple(rec["limits"]["velocity_rad_s"]),
                    acceleration_rad_s2=tuple(rec["limits"]["acceleration_rad_s2"]),
                    jerk_rad_s3=(
                        tuple(rec["limits"]["jerk_rad_s3"])
                        if rec["limits"].get("jerk_rad_s3") is not None
                        else None
                    ),
                    scale_tag=str(rec["limits"]["scale_tag"]),
                ),
                tolerances=ToleranceSpec(**rec["tolerances"]),
                hold_duration_s=float(rec["hold_duration_s"]),
                switch_step=rec["switch_step"],
                scene=parse_scene_spec(rec.get("scene")),
            )
        )
    return cases, manifest


def ensure_suite_corpus(
    suite: SuiteSpec,
    corpus_root: Path,
) -> tuple[list[MotionCase], dict[str, Any], Path]:
    """Load cached static corpus if valid, otherwise generate and freeze once."""
    suite_dir = corpus_root / suite.name / suite.corpus_sha256[:16]
    if (suite_dir / "manifest.json").is_file() and (
        suite_dir / "cases.safetensors"
    ).is_file():
        cases, manifest = load_corpus(suite_dir)
        if manifest.get("suite_corpus_sha256") == suite.corpus_sha256:
            return cases, manifest, suite_dir
    cases = generate_suite_cases(suite)
    manifest = save_corpus(cases, suite_dir, suite=suite)
    return cases, manifest, suite_dir
