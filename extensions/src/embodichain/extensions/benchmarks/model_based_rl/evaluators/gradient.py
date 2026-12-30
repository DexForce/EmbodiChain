# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""Analytic VJP vs finite-difference gradient quality audit by contact stratum."""

from __future__ import annotations

from collections.abc import Sequence
import math
from pathlib import Path
from typing import Any

from ..contracts import (
    ContactStratum,
    GradientAuditRecord,
    GradientStratumSummary,
    TaskSpec,
)

__all__ = [
    "audit_task_gradients",
    "classify_contact_stratum",
]


def classify_contact_stratum(contact_counts: Sequence[int]) -> ContactStratum:
    """Classify a rollout's contact sequence into no/sustained/switching contact."""
    if not contact_counts or all(int(c) <= 0 for c in contact_counts):
        return "no_contact"
    active = [int(c) > 0 for c in contact_counts]
    if all(active) and len({int(c) for c in contact_counts}) == 1:
        return "sustained_contact"
    return "contact_switch"


def _summarize_stratum(
    stratum: ContactStratum,
    rel_errs: Sequence[float],
    cosines: Sequence[float],
    *,
    tol: float,
) -> GradientStratumSummary:
    if not rel_errs:
        return GradientStratumSummary(stratum=stratum, samples=0, passed=0)
    passed = sum(1 for err in rel_errs if math.isfinite(err) and err < tol)
    valid_cos = [c for c in cosines if math.isfinite(c)]
    return GradientStratumSummary(
        stratum=stratum,
        samples=len(rel_errs),
        passed=passed,
        pass_rate=passed / len(rel_errs),
        mean_rel_err=sum(rel_errs) / len(rel_errs),
        max_rel_err=max(rel_errs),
        mean_cosine=(sum(valid_cos) / len(valid_cos)) if valid_cos else None,
    )


def audit_task_gradients(
    *,
    task: TaskSpec,
    task_config_dir: Path,
    device: str = "cuda:0",
    num_envs: int = 8,
    horizon_steps: int = 6,
    eps: float = 1.0e-3,
    rel_err_tol: float = 1.0e-2,
    seed: int = 7,
) -> GradientAuditRecord:
    """Compare analytic VJP gradients against directional central finite differences.

    Captures an initial checkpoint, rolls out ``horizon_steps`` differentiable
    control steps, computes per-environment directional finite differences along
    the normalized analytic gradient direction, and stratifies per-world results
    into ``no_contact``, ``sustained_contact``, and ``contact_switch``.
    """
    import torch
    import yaml

    from embodichain.lab.gym.utils.gym_utils import config_to_cfg, get_manager_modules
    from embodichain.lab.gym.utils.registration import (
        build_env,
        discover_task_packages,
        execute_init_hooks,
    )

    from ..tasks import register_tasks

    discover_task_packages()
    execute_init_hooks()
    register_tasks()

    env_yaml = task_config_dir / "env.yaml"
    raw_env = yaml.safe_load(env_yaml.read_text(encoding="utf-8"))
    raw_env["num_envs"] = int(num_envs)
    raw_env["device"] = device
    raw_env["headless"] = True
    raw_env["renderer"] = "no-render"
    if (
        isinstance(raw_env.get("physics_config"), dict)
        and isinstance(raw_env["physics_config"].get("solver_cfg"), dict)
        and isinstance(raw_env["physics_config"]["solver_cfg"].get("adjoint"), dict)
    ):
        raw_env["physics_config"]["solver_cfg"]["adjoint"][
            "use_forward_cuda_graph"
        ] = False

    env_cfg = config_to_cfg(
        raw_env, manager_modules=get_manager_modules(), source_path=env_yaml
    )
    env = build_env(task.env_id, base_env_cfg=env_cfg)
    try:
        dev = torch.device(device)
        torch.manual_seed(seed)
        env.reset(seed=seed)
        snap_t, snap_m = env.capture_checkpoint_state()

        act_dim = int(env.single_action_space.shape[0])
        actions = torch.zeros(
            (horizon_steps, num_envs, act_dim), device=dev, requires_grad=True
        )
        with torch.no_grad():
            actions.uniform_(-0.25, 0.25)
            if task.env_id == "ForceSlide-v1":
                actions[:, :, 2] = -0.3

        per_env_contacts: list[list[int]] = [[] for _ in range(num_envs)]
        total_r = torch.zeros(num_envs, device=dev)
        for t in range(horizon_steps):
            _, rew, _, _, info = env.step(actions[t])
            total_r = total_r + rew
            # Use contact impulse norm when exposed; fallback to 0 (no_contact).
            impulse = info.get("contact_impulse")
            if isinstance(impulse, torch.Tensor) and impulse.shape[0] == num_envs:
                active = impulse.detach().abs().reshape(num_envs, -1).sum(dim=-1) > 1e-6
                for idx in range(num_envs):
                    per_env_contacts[idx].append(1 if bool(active[idx].item()) else 0)
            else:
                for idx in range(num_envs):
                    per_env_contacts[idx].append(0)

        total_r.mean().backward()
        assert actions.grad is not None
        grad_ana = actions.grad.detach().clone()

        # Global directional FD check.
        g_norm = grad_ana.norm().clamp_min(1.0e-8)
        direction = grad_ana / g_norm

        def _eval_vec(delta: float, dir_tensor: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                env.restore_checkpoint_state(tuple(t.clone() for t in snap_t), snap_m)
                acc = torch.zeros(num_envs, device=dev)
                for t in range(horizon_steps):
                    _, rew, _, _, _ = env.step(
                        actions.detach()[t] + delta * dir_tensor[t]
                    )
                    acc = acc + rew
                return acc

        r_plus = _eval_vec(eps, direction)
        r_minus = _eval_vec(-eps, direction)
        fd_global = float(((r_plus - r_minus) / (2.0 * eps)).mean().item())
        ana_global = float((grad_ana * direction).sum().item())
        overall_rel_err = abs(ana_global - fd_global) / max(abs(fd_global), 1.0e-6)

        # Per-world directional error stratified by contact regime.
        # Because total_r.mean() divides each world's reward by num_envs,
        # grad_ana[:, i, :] == (1 / num_envs) * d(total_r[i]) / d(actions[:, i, :]).
        by_stratum_err: dict[ContactStratum, list[float]] = {
            "no_contact": [],
            "sustained_contact": [],
            "contact_switch": [],
        }
        by_stratum_cos: dict[ContactStratum, list[float]] = {
            "no_contact": [],
            "sustained_contact": [],
            "contact_switch": [],
        }
        fd_per_env = ((r_plus - r_minus) / (2.0 * eps)) / float(num_envs)
        ana_per_env = (grad_ana * direction).sum(dim=(0, 2))
        for idx in range(num_envs):
            stratum = classify_contact_stratum(per_env_contacts[idx])
            a_i = float(ana_per_env[idx].item())
            f_i = float(fd_per_env[idx].item())
            rel_i = abs(a_i - f_i) / max(abs(f_i), 1.0e-6)
            sign_cos = 1.0 if a_i * f_i > 0.0 else (-1.0 if a_i * f_i < 0.0 else 0.0)
            by_stratum_err[stratum].append(rel_i)
            by_stratum_cos[stratum].append(sign_cos)

        strata = {
            name: _summarize_stratum(
                name, by_stratum_err[name], by_stratum_cos[name], tol=rel_err_tol
            )
            for name in ("no_contact", "sustained_contact", "contact_switch")
        }
        passed = math.isfinite(overall_rel_err) and overall_rel_err < rel_err_tol
        overall_cos = (
            1.0
            if ana_global * fd_global > 0.0
            else (-1.0 if ana_global * fd_global < 0.0 else 0.0)
        )
        return GradientAuditRecord(
            task_id=task.task_id,
            env_id=task.env_id,
            status="passed" if passed else "failed_threshold",
            horizon_steps=horizon_steps,
            rel_err_tol=rel_err_tol,
            overall_rel_err=overall_rel_err,
            overall_cosine=overall_cos,
            overall_passed=passed,
            strata=strata,
        )
    finally:
        env.close()
