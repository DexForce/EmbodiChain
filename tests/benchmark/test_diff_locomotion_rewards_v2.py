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
"""CPU/autograd unit tests for minimal stateless ``diff_smooth_v2`` & CG-NablaPO annealing."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import torch

_REWARDS_V2_PATH = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "benchmark"
    / "rl"
    / "diff_locomotion"
    / "rewards_v2.py"
)
_SPEC = importlib.util.spec_from_file_location(
    "diff_locomotion_rewards_v2", _REWARDS_V2_PATH
)
assert _SPEC is not None and _SPEC.loader is not None
_REWARDS_V2 = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_REWARDS_V2)

annealed_target_step_rms = _REWARDS_V2.annealed_target_step_rms
compute_diff_smooth_v2_terms = _REWARDS_V2.compute_diff_smooth_v2_terms
resolve_quad_diagonal_pairs = _REWARDS_V2.resolve_quad_diagonal_pairs


def _base_inputs(*, num_feet: int, is_biped: bool, B: int = 4) -> dict:
    return dict(
        r_cont_base=torch.zeros(B, dtype=torch.float64),
        lin_err_sq=torch.full((B,), 0.25, dtype=torch.float64),
        ang_err_sq=torch.full((B,), 0.16, dtype=torch.float64),
        cmd_xy=torch.tensor([[0.8, 0.0]] * B, dtype=torch.float64),
        foot_z_rel=torch.full((B, num_feet), 0.05, dtype=torch.float64),
        foot_swing_speed_xy=torch.full((B, num_feet), 0.5, dtype=torch.float64),
        foot_contact_speed_xy=torch.full((B, num_feet), 0.2, dtype=torch.float64),
        root_clearance=torch.full((B,), 0.35, dtype=torch.float64),
        proj_grav_z=torch.full((B,), -0.95, dtype=torch.float64),
        alive_bonus=2.5,
        w_lin_pot=1.5,
        w_ang_pot=1.0,
        charb_delta=0.25,
        w_clearance=0.6,
        z_tgt=0.08,
        h_gate=0.035,
        w_slide=-0.2,
        w_safe_barrier=15.0,
        z_safe=0.26,
        tilt_safe_cos=0.65,
        is_biped=is_biped,
        undesired_z_rel=torch.full((B, 4), 0.10, dtype=torch.float64),
        w_undesired_raw=-1.0,
        h_undesired=0.12,
    )


def test_resolve_quad_diagonal_pairs() -> None:
    assert resolve_quad_diagonal_pairs(
        ["FL_calf", "FR_calf", "RL_calf", "RR_calf"]
    ) == (
        (0, 3),
        (1, 2),
    )
    assert resolve_quad_diagonal_pairs(
        ["hr_foot", "fl_foot", "hl_foot", "fr_foot"]
    ) == (
        (1, 0),
        (3, 2),
    )


def test_velocity_positivity_and_gradients() -> None:
    # Standing worst-case (e_xy=1.2, e_yaw=1.0): 2.5 - 1.5*0.976 - 1.0*0.781 = +0.255 > 0
    e_xy = torch.tensor(
        [0.0, 0.1, 0.5, 1.0, 1.2, 2.0], dtype=torch.float64, requires_grad=True
    )
    e_yaw = torch.tensor(
        [0.0, 0.1, 0.5, 1.0, 1.0, 1.0], dtype=torch.float64, requires_grad=True
    )
    r_raw = 1.5 * torch.exp(-(e_xy**2) / 0.25) + 0.75 * torch.exp(-(e_yaw**2) / 0.25)
    kw = _base_inputs(num_feet=4, is_biped=False, B=6)
    kw.update(
        r_cont_base=r_raw,
        lin_err_sq=e_xy**2,
        ang_err_sq=e_yaw**2,
        w_clearance=0.0,
        w_slide=0.0,
        w_safe_barrier=0.0,
        undesired_z_rel=None,
    )
    r_tot = compute_diff_smooth_v2_terms(**kw)
    assert (
        float(r_tot[4].item()) > 0.2
    ), f"Standing worst-case must stay >0, got {r_tot[4].item()}"
    assert float(r_tot[0].item()) > 4.5, f"Optimal reward too low: {r_tot[0].item()}"
    # Charbonnier derivative: exact 0 at e=0, non-vanishing at e=2.0
    kw["r_cont_base"] = torch.zeros(6, dtype=torch.float64)
    r_pot = compute_diff_smooth_v2_terms(**kw)
    g_xy, g_yaw = torch.autograd.grad(r_pot.sum(), (e_xy, e_yaw))
    assert abs(float(g_xy[0].item())) < 1e-12
    assert abs(float(g_yaw[0].item())) < 1e-12
    assert float(-g_xy[5].item()) > 1.45, f"Far-field slope decayed: {g_xy[5].item()}"
    assert float(-g_yaw[3].item()) > 0.95, f"Yaw slope too weak: {g_yaw[3].item()}"


def test_gaussian_clearance_peak_preserved() -> None:
    zs = torch.tensor([0.0, 0.04, 0.08, 0.16], dtype=torch.float64)
    kw = _base_inputs(num_feet=4, is_biped=False, B=4)
    kw.update(
        foot_z_rel=zs.unsqueeze(-1).expand(4, 4),
        w_lin_pot=0.0,
        w_ang_pot=0.0,
        alive_bonus=0.0,
        w_slide=0.0,
        w_safe_barrier=0.0,
        undesired_z_rel=None,
    )
    r_clr = compute_diff_smooth_v2_terms(**kw)
    # Peak strictly at z_tgt=0.08m (no high-stepping energy inflation above 8 cm)
    assert float(r_clr[2].item()) > float(r_clr[1].item())
    assert float(r_clr[2].item()) > float(r_clr[3].item())
    kw["foot_swing_speed_xy"] = torch.zeros((4, 4), dtype=torch.float64)
    assert torch.allclose(
        compute_diff_smooth_v2_terms(**kw),
        torch.zeros(4, dtype=torch.float64),
        atol=1e-12,
    )


def test_autograd_gradcheck() -> None:
    torch.manual_seed(0)
    for num_feet, is_biped in ((4, False), (2, True)):
        kw = _base_inputs(num_feet=num_feet, is_biped=is_biped, B=2)
        lin_err = torch.tensor([0.3, 0.9], dtype=torch.float64, requires_grad=True)
        ang_err = torch.tensor([0.2, 0.7], dtype=torch.float64, requires_grad=True)
        fz = (torch.rand((2, num_feet), dtype=torch.float64) * 0.12).requires_grad_(
            True
        )
        rc = torch.tensor([0.22, 0.36], dtype=torch.float64, requires_grad=True)

        def fn(le, ae, z, r_clr):
            local = dict(kw)
            local.update(
                lin_err_sq=le**2, ang_err_sq=ae**2, foot_z_rel=z, root_clearance=r_clr
            )
            return compute_diff_smooth_v2_terms(**local).sum()

        assert torch.autograd.gradcheck(
            fn, (lin_err, ang_err, fz, rc), eps=1e-6, atol=1e-5
        )


def test_nablapo_cosine_annealing() -> None:
    assert (
        annealed_target_step_rms(
            100, initial_rms=0.08, final_rms=None, total_updates=630
        )
        == 0.08
    )
    vals = [
        annealed_target_step_rms(
            u,
            initial_rms=0.08,
            final_rms=0.015,
            total_updates=630,
            anneal_start_frac=0.30,
        )
        for u in range(630)
    ]
    assert math.isclose(vals[0], 0.08, abs_tol=1e-12)
    assert math.isclose(vals[188], 0.08, abs_tol=1e-12)
    assert math.isclose(vals[629], 0.015, abs_tol=1e-12)
    for a, b in zip(vals, vals[1:]):
        assert b <= a + 1e-12


if __name__ == "__main__":
    test_resolve_quad_diagonal_pairs()
    test_velocity_positivity_and_gradients()
    test_gaussian_clearance_peak_preserved()
    test_autograd_gradcheck()
    test_nablapo_cosine_annealing()
    print("ALL 5 minimal diff_smooth_v2 + annealing unit tests PASSED.")
