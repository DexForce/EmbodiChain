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
"""Cross-check the experiment dispatch, coordinates and reset-sensitive rewards."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from examples.learning.diff_mujoco_rl import isaaclab_assembly_comparison as mapped
from examples.learning.diff_mujoco_rl import run_rigid_comparison as study
from examples.learning.diff_mujoco_rl.run_gradient_study import _parse_args
from examples.learning.diff_mujoco_rl.tasks.p0_nut import _factory_terms
from examples.learning.diff_mujoco_rl.tasks.p0_pin import (
    _coordination_cost,
    _factory_score,
    _pin_feed_reward,
)
from examples.learning.diff_mujoco_rl.tasks.panda_pin import PandaPin

pytestmark = pytest.mark.no_sim


def test_fixed_budget_differentiable_pair(tmp_path: Path) -> None:
    """No legacy PPO, checkpoint, or controller intervention in the training pair."""
    for task in study._TASKS:
        apg, shac = [
            study._diff_command(task, method, tmp_path) for method in ("apg", "shac")
        ]
        assert apg[apg.index("--method") + 1] == "apg"
        assert shac[shac.index("--method") + 1] == "shac"
        assert [s if s != "apg" else "shac" for s in apg] == shac
        if task == "cube":
            assert shac[2].endswith("run_native_cable") and "--cube-model" in shac
            continue
        args = _parse_args(shac[3:])
        assert args.fixed_updates and args.steps == study._STEPS and args.seed == 11
        assert args.study_control == ("c0" if task in {"pin", "forge_nut"} else None)


def test_peg_tip_and_factory_midpoint_conversion() -> None:
    """The center-to-tip shift must account for a tilted 50 mm shaft."""
    q = torch.tensor(
        [[0.0, 0.0, 0.0, 1.0], [0.01, 0.0, 0.0, 0.99994999875]], dtype=torch.float64
    )
    base = torch.tensor([[0.0, 0.0, 0.0008], [0.00015, 0.0, 0.024]], dtype=q.dtype)
    delta = mapped._axis_delta(q)
    mid = base + 0.025 * delta
    target = torch.tensor([0.47, 0.0, 0.025], dtype=q.dtype)
    state = q.new_zeros((2, 16))
    state[:, 9:12] = target + mid
    state[:, 12:16] = q[:, [3, 0, 1, 2]]
    original = _factory_score(state, target)[1]
    depth = 25 - 1000 * base[:, 2]
    c = mid[:, :2] * 1000
    tip = base[:, :2] * 1000
    zero = q.new_zeros(2)
    score = original + 0.03 / (1 + tip.square().sum(1) / 0.257**2)
    score += (
        0.55
        * torch.sigmoid((depth + 0.5) / 1.5)
        / (1 + tip.square().sum(1) / 0.257**2 + c.square().sum(1) / 0.6**2)
    )
    score += 0.35 * torch.sigmoid((depth + 1.5) / 0.6) + 0.45 * torch.sigmoid(
        (depth - 24.08) / 0.12
    )
    score -= _coordination_cost(state[:, :3], c, tip, depth)
    score += _pin_feed_reward(depth, zero, zero, c - tip)
    torch.testing.assert_close(mapped._peg(base, q), score)
    state[:, 7:9] = 0.004
    old = state.clone()
    old[:, 11] += 0.001
    ref = PandaPin._reward(SimpleNamespace(target=target), old, state, q * 0, q * 0)
    torch.testing.assert_close(
        mapped._forge_peg(base, q, old[:, 9:12] - target, state[:, 7:9]), ref
    )


def test_nut_keeps_signed_gate_and_resets_previous_value() -> None:
    q = torch.tensor([[0.0, 0.0, 0.0, 1.0]]).expand(2, -1)
    base = torch.tensor([[0.0, 0.0, 0.0007]]).expand(2, -1)
    yaw = torch.tensor([-0.2, 0.2])
    previous = torch.zeros(2)
    step = torch.ones(2, dtype=torch.long)
    reference = _factory_terms(
        base, mapped._axis_delta(q), yaw, torch.full((2,), 0.002)
    )[1]
    ordinary = mapped._nut(base, q, yaw, 0.002, step, previous, False)
    torch.testing.assert_close(ordinary[0] - ordinary[1], reference[0] - reference[1])
    first = mapped._nut(base, q, yaw, 0.002, step, previous, True)
    terminal = mapped._nut(base, q, yaw, 0.002, step * 449, previous, True)
    assert terminal[0] - terminal[1] >= 48
    again = mapped._nut(base, q, yaw, 0.002, step, previous, True)
    torch.testing.assert_close(again, first)


def test_manipulation_ppo_uses_same_plant_and_budget(tmp_path: Path) -> None:
    """PPO changes the optimizer while retaining the paired task and settings."""
    from examples.learning.diff_mujoco_rl.benchmark_manipulation import _command

    for task in study._TASKS:
        cmd = _command(task, "ppo", tmp_path)
        assert cmd[cmd.index("--method") + 1] == "ppo"
        assert cmd[cmd.index("--steps") + 1] == "4718592"
        if task == "cube":
            assert "--linear-actor" in cmd and "--cube-model" in cmd
            continue
        a = _parse_args(cmd[3:])
        b = _parse_args(_command(task, "apg", tmp_path)[3:])
        for key in (
            "task",
            "seed",
            "num_envs",
            "eval_envs",
            "study_control",
            "variant",
            "seat_study",
            "controller",
            "gear_release",
            "gear_feedback",
        ):
            assert getattr(a, key) == getattr(b, key)


def test_manipulation_scoring_respects_first_episode_and_timeout(
    tmp_path: Path,
) -> None:
    """Reject post-reset cube hits and avoid shifting the Factory timeout by one step."""
    import numpy as np
    from examples.learning.diff_mujoco_rl.benchmark_manipulation import _metrics

    valid = np.ones((2, 256), dtype=bool)
    valid[1, 2] = False
    hit = np.zeros((2, 256), dtype=np.float32)
    hit[0, :2] = 1
    hit[1, 2] = 1
    np.savez(tmp_path / "test.npz", valid=valid, hit=hit)
    result = _metrics("cube", tmp_path, {"test": {"hits": 2}})
    assert result["primary_success_rate"] == 2 / 256
    mask = np.zeros((150, 256), dtype=bool)
    mask[148, :3] = True
    mask[149, :10] = True
    np.savez(tmp_path / "test.npz", isaac_valid=mask)
    result = _metrics(
        "pin", tmp_path, {"test": {"isaac_timeout": 3, "both_endpoints_safe": 2}}
    )
    assert result["primary_success_rate"] == 3 / 256
    assert result["specialist_metrics"]["reference_final"] == 10 / 256
    assert result["specialist_metrics"]["reference_step"] == 149
    assert result["specialist_metrics"]["reference_nominal"] == 10 / 256
    assert result["specialist_metrics"]["both_endpoints_safe"] == 2 / 256
    with pytest.raises(ValueError, match="primary result"):
        _metrics("pin", tmp_path, {"test": {"isaac_timeout": 10}})


def test_manipulation_requires_load_safety_and_real_release(tmp_path: Path) -> None:
    """A geometric hit cannot compensate for overload or failure to hold or release."""
    import numpy as np
    from examples.learning.diff_mujoco_rl.benchmark_manipulation import _metrics

    loads = np.ones((2, 256, 2))
    loads[0, 5, 0] = 1.01
    trace = np.ones((2, 256, 4))
    trace[-1, 2, 3] = 0
    initial = np.zeros((256, 1))
    np.savez(tmp_path / "test.npz", initial=initial, trace=trace, load_limit_n=loads)
    pin = _metrics("forge_pin", tmp_path, {"test": {"safe_hits": 254}})
    assert pin["primary_success_rate"] == 254 / 256

    release = tmp_path / "release"
    release.mkdir()
    (release / "seat.json").write_text(
        '{"safe150": 256, "safe250": 255, "safe350": 254, "p95_350_n": 2.0}'
    )
    scenes = np.arange(256)
    valid = np.ones((250, 256), dtype=bool)
    valid[142, 3] = False
    assert (valid[143:]).all()
    yes = np.ones(256, dtype=bool)
    data = dict(
        initial=initial,
        valid=valid,
        peak=np.ones(256),
        limit=np.ones(256),
        held=scenes != 3,
        passed=(scenes != 3) & (scenes != 7),
        safe=yes,
        clear=yes,
        aligned=yes,
        stable=yes,
        supported=scenes != 7,
    )
    np.savez(release / "seat.npz", **data)
    gear = _metrics("forge_gear", tmp_path, {"test": {}})
    assert gear["primary_success_rate"] == 254 / 256
    np.savez(release / "seat.npz", **dict(data, stable=scenes != 11))
    with pytest.raises(ValueError, match="gate disagreement"):
        _metrics("forge_gear", tmp_path, {"test": {}})
    np.savez(release / "seat.npz", initial=initial + 1)
    with pytest.raises(ValueError, match="same state"):
        _metrics("forge_gear", tmp_path, {"test": {}})


def test_manipulation_nist_separates_shared_and_full_scores(tmp_path: Path) -> None:
    """All three unmatched nut sizes count only in the full score."""
    import numpy as np
    from examples.learning.diff_mujoco_rl.benchmark_manipulation import _metrics

    parts = np.resize(
        [
            f"{shape}{d}"
            for shape in ("round", "rectangular", "nut")
            for d in (4, 8, 12, 16)
        ],
        256,
    )
    trace = np.zeros((1, 256, 4))
    trace[0, :, 3] = np.isin(parts, ["nut4", "nut8", "nut12"])
    np.savez(tmp_path / "test.npz", trace=trace, part=parts)
    result = _metrics("nist", tmp_path, {"test": {"strict": 63}})
    assert result["primary_success_rate"] == 0
    assert result["strict_success_rate"] == 63 / 256

    parts[parts == "nut8"] = "other"
    np.savez(tmp_path / "test.npz", trace=trace, part=parts)
    with pytest.raises(ValueError, match="NIST part mix"):
        _metrics("nist", tmp_path, {"test": {"strict": 63}})


def test_manipulation_cube_holdout_requires_paired_targets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Even a matching report digest cannot legitimize a different goal."""
    import hashlib
    import numpy as np
    from examples.learning.diff_mujoco_rl import _manipulation_protocol as protocol

    first = dict(initial_state=np.zeros((256, 16)), initial_goal=np.ones((256, 3)))
    expected = hashlib.sha256(
        first["initial_state"].tobytes() + first["initial_goal"].tobytes()
    ).hexdigest()
    monkeypatch.setitem(
        protocol._PROTOCOLS, "cube", (1500128, 250, "legacy_resolve", expected)
    )
    assert protocol._verify_holdout("cube", first, expected) == expected
    first["initial_goal"][5, 1] += 0.002
    with pytest.raises(ValueError, match="Initial-state digest mismatch"):
        protocol._verify_holdout("cube", first, expected)
