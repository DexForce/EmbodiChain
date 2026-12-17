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

"""H1 training schedules, hard starts and strict replay semantics."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch
import pytest
from scipy.spatial.transform import Rotation

from embodichain.utils.utility import load_config
from examples.learning.motion_tracking import train_h1, evaluate_h1, replay
from examples.learning.motion_tracking._h1_runtime import CONFIG, anchors


@pytest.mark.parametrize("recipe", train_h1._RECIPES)
def test_packaged_recipes(recipe: str) -> None:
    cfg = load_config(f"{CONFIG}/agents/{recipe}.yaml")
    assert set(cfg) == {"trainer", "policy", "algorithm"}
    train_h1._validate(cfg)
    scene = load_config(cfg["trainer"]["gym_config"])
    assert scene["id"] == "DexForceH1MotionRL-v1"
    physics = scene["physics_config"]
    if recipe == "shac":
        assert physics["requires_grad"] and physics["solver_cfg"]["adjoint"]["enabled"]
    else:
        assert not physics["requires_grad"]
        assert "adjoint" not in physics["solver_cfg"]
    assert cfg["policy"]["cfg"]["action_dim"] == 31
    assert cfg["trainer"]["num_envs"] == 4096
    assert cfg["trainer"]["iterations"] == 10_000


@pytest.mark.parametrize(
    "override", [{"method": "ppo"}, {"recovery": [{"through": 4000}]}]
)
def test_retired_h1_configs_do_not_fall_back_to_baseline(override: dict) -> None:
    cfg = load_config(f"{CONFIG}/agents/model_based_full.yaml")
    cfg["trainer"]["workflow"].update(override)
    with pytest.raises(ValueError, match="H1"):
        train_h1._validate(cfg)


def test_evaluation_anchors_require_matching_clip_lengths() -> None:
    motion = SimpleNamespace(
        names=("dance1_subject1", "fallAndGetUp1_subject1"),
        lengths=torch.tensor([6574, 8411]),
    )
    e = SimpleNamespace(motion=motion)
    assert len(anchors(e)) == 14
    motion.lengths[1] -= 1
    assert anchors(e) == [(0, 5360), (0, 5806)]


def test_signed_turn_and_strict_gate() -> None:
    x = np.zeros((111, 75))
    x[:, 3:7] = Rotation.from_euler(
        "z", np.linspace(0, -2 * np.pi, len(x))[:, None]
    ).as_quat()[:, [3, 0, 1, 2]]
    assert evaluate_h1._turn_scores(x, x)[0]["passed"]
    assert not evaluate_h1._turn_scores(x[::-1], x)[0]["passed"]
    assert evaluate_h1._turn_scores(x[:90], x)[0]["actual"] is None
    row = dict(
        name="clip",
        coverage=1.0,
        complete=True,
        turns=[],
        head_contact_frames=0,
        root_rmse_m=0.05,
        joint_rmse_rad=0.1,
        rot_rmse_deg=3.0,
        slip_mps=0.05,
        normalized_return=0.93,
        g1_style_return=0.92,
    )
    rows = [dict(row) for _ in range(40)]
    rows[0]["turns"] = [dict(actual=-360.0, passed=True)] * 95
    assert evaluate_h1._summary(rows, [8] * 51, full=True)["qualified"]
    assert not evaluate_h1._summary(rows, [8] * 51, full=False)["qualified"]
    rows[0]["head_contact_frames"] = 1
    assert not evaluate_h1._summary(rows, [8] * 51, full=True)["qualified"]


@pytest.mark.parametrize("h1", [True, False])
def test_portable_replay_frame_origin(tmp_path, h1: bool) -> None:
    path = tmp_path / "recording.npz"
    dof = 31 if h1 else 29
    x = np.zeros((3, 1, 18 + 2 * dof))
    np.savez(
        path,
        state=x,
        reference=x,
        active=np.ones((3, 1), bool),
        dt=0.02,
        names=["clip"],
        joint_names=[str(i) for i in range(dof)],
        tracked_link_names=["root"],
        **({"robot": "DexforceH1"} if h1 else {}),
    )
    args = replay.build_parser().parse_args([str(path), "--output", "demo.mp4"])
    data = replay._load(args)
    assert data["h1"] == h1 and data["clips"][0]["first_frame"] == int(not h1)


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.subprocess_sim
def test_h1_training_boundaries(tmp_path) -> None:
    """Exercise all three learning paths against one synthetic two-second clip."""
    from pathlib import Path
    import subprocess
    import sys

    from embodichain.data_pipeline.datasets import MotionLibrary
    from embodichain.extensions.robots.dexforce.h1._tracking import JOINTS

    poses = np.zeros((100, 38), np.float32)
    poses[:, 2] = 1.065
    poses[:, 6] = 1
    MotionLibrary(
        poses, np.zeros((100, 37), np.float32), [100], ["stand"], JOINTS, 50.0
    ).save_npz(tmp_path / "motion.npz")
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import runpy,sys;runpy.run_path(sys.argv[1])['_train_and_resume'](sys.argv[2])",
            str(Path(__file__).resolve()),
            str(tmp_path),
        ],
        check=True,
    )


def _train_and_resume(directory: str) -> None:
    from pathlib import Path
    from examples.learning.motion_tracking._h1_runtime import make_env

    root = Path(directory)
    for name in train_h1._RECIPES:
        cfg = load_config(f"{CONFIG}/agents/{name}.yaml")
        cfg["trainer"]["num_envs"] = 8
        flow = cfg["trainer"]["workflow"]
        flow["horizon"] = 4
        is_rwm = flow["method"] == "rwm"
        if is_rwm:
            flow.update(
                wm_horizon=2,
                wm_batch=8,
                wm_hidden=[32],
                wm_batches=1,
                prefill_steps=16,
                buffer_steps=32,
            )
        else:
            flow["segment_length"] = 2
        cfg["policy"]["cfg"].update(
            encoder_hidden=[32],
            decoder_hidden=[32],
            critic_hidden=[32],
            amp_bfloat16=False,
        )
        e = make_env(
            8,
            motion=root / "motion.npz",
            evaluation=True,
            gym_config=cfg["trainer"]["gym_config"],
        )
        try:
            run = train_h1._Run(e, cfg)
            run.initialize()
            before = run.net.actor.decoder[-1].weight.detach().clone()
            first = run.update()
            assert not torch.equal(before, run.net.actor.decoder[-1].weight)
            assert first["physical_steps"] == (19 * 8 if is_rwm else 4 * 8)
            assert first["imagined_steps"] == (4 * 8 if is_rwm else 0)
            cursor = e.frame.clone()
            run.checkpoint(root / "latest.pt")
            e.reset()
            resumed = train_h1._Run(e, cfg)
            resumed.restore(root / "latest.pt")
            assert resumed.index == 1 and torch.equal(cursor, e.frame)
            torch.testing.assert_close(
                run.net.actor.decoder[-1].weight, resumed.net.actor.decoder[-1].weight
            )
            if run.world:
                assert resumed.world.schedule.policy_updates == 1
                assert resumed.world.replay.size == run.world.replay.size
            second = resumed.update()
            assert (
                resumed.index == 2
                and second["physical_steps"] > first["physical_steps"]
            )
            assert all(np.isfinite(v) for v in second.values())
        finally:
            e.close()
