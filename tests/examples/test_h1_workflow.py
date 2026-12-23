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

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch
import pytest
from scipy.spatial.transform import Rotation

from embodichain.utils.utility import load_config
from examples.learning.motion_tracking import (
    download_pretrained,
    h1_onnx,
    replay,
)
from embodichain.extensions.tasks.locomotion.tracking._training.packed_runtime import (
    CONFIG,
    anchors,
)
from embodichain.extensions.tasks.locomotion.tracking._training.presets import (
    compose,
    PRESETS,
)
from embodichain.extensions.tasks.locomotion.tracking._training import (
    packed_evaluation as evaluate_h1,
)
from embodichain.extensions.tasks.locomotion.tracking._training.config import (
    validate_packed,
)


@pytest.mark.parametrize("h1", [False, True])
def test_motion_bundle_selection(tmp_path: Path, monkeypatch, h1: bool) -> None:
    """Keep G1 as the default and reject corrupted H1 files before recording them."""
    revision = "a" * 40
    args = ["download_pretrained", "--output", str(tmp_path), "--revision", revision]
    if h1:
        args.extend(["--robot", "h1"])
    monkeypatch.setattr(sys, "argv", args)
    folder = (
        "policies/dexforce-h1-motion-rwm-dexuni"
        if h1
        else "neural_dynamics/motion_tracking/g1/v1"
    )
    checkpoint = "checkpoint.pt" if h1 else "weights.pt"
    bundle = tmp_path / revision / folder

    def download(*, allow_patterns, **kwargs):
        checksums = {}
        for item in allow_patterns:
            path = kwargs["local_dir"] / item
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.name != "manifest.json":
                checksums[path.relative_to(bundle).as_posix()] = hashlib.sha256(
                    b"data"
                ).hexdigest()
                path.write_bytes(b"data")
        (bundle / "manifest.json").write_text(
            json.dumps(
                dict(
                    format="embodichain-motion-inference-v1",
                    checkpoint=checkpoint,
                    task="DexForceH1MotionRL-v1" if h1 else "UnitreeG1MotionRL-v1",
                    sha256=checksums,
                )
            )
        )

    monkeypatch.setattr(download_pretrained, "snapshot_download", download)
    download_pretrained.main()
    record = json.loads((tmp_path / "download.json").read_text())
    assert Path(record["checkpoint"]) == bundle / checkpoint
    if h1:
        assert (bundle / "run-manifest.json").is_file()
        assert Path(record["onnx"]) == bundle / "policy.onnx"
        Path(record["onnx"]).write_bytes(b"corrupt")
        monkeypatch.setattr(
            download_pretrained, "snapshot_download", lambda **kwargs: None
        )
        with pytest.raises(ValueError, match="SHA-256 for policy.onnx"):
            download_pretrained.main()
    else:
        assert (bundle / "robot-LICENSE.txt").is_file()
        assert "onnx" not in record


def test_h1_onnx_clip_memory_and_preview(tmp_path: Path, monkeypatch) -> None:
    """Joint I/O is reordered while preview and memory remain in training order."""
    names = [f"joint_{i}" for i in range(31)]
    library = dict(
        model="DexforceH1",
        fps=50,
        joints=names,
        sim_order="root_xyz wxyz joint_q world_v local_w joint_qd",
        frames=6,
        clips=["a", "dance", "b"],
        starts=[0, 1, 4],
        lengths=[1, 3, 2],
    )
    (tmp_path / "library.json").write_text(json.dumps(library))
    x = np.arange(6 * 75, dtype=np.float32).reshape(6, 75)
    np.save(tmp_path / "sim_states.npy", x)
    seen = []

    def infer(outputs, inputs):
        seen.append(inputs)
        return np.zeros((1, 31)), np.ones((1, 922), dtype=np.float32)

    meta = dict(
        schema="dexforce-h1-external-preview-v1",
        joint_names=",".join(reversed(names)),
        reference_joint_names=",".join(names),
    )
    session = SimpleNamespace(
        get_modelmeta=lambda: SimpleNamespace(custom_metadata_map=meta), run=infer
    )
    monkeypatch.setitem(
        sys.modules,
        "onnxruntime",
        SimpleNamespace(
            SessionOptions=SimpleNamespace,
            InferenceSession=lambda *args, **kwargs: session,
        ),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "h1_onnx",
            "model",
            "--library",
            str(tmp_path),
            "--clip",
            "dance",
            "--steps",
            "2",
        ],
    )
    h1_onnx.main()
    first, second = seen
    np.testing.assert_array_equal(first["joint_pos"][0], x[1, 7:38][::-1])
    np.testing.assert_array_equal(first["reference"][0], x[[2] + [3] * 9])
    np.testing.assert_array_equal(second["reference"][0], x[[3] * 10])
    assert not first["memory"].any() and second["memory"].all()


def test_timing_uses_recorded_physical_batch(tmp_path) -> None:
    import os
    from examples.learning.motion_tracking.score_checkpoints import _STEPS, _timing

    stamps = tmp_path / "stamps"
    stamps.write_text("1970-01-01T00:00:00+00:00\n1970-01-01T00:10:01+00:00\n")
    for step in _STEPS:
        path = tmp_path / f"policy-{step:06d}.pt"
        path.touch()
        os.utime(path, (step / 100, step / 100))
    for recipe in (
        {"trainer": {"num_envs": 8}},
        {"trainer": {"num_envs": 4}, "workflow": {"num_envs": 8}},
    ):
        (tmp_path / "config.json").write_text(json.dumps(recipe))
        _, stats = _timing(tmp_path, stamps)
        assert stats["transitions_per_s"] == pytest.approx(800)


def test_packaged_baseline() -> None:
    cfg = load_config(f"{CONFIG}/agents/model_based_full.yaml")
    validate_packed(cfg)
    scene = load_config(cfg["trainer"]["gym_config"])
    assert scene["id"] == "DexForceH1MotionRL-v1"
    physics = scene["physics_config"]
    assert not physics["requires_grad"]
    assert "adjoint" not in physics["solver_cfg"]
    assert cfg["policy"]["cfg"]["action_dim"] == 31
    assert cfg["trainer"]["num_envs"] == 4096
    assert cfg["trainer"]["iterations"] == 10000
    assert cfg["trainer"]["workflow"]["wm_cuda_graph"] is True


@pytest.mark.parametrize(
    "override", [{"method": "ppo"}, {"recovery": [{"through": 4000}]}]
)
def test_retired_h1_configs_do_not_fall_back_to_baseline(override: dict) -> None:
    cfg = load_config(f"{CONFIG}/agents/model_based_full.yaml")
    cfg["trainer"]["workflow"].update(override)
    with pytest.raises(ValueError, match="packed"):
        validate_packed(cfg)


def test_evaluation_anchors_require_matching_clip_lengths() -> None:
    motion = SimpleNamespace(
        names=("dance1_subject1", "fallAndGetUp1_subject1"),
        lengths=torch.tensor([6574, 8411]),
    )
    from embodichain.extensions.robots._motion import load_tracking_profile

    e = SimpleNamespace(motion=motion, profile=load_tracking_profile("dexforce/h1"))
    assert len(anchors(e)) == 14
    motion.lengths[1] -= 1
    assert anchors(e) == [(0, 5360), (0, 5806)]


def test_drift_uses_vector_differences_and_reached_frames() -> None:
    from embodichain.extensions.tasks.locomotion.tracking._training.drift import (
        root_drift,
        summarize_drift,
    )

    t = np.arange(6001) * 0.02
    error = np.stack((3 + t * 0.03, 4 + t * 0.04, np.full_like(t, -0.25)), axis=-1)
    full = root_drift(error, 0.02)
    assert full["root_z_rmse_m"] == pytest.approx(0.25)
    assert full["root_xy_rmse_m"] == pytest.approx(
        np.linalg.norm(5 + 0.05 * t) / np.sqrt(len(t))
    )
    assert full["xy_drift_120s_m"] == pytest.approx(11.0)
    for label, seconds in (("500ms", 0.5), ("2s", 2), ("5s", 5)):
        assert full[f"xy_disp_rmse_{label}_m"] == pytest.approx(seconds * 0.05)
    short = root_drift(error[:1500], 0.02)
    assert short["xy_drift_30s_m"] is None
    summary = summarize_drift([short, full])
    assert summary["xy_drift_30s_m_count"] == 1
    assert summary["xy_drift_30s_m"] == pytest.approx(6.5)
    assert root_drift(error[:1], 0.02, include_start=False)["root_xy_rmse_m"] is None
    opposite = np.array([[1.0, 0.0, 0.0]] * 25 + [[-1.0, 0.0, 0.0]])
    assert root_drift(opposite, 0.02)["xy_disp_rmse_500ms_m"] == 2.0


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
    extra = dict(row, complete=False, coverage=0.01, normalized_return=0.0)
    assert not evaluate_h1._summary(rows + [extra], [8] * 51, full=True)["qualified"]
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
@pytest.mark.usefixtures("h1_motion_asset")
def test_h1_training_boundaries(tmp_path) -> None:
    """Train and resume on one synthetic two-second clip."""
    import subprocess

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
    from embodichain.extensions.tasks.locomotion.tracking._training.packed_runtime import (
        load_policy,
    )
    from embodichain.extensions.tasks.locomotion.tracking._training.session import (
        MotionTraining,
    )

    import math

    root = Path(directory)
    for name in ("model_based_full", *PRESETS):
        cfg = compose(load_config(f"{CONFIG}/agents/{name}.yaml"), root)
        cfg["trainer"]["num_envs"] = 8
        flow = cfg["workflow"] if "workflow" in cfg else cfg["trainer"]["workflow"]
        flow["horizon"] = 4
        flow.update(
            wm_horizon=2,
            wm_batch=8,
            wm_hidden=[32, 32],
            wm_batches=4,
            prefill_steps=16,
            buffer_steps=32,
        )
        cfg["policy"]["cfg"].update(
            encoder_hidden=[32, 32],
            decoder_hidden=[32, 32],
            critic_hidden=[32],
            amp_bfloat16=False,
        )
        gym = load_config(cfg["trainer"]["gym_config"])
        offsets = list(range(0, 50, 5))
        gym["env"]["extensions"]["motion_tracking"].update(
            future_offsets=offsets, align_body_velocity_heading=True
        )
        path = root / "preview.json"
        path.write_text(json.dumps(gym))
        cfg["trainer"]["gym_config"] = str(path)
        cfg["trainer"]["motion"] = str(root / "motion.npz")
        run = MotionTraining(cfg, root)
        e = run.env
        try:
            before = run.policy.actor.decoder[-1].weight.detach().clone()
            first = run.update()
            assert run.learner._graph.is_captured
            assert not torch.equal(before, run.policy.actor.decoder[-1].weight)
            assert (
                first["physical_steps"]
                == (16 + math.ceil(1 / flow["updates_per_collect"])) * 8
            )
            assert first["imagined_steps"] == 4 * 8
            cursor = e.frame.clone()
            assert run.snapshot()["h1"]["actor_goal"] == "reference_displacement_v1"
            run.checkpoint(root / "latest.pt")
            e.reset()
            saved = run.policy.actor.decoder[-1].weight.detach().clone()
            size = run.replay.size
            run.close()
            resumed = MotionTraining(cfg, root, resume=root / "latest.pt")
            e = resumed.env
            assert resumed.index == 1 and torch.equal(cursor, e.frame)
            torch.testing.assert_close(saved, resumed.policy.actor.decoder[-1].weight)
            assert resumed.schedule.policy_updates == 1
            assert resumed.replay.size == size
            assert resumed.learner.num_updates == 4
            second = resumed.update()
            assert resumed.learner.num_updates == 8
            assert resumed.learner._graph.is_captured
            assert (
                resumed.index == 2
                and second["physical_steps"] > first["physical_steps"]
            )
            assert all(np.isfinite(v) for v in second.values())
            legacy = torch.load(
                root / "latest.pt", weights_only=True, map_location="cpu"
            )
            del legacy["h1"]["actor_goal"]
            saved = legacy["recipe"]
            saved_flow = saved.get("workflow", saved["trainer"].get("workflow"))
            del saved_flow["wm_cuda_graph"]
            if saved_flow.get("mimic"):
                # This short run has only eight worlds despite the original 2,048-start recipe.
                resumed.config["workflow"]["learning_batch"] = e.num_envs
            torch.save(legacy, root / "legacy.pt")
            resumed.restore(root / "legacy.pt")
            assert not e.task.reference_displacement
            assert "actor_goal" not in resumed.snapshot()["h1"]
            # Same tensor width, different preview. Standalone evaluation
            # must recover the original policy inputs even in a reused scene.
            del (
                legacy["h1"]["future_offsets"],
                legacy["h1"]["align_body_velocity_heading"],
            )
            torch.save(legacy, root / "original.pt")
            load_policy(e, root / "original.pt")
            assert e.task.future_offsets.tolist() == list(range(1, 11))
            assert not e.task.cfg.align_body_velocity_heading
            # Loading a different preview width must rebuild the cached Gym spaces.
            from embodichain.extensions.models.policy.motion_tracking import (
                MotionTrackingPolicy,
            )

            short = resumed.policy.cfg.replace(
                goal_dim=2 * 77, critic_dim=e.task.feature_dim + 2 * 77
            )
            legacy["h1"]["future_offsets"] = (1, 3)
            legacy["policy"] = MotionTrackingPolicy(short).state_dict()
            actor = load_policy(e, legacy).actor
            assert actor(e.obs["policy"]).shape == e.prev.shape
            legacy["h1"]["solver_steps"] = e.solver_steps * 2
            with pytest.raises(ValueError, match="solver"):
                load_policy(e, legacy)
            load_policy(e, root / "latest.pt")
            assert e.task.future_offsets.tolist() == offsets
            assert (
                e.task.cfg.align_body_velocity_heading and e.task.reference_displacement
            )
        finally:
            e.close()
