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
from embodichain.extensions.tasks.locomotion.tracking.evaluation.protocol import (
    contact_protocol,
    export_evaluation,
    contact_score,
    challenge_windows,
    summarize_tracking,
    turn_scores,
)
from embodichain.extensions.tasks.locomotion.tracking._config import (
    compose,
    deployment,
)
from embodichain.extensions.tasks.locomotion.tracking.evaluation import (
    physical,
)

TRACK = "embodichain/extensions/tasks/configs/tasks/locomotion/tracking"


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
    x = np.arange(7 * 75, dtype=np.float32).reshape(7, 75)
    x[:, 3:7] = [0, 0, 1, 0]
    x[:, 41:44] = [1, 2, 3]
    np.savez(
        tmp_path / "motion.npz",
        qpos=x[:, :38],
        qvel=x[:, 38:],
        lengths=[2, 3, 2],
        names=["a", "dance", "b"],
        joint_names=names,
        quaternion_order="xyzw",
        fps=50.0,
    )
    x[:, 3:7] = [0, 0, 0, 1]
    x[:, 41:44] = [-1, -2, 3]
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
    np.testing.assert_array_equal(first["joint_pos"][0], x[2, 7:38][::-1])
    np.testing.assert_array_equal(first["reference"][0], x[[3] + [4] * 9])
    np.testing.assert_array_equal(second["reference"][0], x[[4] * 10])
    assert not first["memory"].any() and second["memory"].all()


def test_timing_uses_recorded_physical_batch(tmp_path) -> None:
    import os
    from examples.learning.motion_tracking import score_checkpoints as scoring

    grid = scoring.Comparison(
        **load_config(Path(scoring.__file__).with_name("score_lafan1.yaml"))
    ).checkpoints()
    assert len(grid) == 57 and sum(grid.values()) == 304
    assert grid[9500] == 8 and grid[10000] == 4

    stamps = tmp_path / "stamps"
    stamps.write_text("1970-01-01T00:00:00+00:00\n1970-01-01T00:10:01+00:00\n")
    for step in grid:
        path = tmp_path / f"policy-{step:06d}.pt"
        path.touch()
        os.utime(path, (step / 100, step / 100))
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "train.json").write_text(
        json.dumps({"trainer": {"num_envs": 8}})
    )
    _, stats = scoring._timing(tmp_path, stamps, tuple(grid))
    assert stats["transitions_per_s"] == pytest.approx(800)


def test_final_only_timing_needs_only_last_policy(tmp_path, monkeypatch) -> None:
    import os
    from examples.learning.motion_tracking import score_checkpoints as scoring

    stamps = tmp_path / "stamps"
    stamps.write_text("1970-01-01T00:00:00+00:00\n1970-01-01T00:10:01+00:00\n")
    final = tmp_path / "policy-060000.pt"
    final.touch()
    os.utime(final, (600, 600))

    def replay(policy, root, repeat, comparison):
        assert policy == final
        errors = dict(root_pos=0.1, body_pos=0.1, root_ori=0.0, body_ori=0.0)
        return [
            dict(
                iteration=60000,
                training={},
                identity={},
                protocol={},
                metrics=dict(reward=0.85, complete=1),
                clips=[dict(clip="dance", reference_steps=99, tracking_rmse=errors)],
            )
        ] * repeat

    monkeypatch.setattr(scoring, "_replay", replay)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "score",
            str(tmp_path),
            "--output",
            str(tmp_path),
            "--timing",
            str(stamps),
            "--final-only",
        ],
    )
    scoring.main()
    result = json.loads((tmp_path / "final.json").read_text())
    assert result["final"]["elapsed_s"] == 600 and result["wall_s"] == 601
    assert "first_s" not in result and "steady_ms" not in result


def test_evaluation_disables_training_events_before_build() -> None:
    from embodichain.extensions.tasks.locomotion.tracking.evaluation.physical import (
        prepare_evaluation,
    )

    gym = deployment(_recipe("blinkmimic")).gym
    options = gym["env"]["extensions"]["motion_tracking"]
    flags = (
        "observation_noise",
        "compact_motion",
        "adaptive_sampling",
        "domain_randomization",
        "reset_noise",
        "random_start",
        "fixed_clip_assignment",
    )
    options.update(dict.fromkeys(flags, True), compile_mode="reduce-overhead")
    options["curriculum"] = {"kind": "review"}
    prepare_evaluation(gym)
    assert options["curriculum"] == {}
    assert all(options[k] is False for k in flags)
    assert options["compile_mode"] is None and gym["max_episode_steps"] > 100000


@pytest.mark.parametrize("change", ["iteration", "identity", "protocol", "training"])
def test_curve_rejects_inconsistent_checkpoints(
    tmp_path, monkeypatch, change: str
) -> None:
    """A mislabeled or incomparable second checkpoint cannot contribute to time-to-target."""
    from examples.learning.motion_tracking import score_checkpoints as scoring

    def replay(policy, root, repeat, comparison):
        step = int(policy.stem.split("-")[-1])
        report = dict(
            iteration=step,
            identity={"motion": "first"},
            training={"method": "blinkmimic", "run_id": "a"},
            protocol={"protocol": "task"},
            metrics=dict(
                reward=0.85,
                complete=1,
                root=0.1,
                joint=0.1,
                rotation=3,
                turns=0,
                passed=0,
            ),
            clips=[
                dict(
                    clip="dance",
                    reference_steps=99,
                    tracking_rmse=dict(
                        root_pos=0.1, body_pos=0.1, root_ori=0.0, body_ori=0.0
                    ),
                )
            ],
        )
        if step == 60000:
            report[change] = {
                "iteration": 500,
                "identity": {"motion": "second"},
                "training": {"method": "blinkmimic", "run_id": "b"},
                "protocol": {"protocol": "contact"},
            }[change]
        return [report] * repeat

    path = tmp_path / "comparison.yaml"
    path.write_text(
        "ranges: [[500,60000,59500,1]]\nclips: 1\nframes: 100\nthreshold: 0.8\n"
    )
    monkeypatch.setattr(scoring, "_replay", replay)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "score_checkpoints.py",
            "run",
            "--output",
            str(tmp_path),
            "--protocol",
            str(path),
        ],
    )
    with pytest.raises(ValueError, match="collection 60000"):
        scoring.main()
    assert not (tmp_path / "curve.csv").exists()


def _recipe(method: str = "supermimic") -> dict:
    selector = load_config(f"{TRACK}/motion_tracking/agents/{method}.yaml")
    selector["trainer"]["gym_config"] = f"{TRACK}/motion_tracking/env.h1.dexuni.yaml"
    return compose(selector, Path.cwd())


def test_evaluation_anchors_require_matching_clip_lengths() -> None:
    motion = SimpleNamespace(
        names=("dance1_subject1", "fallAndGetUp1_subject1"),
        lengths=torch.tensor([6574, 8411]),
    )
    gym = deployment(_recipe()).gym
    protocol = contact_protocol(gym["env"]["extensions"])
    assert len(protocol.starts(motion)) == 14
    motion.lengths[1] -= 1
    assert protocol.starts(motion) == [(0, 5360), (0, 5806)]


@pytest.mark.parametrize("external", [False, True], ids=["inline", "score-file"])
def test_scoring_bank_uses_declaring_file_for_both_trainers(
    tmp_path: Path, external: bool
) -> None:
    """The same bank name in three directories must freeze the right windows."""
    from embodichain.lab.gym.utils.gym_utils import config_to_cfg
    from embodichain.learning.rl.train import _freeze_gym_config

    deploy, shared, scores = [
        tmp_path / name for name in ("deploy", "shared", "scores")
    ]
    for folder, frame in ((deploy, 120), (shared, 145), (scores, 170)):
        folder.mkdir()
        (folder / "anchors.h1.json").write_text(
            json.dumps({"clip": {"length": 320, "frames": [frame]}})
        )

    root = f"{TRACK}/motion_tracking"
    scene = load_config(f"{root}/env.mujoco_warp.yaml")
    scene["env"] = load_config(f"{root}/env.h1.mujoco_warp.yaml")["env"]
    protocol = load_config(f"{root}/evaluation.h1.yaml")
    if external:
        (scores / "score.yaml").write_text(json.dumps(protocol))
        protocol = "../scores/score.yaml"
    scene["env"]["extensions"]["motion_evaluation"] = protocol
    (shared / "world.yaml").write_text(json.dumps(scene))
    raw = dict(
        id="MotionTrackingRL-v1",
        robot={"uid": "robot"},
        environment={"component": "../shared/world.yaml"},
    )
    path = deploy / "run.yaml"
    path.write_text(json.dumps(raw))

    recipe = _recipe()
    recipe["trainer"]["gym_config"] = str(path)
    rwm = deployment(recipe).gym
    env = SimpleNamespace(cfg=config_to_cfg(raw, source_path=path))
    ppo = export_evaluation(env, _freeze_gym_config(raw, path), deploy)
    for bank in tmp_path.glob("*/anchors.h1.json"):
        bank.unlink()
    for snapshot in (rwm, ppo):
        anchors = snapshot["env"]["extensions"]["motion_evaluation"]["anchors"]
        assert anchors == {
            "clip": {"length": 320, "frames": [170 if external else 145]}
        }


def test_anchor_windows_are_clip_local_and_owned_by_deployment(
    tmp_path, monkeypatch
) -> None:
    """Adjacent clips cannot provide the approach or suffix of a challenge."""
    directory = tmp_path / "deploy"
    directory.mkdir()
    gym = deployment(_recipe()).gym
    gym["env"]["extensions"]["motion_evaluation"]["anchors"] = "anchors.json"
    path = directory / "env.json"
    path.write_text(json.dumps(gym))
    cfg = _recipe()
    cfg["trainer"]["gym_config"] = str(path)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "anchors.json").write_text("{}")
    bank = directory / "anchors.json"
    bank.write_text(json.dumps({"second": {"length": 300, "frames": [95, 199]}}))
    protocol = contact_protocol(deployment(cfg).gym["env"]["extensions"])
    # Native PPO relocates a flat Gym config. Freeze the scoring file and its
    # relative frame bank before the deployment directory can change.
    from embodichain.lab.gym.utils.gym_utils import config_to_cfg

    settings = gym["env"]["extensions"]
    (directory / "score.json").write_text(json.dumps(settings["motion_evaluation"]))
    settings["motion_evaluation"] = "score.json"
    gym["robot"] = {"uid": "robot"}  # Exporting score metadata needs no robot assets.
    env = SimpleNamespace(cfg=config_to_cfg(gym, source_path=path))
    snapshot = export_evaluation(env, gym, tmp_path)
    (directory / "score.json").unlink()
    assert (
        contact_protocol(snapshot["env"]["extensions"]).anchor_bank()
        == protocol.anchor_bank()
    )
    anchors = protocol.starts(
        SimpleNamespace(names=("first", "second"), lengths=torch.tensor([300, 300]))
    )
    windows = challenge_windows([0, 300], anchors)
    assert len(windows) == 18 and min(start for start, _ in windows) == 300
    assert max(start + length for start, length in windows) == 600
    bank.write_text(json.dumps({"second": {"length": 300, "frames": [150]}}))
    # A saved deployment must keep its ranking set even after the source changes.
    motion = SimpleNamespace(
        names=("first", "second"), lengths=torch.tensor([300, 300])
    )
    assert protocol.starts(motion) == [(1, 95), (1, 199)]
    assert contact_protocol(deployment(cfg).gym["env"]["extensions"]).starts(
        motion
    ) == [(1, 150)]
    for frame in (94, 200, 100.5):
        bank.write_text(json.dumps({"second": {"length": 300, "frames": [frame]}}))
        with pytest.raises(ValueError, match="outside clip second"):
            deployment(cfg).gym


def test_contact_requires_declared_feet_and_head() -> None:
    from embodichain.extensions.tasks.locomotion.tracking.evaluation.protocol import (
        contact_reference_task,
    )
    from embodichain.extensions.robots.motion import load_tracking_profile

    with pytest.raises(ValueError, match="head geometry and feet"):
        contact_reference_task(
            SimpleNamespace(profile=load_tracking_profile("unitree/g1"))
        )


def test_catalog_scoring_restores_rows_and_keeps_only_usable_steps(
    monkeypatch, tmp_path
):
    """Exercise a partial last batch, early termination and a drift slab boundary."""
    from embodichain.data_pipeline.datasets.motion import MotionLibrary
    from embodichain.extensions.tasks.locomotion.tracking._task import (
        MotionTrackingTask,
    )

    names = ("a", "b", "c", "d", "e")
    lengths = [3, 260, 2, 259, 4]
    qpos = np.zeros((sum(lengths), 8), np.float32)
    qpos[:, 6] = 1
    motion = MotionLibrary(
        qpos, np.zeros((len(qpos), 7), np.float32), lengths, names, ["joint"], 50
    )
    task = SimpleNamespace(
        dof=1,
        reward_names=MotionTrackingTask.reward_names,
        max_step_reward=1,
        failure_reasons=lambda state, ref: {"height": state["pos"][:, 2] > 0.25},
        cfg=SimpleNamespace(to_dict=dict),
    )
    env = SimpleNamespace(
        num_envs=2,
        motion=motion,
        task=task,
        rest=torch.zeros(1),
        step_dt=0.02,
        device="cpu",
        cfg=SimpleNamespace(extensions={}),
        motion_cfg=SimpleNamespace(start_gap=0.0),
        names=["joint"],
        profile_key="sliders",
        profile=SimpleNamespace(tracked_links=[]),
        ticks=0,
    )

    def reset(*, seed, options):
        env.origin = options["motion_frames"]
        env.i = 0
        return None, {}

    def step(action):
        env.ticks += 1
        env.i += 1
        state = env.read_state()
        state["pos"][:, 0] = env.i
        fail = (env.origin == motion.starts[0]) & (env.i == 1)
        invalid = (env.origin == motion.starts[4]) & (env.i == 1)
        state["pos"][fail, 2] = 1
        tr = dict(
            state=state,
            action=action,
            usable=~invalid,
            reference_pos=torch.zeros(2, 3),
            tracking_errors={
                k: torch.full((2,), float(env.i**2)) for k in task.reward_names[:6]
            },
        )
        return (
            None,
            (~invalid).float(),
            fail | invalid,
            torch.zeros(2, dtype=torch.bool),
            {"transition": tr},
        )

    env.reset, env.step, env.read_state = reset, step, lambda: motion.frame(env.origin)
    monkeypatch.setattr(
        physical, "infer_policy_action", lambda *a, **kw: torch.zeros(2, 1)
    )
    report = physical.score(env, None)
    assert env.ticks < 275
    assert report["metrics"]["foot_slip_proxy_mps"] is None
    assert report["metrics"]["self_contact_proxy_rate"] is None
    assert report["metrics"]["worst_1pct_reward"] == 0
    assert env.task.observe_links is None
    assert [r["clip"] for r in report["clips"]] == list(names)
    a, b, c, d, e = report["clips"]
    assert a["end_reasons"] == ["height"] and a["normalized_return"] == 0.5
    assert e["end_reasons"] == ["invalid_transition"] and e["measured_steps"] == 0
    assert b["xy_disp_rmse_5s_m"] == pytest.approx(250.0)
    assert b["tracking_rmse"]["root_pos"] == pytest.approx(
        np.sqrt(np.mean(np.arange(1.0, 260) ** 2))
    )
    assert c["steps"] == 1 and d["steps"] == 258
    record = tmp_path / "record.npz"
    recorded = physical.score(env, None, record=record)
    assert recorded["clips"] == report["clips"]
    with np.load(record) as data:
        np.testing.assert_array_equal(data["active"].sum(axis=0), [2, 260, 2, 259, 1])


def test_streamed_contact_proxies_exclude_invalid_and_airborne_feet():
    from embodichain.compute.kinematics import TreeKinematics
    from embodichain.extensions.tasks.locomotion.tracking._task import (
        MotionTrackingTask,
    )
    from embodichain.extensions.tasks.locomotion.tracking.evaluation.metrics import (
        ContactProxies,
        summary,
    )

    links = ("left", "right")
    joints = "".join(
        f'<link name="{k}"/><joint name="{k}" type="prismatic">'
        f'<parent link="base"/><child link="{k}"/><axis xyz="0 1 0"/>'
        '<limit lower="-1" upper="1"/></joint>'
        for k in links
    )
    kin = TreeKinematics(
        f'<robot name="feet"><link name="base"/>{joints}</robot>', links
    )
    rest = torch.zeros(2)
    task = MotionTrackingTask(
        kin, rest, torch.ones(2), kin.position_limits, torch.ones(2), links
    )
    profile = SimpleNamespace(
        tracked_links=links, clearance={k + "_leg": [(k, k, 0.05)] for k in links}
    )
    proxies = ContactProxies(
        SimpleNamespace(
            profile=profile, kin=kin, task=task, rest=rest, num_envs=2, device="cpu"
        )
    )
    task.observe_links = proxies.observe
    state = dict(
        pos=torch.tensor([[0.0, 0.0, 0.05], [0.0, 0.0, 0.07]]),
        rot=torch.eye(3).repeat(2, 1, 1),
        v=torch.zeros(2, 3),
        w=torch.zeros(2, 3),
        q=torch.tensor([[0.0, 0.05], [0.0, 0.2]]),
        qd=torch.tensor([[0.3, -0.5], [1.0, 1.0]]),
    )
    zeros = torch.zeros(2, 2)

    def step(mask):
        future = {k: v[:, None] for k, v in state.items()}
        task.analytics(state, state, future, zeros, zeros, zeros)
        proxies.add(torch.tensor(mask))

    step([True, True])
    state["qd"].fill_(9.0)
    state["q"][:, 1] = 0.2
    step([False, True])
    a, b = proxies.finish([1, 2])
    assert a["foot_support_proxy_samples"] == 2
    assert a["foot_slip_proxy_mps"] == pytest.approx(0.4)
    assert a["self_contact_proxy_rate"] == 1.0
    assert b["foot_slip_proxy_mps"] is None and b["self_contact_proxy_rate"] == 0
    # Macro averages give equal clip weights. The worst 1% rounds up.
    base = dict(complete=False, coverage=0.1, normalized_return=1.0)
    rows = [{**base, **b} for _ in range(99)]
    metrics = summary(
        rows + [{**base, **a, "normalized_return": v} for v in (-0.1, 0.3)], invalid=0
    )
    assert metrics["worst_1pct_reward"] == pytest.approx(0.1)
    assert metrics["foot_slip_proxy_mps_count"] == 2
    assert metrics["self_contact_proxy_rate"] == pytest.approx(2 / 101)


def test_usable_terminal_successor_is_measured_but_does_not_complete() -> None:
    from embodichain.extensions.tasks.locomotion.tracking.evaluation.metrics import (
        clip_metrics,
    )

    row = clip_metrics(
        {"root_pos": torch.tensor(0.25), "body_pos": torch.tensor(0.04)},
        np.array([[0.0, 0.0, 0.0], [0.3, 0.4, 0.0]]),
        0.02,
        1,
        True,
    )
    assert row["coverage"] == 1.0 and not row["complete"]
    assert row["root_xy_rmse_m"] == pytest.approx(0.5)
    assert row["tracking_rmse"] == pytest.approx({"root_pos": 0.5, "body_pos": 0.2})


def test_tracking_discount_rejects_singular_sampling_normalization() -> None:
    from embodichain.extensions.tasks.locomotion.tracking._deployment import (
        TrackingOptions,
    )

    with pytest.raises(ValueError, match="discount"):
        TrackingOptions(gamma=1.0)


def test_drift_uses_vector_differences_and_reached_frames() -> None:
    from embodichain.extensions.tasks.locomotion.tracking.evaluation.drift import (
        root_drift,
        summarize_drift,
    )

    t = np.arange(6001) * 0.02
    error = np.stack((3 + t * 0.03, 4 + t * 0.04, np.full_like(t, -0.25)), axis=-1)
    full = root_drift(error, 0.02)
    assert full["root_z_rmse_m"] == pytest.approx(0.25)
    assert full["root_xy_rmse_m"] == pytest.approx(
        np.linalg.norm(5 + 0.05 * t[1:]) / np.sqrt(len(t) - 1)
    )
    assert full["xy_drift_120s_m"] == pytest.approx(11.0)
    for label, seconds in (("500ms", 0.5), ("2s", 2), ("5s", 5)):
        assert full[f"xy_disp_rmse_{label}_m"] == pytest.approx(seconds * 0.05)
    short = root_drift(error[:1500], 0.02)
    assert short["xy_drift_30s_m"] is None
    summary = summarize_drift([short, full])
    assert summary["xy_drift_30s_m_count"] == 1
    assert summary["xy_drift_30s_m"] == pytest.approx(6.5)
    assert root_drift(error[:1], 0.02)["root_xy_rmse_m"] is None
    opposite = np.array([[1.0, 0.0, 0.0]] * 25 + [[-1.0, 0.0, 0.0]])
    assert root_drift(opposite, 0.02)["xy_disp_rmse_500ms_m"] == 2.0


def test_contact_return_includes_unfinished_suffix() -> None:
    """One perfect step out of two earns exactly half of the reference maximum."""
    original = SimpleNamespace(
        cfg=SimpleNamespace(control_dt=0.02),
        max_step_reward=1.0,
        reward=lambda *_: (torch.ones(1), None),
    )
    state = {"q": torch.zeros(1, 2), "w": torch.zeros(1, 3)}
    action = torch.zeros(1, 2)
    assert contact_score(
        original, state, state, action, action, torch.ones(2), 2
    ) == pytest.approx(0.5)


def test_signed_turn_and_strict_gate() -> None:
    x = np.zeros((111, 75))
    x[:, 3:7] = Rotation.from_euler(
        "z", np.linspace(0, -2 * np.pi, len(x))[:, None]
    ).as_quat()[:, [3, 0, 1, 2]]
    assert turn_scores(x, x)[0]["passed"]
    assert not turn_scores(x[::-1], x)[0]["passed"]
    assert turn_scores(x[:90], x)[0]["actual"] is None
    row = dict(
        clip="clip",
        coverage=1.0,
        complete=True,
        turns=[],
        head_contact_frames=0,
        tracking_rmse={"root_pos": 0.05, "root_ori": np.deg2rad(3.0)},
        joint_rmse_rad=0.1,
        slip_mps=0.05,
        normalized_return=0.93,
        contact_return=0.92,
    )
    rows = [dict(row) for _ in range(40)]
    rows[0]["turns"] = [dict(actual=-360.0, passed=True)] * 95
    gym = deployment(_recipe()).gym
    extensions = gym["env"]["extensions"]
    protocol = contact_protocol(extensions)
    assert protocol.to_dict() == extensions["motion_evaluation"]

    def summary(clips, *, full=True):
        return summarize_tracking(clips, [8] * 51, full=full, protocol=protocol)

    from embodichain.extensions.tasks.locomotion.tracking.evaluation.protocol import (
        checkpoint_rank,
    )

    contact = summary(rows)
    basic = summarize_tracking(rows, [], full=True, protocol=None)
    assert contact["qualified"]
    assert contact["contact_return"] == pytest.approx(0.92)
    assert contact["reward"] == pytest.approx(0.93)
    assert checkpoint_rank(contact) == checkpoint_rank(basic)
    invalid = dict(row, complete=False, end_reasons=["invalid_transition"])
    assert summarize_tracking([invalid], [], full=True, protocol=None)["invalid"] == 1
    assert not summary([dict(r, contact_return=0.0) for r in rows])["qualified"]
    assert not summary(rows, full=False)["qualified"]
    extra = dict(row, complete=False, coverage=0.01, normalized_return=0.0)
    assert not summary(rows + [extra])["qualified"]
    rows[0]["head_contact_frames"] = 1
    assert not summary(rows)["qualified"]
    # A smaller dataset can declare its own counts. Geometry never enables a gate.
    extensions["motion_evaluation"].update(clips=1, turns=0)
    protocol = contact_protocol(extensions)
    assert summary([row])["qualified"]
    extensions.pop("motion_evaluation")
    protocol = contact_protocol(extensions)
    assert "qualified" not in summary(rows)


@pytest.mark.parametrize("h1", [True, False])
def test_portable_replay_frame_origin(tmp_path, h1: bool) -> None:
    path = tmp_path / "recording.npz"
    dof = 31 if h1 else 29
    x = np.zeros((3, 1, 18 + 2 * dof))
    from embodichain.extensions.robots.motion import load_tracking_profile
    from embodichain.extensions.tasks.locomotion.tracking.evaluation.rollout import (
        record_trajectory,
    )

    key = "dexforce/h1" if h1 else "unitree/g1"
    profile = load_tracking_profile(key)
    env = SimpleNamespace(
        profile_key=key,
        profile=profile,
        names=profile.joint_names,
        step_dt=0.02,
        motion=SimpleNamespace(names=["clip"]),
    )
    record_trajectory(path, env, x, x, np.ones((3, 1), bool))
    args = replay.build_parser().parse_args([str(path), "--output", "demo.mp4"])
    data = replay._load(args)
    assert data["profile"].robot == profile.robot
    assert data["clips"][0]["first_frame"] == 0


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.subprocess_sim
@pytest.mark.usefixtures("h1_motion_asset")
def test_h1_training_boundaries(tmp_path) -> None:
    """Train and resume on one synthetic two-second clip."""
    import subprocess

    from embodichain.data_pipeline.datasets import MotionLibrary
    from embodichain.extensions.robots.motion import load_tracking_profile

    joints = load_tracking_profile("dexforce/h1").joint_names

    poses = np.zeros((100, 38), np.float32)
    poses[:, 2] = 1.065
    poses[:, 6] = 1
    MotionLibrary(
        poses, np.zeros((100, 37), np.float32), [100], ["stand"], joints, 50.0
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
    from embodichain.extensions.tasks.locomotion.tracking._storage.checkpoint import (
        load_evaluation_state,
    )

    from embodichain.extensions.tasks.locomotion.tracking.evaluation.rollout import (
        load_policy,
    )
    from embodichain.extensions.tasks.locomotion.tracking._training.session import (
        TrackingSession,
    )

    import math

    root = Path(directory)
    for name in ("supermimic", "blinkmimic", "xmimic_v2"):
        cfg = _recipe(name)
        # The fixed single-clip deployment never needs an environment RNG.
        fixed = name == "supermimic"
        cfg["trainer"]["num_envs"] = 1 if fixed else 8
        flow = cfg["workflow"]
        if fixed:
            flow["task_options"].update(
                fixed_clip_assignment=True,
                adaptive_sampling=False,
                random_start=False,
                reset_noise=False,
                domain_randomization=False,
            )
        flow["learning_batch"] = 8
        flow["paired_ablation"] = name == "xmimic_v2"
        execution = flow["execution"]
        execution["compile_mode"] = None
        flow["method"]["world_model"].update(hidden_dims=[32, 32], amp_bfloat16=False)
        flow["horizon"] = 4
        if name == "blinkmimic":
            execution["fit_cuda_graph"] = False
        flow.update(
            wm_horizon=2,
            wm_batch=8,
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
        gym = deployment(cfg).gym
        offsets = [1, 2, 3, 4, 5]
        gym["env"]["extensions"]["motion_tracking"].update(
            task=dict(future_offsets=offsets, align_body_velocity_heading=True),
            observation_noise=False,
        )
        path = root / "preview.json"
        path.write_text(json.dumps(gym))
        cfg["trainer"]["gym_config"] = str(path)
        flow["motion_path"] = str(root / "motion.npz")
        run = TrackingSession(cfg, deployment(cfg), root)
        assert run.config["workflow"]["learning_batch"] == run.imagined.num_envs == 8
        assert not run.env.motion_cfg.observation_noise
        assert not run.imagined.cfg.observation_noise
        run.initialize_world()
        assert all(
            run.execution_report()[stage] == "not_run"
            for stage in ("fit", "replay", "actor_optimizer", "world_model_optimizer")
        )
        e = run.env
        try:
            before = run.policy.actor.decoder[-1].weight.detach().clone()
            while run.schedule.policy_updates < 1:
                first = run.update()
            assert run.policy.cfg.goal_dim == 385
            assert not torch.equal(before, run.policy.actor.decoder[-1].weight)
            assert (
                first["physical_steps"]
                == (16 + math.ceil(1 / flow["updates_per_collect"])) * e.num_envs
            )
            assert first["imagined_steps"] == 4 * 8
            assert run.snapshot()["identity"]["observation"]["reference_displacement"]
            if flow["paired_ablation"]:
                # Trigger a real APG rejection at the session boundary. The CLI
                # deliberately aborts unhealthy runs before writing a checkpoint.
                hook = run.policy.actor.decoder[-1].weight.register_hook(
                    lambda grad: torch.full_like(grad, float("nan"))
                )
                try:
                    while run.schedule.policy_updates < 2:
                        run.update()
                finally:
                    hook.remove()
                assert run.trainer.num_skipped_updates == 1
                assert run.learning.ema.n_averaged.item() == 1
            boundary = run.schedule.policy_updates
            run.checkpoint(root / "latest.pt")
            full = load_evaluation_state(root / "latest.pt")
            if fixed:
                assert full["simulation"]["environment_rng"] == {}
            assert ("ema" in full) == (name != "supermimic")
            run.save_policy(root / "policy.pt")
            exported = load_evaluation_state(root / "policy.pt")
            torch.testing.assert_close(
                full["policy"], exported["policy"], rtol=0, atol=0
            )
            for stage in ("fit", "replay", "world_model_optimizer"):
                flag = "optimizer" if stage == "world_model_optimizer" else stage
                assert (full["execution"][stage] == "cuda_graph") == execution[
                    flag + "_cuda_graph"
                ]
            # Graph choices are invocation-local, including a change in the fitting learner.
            execution["fit_cuda_graph"] = not execution["fit_cuda_graph"]
            execution["optimizer_cuda_graph"] = False
            execution["replay_cuda_graph"] = not execution["replay_cuda_graph"]
            e.reset()
            saved = run.policy.actor.decoder[-1].weight.detach().clone()
            run.close()
            cfg = json.loads(json.dumps(cfg))
            cfg["workflow"]["source_preset"] = "independent-run"
            cfg = compose(cfg, root)
            resumed = TrackingSession(
                cfg, deployment(cfg), root, resume=root / "latest.pt"
            )
            e = resumed.env
            assert resumed.index == math.ceil(boundary / flow["updates_per_collect"])
            assert resumed.snapshot()["method"] == name
            assert resumed.workflow["source_preset"] == name
            assert resumed.trainer.num_skipped_updates == boundary - 1
            for stream, gen in resumed.paired_generators.items():
                assert torch.equal(
                    gen.get_state(), run.paired_generators[stream].get_state()
                )
            torch.testing.assert_close(saved, resumed.policy.actor.decoder[-1].weight)
            assert (
                resumed.run_id == run.run_id
                and resumed.snapshot()["run_id"] == run.run_id
            )
            assert resumed.schedule.policy_updates == boundary
            assert resumed.replay.size == 0
            credit = resumed.schedule.credit
            resumed.initialize_world()
            assert resumed.schedule.credit == credit
            assert resumed.replay.size == 16
            assert resumed.fitter.learner.num_updates == boundary * 4
            while resumed.schedule.policy_updates <= boundary:
                second = resumed.update()
            assert resumed.fitter.learner.num_updates == (boundary + 1) * 4
            observed = resumed.execution_report()
            for stage in ("fit", "replay"):
                assert (observed[stage] == "cuda_graph") == execution[
                    stage + "_cuda_graph"
                ]
            assert observed["world_model_optimizer"] == "eager (graph disabled)"
            assert (
                resumed.index
                == math.ceil((boundary + 1) / flow["updates_per_collect"] - 1e-12)
                and second["physical_steps"] > first["physical_steps"]
            )
            assert all(np.isfinite(v) for v in second.values())
            resumed.checkpoint(root / "after.pt")
            resumed.save_policy(root / "policy.pt")
            after = load_evaluation_state(root / "after.pt")
            snapshot = load_evaluation_state(root / "policy.pt")
            torch.testing.assert_close(
                after["policy"], snapshot["policy"], rtol=0, atol=0
            )
            if "ema" in after:
                assert after["ema"]["n_averaged"].item() == 2
                assert any(
                    not torch.equal(
                        snapshot["policy"]["actor." + key], value.detach().cpu()
                    )
                    for key, value in resumed.policy.actor.named_parameters()
                )
            assert snapshot["identity"]["observation"]["future_offsets"] == tuple(
                offsets
            )
            policy = load_policy(e, snapshot["policy"])
            assert policy.actor(e.get_obs()["policy"]).shape == (e.num_envs, 31)
            if name == "supermimic":
                contact = physical.score(e, policy, max_steps=3)
                assert contact["protocol"]["protocol"] == "task"
                assert contact["protocol"]["contact"]["protocol"] == "contact"
                assert "contact_return" in contact["metrics"]
                assert not contact["metrics"]["qualified"]
                e.cfg.extensions.pop("motion_evaluation")
                task = physical.score(e, policy, max_steps=3)
                assert "qualified" not in task["metrics"]
                assert task["metrics"]["reward"] == pytest.approx(
                    task["clips"][0]["normalized_return"]
                )
            state = torch.load(
                root / "latest.pt", weights_only=True, map_location="cpu"
            )
            current = resumed.policy.actor.decoder[-1].weight.detach().clone()
            group = state["algorithm"]["optimizer"]["param_groups"][0]
            group["param_names"].reverse()
            torch.save(state, root / "mismatch.pt")
            with pytest.raises(ValueError, match="optimizer parameter layout"):
                resumed.checkpoints.restore(root / "mismatch.pt", resumed.identity)
            assert torch.equal(current, resumed.policy.actor.decoder[-1].weight)
            assert resumed.schedule.policy_updates == boundary + 1
            group["param_names"].reverse()
            adam = state["algorithm"]["optimizer"]["param_groups"][-1]
            original = adam["betas"]
            adam["betas"] = (0.5, 0.8)
            torch.save(state, root / "mismatch.pt")
            with pytest.raises(ValueError, match="betas"):
                resumed.checkpoints.restore(root / "mismatch.pt", resumed.identity)
            adam["betas"] = original
            state["identity"]["solver_steps"] += 1
            torch.save(state, root / "mismatch.pt")
            with pytest.raises(ValueError, match="identity"):
                resumed.checkpoints.restore(root / "mismatch.pt", resumed.identity)
        finally:
            e.close()
