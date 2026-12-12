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

import json
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from embodichain.lab.gym.envs.episode_context import EpisodeContext
from embodichain.lab.gym.envs.managers.record import record_camera_data_async

from embodichain.lab.gym.envs.managers import FunctorCfg
from embodichain.lab.gym.envs.managers.record import record_camera_data
from embodichain.lab.sim.sensors import CameraCfg


class _CameraHandle:
    group_id = 7
    group_ids = (7, 8)


class _Simulation:
    def __init__(self) -> None:
        self.camera = _CameraHandle()
        self.sensor_cfg: CameraCfg | None = None

    def add_sensor(self, sensor_cfg: CameraCfg) -> _CameraHandle:
        self.sensor_cfg = sensor_cfg
        return self.camera


class _Environment:
    def __init__(self) -> None:
        self.sim = _Simulation()
        self.camera_group_ids: list[int] = []

    def add_camera_group_id(self, group_id: int) -> None:
        self.camera_group_ids.append(group_id)


def test_record_camera_is_marked_for_visualization() -> None:
    env = _Environment()
    cfg = FunctorCfg(func=record_camera_data, params={"name": "episode_camera"})

    record_camera_data(cfg, env)

    assert env.sim.sensor_cfg is not None
    assert env.sim.sensor_cfg.visualization_role == "record"
    assert env.camera_group_ids == [7, 8]


@pytest.mark.parametrize("kind", [record_camera_data, record_camera_data_async])
def test_disabled_outcomes_reject_camera_recorder_before_sensor_creation(kind):
    env = _Environment()
    env.cfg = SimpleNamespace(record_episode_outcomes=False)
    with pytest.raises(ValueError, match="record_episode_outcomes=False"):
        kind(FunctorCfg(func=kind), env)
    assert env.sim.sensor_cfg is None


@pytest.mark.parametrize("fps", [0, -1, float("nan"), float("inf")])
def test_invalid_recording_rate_does_not_create_camera(fps):
    env = _Environment()
    cfg = FunctorCfg(func=record_camera_data, params={"name": "camera", "fps": fps})
    with pytest.raises(ValueError, match="fps"):
        record_camera_data(cfg, env)
    assert env.sim.sensor_cfg is None


@pytest.fixture
def camera_env():
    context = EpisodeContext(4)
    context._begin_episode([0, 1, 2, 3])
    context._finish_initialization([0, 1, 2, 3])
    rgb = torch.stack([torch.full((4, 6, 4), i, dtype=torch.uint8) for i in range(4)])
    camera = SimpleNamespace(
        group_ids=(1, 2), update=lambda **kwargs: None, get_data=lambda: {"color": rgb}
    )
    env = SimpleNamespace(
        num_envs=4,
        device=torch.device("cpu"),
        episode_context=context,
        sim=SimpleNamespace(
            add_sensor=lambda **kwargs: camera, render_camera_group=lambda groups: None
        ),
        add_camera_group_id=lambda group_id: None,
    )
    return env, rgb


def test_camera_recording_uses_control_rate_and_renders_current_state(
    camera_env, tmp_path, monkeypatch
):
    from embodichain.lab.gym.envs.managers import record

    env, _ = camera_env
    env.control_frequency = 40.0
    rendered = []
    env.sim.render_camera_group = rendered.append
    rates = []

    def save(frames, directory, name, fps):
        rates.append(fps)
        (Path(directory) / (name + ".mp4")).write_bytes(b"video")

    monkeypatch.setattr(record, "images_to_video", save)
    recorder = record_camera_data(
        FunctorCfg(
            func=record_camera_data,
            params={"name": "camera", "save_path": str(tmp_path), "fps": None},
        ),
        env,
    )
    recorder(env, [0], name="camera", fps=None)
    recorder.save_and_clear([0])
    assert rendered == [[1, 2]]
    assert rates == [40.0]


@pytest.mark.parametrize("kind", [record_camera_data, record_camera_data_async])
def test_videos_commit_valid_rows_and_keep_other_live_buffers(
    camera_env, kind, tmp_path, monkeypatch
):
    from embodichain.lab.gym.envs.managers import record

    env, rgb = camera_env
    writes = []

    def save(frames, directory, name, fps):
        writes.append((name, [frame.copy() for frame in frames]))
        (Path(directory) / (name + ".mp4")).write_bytes(b"video")

    monkeypatch.setattr(record, "images_to_video", save)
    recorder = kind(
        FunctorCfg(func=kind, params={"name": "camera", "save_path": str(tmp_path)}),
        env,
    )
    recorder(env, None, name="camera")
    rgb.fill_(99)
    with env.episode_context.check("layout", [3]) as finish:
        finish(accepted=False, reasons="no layout")
    recorder.save_and_clear([1, 3])
    assert [len(row) for row in recorder._frames_list] == [1, 0, 1, 1]
    recorder.save_and_clear([3], purpose="diagnostic")
    recorder.discard_and_clear([0])
    assert len(recorder._frames_list[2]) == 1
    recorder.finalize()
    recorder.close()
    assert len(writes) == 2
    assert sorted(int(frames[0][0, 0, 0]) for _, frames in writes) == [1, 3]
    normal = list((tmp_path / "env_001").glob("*.json"))
    diagnostic = list((tmp_path / "diagnostics/env_003").glob("*.json"))
    assert len(normal) == len(diagnostic) == 1
    assert json.loads(normal[0].read_text())["episode_context"]["recordable"]
    assert not json.loads(diagnostic[0].read_text())["episode_context"]["recordable"]
    assert json.loads(diagnostic[0].read_text())["artifact_purpose"] == "diagnostic"
    assert not (tmp_path / "env_002").exists()


@pytest.mark.parametrize("retry", ["save_and_clear", "flush"])
def test_sync_video_io_failure_retains_owned_job_for_retry(
    camera_env, tmp_path, monkeypatch, retry
):
    from embodichain.lab.gym.envs.managers import record

    env, rgb = camera_env
    recorder = record_camera_data(
        FunctorCfg(
            func=record_camera_data,
            params={"name": "camera", "save_path": str(tmp_path)},
        ),
        env,
    )
    recorder(env, [3], name="camera")
    calls = []
    failures = 2 if retry == "flush" else 1

    def save(frames, directory, name, fps):
        calls.append(name)
        if len(calls) <= failures:
            raise OSError("disk full")
        assert np.all(frames[0] == 3)
        (Path(directory) / (name + ".mp4")).write_bytes(b"video")

    monkeypatch.setattr(record, "images_to_video", save)
    with pytest.raises(OSError, match="disk full"):
        recorder.save_and_clear([3])
    assert len(recorder._jobs) == 1
    rgb.fill_(99)
    if retry == "flush":
        with pytest.raises(OSError, match="disk full"):
            recorder.flush()
        recorder.flush()
    else:
        recorder.save_and_clear([3])
    recorder.finalize()
    assert calls == ["episode_000000_camera"] * (failures + 1)
    assert not recorder._jobs
    assert len(list(tmp_path.rglob("*.mp4"))) == 1


@pytest.mark.parametrize(
    "source", ["cpu", "numpy", pytest.param("cuda", marks=pytest.mark.gpu)]
)
def test_async_writer_owns_frames_and_provenance_before_partial_reset(
    camera_env, tmp_path, monkeypatch, source
):
    from embodichain.lab.gym.envs.managers import record

    env, rgb = camera_env
    rgb = rgb.numpy() if source == "numpy" else rgb.to(source)
    entered, release = threading.Event(), threading.Event()

    def save(frames, directory, name, fps):
        entered.set()
        assert release.wait(timeout=5)
        assert len(frames) == 2
        for frame, expected in zip(frames, [1, 7]):
            np.testing.assert_array_equal(
                frame, np.full((4, 6, 3), expected, dtype=np.uint8)
            )
        (Path(directory) / (name + ".mp4")).write_bytes(b"video")

    monkeypatch.setattr(record, "images_to_video", save)
    recorder = record_camera_data_async(
        FunctorCfg(
            func=record_camera_data_async,
            params={"name": "camera", "save_path": str(tmp_path)},
        ),
        env,
    )
    recorder.camera.get_data = lambda: {"color": rgb}
    recorder(env, [1], name="camera")
    rgb[1] = 7
    recorder(env, [1], name="camera")
    recorder.save_and_clear([1])
    try:
        assert entered.wait(timeout=5)
        env.episode_context._begin_episode([1])
        env.episode_context._finish_initialization([1])
        rgb[1] = 9
        recorder(env, [1], name="camera")
        recorder.discard_and_clear([1])
        rgb[:] = 99
    finally:
        release.set()
        recorder.finalize()
    sidecar = json.loads(next(tmp_path.rglob("*.json")).read_text())
    assert sidecar["episode_context"]["episode"] == 0
    assert env.episode_context.snapshot([1])[0]["episode"] == 1


@pytest.mark.parametrize("kind", [record_camera_data, record_camera_data_async])
def test_close_discards_uncommitted_rows(camera_env, kind, tmp_path, monkeypatch):
    from embodichain.lab.gym.envs.managers import record

    env, _ = camera_env
    monkeypatch.setattr(
        record,
        "images_to_video",
        lambda *a, **k: pytest.fail("Close committed live frames"),
    )
    recorder = kind(
        FunctorCfg(func=kind, params={"name": "camera", "save_path": str(tmp_path)}),
        env,
    )
    recorder(env, None, name="camera")
    recorder.finalize()
    recorder.finalize()
    assert not any(recorder._frames_list)
    assert not list(tmp_path.rglob("*.mp4"))


@pytest.mark.parametrize("retry", ["save_and_clear", "flush"])
def test_async_failed_video_retries_with_owned_episode_identity(
    camera_env, tmp_path, monkeypatch, retry
):
    from embodichain.lab.gym.envs.managers import record

    env, rgb = camera_env
    calls = []

    def save(frames, directory, name, fps):
        calls.append(name)
        if len(calls) == 1:
            raise OSError("disk full")
        assert np.all(frames[0] == 3)
        (Path(directory) / (name + ".mp4")).write_bytes(b"video")

    monkeypatch.setattr(record, "images_to_video", save)
    recorder = record_camera_data_async(
        FunctorCfg(
            func=record_camera_data_async,
            params={"name": "camera", "save_path": str(tmp_path)},
        ),
        env,
    )
    try:
        recorder(env, [3], name="camera")
        recorder.save_and_clear([3])
        with pytest.raises(OSError, match="disk full"):
            next(iter(recorder._futures.values())).result(timeout=5)
        env.episode_context._begin_episode([3])
        env.episode_context._finish_initialization([3])
        rgb.fill_(99)
        # The first caller observes the failed future; the explicit retry uses
        # the owned old job even after the live environment starts episode 1.
        retry_write = (
            recorder.flush if retry == "flush" else lambda: recorder.save_and_clear([3])
        )
        with pytest.raises(OSError, match="disk full"):
            retry_write()
        assert len(recorder._jobs) == 1
        retry_write()
    finally:
        recorder.finalize()
    assert calls == ["episode_000000_camera", "episode_000000_camera"]
    assert len(list(tmp_path.rglob("*.mp4"))) == 1
    sidecar = json.loads(next(tmp_path.rglob("*.json")).read_text())
    assert sidecar["episode_context"]["episode"] == 0


def test_async_finalize_preserves_other_committed_rows_after_retry_failure(
    camera_env, tmp_path, monkeypatch
):
    from embodichain.lab.gym.envs.managers import record

    env, _ = camera_env
    written = []

    def save(frames, directory, name, fps):
        row = int(frames[0][0, 0, 0])
        written.append(row)
        if row == 0:
            raise OSError("row zero write failed")
        (Path(directory) / (name + ".mp4")).write_bytes(b"video")

    monkeypatch.setattr(record, "images_to_video", save)
    recorder = record_camera_data_async(
        FunctorCfg(
            func=record_camera_data_async,
            params={"name": "camera", "save_path": str(tmp_path)},
        ),
        env,
    )
    try:
        recorder(env, [0], name="camera")
        recorder.save_and_clear([0])
        with pytest.raises(OSError, match="row zero"):
            next(iter(recorder._futures.values())).result(timeout=5)
        recorder(env, [1], name="camera")
        with pytest.raises(OSError, match="row zero"):
            recorder.save_and_clear([1])
    finally:
        with pytest.raises(OSError, match="row zero"):
            recorder.finalize()

    assert written.count(1) == 1
    assert recorder._receipts[(1, 0, "recording")] == 1
    assert (1, 0, "recording") not in recorder._jobs
    sidecar = json.loads(next((tmp_path / "env_001").glob("*.json")).read_text())
    assert sidecar["env_id"] == 1
    assert sidecar["episode_context"]["episode"] == 0
    assert len(list((tmp_path / "env_001").glob("*.mp4"))) == 1


@pytest.mark.parametrize("kind", [record_camera_data, record_camera_data_async])
def test_flush_keeps_uncommitted_frames_and_allows_later_episodes(
    camera_env, kind, tmp_path, monkeypatch
):
    from embodichain.lab.gym.envs.managers import record

    env, rgb = camera_env
    writes = []

    def save(frames, directory, name, fps):
        writes.append([int(frame[0, 0, 0]) for frame in frames])
        (Path(directory) / (name + ".mp4")).write_bytes(b"video")

    monkeypatch.setattr(record, "images_to_video", save)
    recorder = kind(
        FunctorCfg(func=kind, params={"name": "camera", "save_path": str(tmp_path)}),
        env,
    )
    try:
        recorder(env, [1, 2], name="camera")
        recorder.save_and_clear([1])
        recorder.flush()
        assert writes == [[1]]
        assert len(list((tmp_path / "env_001").glob("*.json"))) == 1
        assert not (tmp_path / "env_002").exists()

        env.episode_context._begin_episode([1])
        env.episode_context._finish_initialization([1])
        rgb[1].fill_(7)
        rgb[2].fill_(9)
        recorder(env, [1, 2], name="camera")
        recorder.save_and_clear([1, 2])
        recorder.flush()
        recorder.flush()
        # Row 1 starts a fresh episode; row 2 retains its earlier live frame.
        assert sorted(writes) == [[1], [2, 9], [7]]
        assert len(list((tmp_path / "env_001").glob("*.json"))) == 2
        assert len(list((tmp_path / "env_002").glob("*.json"))) == 1
    finally:
        recorder.finalize()


@pytest.mark.parametrize("kind", [record_camera_data, record_camera_data_async])
def test_reset_seeds_authoritative_camera_first_frame_only_for_selected_rows(
    camera_env, kind, tmp_path
):
    from embodichain.lab.gym.envs.embodied_env import EmbodiedEnv

    env, rgb = camera_env
    recorder = kind(
        FunctorCfg(func=kind, params={"name": "camera", "save_path": str(tmp_path)}),
        env,
    )
    try:
        recorder(env, None, name="camera")
        rgb[1].fill_(7)
        rgb[3].fill_(8)
        env.cfg = SimpleNamespace(events=True)
        env.event_manager = SimpleNamespace(
            _mode_functor_cfgs={
                "interval": [SimpleNamespace(func=recorder, params={"name": "camera"})]
            }
        )
        seeded = []
        env._seed_recording_state = lambda obs, ids: seeded.append(ids.tolist())
        EmbodiedEnv._after_episode_reset(env, object(), torch.tensor([3, 1]))
        assert seeded == [[3, 1]]
        assert [len(frames) for frames in recorder._frames_list] == [1, 1, 1, 1]
        assert [int(frames[0][0, 0, 0]) for frames in recorder._frames_list] == [
            0,
            7,
            2,
            8,
        ]
        assert env._active_task_program_bridge is None
    finally:
        recorder.finalize()
