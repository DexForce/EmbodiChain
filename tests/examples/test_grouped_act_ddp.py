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

"""Grouped ACT routing, weighted DDP updates and supply evidence."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import timedelta
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from tensordict import TensorDict
from torch.nn.parallel import DistributedDataParallel

from examples.learning.act._grouped_ddp import (
    BatchTransfer,
    IMAGE,
    MaskedACTLoss,
    QPOS,
    RGB,
    RankFailure,
    Ranks,
    training_batch,
)
from examples.learning.act import paired_grouped
from examples.learning.act.audit_grouped import _audit, _audit_draws, _audit_supply
from examples.learning.act._grouped_replay import GroupReplay
from examples.learning.act.grouped import _calibration_stats, _inputs, _scene_shard


class _TinyACT(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(0.5, dtype=torch.float64))
        self.config = SimpleNamespace(image_features=(), use_vae=True, kl_weight=0.2)

    def model(self, batch: dict):
        feature = batch["feature"] * self.weight
        return feature[:, None, :].expand(-1, 2, -1), (
            feature,
            torch.zeros_like(feature),
        )


def _peer(rank: int, store: Path) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=store.as_uri(),
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=25),
    )
    try:
        ranks = Ranks(torch.device("cpu"), dist.group.WORLD)
        for layout in ("per-rank", "shared"):
            commits = []
            sample_size = 4 if layout == "shared" else 2
            start = 0 if layout == "shared" else 2 * rank
            transfer = BatchTransfer(ranks, 2, [RGB]) if layout == "shared" else None
            storage = None
            for step in range(3):

                @contextmanager
                def draw():
                    ids = torch.arange(start, start + sample_size)
                    sample = TensorDict(
                        {
                            RGB: (ids + 10 * step).to(torch.uint8).reshape(-1, 1),
                            "actions": torch.zeros(sample_size, 2, 1),
                            "action_is_pad": torch.zeros(
                                sample_size, 2, dtype=torch.bool
                            ),
                            "ods_episode_id": ids,
                        },
                        batch_size=[sample_size],
                    )
                    yield sample
                    commits.extend(sample["ods_episode_id"].tolist())

                source = draw if layout == "per-rank" or rank == 0 else None
                aborted = False
                try:
                    with training_batch(ranks, source, transfer, {}) as batch:
                        with ranks.stage("optimizer"):
                            assert batch["ods_episode_id"].tolist() == [
                                rank * 2,
                                rank * 2 + 1,
                            ]
                            assert batch[RGB].flatten().tolist() == [
                                rank * 2 + 10 * step,
                                rank * 2 + 1 + 10 * step,
                            ]
                            if rank == 1 and transfer is not None:
                                pointer = batch[RGB].data_ptr()
                                if storage is None:
                                    storage = pointer
                                assert storage == pointer
                            if step == 2 and rank == 1:
                                raise ValueError("injected update error")
                except RankFailure as error:
                    assert step == 2 and "injected update error" in str(error)
                    aborted = True
                assert aborted == (step == 2)
            assert commits == (
                list(range(start, start + sample_size)) * 2 if source else []
            )

        native = _TinyACT()
        model = DistributedDataParallel(MaskedACTLoss(native, 2))
        feature = torch.tensor([[2.0], [4.0], [6.0], [8.0]], dtype=torch.float64)
        valid = torch.tensor(
            [[True, True], [True, False], [True, False], [True, False]]
        )
        part = slice(2 * rank, 2 * (rank + 1))
        local = {
            "feature": feature[part],
            "action": torch.zeros(2, 2, 1, dtype=torch.float64),
            "action_is_pad": ~valid[part],
        }
        model(local, ranks.sum_int(int(valid[part].sum()))).backward()

        weight = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
        prediction = weight * feature
        reference = (
            prediction.abs() * valid
        ).sum() / valid.sum() + 0.1 * prediction.square().mean()
        reference.backward()
        torch.testing.assert_close(native.weight.grad, weight.grad, atol=1e-12, rtol=0)
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not dist.is_gloo_available(), reason="The rank test requires Gloo")
def test_rank_delivery_commit_and_weighted_loss(tmp_path: Path) -> None:
    ctx = mp.get_context("spawn")
    ranks = [
        ctx.Process(target=_peer, args=(rank, tmp_path / "rendezvous"))
        for rank in range(2)
    ]
    try:
        for process in ranks:
            process.start()
        for process in ranks:
            process.join(45)
        assert [process.exitcode for process in ranks] == [0, 0]
    finally:
        for process in ranks:
            if process.is_alive():
                process.terminate()
                process.join(5)


@pytest.mark.parametrize("layout", ["per-rank", "shared"])
def test_audit_requires_release_for_each_authorized_generation(layout: str) -> None:
    count = 2 if layout == "per-rank" else 1
    width = 10 // count
    devices = [dict(rank=i, pid=100 + i, gpu_uuid=f"GPU-{i}") for i in range(2)]
    recipe = dict(world_size=2, producer_layout=layout, ranks=devices)
    steps = 400
    spec = dict(
        producer_envs=10, shared_slots=20, episodes=100, batch_size=32, draw_floor=192
    )
    producers = [
        dict(
            rank=i,
            pid=200 + i,
            gpu_uuid=devices[i]["gpu_uuid"],
            width=width,
            slots=2 * width,
            cap=10 * width,
            engine=dict(
                run_id=1000 + i,
                successful_episodes=3 * width,
                completed_generation=3,
                requested_generation=4,
                sampled_chunks=steps * 32 // count,
            ),
            releases=[
                dict(requested_generation=2, episode_ids=[], committed_draws=[]),
                dict(
                    requested_generation=3,
                    episode_ids=list(range(width)),
                    committed_draws=[192] * width,
                ),
                dict(
                    requested_generation=4,
                    episode_ids=list(range(width, 2 * width)),
                    committed_draws=[220] * width,
                ),
            ],
        )
        for i in range(count)
    ]
    supply = dict(
        step=steps,
        ranks=[dict(rank=i, committed_draws=steps * 16) for i in range(2)],
        producers=producers,
    )
    assert (
        _audit_supply(recipe, supply, spec) == ([192] * width + [220] * width) * count
    )
    missing = producers[-1]["releases"].pop()
    with pytest.raises(ValueError, match="incomplete release chain"):
        _audit_supply(recipe, supply, spec)
    producers[-1]["releases"].append(missing)
    producers[-1]["releases"][1]["committed_draws"][-1] = 191
    with pytest.raises(ValueError, match="committed-draw floor"):
        _audit_supply(recipe, supply, spec)


def test_retired_samples_commit_and_audit_separately() -> None:
    first = TensorDict({"ods_episode_id": torch.zeros(32, dtype=torch.long)}, [32])

    @contextmanager
    def live_batch(n, horizon, **kwargs):
        yield TensorDict({"ods_episode_id": torch.full((n,), 2)}, [n])

    engine = SimpleNamespace(
        group_batch=live_batch,
        try_refill_group_with_anchors=lambda *args, **kwargs: (3, (first,)),
    )
    sampler = GroupReplay(engine, 12, True, 4, 30, ["obs"], torch.Generator())
    assert sampler.refill() == 3
    with pytest.raises(ArithmeticError):
        with sampler.draw():
            raise ArithmeticError("failed optimizer")
    assert sampler.steps == []
    with sampler.draw() as batch:
        assert batch["ods_episode_id"].tolist() == [2, 2, 2, 0]
    assert sampler.steps == [([2, 2, 2], [0])]

    # First update earns the four live credits needed to displace episode 0.
    journal = dict(steps=[([0] * 4, []), *sampler.steps], release_before_step=[1, 2])
    spec = dict(retired_history=True, batch_size=4)
    release = dict(requested_generation=3, episode_ids=[0], committed_draws=[4])
    producer = dict(
        width=1,
        engine=dict(completed_generation=3),
        releases=[
            dict(requested_generation=2, episode_ids=[], committed_draws=[]),
            release,
        ],
    )
    supply = dict(step=2, producers=[producer])
    result = _audit_draws(journal, dict(world_size=1), supply, spec)
    assert (result["live_draws"], result["history_draws"]) == (7, 1)
    release["committed_draws"] = [5]
    with pytest.raises(ValueError, match="Release credits"):
        _audit_draws(journal, dict(world_size=1), supply, spec)


def test_legacy_audit_requires_pending_group_receipt(tmp_path: Path) -> None:
    spec = dict(
        producer_envs=2,
        shared_slots=4,
        batch_size=32,
        draw_floor=192,
        checkpoints=[],
        deadline_seconds=300,
        required_reserved_successes=95,
    )
    seed = 7
    releases = [
        dict(requested_generation=2, episode_ids=[], committed_draws=[]),
        dict(requested_generation=3, episode_ids=[0, 1], committed_draws=[192, 193]),
        dict(requested_generation=4, episode_ids=[2, 3], committed_draws=[200, 201]),
    ]
    # The old launcher took its snapshot before shutdown. A pending group can
    # contribute its accepted episodes before the published generation advances.
    supply = dict(
        step=100,
        first_update=1.0,
        releases=releases,
        engine=dict(
            completed_generation=3,
            requested_generation=4,
            successful_episodes=8,
            sampled_chunks=3200,
        ),
    )
    for name, data in {
        "recipe": dict(protocol=spec, seed=seed, gpu="0", source_hashes={}),
        "supply": supply,
        "development": [],
        "deadline": dict(budget_seconds=300, chosen=None),
        "metrics": dict(
            seed=seed, selected=None, reserved_successes=None, pass_gate=False
        ),
    }.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(data))

    assert _audit(tmp_path, spec, seed)["authorized_episode_replacements"] == 4

    releases.pop()
    (tmp_path / "supply.json").write_text(json.dumps(supply))
    with pytest.raises(ValueError, match="incomplete release chain"):
        _audit(tmp_path, spec, seed)


@pytest.mark.skipif(os.name != "posix", reason="The cold launcher uses Xvfb")
def test_paired_seed_launches_installed_example_outside_checkout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import embodichain

    source = Path(paired_grouped.__file__).parent
    installed = tmp_path / "prefix/share/embodichain/examples/learning/act"
    installed.mkdir(parents=True)
    for package in (installed, installed.parent, installed.parents[1]):
        (package / "__init__.py").touch()
    for name in (
        "timed_grouped.py",
        "grouped.py",
        "_environment.py",
        "_grouped_ddp.py",
        "_grouped_replay.py",
        "_study_panel.py",
    ):
        shutil.copyfile(source / name, installed / name)

    core = Path(embodichain.__file__).resolve().parent
    site = tmp_path / "prefix/lib/site-packages"
    site.mkdir(parents=True)
    (site / "embodichain").symlink_to(core, target_is_directory=True)
    dependency = site / "act_test_dependency.py"
    dependency.write_text("VALUE = 51\n")

    caller = tmp_path / "caller"
    caller.mkdir()
    (caller / "examples").mkdir()
    (caller / "examples/__init__.py").write_text(
        "raise AssertionError('caller examples shadowed the wheel')\n"
    )
    monkeypatch.chdir(caller)
    # Stand in for Xvfb and the GPUs while keeping the real cold launcher and
    # a fresh Python process with its inherited environment.
    xvfb = caller / "xvfb-run"
    xvfb.write_text('#!/bin/sh\nexec "$2" -B launch_probe.py\n')
    xvfb.chmod(0o755)
    (caller / "launch_probe.py").write_text(
        "import json\n"
        "from pathlib import Path\n"
        "from act_test_dependency import VALUE\n"
        "from examples.learning.act import grouped\n"
        "assert VALUE == 51\n"
        "Path('launch.json').write_text(json.dumps(grouped._source_hashes()))\n"
    )
    env = {
        **os.environ,
        "PATH": f"{caller}{os.pathsep}{os.environ['PATH']}",
        "PYTHONPATH": str(site),
        "CUDA_VISIBLE_DEVICES": "0,1",
    }
    env.pop("PYTHONSAFEPATH", None)
    monkeypatch.setattr(
        paired_grouped, "__file__", str(installed / "paired_grouped.py")
    )
    monkeypatch.setattr(paired_grouped, "_telemetry", lambda *_: None)
    root = tmp_path / "runs"
    root.mkdir()
    path, outcome = paired_grouped._run_seed(
        root,
        "A",
        7,
        Path("protocol.json"),
        Path("qualify.json"),
        env,
        {"deadline_seconds": 1},
        smoke=True,
    )
    assert outcome["returncode"] == 0, path.with_suffix(".log").read_text()
    hashes = json.loads((caller / "launch.json").read_bytes())
    assert str(installed / "grouped.py") in hashes
    engine = core / "data_pipeline/engine/data.py"
    assert hashes[str(engine)] == hashlib.sha256(engine.read_bytes()).hexdigest()


@pytest.mark.parametrize(
    ("has_wrapper", "panel", "expected_captures"),
    [
        (True, "development", [2, 4]),
        (True, "test", [1, 2, 3, 4]),
        (False, "development", [1, 2, 3, 4]),
    ],
)
def test_study_panel_captures_at_act_query_boundaries(
    has_wrapper: bool,
    panel: str,
    expected_captures: list[int],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from embodichain.extensions.models.policy import act
    from embodichain.lab.gym.envs import wrapper
    from examples.learning.act import _study_panel

    qpos = torch.zeros(1, 7)
    elapsed = 0
    captures = []
    flags = torch.zeros(1, dtype=torch.bool)

    def observation(capture: bool) -> dict:
        obs = {"robot": {"qpos": qpos}}
        if capture:
            obs["sensor"] = {
                "cam_high": {
                    "color": torch.full((1, 1, 1, 3), elapsed, dtype=torch.uint8)
                }
            }
        return obs

    capture = True

    def step(action):
        nonlocal elapsed, capture
        elapsed += 1
        if capture:
            captures.append(elapsed)
        info = {"success": flags, "metrics": {"distance_to_goal": torch.zeros(1)}}
        obs = observation(capture)
        capture = True
        return obs, torch.zeros(1), flags, flags, info

    class ChunkPolicy:
        metadata = {"schema": {}, "query_period": 2, "policy_sha256": "fixture"}

        def reset(self):
            self.actions = 0

        @property
        def needs_observation(self):
            return self.actions % 2 == 0

        def select_action(self, rgb, state):
            if self.needs_observation:
                assert rgb.flatten().tolist() == [self.actions] * 3
            else:
                assert rgb is None
            self.actions += 1
            return torch.zeros(1, 8)

    raw = SimpleNamespace(
        device=torch.device("cpu"),
        max_episode_steps=4,
        num_envs=1,
        single_action_space=SimpleNamespace(low=[-1.0] * 8, high=[1.0] * 8),
        sim=SimpleNamespace(
            get_rigid_object=lambda uid: SimpleNamespace(get_local_pose=lambda: qpos)
        ),
        goal_pose=torch.eye(4).unsqueeze(0),
    )
    env = SimpleNamespace(
        unwrapped=raw,
        reset=lambda **kwargs: (observation(True), {}),
        step=step,
    )

    def request_step_observation(mode):
        nonlocal capture
        assert mode == "proprio"
        capture = False

    if has_wrapper:

        def wrap(env):
            env.request_step_observation = request_step_observation
            return env

        monkeypatch.setattr(wrapper, "StepObservationWrapper", wrap, raising=False)
    else:
        monkeypatch.delattr(wrapper, "StepObservationWrapper", raising=False)
    monkeypatch.setattr(act, "load_act_policy", lambda *args, **kwargs: ChunkPolicy())
    monkeypatch.setattr(_study_panel, "schema_for_env", lambda env: {})
    monkeypatch.setattr(
        _study_panel, "_validate_policy_identity", lambda *a, **kw: None
    )

    _study_panel.score(env, Path("fixture"), [1], panel)
    assert captures == expected_captures


def test_calibration_merges_rank_frames_and_episode_lengths() -> None:
    first = {
        "state": torch.tensor([[0.0], [2.0]]),
        "action": torch.tensor([[1.0], [3.0]]),
        "frames": torch.arange(2),
        "lengths": torch.tensor([2]),
    }
    second = {
        "state": torch.tensor([[6.0]]),
        "action": torch.tensor([[8.0]]),
        "frames": torch.arange(1),
        "lengths": torch.tensor([1]),
    }
    stats, scale = _calibration_stats([first, second], elapsed=True)
    assert scale == 1
    torch.testing.assert_close(
        stats["observation.state"]["mean"], torch.tensor([8 / 3, 1 / 3])
    )
    torch.testing.assert_close(stats["action"]["mean"], torch.tensor([4.0]))


def test_grouped_inputs_pool_rgb_and_append_only_elapsed_progress() -> None:
    qpos = torch.arange(18, dtype=torch.float32).reshape(2, 9)
    pixels = torch.zeros(2, 8, 8, 4, dtype=torch.uint8)
    pixels[:, :4, :4, 0] = 255
    pixels[:, 4:, 4:, 1] = 255
    batch = {
        RGB: pixels,
        QPOS: qpos,
        "ods_frame_index": torch.tensor([1, 8]),
        "actions": torch.zeros(2, 30, 8),
        "action_is_pad": torch.zeros(2, 30, dtype=torch.bool),
    }
    inputs = _inputs(batch, "cpu", 4, 4.0)
    assert inputs[IMAGE].shape == (2, 3, 4, 4)
    torch.testing.assert_close(
        inputs["observation.state"],
        torch.cat((qpos, torch.tensor([[0.25], [1.0]])), dim=1),
    )


def test_scene_shards_reconstruct_the_original_attempt() -> None:
    seen = set()
    for seed in range(100, 500, 10):
        first = _scene_shard(seed, 10, 0, 5, True)
        second = _scene_shard(seed, 10, 5, 5, True)
        assert first + second == _scene_shard(seed, 10, 0, 10, True)
        assert {stratum for _, stratum in first + second} == set(range(10))
        ids = {scene for scene, _ in first + second}
        assert not ids & seen
        seen.update(ids)
