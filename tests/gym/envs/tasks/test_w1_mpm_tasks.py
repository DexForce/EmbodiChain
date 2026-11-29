# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

"""Task discovery and deployment contracts for the W1 MPM workbench."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from embodichain.lab.gym.envs import BaseEnv, DemoSegment
from embodichain.lab.gym.utils.gym_utils import config_to_cfg
from embodichain.lab.gym.utils.registration import discover_task_packages, get_env_spec
from embodichain.lab.sim.cfg import NewtonPhysicsCfg
from embodichain.utils.utility import load_config


@pytest.mark.parametrize(
    ("task", "prefix", "steps"),
    [
        ("pour_rice", "PourRice", 990),
        ("cut_bread", "CutBread", 1200),
        ("scoop_sand", "ScoopSand", 660),
        ("roll_dough", "RollDough", 420),
    ],
)
def test_w1_workbench_task_resolves_and_preflights(
    task: str, prefix: str, steps: int
) -> None:
    """Each packaged deployment selects its native W1 Task Program."""
    discover_task_packages()
    repository = Path(__file__).resolve().parents[4]
    path = (
        repository
        / f"embodichain/extensions/tasks/configs/tasks/manipulation/{task}/task.w1_v030.yaml"
    )
    declaration = load_config(path)
    env_id = f"{prefix}-DexforceW1V030-DexUni-v1"
    assert declaration["id"] == env_id
    cfg = config_to_cfg(declaration, source_path=path, _register_env=False)
    spec = get_env_spec(env_id)
    factory = spec.task_program_adapter_factory
    assert spec.cls.__module__ == f"embodichain.extensions.tasks.manipulation.{task}"
    assert issubclass(spec.cls, BaseEnv)
    assert factory.registration is spec.task_program_registration
    assert isinstance(cfg.sim_cfg.physics_cfg, NewtonPhysicsCfg)
    assert str(cfg.sim_cfg.physics_cfg.device).startswith("cuda")
    assert cfg.sim_cfg.physics_dt == pytest.approx(1 / 60)
    assert cfg.sim_steps_per_control == 1
    assert cfg.max_episode_steps > steps == factory.steps
    assert cfg.robot.uid == "w1"
    compiled = factory.registration.catalog.preflight(factory.program)
    assert compiled.segment_count >= 3


def test_w1_native_reset_restores_drive_checkpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reset restores the drive interpolation state as well as the model."""
    import warp as wp

    from embodichain.extensions.tasks.manipulation._w1_mpm import _NativeWorkbench

    events = []
    checkpoint = {"endpoint": "last_episode"}

    def prepare(indices):
        assert indices == (0,)

        def restore():
            assert events[-1] == ("scene", False)
            checkpoint["endpoint"] = "initial"
            events.append("drive")

        return restore

    demo = SimpleNamespace(
        args=SimpleNamespace(device="cuda:0"),
        frame=1200,
        sim_time=20.0,
        scene=SimpleNamespace(
            arenas=[object()],
            reset=lambda *, reset_clock: events.append(("scene", reset_clock)),
        ),
        control=SimpleNamespace(prepare_episode_reset=prepare),
        ik_q=SimpleNamespace(assign=lambda value: events.append(("ik", value))),
        restore_bread_history=lambda: events.append("cohesion"),
        publish_bread_skin=lambda: events.append("publish"),
        observed_piece_counts={1, 2, 3},
    )
    workbench = object.__new__(_NativeWorkbench)
    workbench.demo = demo
    workbench.task = "cut_bread"
    workbench._initial_ik = "initial_ik"
    workbench._history = {"observed_piece_counts": set()}
    monkeypatch.setattr(wp, "ScopedDevice", lambda _: nullcontext())
    monkeypatch.setattr(wp, "synchronize_device", lambda _: None)

    workbench.reset_objects_state(
        env_ids=[0], excluded_uids=[], excluded_sensor_uids=[]
    )

    assert checkpoint["endpoint"] == "initial"
    assert events == [
        ("scene", False),
        "drive",
        ("ik", "initial_ik"),
        "cohesion",
        "publish",
    ]
    assert (demo.frame, demo.sim_time) == (0, 0.0)
    assert not demo.observed_piece_counts


def test_w1_viewer_close_returns_safe_hold_to_gym() -> None:
    """A closed viewer leaves the pending motion unconsumed and emits the hold."""
    from embodichain.extensions.tasks.manipulation._w1_mpm import _W1MPMEnv

    states = iter((True, False))
    env = object.__new__(_W1MPMEnv)
    env.sim_cfg = SimpleNamespace(headless=False)
    env.sim = SimpleNamespace(
        demo=SimpleNamespace(
            world=SimpleNamespace(is_window_initialized=lambda: next(states)),
        )
    )
    env._tcp_samples = object()
    aborted = []

    def abort(reason, *, last_action_consumed):
        aborted.append((reason, last_action_consumed))
        return ("safe_hold",)

    segment = DemoSegment(actions=("move", "pending"), abort_actions=abort)
    guarded = env._guard_native_viewer(segment)
    assert list(guarded.actions) == ["move", "safe_hold"]
    assert aborted == [("Native viewer closed.", False)]
    assert env._tcp_samples is None
