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

"""Two independently positioned roots with identically named local joints."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from scipy.spatial.transform import Rotation

from embodichain.lab.calibration.session import CalibrationSession
from embodichain.lab.gym.envs.embodied_env import EmbodiedEnv, EmbodiedEnvCfg
from embodichain.lab.gym.envs.types import ControllerAction
from embodichain.lab.gym.envs.wrapper.replay import ReplayWrapper
from embodichain.lab.gym.utils.gym_utils import config_to_cfg, load_trajectory
from embodichain.lab.sim import SimulationManager


def _configuration(
    managed: bool = False, *, heterogeneous: bool = False, newton: bool = False
) -> EmbodiedEnvCfg:
    asset = next(
        (Path(__file__).resolve().parents[2] / "fixtures" / "external_task").rglob(
            "slider.urdf"
        )
    )
    robots = []
    arms = []
    for name, y, bias in (("west", -0.4, 0.01), ("east", 0.4, -0.02)):
        robots.append(
            dict(
                uid=name,
                fpath=str(asset),
                init_pos=(0.0, y, 0.5),
                init_qpos=[0.0],
                control_parts={"slide_axis": ["slide"]},
            )
        )
        base = torch.eye(4)
        base[1, 3] = y
        base[2, 3] = 0.5
        arms.append(
            dict(
                arm_id=name,
                robot_uid=name,
                part="slide_axis",
                base_link="base",
                base=base.tolist(),
                joint_names=["slide"],
                zero=[bias],
            )
        )
    if heterogeneous:
        chain = (
            Path(__file__).resolve().parents[2] / "fixtures/kinematics/seven_dof.urdf"
        )
        robots[1].update(
            fpath=str(chain),
            init_qpos=[0.0] * 7,
            control_parts={"slide_axis": ["j3", "j5"]},
        )
        arms[1]["joint_names"] = ["j5"]
    shift = [0.0] * 14
    shift[3] = 0.02
    shift[10] = -0.01
    profile = dict(
        schema="embodichain.calibration/1",
        units=["m", "rad"],
        arms=arms,
        posterior=dict(
            kind="gaussian", shift=shift, cov_theta=(1e-8 * torch.eye(14)).tolist()
        ),
    )
    event = dict(
        func="ApplyCalibratedRandomization",
        mode="reset",
        params=dict(entity_cfgs=[{"uid": "east"}, {"uid": "west"}], profile=profile),
    )
    actions = (
        {
            "actions": {
                k: dict(
                    contract="joint_position.absolute@1",
                    params={
                        "part_name": k,
                        "scale": 0.5 if heterogeneous else 1.0,
                        "offset": 0.005 if heterogeneous else 0.0,
                    },
                )
                for k in ("west", "east")
            }
        }
        if managed
        else {}
    )
    return config_to_cfg(
        dict(
            id="MultiArmCalibration-v0",
            physics="newton" if newton else "default",
            **(
                {
                    "physics_config": {
                        "solver_cfg": {
                            "solver_type": "mujoco_warp",
                            "separate_worlds": True,
                            "use_mujoco_cpu": False,
                        }
                    }
                }
                if newton
                else {}
            ),
            headless=True,
            enable_ground_plane=False,
            num_envs=2,
            device="cuda:0" if newton else "cpu",
            robot={"robots": robots[::-1]},
            env={"events": {"calibration": event}, **actions},
            max_episode_steps=20,
            enable_sensor=False,
        ),
        _register_env=False,
    )


@pytest.mark.requires_sim
@pytest.mark.gpu
def test_newton_reset_clears_both_arms_only_in_selected_world() -> None:
    """A Newton solver owns all articulations of a world together."""
    pytest.importorskip("newton")
    pytest.importorskip("mujoco_warp")
    env = EmbodiedEnv(_configuration(newton=True))
    try:
        env.reset(seed=42)
        for robot in env.robots.values():
            robot.set_state(qvel=torch.full_like(robot.get_qvel(), 0.1))
        untouched = env.calibration.metadata(0)
        env.calibration.reset([1], distribution="nominal")
        for name, zero in (("west", 0.01), ("east", -0.02)):
            robot = env.robots[name]
            assert robot.get_qvel()[:, 0].tolist() == pytest.approx(
                [0.1, 0.0], abs=1e-6
            )
            assert robot.get_qpos(target=True)[1, 0].item() == pytest.approx(
                zero, abs=1e-6
            )
        assert env.calibration.metadata(0) == untouched
    finally:
        env.close()
        SimulationManager.flush_cleanup_queue()


def test_calibrated_camera_rejects_intrinsic_randomization() -> None:
    from embodichain.lab.gym.envs.managers.cfg import EventCfg, SceneEntityCfg
    from embodichain.lab.gym.envs.managers.randomization.calibrated import (
        _profile_for_env,
    )
    from embodichain.lab.gym.envs.managers.randomization.visual import (
        randomize_camera_intrinsics,
    )

    cfg = _configuration()
    cfg.enable_sensor = True
    profile = cfg.events.calibration.params["profile"]
    profile.pop("posterior")
    profile["arms"][0]["camera"] = dict(
        uid="wrist",
        parent="base",
        mount_cv=torch.eye(4).tolist(),
        cov_b=torch.zeros(6, 6).tolist(),
    )
    cfg.events.intrinsic = EventCfg(
        func=randomize_camera_intrinsics,
        mode="reset",
        params=dict(entity_cfg=SceneEntityCfg(uid="wrist"), focal_x_range=(10.0, 20.0)),
    )
    env = SimpleNamespace(
        cfg=cfg,
        sim_cfg=SimpleNamespace(device="cpu"),
        _configured_functor_callable=EmbodiedEnv._configured_functor_callable,
    )
    with pytest.raises(ValueError, match="conflicts with event intrinsic"):
        _profile_for_env(env)


@pytest.mark.requires_sim
class TestCalibratedArms:
    @pytest.fixture(
        autouse=True, params=[False, True], ids=["direct", "action_manager"]
    )
    def setup_environment(self, request: pytest.FixtureRequest) -> None:
        self.env = EmbodiedEnv(_configuration(request.param))

        request.addfinalizer(self.cleanup)

    def cleanup(self) -> None:
        self.env.close()
        SimulationManager.flush_cleanup_queue()
        gc.collect()

    def test_encoder_actions_subsets_and_replay(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env = self.env
        env.reset(seed=0)
        assert env.calibration.metadata(1)["seed"] == 0
        obs, _ = env.reset(seed=42)
        assert torch.allclose(obs["robot"]["qpos"], torch.zeros(2, 2), atol=1e-6)
        saved = json.loads(json.dumps(env.get_demo_episode_metadata(1)["calibration"]))
        assert saved["joint_names"] == ["west/slide", "east/slide"]
        west = env.robots["west"]
        east = env.robots["east"]
        pos = west.get_local_pose().clone()
        for robot, offset, y in [(west, 0, -0.4), (east, 7, 0.4)]:
            delta = saved["draw"][offset : offset + 6]
            expected = Rotation.from_rotvec(delta[:3]).apply([0.0, y, 0.5]) + delta[3:]
            assert robot.get_local_pose()[1, :3].tolist() == pytest.approx(
                expected, abs=1e-5
            )
        q = torch.tensor([[0.01, 0.02], [0.03, 0.04]])
        env.step(q)
        assert west.get_qpos(target=True)[1, 0].item() == pytest.approx(
            0.03 + 0.01 + saved["draw"][6], abs=1e-6
        )
        assert east.get_qpos(target=True)[1, 0].item() == pytest.approx(
            0.04 - 0.02 + saved["draw"][13], abs=1e-6
        )
        env.reset(options={"reset_ids": [1]})
        assert torch.equal(pos[0], west.get_local_pose()[0])
        assert env.calibration.metadata(1)["draw"] != saved["draw"]
        env.reset(options={"reset_ids": [1], "calibration_replay": {1: saved}})
        torch.testing.assert_close(west.get_local_pose(), pos)
        env.reset(seed=42)
        assert env.calibration.metadata(1) == saved

        # Off uses the original asset, nominal applies only fitted constants.
        env.calibration.reset(distribution="off")
        assert west.get_qpos()[0, 0].item() == pytest.approx(0.0)
        env.calibration.reset(distribution="nominal")
        assert west.get_qpos()[0, 0].item() == pytest.approx(0.01)
        assert east.get_qpos()[0, 0].item() == pytest.approx(-0.02)
        env.reset(seed=42)

        # A failure on the second physical root must undo the first write.
        before = {k: r.get_local_pose().clone() for k, r in env.robots.items()}
        original = east.set_state

        def fail_once(**kwargs) -> None:
            monkeypatch.setattr(east, "set_state", original)
            raise RuntimeError("injected failure")

        monkeypatch.setattr(east, "set_state", fail_once)
        with pytest.raises(RuntimeError, match="injected failure"):
            env.calibration.reset([1], seed=9)
        for k, r in env.robots.items():
            torch.testing.assert_close(r.get_local_pose(), before[k])
        with pytest.raises(RuntimeError, match="invalid calibration"):
            env.calibration.command(q)
        env.reset(options={"reset_ids": [1]})
        with pytest.raises(ValueError, match="mismatch"):
            env.calibration.reset([1], replay={1: {**saved, "profile": "wrong"}})


@pytest.mark.requires_sim
@pytest.mark.parametrize("managed", [False, True])
def test_physical_plans_and_recorded_calibration(
    tmp_path: Path, managed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Convert unequal-width plans once and bind asynchronous row exports to their samples."""
    cfg = _configuration(managed, heterogeneous=True)
    cfg.expert_trajectory.use_action_manager = managed
    cfg.record_trajectory = True
    cfg.trajectory_auto_save = False
    env = EmbodiedEnv(cfg)
    try:
        env.reset(seed=42)
        session = env.calibration
        east = torch.zeros(2, 3, 7)
        east[..., 3] = 0.037
        east[..., 5] = torch.tensor([0.015, 0.025, 0.03])
        west = torch.full((2, 3, 1), 0.02)
        actions = ControllerAction.from_calibrated_trajectory(
            session, {"east": east, "west": west}, layout="robot"
        )
        compact = session.encoder_trajectory(
            {"east": east[:, :2, [3, 5]], "west": west[:, :2]}, layout="arm"
        )
        torch.testing.assert_close(
            compact, torch.stack([a.value for a in actions[:2]], dim=1)
        )
        with pytest.raises(ValueError, match="matching"):
            session.encoder_trajectory(
                {"east": east, "west": west[:, :2]}, layout="robot"
            )
        first = session.metadata(1)
        if not managed:
            robot = env.robots["east"]
            with monkeypatch.context() as patch:
                original = robot.get_joint_ids
                patch.setattr(
                    robot,
                    "get_joint_ids",
                    lambda *a, **kw: list(reversed(original(*a, **kw))),
                )
                reordered = CalibrationSession(env.sim, session.profile)
                reordered.reset(seed=42)
                assert reordered.sample_id(1) != session.sample_id(1)
            env.reset(seed=42)
        # The manager owns raw policy recordings. Direct expert recordings
        # store the final encoder command after masking.
        env.step(actions[0].snapshot())
        torch.testing.assert_close(
            env.robots["east"].get_qpos(target=True)[:, [3, 5]], east[:, 0, [3, 5]]
        )
        path = tmp_path / "first.pt"
        env.save_trajectory(str(path), env_ids=[1])
        env.reset(options={"reset_ids": [1]})
        assert first["sample_id"] != session.sample_id(1)
        with pytest.raises(ValueError, match="Stale calibration"):
            env._preprocess_action(actions[1])
        env._demo_no_auto_reset = True
        env._set_demo_active_mask([True, False])
        hold = env.robots["east"].get_qpos()[1].clone()
        env.step(actions[1])
        torch.testing.assert_close(
            env.robots["east"].get_qpos(target=True)[1, [3, 5]], hold[[3, 5]]
        )
        torch.testing.assert_close(
            env.robots["east"].get_qpos(target=True)[0, [3, 5]], east[0, 1, [3, 5]]
        )
        env._demo_no_auto_reset = False
        other_path = tmp_path / "other.pt"
        env.save_trajectory(str(other_path), env_ids=[0])
        other = load_trajectory(other_path)
        assert other["meta"]["lengths"] == [2]
        assert other["meta"]["demo_episodes"][0]["calibration"] == session.metadata(0)

        replay = ReplayWrapper(env, str(path))
        replay.reset(seed=812)
        assert session.metadata(0) == session.metadata(1) == first
        replay.step(None)
        torch.testing.assert_close(
            env.robots["east"].get_qpos(target=True)[:, [3, 5]], east[:, 0, [3, 5]]
        )
        if managed:
            wrong_order = load_trajectory(path)
            wrong_order["meta"]["action_terms"].reverse()
            with pytest.raises(ValueError, match="policy action layout"):
                ReplayWrapper(env, wrong_order)
        bad = load_trajectory(path)
        bad["meta"]["demo_episodes"][0]["calibration"]["draw"][6] += 0.01
        with pytest.raises(ValueError, match="mismatch"):
            ReplayWrapper(env, bad)
        with pytest.raises(ValueError, match="mismatch"):
            env.reset(
                options={
                    "reset_ids": [1],
                    "calibration_replay": {
                        1: bad["meta"]["demo_episodes"][0]["calibration"]
                    },
                }
            )
        assert session.metadata(1) == first
    finally:
        env.close()
        SimulationManager.flush_cleanup_queue()
        gc.collect()
