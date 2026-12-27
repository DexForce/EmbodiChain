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
from tensordict import TensorDict

from embodichain.lab.calibration.profile import CalibrationProfile

from embodichain.lab.calibration.session import CalibrationSession
from embodichain.lab.gym.envs.embodied_env import EmbodiedEnv, EmbodiedEnvCfg
from embodichain.lab.gym.envs.types import ControllerAction
from embodichain.lab.gym.envs.wrapper.replay import ReplayWrapper
from embodichain.lab.gym.utils.gym_utils import config_to_cfg, load_trajectory


def _configuration(
    managed: bool = False,
    *,
    heterogeneous: bool = False,
    newton: bool = False,
    interval: int = 1,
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
                            "update_data_interval": interval,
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
@pytest.mark.parametrize("interval", [1, 0])
def test_newton_reset_clears_both_arms_only_in_selected_world(
    interval: int, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A Newton solver owns all articulations of a world together."""
    pytest.importorskip("newton")
    pytest.importorskip("mujoco_warp")
    cfg = _configuration(newton=True, interval=interval)
    cfg.record_trajectory = interval == 0
    cfg.trajectory_auto_save = False
    if interval == 0:
        from embodichain.lab.sim.cfg import ArticulationCfg

        cfg.articulation = [
            ArticulationCfg(
                uid="drawer",
                fpath=cfg.robot.fpath,
                init_pos=(0, 0.9, 0.5),
                init_qpos=[0.0],
            )
        ]
    env = EmbodiedEnv(cfg)
    try:
        env.reset(seed=42)
        if interval:
            for robot in env.robots.values():
                robot.set_state(qvel=torch.full_like(robot.get_qvel(), 0.1))
        else:
            # Sparse input rejects individual state writes. Exercise restore
            # after an actual complete-world write has succeeded.
            before = {uid: r.get_qpos().clone() for uid, r in env.robots.items()}
            with monkeypatch.context() as patch:

                def fail(*args: object) -> None:
                    raise RuntimeError("injected readback failure")

                patch.setattr(env.calibration, "_verify", fail)
                with pytest.raises(RuntimeError, match="injected readback failure"):
                    env.calibration.reset([1], distribution="off")
            for uid, robot in env.robots.items():
                torch.testing.assert_close(robot.get_qpos(), before[uid])
                torch.testing.assert_close(robot.get_qpos(target=True), before[uid])

        untouched = env.calibration.metadata(0)
        env.calibration.reset([1], distribution="nominal")
        for name, zero in (("west", 0.01), ("east", -0.02)):
            robot = env.robots[name]
            assert robot.get_qvel()[:, 0].tolist() == pytest.approx(
                [0.1 if interval else 0.0, 0.0], abs=1e-6
            )
            assert robot.get_qpos(target=True)[1, 0].item() == pytest.approx(
                zero, abs=1e-6
            )
        assert env.calibration.metadata(0) == untouched

        if interval == 0:
            env.reset(seed=42)
            command = torch.full_like(env.robot.get_qpos(), 0.02)
            env.step(ControllerAction(command))
            path = tmp_path / "sparse.pt"
            env.save_trajectory(str(path))
            data = load_trajectory(path)
            # Recorded velocities can differ from those produced by reset.
            data["states"]["robots", "west", "qvel"][1, 0, 0] = 0.05
            data["states"]["articulations", "drawer", "qpos"][0, 0, 0] = 0.08
            replay = ReplayWrapper(env, data, mode="dynamic")
            replay.reset()
            assert env.sim.physics_enabled
            assert env.robots["west"].get_qvel()[:, 0].tolist() == pytest.approx(
                [0.0, 0.05], abs=1e-6
            )
            drawer = env.sim.get_articulation("drawer")
            assert drawer.get_qpos()[:, 0].tolist() == pytest.approx(
                [0.08, 0.0], abs=1e-6
            )
            # Teleporting a measured state must not retarget the drawer drive.
            reset_target = torch.zeros_like(drawer.get_qpos())
            torch.testing.assert_close(drawer.get_qpos(target=True), reset_target)
            replay.step(None)
            torch.testing.assert_close(env.robot.get_qpos(target=True), command)
            torch.testing.assert_close(drawer.get_qpos(target=True), reset_target)
    finally:
        env.close()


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
        gc.collect()

    def test_one_saved_profile_binds_two_layouts(self, tmp_path: Path) -> None:
        """Swapping equal-width native routes must still invalidate replay."""
        env = self.env
        env.reset(seed=42)
        original = env.calibration
        raw = original.profile.to_dict(include_binding=False)
        path = tmp_path / "profile.json"
        path.write_text(json.dumps(raw))
        p = CalibrationProfile.load(path)
        assert p.digest == original.profile.digest
        mapping = original.binding.to_dict()
        first = CalibrationSession(env.sim, p, binding=mapping)
        first.validate_record(original.metadata(0))
        mapping["west"]["robot_uid"], mapping["east"]["robot_uid"] = "east", "west"
        other = CalibrationSession(env.sim, p, binding=mapping)
        with pytest.raises(ValueError, match="binding"):
            other.reset([0], replay={0: original.metadata(0)})
        other.reset(distribution="calibrated")
        assert other.metadata(0)["profile"] == original.metadata(0)["profile"]
        assert other.metadata(0)["binding"] != original.metadata(0)["binding"]
        assert env.robots["east"].get_qpos()[0, 0].item() == pytest.approx(0.01)
        assert env.robots["east"].get_local_pose()[0, 0].item() == pytest.approx(0.02)
        assert first.native_part("west")[0] is env.robots["west"]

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

        # The legal encoder range moves with each row's zero. A later
        # native limit update must reject the whole batch before any write.
        physical = torch.tensor([[-0.149, 0.149], [0.08, 0.0]])
        session = env.calibration
        session.reset(distribution="nominal")
        encoded = session.to_encoder(physical)
        assert encoded[0, 0] < -0.15 and encoded[0, 1] > 0.15
        session.command(encoded)
        torch.testing.assert_close(west.get_qpos(target=True)[:, 0], physical[:, 0])
        torch.testing.assert_close(east.get_qpos(target=True)[:, 0], physical[:, 1])
        west.set_qpos_limits(torch.tensor([[[-0.15, 0.05]]]), env_ids=[1])
        assert env.robot.body_data.qpos_limits[:, 0, 1].tolist() == pytest.approx(
            [0.14, 0.04]
        )
        encoded[0, 0] = 0.0
        with pytest.raises(ValueError, match="limits"):
            session.command(encoded)
        torch.testing.assert_close(west.get_qpos(target=True)[:, 0], physical[:, 0])
        west.set_qpos_limits(torch.tensor([[[-0.15, 0.15]]]), env_ids=[1])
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
def test_calibrated_policy_requests_round_trip_live_encoder_limits(
    tmp_path: Path,
) -> None:
    """Record unscaled requests and replay near-limit physical targets in two worlds."""
    cfg = _configuration(managed=True)
    cfg.expert_trajectory.use_action_manager = True
    cfg.rollout_action_semantics = "policy_request"
    cfg.actions.east.params.update(scale=-0.5, offset=0.005)
    # Policy slices need not follow the profile's west/east joint order.
    cfg.actions = {"east": cfg.actions.east, "west": cfg.actions.west}
    cfg.record_trajectory = True
    cfg.trajectory_auto_save = False
    env = EmbodiedEnv(cfg)
    try:
        env.reset(seed=42)
        west, east = env.robots["west"], env.robots["east"]
        # The sliders start at encoder zero. Both near-limit targets in
        # the first world encode outside the original [-0.15, 0.15] interval.
        zeros = torch.cat([west.get_qpos(), east.get_qpos()], dim=1)
        physical = torch.tensor([[-0.149, 0.149], [0.08, 0.0]])
        encoder = physical - zeros
        expected = torch.stack(((encoder[:, 1] - 0.005) / -0.5, encoder[:, 0]), dim=1)
        env.step(ControllerAction(encoder))
        path = tmp_path / "requests.pt"
        env.save_trajectory(str(path))
        data = load_trajectory(path)
        torch.testing.assert_close(data["actions"][:, 0], expected)
        torch.testing.assert_close(west.get_qpos(target=True), physical[:, :1])
        torch.testing.assert_close(east.get_qpos(target=True), physical[:, 1:])

        replay = ReplayWrapper(env, data, mode="dynamic")
        replay.reset()
        replay.step(None)
        torch.testing.assert_close(west.get_qpos(target=True), physical[:, :1])
        torch.testing.assert_close(east.get_qpos(target=True), physical[:, 1:])
        # Only the second world's limit changes. A cached or row-zero
        # action space would accept this otherwise legal request.
        west.set_qpos_limits(torch.tensor([[[-0.15, 0.05]]]), env_ids=[1])
        request = expected.clone()
        request[0].zero_()
        before = env.get_raw_action_history(1).clone()
        with pytest.raises(ValueError, match="bounds"):
            env._preprocess_action(request)
        torch.testing.assert_close(env.get_raw_action_history(1), before)
    finally:
        env.close()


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
        targets = env.robot.get_qpos(target=True).clone()
        mixed = TensorDict(
            {"qpos": targets + 0.005, "qvel": targets, "qf": targets}, batch_size=[2]
        )
        with pytest.raises(ValueError, match="absolute qpos only"):
            env._preprocess_action(ControllerAction(mixed))
        torch.testing.assert_close(env.robot.get_qpos(target=True), targets)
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
                # The source asset lists j0 last. Use the native conversion on
                # distinct, unnamed positions just as an ordinary reset would.
                source = list(robot.joint_names[1:]) + [robot.joint_names[0]]
                handle = SimpleNamespace(
                    get_actived_joint_names=lambda: source,
                    joint_dof_layout=[
                        SimpleNamespace(name=k) for k in robot.joint_names
                    ],
                )
                patch.setattr(
                    robot.cfg, "init_qpos", [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07]
                )
                patch.setattr(robot.cfg, "init_qpos_joint_names", None)
                patch.setattr(robot, "_entities", [handle, *robot._entities[1:]])
                initial = CalibrationSession(env.sim, session.profile)
            initial.reset(distribution="off")
            assert robot.get_qpos()[0].tolist() == pytest.approx(
                [0.07, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
            )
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
        gc.collect()
