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

"""Unit tests for built-in official policy providers and MicroDuckSessionAdapter."""

from __future__ import annotations

import json
from collections.abc import Iterator
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from dexsim.kit.motion_policy import (
    AdapterRequest,
    EvaluationFrame,
    PolicyContext,
    RobotDescription,
    RobotState,
)

from embodichain import policy_registry as pr
from embodichain import robot_registry as rr
from embodichain.extensions.models.policy._providers.motion_policy import (
    MotionPolicyProvider,
)
from embodichain.extensions.models.policy._providers.rl_bundle import RLBundleProvider
from embodichain.extensions.models.policy.microduck_actor import (
    MICRODUCK_JOINTS,
    MicroDuckSessionAdapter,
)
from embodichain.extensions.models.policy.partymimic import PartyMimicSessionAdapter
from embodichain.lab.policy.composition import ComposedRobotPolicy
from embodichain.lab.policy.playground import (
    MotionPolicyPlaygroundSession,
    NativeGymPlaygroundSession,
    SimulationPlaygroundSession,
)
from embodichain.lab.policy.provider import (
    PlaygroundRunOptions,
    PreparedArtifacts,
    resolve_policy_provider,
)
from embodichain.lab.gym.utils.control_timing import resolve_control_timing
from embodichain.lab.sim.dexsim_session.capabilities import load_capability

pytestmark = pytest.mark.no_sim


@pytest.fixture
def official_registries(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    entries = {
        "embodichain.robots": [
            metadata.EntryPoint(
                name="official",
                value="embodichain.extensions.robots._catalog:ROBOT_CONFIGS",
                group="embodichain.robots",
            )
        ],
        "embodichain.policies": [
            metadata.EntryPoint(
                name="official",
                value="embodichain.extensions.models.policy._catalog:POLICY_SPECS",
                group="embodichain.policies",
            )
        ],
    }
    rr._robot_specs.cache_clear()
    pr.clear_policy_registry_cache()
    pr._MANUAL_SPECS.clear()
    monkeypatch.setattr(
        rr.metadata, "entry_points", lambda *, group=None: list(entries.get(group, ()))
    )
    monkeypatch.setattr(
        pr.metadata, "entry_points", lambda *, group=None: list(entries.get(group, ()))
    )
    yield
    pr._MANUAL_SPECS.clear()
    pr.clear_policy_registry_cache()
    rr._robot_specs.cache_clear()


def _fake_composed(policy_id: str, cache_dir: Path) -> ComposedRobotPolicy:
    spec = pr.get_policy_spec(policy_id)
    compat = pr.check_robot_policy_compatibility(
        spec.robot.robot_id,
        spec,
        variant=spec.robot.default_variant,
        physics_backend=spec.runtime.default_physics_backend,
    )
    return ComposedRobotPolicy(
        robot_id=spec.robot.robot_id,
        variant=compat.resolved_variant,
        robot_cfg=SimpleNamespace(),
        policy_spec=spec,
        physics_backend=spec.runtime.default_physics_backend,
        control_timing=resolve_control_timing(
            physics_dt=spec.runtime.physics_dt,
            sim_steps_per_control=spec.runtime.sim_steps_per_control,
        ),
        compatibility=compat,
        cache_dir=cache_dir,
    )


def test_all_official_providers_resolve_and_report_cold_status(
    official_registries: None, tmp_path: Path
) -> None:
    """Every official catalog policy resolves its generic runtime provider cleanly."""
    expected_types = {
        "g1-flat-ppo-newton": RLBundleProvider,
        "anymal-c-newton-velocity": MotionPolicyProvider,
        "rp1-partymimic-sparse5": MotionPolicyProvider,
        "microduck-walking": MotionPolicyProvider,
    }
    for policy_id, provider_cls in expected_types.items():
        spec = pr.get_policy_spec(policy_id)
        provider = resolve_policy_provider(spec)
        assert isinstance(provider, provider_cls)
        status = provider.artifact_status(spec, cache_dir=tmp_path)
        assert status.ready is False
        assert status.missing
    assert pr.get_policy_spec("microduck-walking").interface.keymap_support is False
    assert pr.get_policy_spec("microduck-velstand").interface.keymap_support is False


def test_rl_bundle_provider_capability_and_playground_session(
    official_registries: None, tmp_path: Path
) -> None:
    """RLBundleProvider emits valid DexSim Capability YAML and NativeGymPlaygroundSession."""
    run_dir = tmp_path / "run"
    (run_dir / "configs").mkdir(parents=True)
    ckpt = run_dir / "checkpoint.pt"
    ckpt.write_bytes(b"weights")
    train_cfg = run_dir / "configs" / "train.yaml"
    train_cfg.write_text("policy: {}\n", encoding="utf-8")
    env_cfg = run_dir / "configs" / "env.yaml"
    env_cfg.write_text(
        "id: UnitreeG1FlatRL-v1\n"
        "physics: newton\n"
        "robot:\n"
        "  class_type: UnitreeG1\n"
        "  init_pos: [0.0, 0.0, 0.78]\n",
        encoding="utf-8",
    )
    (run_dir / "run-manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "configs": {"train": "configs/train.yaml", "gym": "configs/env.yaml"},
                "checkpoints": {"latest": "checkpoint.pt"},
            }
        ),
        encoding="utf-8",
    )

    composed = _fake_composed("g1-flat-ppo-newton", tmp_path)
    provider = RLBundleProvider()
    artifacts = PreparedArtifacts(
        cache_dir=run_dir,
        paths={
            "run_dir": run_dir,
            "checkpoint": ckpt,
            "train_config": train_cfg,
            "env_config": env_cfg,
        },
    )
    session_cap = provider.build_session_capability(composed, artifacts=artifacts)
    written = session_cap.write(tmp_path / "cap_out")
    loaded = load_capability(written)
    assert loaded["id"] == "g1-flat-ppo-newton"
    assert loaded["entrypoint"].endswith("FlatVelocityRLSessionAdapter")
    assert loaded["timing"]["sim_steps_per_control"] == 4
    assert "velocity" in loaded["commands"]

    pg = provider.create_playground_session(
        composed, artifacts=artifacts, options=PlaygroundRunOptions(headless=True)
    )
    assert isinstance(pg, NativeGymPlaygroundSession)

    # Headless native eval must reject viewer-only limits/commands instead of dropping them.
    with pytest.raises(ValueError, match="--control-steps.*--command"):
        pg.run(control_steps=1, command=(0.7, 0.0, 0.0))

    # Headless native eval must preserve episode_outcomes and distinguish unavailable counters.
    captured_args: dict[str, Any] = {}
    report_file = tmp_path / "evaluation.json"
    report_file.write_text(
        json.dumps(
            {
                "mode": "headless",
                "result": {
                    "episodes": 2,
                    "metrics": {"episode_return": 12.5},
                    "episode_outcomes": [
                        {"terminated": False, "truncated": True},
                        {"terminated": True, "truncated": False},
                    ],
                },
            }
        ),
        encoding="utf-8",
    )

    from embodichain.learning.rl.policy_evaluation import cli as eval_cli

    orig_run = eval_cli.run
    try:

        def _fake_eval_run(args: Any) -> Path:
            captured_args.update(vars(args))
            return report_file

        eval_cli.run = _fake_eval_run  # type: ignore[assignment]
        summary = pg.run(episodes=2)
    finally:
        eval_cli.run = orig_run  # type: ignore[assignment]

    assert captured_args["viewer"] is False
    assert captured_args["keymap"] is None
    assert captured_args["termination_behavior"] is None
    assert captured_args["episodes"] == 2
    assert len(summary.episodes) == 2
    assert summary.episodes[0]["truncated"] is True
    assert summary.control_steps is None
    assert summary.simulation_steps is None
    assert summary.simulation_time is None
    assert summary.metrics["episode_return"] == 12.5

    # NativeGymPlaygroundSession honors robot_overrides by writing a merged temp Gym config.
    composed_override = ComposedRobotPolicy(
        robot_id=composed.robot_id,
        variant=composed.variant,
        robot_cfg=composed.robot_cfg,
        policy_spec=composed.policy_spec,
        physics_backend=composed.physics_backend,
        control_timing=composed.control_timing,
        compatibility=composed.compatibility,
        robot_overrides={"init_pos": [0.0, 0.0, 0.90]},
        cache_dir=tmp_path,
    )
    pg_override = provider.create_playground_session(
        composed_override,
        artifacts=artifacts,
        options=PlaygroundRunOptions(headless=True),
    )
    merged_robot_seen: dict[str, Any] = {}
    orig_run = eval_cli.run
    try:

        def _capture_override_gym(args: Any) -> Path:
            assert args.gym_config is not None
            merged = json.loads(Path(args.gym_config).read_text(encoding="utf-8"))
            merged_robot_seen.update(merged["robot"])
            return report_file

        eval_cli.run = _capture_override_gym  # type: ignore[assignment]
        pg_override.run(episodes=1)
    finally:
        eval_cli.run = orig_run  # type: ignore[assignment]
    assert merged_robot_seen["init_pos"] == [0.0, 0.0, 0.90]
    assert merged_robot_seen["class_type"] == "UnitreeG1"

    # Unsupported --record-video fails explicitly instead of silently writing no file.
    pg_video = provider.create_playground_session(
        composed,
        artifacts=artifacts,
        options=PlaygroundRunOptions(headless=True, record_video=tmp_path / "out.mp4"),
    )
    with pytest.raises(ValueError, match="--record-video"):
        pg_video.run(episodes=1)


def test_g1_standalone_session_preserves_newton_constraint_budget(
    official_registries: None, tmp_path: Path
) -> None:
    """Standalone G1 sessions keep num_substeps=1 and njmax=1024 from catalog & bundle."""
    composed = _fake_composed("g1-flat-ppo-newton", tmp_path)
    sim_cfg = composed.build_sim_cfg(headless=True, sim_device="cpu")
    assert sim_cfg.physics_cfg.num_substeps == 1
    assert sim_cfg.physics_cfg.solver_cfg["mujoco_options"]["njmax"] == 1024
    dex_cfg = sim_cfg.physics_cfg.to_dexsim_cfg(0)
    assert dex_cfg.num_substeps == 1
    assert dex_cfg.solver_cfg.mujoco_options["njmax"] == 1024

    # Bundle env_config physics_config overrides flow into SimulationPlaygroundSession.
    run_dir = tmp_path / "g1_run"
    (run_dir / "configs").mkdir(parents=True)
    ckpt = run_dir / "checkpoint.pt"
    ckpt.write_bytes(b"weights")
    train_cfg = run_dir / "configs" / "train.yaml"
    train_cfg.write_text("policy: {}\n", encoding="utf-8")
    env_cfg = run_dir / "configs" / "env.yaml"
    env_cfg.write_text(
        "id: UnitreeG1FlatRL-v1\n"
        "physics: newton\n"
        "physics_config:\n"
        "  num_substeps: 1\n"
        "  solver_cfg:\n"
        "    solver_type: dexuni\n"
        "    mujoco_options:\n"
        "      njmax: 2048\n",
        encoding="utf-8",
    )
    provider = RLBundleProvider()
    artifacts = PreparedArtifacts(
        cache_dir=run_dir,
        paths={
            "run_dir": run_dir,
            "checkpoint": ckpt,
            "train_config": train_cfg,
            "env_config": env_cfg,
        },
    )
    pg = provider.create_playground_session(
        composed,
        artifacts=artifacts,
        options=PlaygroundRunOptions(
            headless=True,
            viewer=False,
            control_steps=10,
            command=(0.7, 0.0, 0.0),
        ),
    )
    assert isinstance(pg, SimulationPlaygroundSession)
    bundle_sim_cfg = composed.build_sim_cfg(
        headless=True, sim_device="cpu", physics_config=pg._physics_config
    )
    assert bundle_sim_cfg.physics_cfg.solver_cfg["mujoco_options"]["njmax"] == 2048


def test_local_flat_velocity_run_dir_honors_headless_steps_and_command(
    official_registries: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run_playground(run_dir=...) routes single-env flat-velocity headless limits cleanly."""
    from embodichain.lab.policy import playground as pg_mod

    run_dir = tmp_path / "local_g1"
    (run_dir / "configs").mkdir(parents=True)
    ckpt = run_dir / "model_100.pt"
    ckpt.write_bytes(b"weights")
    (run_dir / "configs" / "train.yaml").write_text("policy: {}\n", encoding="utf-8")
    (run_dir / "configs" / "env.yaml").write_text(
        "id: UnitreeG1FlatRL-v1\n"
        "physics: newton\n"
        "robot:\n"
        "  class_type: UnitreeG1\n"
        "  init_pos: [0.0, 0.0, 0.81]\n"
        "  uid: saved_g1\n"
        "physics_config:\n"
        "  physics_dt: 0.005\n"
        "  num_substeps: 1\n"
        "  solver_cfg:\n"
        "    solver_type: dexuni\n"
        "    mujoco_options:\n"
        "      njmax: 1024\n"
        "env:\n"
        "  sim_steps_per_control: 4\n",
        encoding="utf-8",
    )
    (run_dir / "run-manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "configs": {"train": "configs/train.yaml", "gym": "configs/env.yaml"},
                "checkpoints": {"latest": "model_100.pt"},
            }
        ),
        encoding="utf-8",
    )

    from embodichain.lab.policy import composition as comp_mod

    seen_robot_overrides: list[dict[str, Any]] = []

    def _capture_resolve(
        robot_id: str,
        overrides: dict[str, Any] | None = None,
        *,
        variant: str | None = None,
    ) -> Any:
        del robot_id, variant
        seen_robot_overrides.append(dict(overrides or {}))
        return SimpleNamespace(
            uid=(overrides or {}).get("uid", "robot"), validate=lambda: None
        )

    monkeypatch.setattr(comp_mod, "resolve_robot_cfg", _capture_resolve)

    # Confirming the saved backend works; switching it is rejected.
    with pytest.raises(ValueError, match="cannot switch"):
        pg_mod._validate_local_run_physics(run_dir, "default")

    opts = PlaygroundRunOptions(
        viewer=False,
        headless=True,
        physics_backend="newton",
        num_envs=1,
        control_steps=1,
        command=(0.7, 0.0, 0.0),
    )
    composed_local = pg_mod._try_compose_local_run(
        run_dir,
        robot=None,
        variant=None,
        robot_overrides={"uid": "caller_g1"},
        policy_overrides={"device": "cpu"},
        options=opts,
    )
    assert composed_local is not None
    assert seen_robot_overrides[-1]["init_pos"] == [0.0, 0.0, 0.81]
    assert seen_robot_overrides[-1]["uid"] == "caller_g1"

    session = composed_local.create_playground(opts)
    assert isinstance(session, SimulationPlaygroundSession)
    sim_cfg = session._composed.build_sim_cfg(
        headless=True, sim_device="cpu", physics_config=session._physics_config
    )
    assert sim_cfg.physics_cfg.solver_cfg["mujoco_options"]["njmax"] == 1024
    assert session._options.control_steps == 1
    assert session._command == (0.7, 0.0, 0.0)


def test_simulation_playground_webrtc_builds_valid_visualization_cfg(
    official_registries: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SimulationPlaygroundSession --web uses visualization_cfg_from_args cleanly."""
    from embodichain.lab.sim import sim_manager as sim_manager_mod

    composed = _fake_composed("microduck-standup", tmp_path)
    captured_sim_cfgs: list[Any] = []

    class _FakeSimManager:
        def __init__(self, cfg: Any) -> None:
            captured_sim_cfgs.append(cfg)
            self.is_viewer_open = False

        def add_robot(self, *, cfg: Any) -> Any:
            return SimpleNamespace(cfg=cfg)

        def prepare(self) -> None:
            return None

        def open_viewer(self) -> None:
            return None

        def destroy(self, *, exit_process: bool = False) -> None:
            del exit_process

    class _FakeController:
        def bind(self, robot: Any, *, sim: Any = None, env: Any = None) -> None:
            del robot, sim, env

        def reset(self, *, command: Any = None) -> None:
            del command

        def close(self) -> None:
            return None

    monkeypatch.setattr(sim_manager_mod, "SimulationManager", _FakeSimManager)

    opts = PlaygroundRunOptions(
        viewer=False,
        web=True,
        headless=False,
        web_port=8899,
        extra={"web_fps": 20.0},
    )
    with SimulationPlaygroundSession(
        composed=composed, controller=_FakeController(), options=opts
    ):
        pass

    assert len(captured_sim_cfgs) == 1
    vis = captured_sim_cfgs[0].visualization
    assert vis.backend == "dexsim-web"
    assert vis.web.port == 8899
    assert vis.web.fps == 20.0


def test_partymimic_requires_both_reference_resources_for_session_capability(
    official_registries: None, tmp_path: Path
) -> None:
    """RP1 is not advertised as session-ready without validated clip and MJCF files."""
    spec = pr.get_policy_spec("rp1-partymimic-sparse5")
    assert spec.runtime.supports_session_attach is False

    actor = tmp_path / "rp1_sparse5.onnx"
    actor.write_bytes(b"onnx")
    artifacts = PreparedArtifacts(cache_dir=tmp_path, paths={"actor": actor})
    provider = MotionPolicyProvider()

    composed_empty = _fake_composed("rp1-partymimic-sparse5", tmp_path)
    with pytest.raises(ValueError, match="reference_clip.*reference_mjcf"):
        provider.build_session_capability(composed_empty, artifacts=artifacts)

    clip = tmp_path / "step_up.npz"
    mjcf = tmp_path / "rp1_28dof.xml"
    np.savez(clip, poses=np.zeros((15, 6, 7), dtype=np.float32))
    mjcf.write_text("<mujoco/>", encoding="utf-8")
    composed_ready = ComposedRobotPolicy(
        robot_id=composed_empty.robot_id,
        variant=composed_empty.variant,
        robot_cfg=composed_empty.robot_cfg,
        policy_spec=composed_empty.policy_spec,
        physics_backend=composed_empty.physics_backend,
        control_timing=composed_empty.control_timing,
        compatibility=composed_empty.compatibility,
        policy_overrides={"reference_clip": str(clip), "reference_mjcf": str(mjcf)},
        cache_dir=tmp_path,
    )
    cap_spec = provider.build_session_capability(composed_ready, artifacts=artifacts)
    assert cap_spec.capability["resources"] == {
        "reference_clip": str(clip.resolve()),
        "reference_mjcf": str(mjcf.resolve()),
    }

    # Verify PartyMimicSessionAdapter receives composed.policy_overrides (reference_clip)
    # through MotionPolicyProvider.create_playground_session() and releases actor on close().
    import embodichain.extensions.models.policy.partymimic as pm_mod

    closed_actors: list[bool] = []

    class _FakePartyMimicActor:
        def close(self) -> None:
            closed_actors.append(True)

    orig_from_onnx = pm_mod.PartyMimicPolicy.from_onnx
    try:
        pm_mod.PartyMimicPolicy.from_onnx = classmethod(
            lambda cls, path: _FakePartyMimicActor()
        )
        pg = provider.create_playground_session(
            composed_ready,
            artifacts=artifacts,
            options=PlaygroundRunOptions(headless=True),
        )
        assert isinstance(pg, SimulationPlaygroundSession)
        adapter = pg._controller._adapter
        assert isinstance(adapter, PartyMimicSessionAdapter)
        assert adapter.clip_poses is not None
        assert adapter.clip_poses.shape == (15, 6, 7)
        adapter.close()
    finally:
        pm_mod.PartyMimicPolicy.from_onnx = orig_from_onnx
    assert closed_actors == [True]


def test_anymal_c_provider_capability_spec_and_playground_session(
    official_registries: None, tmp_path: Path
) -> None:
    """MotionPolicyProvider exports ANYmal-C Policy Spec YAML and MotionPolicyPlaygroundSession."""
    ckpt = tmp_path / "mjw_anymal.pt"
    urdf = tmp_path / "anymal.urdf"
    ckpt.write_bytes(b"pt")
    urdf.write_text("<robot name='anymal'/>", encoding="utf-8")

    composed = _fake_composed("anymal-c-newton-velocity", tmp_path)
    provider = MotionPolicyProvider()
    artifacts = PreparedArtifacts(
        cache_dir=tmp_path,
        paths={"checkpoint": ckpt, "robot_asset": urdf, "resource_root": tmp_path},
    )
    session_cap = provider.build_session_capability(composed, artifacts=artifacts)
    written = session_cap.write(tmp_path / "anymal_cap")
    loaded = load_capability(written)
    assert loaded["id"] == "anymal-c-newton-velocity"
    assert loaded["apply_drive_control"] is True
    assert Path(loaded["spec"]).is_file()

    pg = provider.create_playground_session(
        composed, artifacts=artifacts, options=PlaygroundRunOptions(headless=True)
    )
    assert isinstance(pg, MotionPolicyPlaygroundSession)


def test_microduck_provider_and_session_adapter_with_fake_onnx(
    official_registries: None, tmp_path: Path
) -> None:
    """MotionPolicyProvider exports MicroDuck capability YAML and runs 61-D obs."""
    actor = tmp_path / "alpha_walking.onnx"
    actor.write_bytes(b"onnx")
    composed = _fake_composed("microduck-walking", tmp_path)
    provider = MotionPolicyProvider()
    artifacts = PreparedArtifacts(cache_dir=tmp_path, paths={"actor": actor})
    session_cap = provider.build_session_capability(composed, artifacts=artifacts)
    written = session_cap.write(tmp_path / "md_cap")
    loaded = load_capability(written)
    assert loaded["id"] == "microduck-walking"
    assert loaded["entrypoint"].endswith("MicroDuckSessionAdapter")

    pg = provider.create_playground_session(
        composed, artifacts=artifacts, options=PlaygroundRunOptions(headless=True)
    )
    assert isinstance(pg, SimulationPlaygroundSession)

    # Exercise MicroDuckSessionAdapter directly with a synthetic MicroDuckActor double.
    class _FakeMicroDuckActor:
        def __init__(self) -> None:
            self.reset_calls = 0
            self.fallback_flags: list[bool] = []
            self.closed = False

        def reset(self) -> None:
            self.reset_calls += 1

        def step(
            self, observation: np.ndarray, *, use_fallback: bool = False
        ) -> np.ndarray:
            assert np.asarray(observation).shape == (61,)
            self.fallback_flags.append(bool(use_fallback))
            return np.full((14,), 0.1, dtype=np.float32)

        def close(self) -> None:
            self.closed = True

    adapter = MicroDuckSessionAdapter(
        AdapterRequest(
            asset_path=actor,
            models={"actor": actor},
            resources={},
            config={"motion": "roll", "seconds": 0.04, "execution_mode": "episodic"},
        )
    )
    from dexsim.kit.motion_policy import JointMap

    fake_actor = _FakeMicroDuckActor()
    adapter.joints = JointMap.from_joint_names(MICRODUCK_JOINTS, MICRODUCK_JOINTS)
    adapter.actor = fake_actor

    state = RobotState(
        joint_names=MICRODUCK_JOINTS,
        qpos=np.zeros(14, dtype=np.float32),
        qvel=np.zeros(14, dtype=np.float32),
        target_qpos=np.zeros(14, dtype=np.float32),
        target_qvel=np.zeros(14, dtype=np.float32),
        joint_effort=np.zeros(14, dtype=np.float32),
        root_name="trunk_base",
        root_pose=np.eye(4, dtype=np.float32),
        root_velocity=np.zeros(6, dtype=np.float32),
        link_names=(),
        link_poses=np.zeros((0, 4, 4), dtype=np.float32),
        link_velocities=np.zeros((0, 6), dtype=np.float32),
    )
    frame = EvaluationFrame(
        control_step=0,
        policy_time=0.0,
        simulation_time=0.0,
        simulation_step=0,
        robot_state=state,
        controls={},
    )
    adapter.reset(frame)
    assert fake_actor.reset_calls == 1
    assert adapter.busy() is True
    assert adapter.report()["state"] == "running"
    obs, _ = adapter.build_observation(frame)
    assert obs.shape == (61,)
    step1 = adapter.infer(frame)
    assert step1.termination_reason is None
    assert step1.action.position.shape == (14,)
    assert adapter.busy() is True
    step2 = adapter.infer(frame)
    assert step2.termination_reason is None
    assert fake_actor.fallback_flags == [True, True]
    step3 = adapter.infer(frame)
    assert step3.termination_reason == "behavior complete"
    assert adapter.busy() is False
    assert adapter.report()["state"] == "done"
    adapter.close()
    assert fake_actor.closed is True
    assert adapter.actor is None


def test_microduck_standup_runs_full_200_updates_under_real_control_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Real ControlHub steps microduck-standup through all 200 updates under controllers_idle."""
    from dexsim.kit.motion_policy.controllers import ControlHub

    import embodichain.extensions.models.policy.microduck_actor as actor_mod

    actor = tmp_path / "alpha_stand.onnx"
    actor.write_bytes(b"onnx")
    created_actors: list[Any] = []

    class _FakeMicroDuckActor:
        def __init__(
            self, checkpoint: Path | str, fallback: Path | str | None = None
        ) -> None:
            self.checkpoint = Path(checkpoint)
            self.fallback = None if fallback is None else Path(fallback)
            self.reset_calls = 0
            self.step_calls = 0
            self.closed = False
            created_actors.append(self)

        def reset(self) -> None:
            self.reset_calls += 1

        def step(
            self, observation: np.ndarray, *, use_fallback: bool = False
        ) -> np.ndarray:
            del observation, use_fallback
            self.step_calls += 1
            return np.zeros((14,), dtype=np.float32)

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(actor_mod, "MicroDuckActor", _FakeMicroDuckActor)

    class _FakeHandle:
        path = "/duck"
        arena_name = "arena_0"
        desc = SimpleNamespace(urdf_path="", path="/duck")
        joint_dof_layout = [
            SimpleNamespace(name=name, dof_index=idx, dof_count=1)
            for idx, name in enumerate(MICRODUCK_JOINTS)
        ]

        def __init__(self, *, non_finite_vel: bool = False) -> None:
            self.qpos = np.zeros(len(MICRODUCK_JOINTS), dtype=np.float32)
            self.qvel = np.zeros(len(MICRODUCK_JOINTS), dtype=np.float32)
            self.target_qpos = np.zeros(len(MICRODUCK_JOINTS), dtype=np.float32)
            self.target_qvel = np.zeros(len(MICRODUCK_JOINTS), dtype=np.float32)
            self.non_finite_vel = non_finite_vel

        def get_actived_joint_names(self, active_only: bool = True) -> list[str]:
            del active_only
            return list(MICRODUCK_JOINTS)

        def get_link_names(self, active_only: bool = True) -> list[str]:
            del active_only
            return ["trunk_base"]

        def get_root_link_name(self) -> str:
            return "trunk_base"

        def get_current_qpos(self) -> np.ndarray:
            return self.qpos.copy()

        def get_current_qvel(self) -> np.ndarray:
            return self.qvel.copy()

        def get_target_qpos(self) -> np.ndarray:
            return self.target_qpos.copy()

        def get_target_qvel(self) -> np.ndarray:
            return self.target_qvel.copy()

        def get_current_qf(self) -> np.ndarray:
            return np.zeros(len(MICRODUCK_JOINTS), dtype=np.float32)

        def get_link_pose(self, name: str) -> np.ndarray:
            del name
            return np.eye(4, dtype=np.float32)

        def get_link_general_velocities(self) -> np.ndarray:
            if self.non_finite_vel:
                return np.full((1, 6), np.nan, dtype=np.float32)
            return np.zeros((1, 6), dtype=np.float32)

        def set_target_qpos(self, qpos: np.ndarray) -> None:
            self.target_qpos = np.asarray(qpos, dtype=np.float32)

        def set_target_qvel(self, qvel: np.ndarray) -> None:
            self.target_qvel = np.asarray(qvel, dtype=np.float32)

        def set_qpos_target(self, qpos: np.ndarray) -> None:
            self.target_qpos = np.asarray(qpos, dtype=np.float32)

        def set_qvel_target(self, qvel: np.ndarray) -> None:
            self.target_qvel = np.asarray(qvel, dtype=np.float32)

    handle = _FakeHandle()
    world_steps = 0

    class _FakeWorld:
        def update(self, dt: float) -> None:
            nonlocal world_steps
            del dt
            world_steps += 1

    scene = SimpleNamespace(get_articulation=lambda path: handle)
    hub = ControlHub(_FakeWorld(), scene)
    attached = hub.attach(
        "/duck",
        entrypoint=(
            "embodichain.extensions.models.policy.microduck_actor:MicroDuckSessionAdapter"
        ),
        models={"actor": str(actor)},
        config={"motion": "getup", "seconds": 4.0, "execution_mode": "episodic"},
        physics_dt=0.005,
        sim_steps_per_control=4,
    )
    assert attached["busy"] is True

    stepped = hub.step(0.005, steps=20000, until="controllers_idle")
    final_status = hub.status("/duck")
    assert stepped["until_reached"] is True
    assert final_status["control_step"] == 200
    assert world_steps >= 800
    assert final_status["state"] == "paused"
    assert final_status["reason"] == "behavior complete"
    assert final_status["busy"] is False
    assert final_status["adapter_report"]["state"] == "done"

    # Also verify non-finite link velocity fails cleanly on first tick in real ControlHub.
    hub.reset("/duck")
    handle.non_finite_vel = True
    hub.step(0.005, steps=10)
    failed_status = hub.status("/duck")
    assert failed_status["state"] == "failed"
    assert failed_status["control_step"] == 0
    assert "Link velocities" in str(failed_status["reason"])
    hub.close()
    assert len(created_actors) == 1
    assert created_actors[0].checkpoint == actor.resolve()
    assert created_actors[0].step_calls == 200
    assert created_actors[0].reset_calls >= 2
    assert created_actors[0].closed is True
