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
from embodichain.extensions.models.policy._providers.anymal_c import AnymalCProvider
from embodichain.extensions.models.policy._providers.microduck import MicroDuckProvider
from embodichain.extensions.models.policy._providers.partymimic import (
    PartyMimicProvider,
)
from embodichain.extensions.models.policy._providers.rl_bundle import RLBundleProvider
from embodichain.extensions.models.policy.microduck import (
    MICRODUCK_JOINTS,
    MicroDuckSessionAdapter,
)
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
    """Every official catalog policy resolves its lazy provider cleanly."""
    expected_types = {
        "g1-flat-ppo-newton": RLBundleProvider,
        "anymal-c-newton-velocity": AnymalCProvider,
        "rp1-partymimic-sparse5": PartyMimicProvider,
        "microduck-walking": MicroDuckProvider,
    }
    for policy_id, provider_cls in expected_types.items():
        spec = pr.get_policy_spec(policy_id)
        provider = resolve_policy_provider(spec)
        assert isinstance(provider, provider_cls)
        status = provider.artifact_status(spec, cache_dir=tmp_path)
        assert status.ready is False
        assert status.missing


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
    env_cfg.write_text("id: UnitreeG1FlatRL-v1\n", encoding="utf-8")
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

    # Headless native eval must not forward viewer-only keymap to eval_cli.
    captured_args: dict[str, Any] = {}
    report_file = tmp_path / "evaluation.json"
    report_file.write_text(
        json.dumps({"result": {"reason": "completed"}}), encoding="utf-8"
    )

    from embodichain.learning.rl.policy_evaluation import cli as eval_cli

    orig_run = eval_cli.run
    try:

        def _fake_eval_run(args: Any) -> Path:
            captured_args.update(vars(args))
            return report_file

        eval_cli.run = _fake_eval_run  # type: ignore[assignment]
        pg.run(episodes=1)
    finally:
        eval_cli.run = orig_run  # type: ignore[assignment]

    assert captured_args["viewer"] is False
    assert captured_args["keymap"] is None
    assert captured_args["termination_behavior"] is None
    assert captured_args["episodes"] == 1


def test_anymal_c_provider_capability_spec_and_playground_session(
    official_registries: None, tmp_path: Path
) -> None:
    """AnymalCProvider exports Policy Spec capability YAML and MotionPolicyPlaygroundSession."""
    ckpt = tmp_path / "mjw_anymal.pt"
    urdf = tmp_path / "anymal.urdf"
    ckpt.write_bytes(b"pt")
    urdf.write_text("<robot name='anymal'/>", encoding="utf-8")

    composed = _fake_composed("anymal-c-newton-velocity", tmp_path)
    provider = AnymalCProvider()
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
    """MicroDuckProvider exports capability YAML and MicroDuckSessionAdapter runs 61-D obs."""
    actor = tmp_path / "alpha_walking.onnx"
    actor.write_bytes(b"onnx")
    composed = _fake_composed("microduck-walking", tmp_path)
    provider = MicroDuckProvider()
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

    # Exercise MicroDuckSessionAdapter directly with a synthetic ONNX session double.
    class _FakeOnnxSession:
        def get_inputs(self) -> list[Any]:
            return [SimpleNamespace(name="obs", shape=(1, 61))]

        def get_outputs(self) -> list[Any]:
            return [SimpleNamespace(name="actions", shape=(1, 14))]

        def run(self, outputs: list[str], feeds: dict[str, Any]) -> list[np.ndarray]:
            assert outputs == ["actions"]
            assert feeds["obs"].shape == (1, 61)
            return [np.full((1, 14), 0.1, dtype=np.float32)]

    adapter = MicroDuckSessionAdapter(
        AdapterRequest(
            asset_path=actor,
            models={"actor": actor},
            resources={},
            config={"motion": "roll", "seconds": 0.04, "execution_mode": "episodic"},
        )
    )
    from dexsim.kit.motion_policy import JointMap

    adapter.joints = JointMap.from_joint_names(MICRODUCK_JOINTS, MICRODUCK_JOINTS)
    adapter.session = _FakeOnnxSession()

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
    obs, _ = adapter.build_observation(frame)
    assert obs.shape == (61,)
    step1 = adapter.infer(frame)
    assert step1.termination_reason is None
    assert step1.action.position.shape == (14,)
    step2 = adapter.infer(frame)
    assert step2.termination_reason is None
    step3 = adapter.infer(frame)
    assert step3.termination_reason == "behavior complete"
    adapter.close()
