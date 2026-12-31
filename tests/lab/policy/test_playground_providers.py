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

"""Unit tests for built-in official policy providers."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from hashlib import sha256
from importlib import metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from embodichain.extensions.models.policy._providers.motion_policy import (
    MotionPolicyProvider,
)
from embodichain.extensions.models.policy._providers.rl_bundle import RLBundleProvider

from embodichain import policy_registry as pr
from embodichain import robot_registry as rr
from embodichain.lab.gym.utils.control_timing import resolve_control_timing
from embodichain.lab.policy.composition import ComposedRobotPolicy
from embodichain.lab.policy.playground import (
    MotionPolicyPlaygroundSession,
    NativeGymPlaygroundSession,
    SimulationPlaygroundSession,
    run_playground,
)
from embodichain.lab.policy.provider import (
    PlaygroundRunOptions,
    PreparedArtifacts,
    resolve_policy_provider,
)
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
    # The isolated catalogs do not include external robot asset entry points.
    monkeypatch.setattr(
        "embodichain.lab.sim.cfg.robot._get_data_path", lambda path: path
    )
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
        "g1-supermimic": MotionPolicyProvider,
        "rp1-xmimic-v2": MotionPolicyProvider,
        "anymal-c-newton-velocity": MotionPolicyProvider,
        "rp1-partymimic-sparse5": MotionPolicyProvider,
        "microduck-roulade": MotionPolicyProvider,
    }
    for policy_id, provider_cls in expected_types.items():
        spec = pr.get_policy_spec(policy_id)
        provider = resolve_policy_provider(spec)
        assert isinstance(provider, provider_cls)
        status = provider.artifact_status(spec, cache_dir=tmp_path)
        assert status.ready is False
        assert status.missing


def test_microduck_scenario_selects_the_matching_scene_and_clock(
    official_registries: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A robot-only scenario can select a non-default actor and its native substeps."""
    from embodichain.extensions.playground.scenarios.microduck import _runtime

    def rollout(name: str, paths: dict[str, Path], **kwargs: Any) -> dict[str, Any]:
        assert name == "basketball"
        assert paths["actor"] == tmp_path / "ball.onnx"
        assert kwargs == {"seed": 101, "steps": 10, "viewer": False}
        return {
            "control_steps": 10,
            "seconds": 0.2,
            "reason": "completed",
            "metrics": {"up_final": 1.0},
        }

    monkeypatch.setattr(_runtime, "run_scene", rollout)
    provider = resolve_policy_provider(pr.get_policy_spec("microduck-basketball"))
    monkeypatch.setattr(provider, "check_dependencies", lambda spec: ())
    monkeypatch.setattr(
        _runtime,
        "resolve_inputs",
        lambda *a, **kw: {"actor": tmp_path / "ball.onnx"},
    )
    result = run_playground(
        robot="MicroDuck",
        options=PlaygroundRunOptions(
            headless=True, scenario="basketball", duration=0.2, output_dir=tmp_path
        ),
    )
    assert result.policy_id == "microduck-basketball"
    assert result.simulation_steps == 80
    assert json.loads(result.report_path.read_text())["metrics"]["up_final"] == 1.0
    with pytest.raises(ValueError, match="--checkpoint"):
        _fake_composed("microduck-jump", tmp_path).create_playground(headless=True)
    with pytest.raises(ValueError, match="record-video"):
        _fake_composed("microduck-basketball", tmp_path).create_playground(
            headless=True, record_video=tmp_path / "unsupported.mp4"
        )


def test_offline_microduck_config_uses_local_actor_and_selected_reset(
    official_registries: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resolve one seed and one digest-checked actor without a default cached copy."""
    from embodichain.extensions.playground.scenarios.microduck import _runtime

    checkpoint = tmp_path / "local.onnx"
    checkpoint.write_bytes(b"local actor")
    replay = replace(
        _runtime.REPLAYS["basketball"],
        sha256=sha256(checkpoint.read_bytes()).hexdigest(),
    )
    monkeypatch.setitem(_runtime.REPLAYS, "basketball", replay)
    monkeypatch.setattr(_runtime, "source_path", lambda root, name, **kw: root / name)
    provider = resolve_policy_provider(pr.get_policy_spec("microduck-basketball"))
    monkeypatch.setattr(provider, "check_dependencies", lambda spec: ())
    fixture = tmp_path / "custom/microduck/fixtures-v1/basketball-42"
    fixture.mkdir(parents=True)
    (fixture / "profile.json").write_text("{}")
    config = tmp_path / "scene.yaml"
    config.write_text(
        "schema_version: 1\n"
        "robot: {class_type: MicroDuck}\n"
        "policy: {scenario: basketball, checkpoint: local.onnx, cache_dir: custom}\n"
        "runtime: {headless: true, offline: true, seed: 42, control_steps: 1}\n"
    )

    def rollout(name: str, paths: dict[str, Path], **kwargs: Any) -> dict[str, Any]:
        assert name == "basketball" and kwargs["seed"] == 42
        assert paths["actor"] == checkpoint and paths["fixture"] == fixture
        return {
            "control_steps": 1,
            "seconds": 0.02,
            "reason": "completed",
            "metrics": {},
        }

    monkeypatch.setattr(_runtime, "run_scene", rollout)
    assert run_playground(config=config).policy_id == "microduck-basketball"
    checkpoint.write_bytes(b"wrong release")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        run_playground(config=config)


def test_microduck_motion_lab_covers_releases_and_frames_the_prop() -> None:
    """Every registered scene has one bay. Keep the ball inside the close shot."""
    from embodichain.extensions.playground.presentations.motion_lab._motion_lab import (
        camera_rail,
        zone_for,
    )
    from embodichain.extensions.playground.presentations.motion_lab._venue import (
        load_layout,
    )
    from embodichain.extensions.playground.scenarios.microduck._catalog import REPLAYS

    layout = load_layout()
    assert {zone_for(name, layout) for name in REPLAYS} == set(layout["zones"])
    assert zone_for("basketball", layout) == "ball"
    root = np.array([[0.0, 0.0, 0.36], [0.35, 0.06, 0.37]])
    eyes, targets, focal = camera_rail("basketball", root)
    np.testing.assert_allclose(targets[:, :2], root[:, :2])
    # The optical axis must stay below the robot's torso to frame its support.
    assert np.all((targets[:, 2] > 0.1) & (targets[:, 2] < root[:, 2]))
    assert np.all(eyes[:, 2] > targets[:, 2]) and focal > 0


@pytest.mark.parametrize(
    "override, cached", [(False, True), (False, False), (True, True)]
)
def test_reference_bundle_forwards_per_clip_budget_and_reports_motion_metrics(
    official_registries: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    override: bool,
    cached: bool,
) -> None:
    """A step cap on motion evaluation must not select the velocity controller."""
    from embodichain.learning.rl.policy_evaluation import cli as eval_cli

    composed = _fake_composed("dexforce-h1-motion-rwm-dexuni", tmp_path)
    clips = [{"name": "dance1_subject1", "alive_frames": 251}]

    def evaluate(args: Any) -> Path:
        assert args.control_steps == 250 and args.command is None
        assert args.expected_robot == composed.robot_id
        assert args.reference_policy == (
            None if override else composed.policy_spec.policy_id
        )
        report = tmp_path / "evaluation.json"
        report.write_text(json.dumps({"clips": clips, "metrics": {"coverage": 0.04}}))
        return report

    monkeypatch.setattr(eval_cli, "run", evaluate)
    session = RLBundleProvider().create_playground_session(
        composed,
        artifacts=PreparedArtifacts(
            cache_dir=tmp_path,
            paths={"run_dir": tmp_path},
            metadata={} if cached else {"model_id": composed.policy_spec.policy_id},
        ),
        options=PlaygroundRunOptions(
            headless=True,
            control_steps=250,
            checkpoint_override=tmp_path / "local.pt" if override else None,
        ),
    )
    with session:
        result = session.run()
    assert result.episodes == tuple(clips)
    assert result.metrics["coverage"] == 0.04
    assert result.control_steps is None


@pytest.mark.parametrize("policy_id", ["g1-supermimic", "rp1-xmimic-v2"])
def test_reference_policy_uses_published_checkpoint_and_registered_workflow(
    policy_id: str,
    official_registries: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Standalone motion weights must reach the per-clip evaluator without a run manifest."""
    from embodichain.extensions.tasks.locomotion.tracking.evaluation import (
        runner,
    )

    composed = _fake_composed(policy_id, tmp_path)
    provider = resolve_policy_provider(composed.policy_spec)
    weights = tmp_path / "weights.pt"
    clips = [{"clip": "walk1_subject1", "steps": 250}]

    def evaluate(
        checkpoint: Path,
        output: Path,
        *,
        max_steps: int,
        num_envs: int | None,
        reference_policy: str,
        expected_robot: str,
    ) -> dict[str, Any]:
        assert expected_robot == composed.robot_id
        assert checkpoint == weights and max_steps == 250
        assert num_envs is None and reference_policy == policy_id
        metadata = output.with_name("metadata.json")
        metadata.write_text("{}")
        return {
            "clips": clips,
            "environment_metadata": metadata.name,
            "metrics": {"invalid": 0},
        }

    monkeypatch.setattr(runner, "evaluate", evaluate)
    with provider.create_playground_session(
        composed,
        artifacts=PreparedArtifacts(cache_dir=tmp_path, paths={"checkpoint": weights}),
        options=PlaygroundRunOptions(
            headless=True, output_dir=tmp_path, control_steps=250
        ),
    ) as session:
        result = session.run()
    assert result.episodes == tuple(clips)
    assert result.metrics["invalid"] == 0


def test_run_options_restrict_robot_assets_before_composition(
    official_registries: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both Python selectors respect the run options before loading a robot."""
    from embodichain.data import constants, dataset
    from embodichain.extensions.robots.unitree.g1.assets import UnitreeG1Locomotion
    from embodichain.lab.policy.config import compose_from_yaml

    # Exercise real path resolution in the otherwise isolated catalog fixture.
    monkeypatch.setattr(
        "embodichain.lab.sim.cfg.robot._get_data_path", dataset.get_data_path
    )
    monkeypatch.setattr(constants, "EMBODICHAIN_DEFAULT_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(dataset, "get_data_class", lambda name: UnitreeG1Locomotion)
    monkeypatch.setattr(
        UnitreeG1Locomotion, "__init__", lambda self: pytest.fail("Unexpected download")
    )
    config = tmp_path / "playground.yaml"
    recipe = "schema_version: 1\npolicy: {id: g1-supermimic}\n"
    config.write_text(recipe)
    missing = "data download --name UnitreeG1Locomotion"
    with pytest.raises(FileNotFoundError, match=missing):
        run_playground(
            policy="g1-supermimic", options=PlaygroundRunOptions(offline=True)
        )
    with pytest.raises(FileNotFoundError, match=missing):
        run_playground(config=config, options=PlaygroundRunOptions(auto_prepare=False))
    config.write_text(recipe + "runtime: {offline: true}\n")
    with pytest.raises(FileNotFoundError, match=missing):
        compose_from_yaml(config)


def test_offline_supermimic_never_constructs_a_downloading_dataset(
    official_registries: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Offline evaluation accepts just the extraction and rejects partial geometry."""
    from embodichain.data import constants, dataset
    from embodichain.extensions.robots.unitree.g1.assets import UnitreeG1Motion
    from embodichain.learning.rl.policy_evaluation import cli as eval_cli

    composed = _fake_composed("g1-supermimic", tmp_path)
    urdf = "g1_29dof_rev_1_0.urdf"
    sources = {
        urdf: sha256(b"model").hexdigest(),
        "mesh.STL": sha256(b"mesh").hexdigest(),
    }
    monkeypatch.setattr(constants, "EMBODICHAIN_DEFAULT_DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(dataset, "get_data_class", lambda name: UnitreeG1Motion)
    monkeypatch.setattr(UnitreeG1Motion, "_sources", staticmethod(lambda: sources))

    def forbid_download(*args: Any) -> None:
        raise AssertionError("Unexpected dataset construction")

    monkeypatch.setattr(UnitreeG1Motion, "__init__", forbid_download)
    directory = tmp_path / "extract" / "UnitreeG1Motion"
    asset = f"UnitreeG1Motion/{urdf}"

    def evaluate(args: Any) -> Path:
        assert dataset.get_data_path(asset) == str(directory / urdf)
        report = tmp_path / "evaluation.json"
        report.write_text('{"clips": []}')
        return report

    monkeypatch.setattr(eval_cli, "run", evaluate)
    with composed.provider.create_playground_session(
        composed,
        artifacts=PreparedArtifacts(
            cache_dir=tmp_path, paths={"checkpoint": tmp_path / "weights.pt"}
        ),
        options=PlaygroundRunOptions(headless=True, offline=True),
    ) as session:
        with pytest.raises(
            FileNotFoundError, match="data download --name UnitreeG1Motion"
        ):
            session.run()
        directory.mkdir(parents=True)
        (directory / urdf).write_bytes(b"model")
        with pytest.raises(FileNotFoundError, match="UnitreeG1Motion"):
            session.run()
        (directory / "mesh.STL").write_bytes(b"mesh")
        assert session.run().episodes == ()
    with pytest.raises(AssertionError, match="Unexpected dataset construction"):
        dataset.get_data_path(asset)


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

    # Legacy bundles missing both class_type and joint_drive_props backfill class_type
    # automatically so calibrated robot preset drives are preserved, and default Newton
    # sessions to dexuni instead of legacy mujoco_warp.
    legacy_env = run_dir / "configs" / "env.yaml"
    legacy_env.write_text(
        "id: UnitreeG1FlatRL-v1\n"
        "physics: newton\n"
        "physics_config:\n"
        "  num_substeps: 1\n"
        "  physics_dt: 0.005\n"
        "  solver_cfg:\n"
        "    solver_type: mujoco_warp\n"
        "    njmax: 1024\n"
        "    nconmax: 256\n"
        "    iterations: 10\n"
        "    ls_iterations: 50\n"
        "robot:\n"
        "  uid: robot\n"
        "  fpath: UnitreeG1Locomotion/g1.usda\n"
        "  init_pos: [0.0, 0.0, 0.8]\n",
        encoding="utf-8",
    )
    legacy_cfg_seen: dict[str, Any] = {}
    orig_run = eval_cli.run
    try:

        def _capture_legacy_gym(args: Any) -> Path:
            assert args.gym_config is not None
            merged = json.loads(Path(args.gym_config).read_text(encoding="utf-8"))
            legacy_cfg_seen.update(merged)
            return report_file

        eval_cli.run = _capture_legacy_gym  # type: ignore[assignment]
        pg.run(episodes=1)
    finally:
        eval_cli.run = orig_run  # type: ignore[assignment]
    assert legacy_cfg_seen["robot"]["class_type"] == "UnitreeG1"
    assert legacy_cfg_seen["robot"]["init_pos"] == [0.0, 0.0, 0.8]
    assert legacy_cfg_seen["physics_config"]["solver_cfg"]["solver_type"] == "dexuni"
    assert (
        legacy_cfg_seen["physics_config"]["solver_cfg"]["mujoco_options"]["iterations"]
        >= 20
    )

    # Also verify standalone local legacy mujoco_warp run upgrades cleanly to dexuni.
    pg_local_legacy = NativeGymPlaygroundSession(
        policy_id="local-legacy-g1",
        robot_id="UnitreeG1",
        variant=None,
        physics_backend="newton",
        run_dir=run_dir,
        options=PlaygroundRunOptions(headless=True),
    )
    local_legacy_seen: dict[str, Any] = {}
    orig_run = eval_cli.run
    try:

        def _capture_local_legacy_gym(args: Any) -> Path:
            assert args.gym_config is not None
            local_legacy_seen.update(
                json.loads(Path(args.gym_config).read_text(encoding="utf-8"))
            )
            return report_file

        eval_cli.run = _capture_local_legacy_gym  # type: ignore[assignment]
        pg_local_legacy.run(episodes=1)
    finally:
        eval_cli.run = orig_run  # type: ignore[assignment]
    solver_seen = local_legacy_seen["physics_config"]["solver_cfg"]
    assert solver_seen["solver_type"] == "dexuni"
    assert solver_seen["mujoco_options"]["njmax"] == 1024
    assert solver_seen["mujoco_options"]["iterations"] == 20

    # Unsupported --record-video fails explicitly instead of silently writing no file.
    pg_video = provider.create_playground_session(
        composed,
        artifacts=artifacts,
        options=PlaygroundRunOptions(headless=True, record_video=tmp_path / "out.mp4"),
    )
    with pytest.raises(ValueError, match="--record-video"):
        pg_video.run(episodes=1)


def test_native_gym_override_preserves_wrenches_paths_unknown_robot_and_syncs_uid(
    official_registries: None, tmp_path: Path
) -> None:
    """NativeGymPlaygroundSession guards wrenches, unknown robot IDs, relative paths, and UID sync."""
    run_dir = tmp_path / "run"
    cfg_dir = run_dir / "configs"
    (cfg_dir / "resources" / "robot").mkdir(parents=True)
    (cfg_dir / "meshes").mkdir(parents=True)
    urdf_file = cfg_dir / "resources" / "robot" / "arm.urdf"
    urdf_file.write_text("<robot name='arm'/>", encoding="utf-8")
    mesh_file = cfg_dir / "meshes" / "box.obj"
    mesh_file.write_text("# obj\n", encoding="utf-8")
    (run_dir / "checkpoint.pt").write_bytes(b"weights")
    (cfg_dir / "train.yaml").write_text("policy: {}\n", encoding="utf-8")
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

    # 1. Joint-wrench / RNE Newton configs must stay on mujoco_warp (dexuni rejects wrenches).
    (cfg_dir / "env.yaml").write_text(
        "id: ForceTask-v1\n"
        "physics: newton\n"
        "physics_config:\n"
        "  enable_joint_wrenches: true\n"
        "  solver_cfg:\n"
        "    solver_type: mujoco_warp\n"
        "    rne_mode: body\n"
        "robot:\n"
        "  uid: robot\n"
        "  class_type: UnitreeG1\n",
        encoding="utf-8",
    )
    wrench_session = NativeGymPlaygroundSession(
        policy_id="force-task",
        robot_id="UnitreeG1",
        variant=None,
        physics_backend="newton",
        run_dir=run_dir,
        options=PlaygroundRunOptions(headless=True),
    )
    assert wrench_session._prepare_gym_config_override(tmp_path / "out_wrench") is None

    # 2. Legacy local runs with unknown robot ID must never inject class_type: "unknown".
    (cfg_dir / "env.yaml").write_text(
        "id: CustomArm-v1\n"
        "physics: default\n"
        "robot:\n"
        "  uid: robot\n"
        "  fpath: ./resources/robot/arm.urdf\n",
        encoding="utf-8",
    )
    unknown_session = NativeGymPlaygroundSession(
        policy_id="legacy-local",
        robot_id="unknown",
        variant=None,
        physics_backend="default",
        run_dir=run_dir,
        options=PlaygroundRunOptions(headless=True),
    )
    assert (
        unknown_session._prepare_gym_config_override(tmp_path / "out_unknown") is None
    )

    # 3. Relative bundle files resolve to absolute paths, logical asset IDs stay untouched,
    #    and robot.uid overrides propagate to ContactSensor, mounted cameras, and env events.
    (cfg_dir / "env.yaml").write_text(
        "id: UnitreeG1FlatRL-v1\n"
        "physics: newton\n"
        "robot:\n"
        "  uid: robot\n"
        "  fpath: ./resources/robot/arm.urdf\n"
        "  logical_usd: UnitreeG1Locomotion/g1.usda\n"
        "rigid_object:\n"
        "  - uid: prop\n"
        "    fpath: ./meshes/box.obj\n"
        "sensor:\n"
        "  - uid: locomotion_contacts\n"
        "    sensor_type: ContactSensor\n"
        "    articulation_cfg_list:\n"
        "      - articulation_uid: robot\n"
        "        link_name_list: []\n"
        "  - uid: head_cam\n"
        "    sensor_type: Camera\n"
        "    offset:\n"
        "      parent: robot/head_link\n"
        "env:\n"
        "  events:\n"
        "    push_robot:\n"
        "      params:\n"
        "        entity_cfg:\n"
        "          uid: robot\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "out_sync"
    out_dir.mkdir()
    uid_session = NativeGymPlaygroundSession(
        policy_id="g1-flat-ppo-newton",
        robot_id="unknown",
        variant=None,
        physics_backend="newton",
        run_dir=run_dir,
        options=PlaygroundRunOptions(headless=True),
        robot_overrides={"uid": "g1_playground"},
    )
    override_path = uid_session._prepare_gym_config_override(out_dir)
    assert override_path is not None
    merged = json.loads(Path(override_path).read_text(encoding="utf-8"))
    assert "class_type" not in merged["robot"]
    assert merged["robot"]["uid"] == "g1_playground"
    assert merged["robot"]["fpath"] == str(urdf_file.resolve())
    assert merged["robot"]["logical_usd"] == "UnitreeG1Locomotion/g1.usda"
    assert merged["rigid_object"][0]["fpath"] == str(mesh_file.resolve())
    assert merged["sensor"][0]["uid"] == "locomotion_contacts"
    assert (
        merged["sensor"][0]["articulation_cfg_list"][0]["articulation_uid"]
        == "g1_playground"
    )
    assert merged["sensor"][1]["offset"]["parent"] == "g1_playground/head_link"
    assert (
        merged["env"]["events"]["push_robot"]["params"]["entity_cfg"]["uid"]
        == "g1_playground"
    )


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

    composed = _fake_composed("g1-flat-ppo-newton", tmp_path)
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

        def close(self) -> None:
            pass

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


def test_partymimic_playground_and_existing_session_have_distinct_resource_contracts(
    official_registries: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Playground builds a carrying scene. Existing sessions still require a clip."""
    from embodichain.lab.sim.dexsim_session import rp1 as rp1_session_mod

    spec = pr.get_policy_spec("rp1-partymimic-sparse5")
    assert spec.runtime.supports_session_attach is False
    assert spec.runtime.scene_mode == "custom_scene"
    assert spec.runtime.supports_viewer
    assert spec.runtime.supports_web is False
    assert spec.runtime.supports_headless

    actor = tmp_path / spec.policy_id / "rp1_sparse5.onnx"
    actor.parent.mkdir()
    actor.write_bytes(b"onnx")
    actor.with_suffix(".yaml").write_text("{}")
    artifacts = PreparedArtifacts(cache_dir=tmp_path, paths={"actor": actor})
    provider = resolve_policy_provider(spec)
    composed_empty = _fake_composed("rp1-partymimic-sparse5", tmp_path)
    monkeypatch.setattr(provider, "check_dependencies", lambda spec: ())
    assert composed_empty.artifact_status().ready
    assert not provider.playground_artifact_status(spec, cache_dir=tmp_path).ready
    with pytest.raises(ValueError, match="--scenario"):
        composed_empty.create_playground(
            PlaygroundRunOptions(headless=True, scenario="missing")
        )
    with pytest.raises(ValueError, match="--web"):
        composed_empty.create_playground(PlaygroundRunOptions(web=True))
    with pytest.raises(ValueError, match="reference_clip.*reference_mjcf"):
        provider.build_session_capability(composed_empty, artifacts=artifacts)
    with pytest.raises(ValueError, match="reference_clip.*reference_mjcf"):
        provider.create_controller(composed_empty, artifacts=artifacts)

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
        policy_overrides={
            "reference_clip": str(clip),
            "reference_mjcf": str(mjcf),
            "crate": "/crate",
            "platform": "/platform",
        },
        cache_dir=tmp_path,
    )
    cap_spec = provider.build_session_capability(composed_ready, artifacts=artifacts)
    assert cap_spec.capability["entrypoint"] == (
        "embodichain.lab.sim.dexsim_session.rp1:RP1ClipAdapter"
    )
    assert cap_spec.capability["resources"] == {
        "reference_clip": str(clip.resolve()),
        "reference_mjcf": str(mjcf.resolve()),
    }

    # Programmatic controller attachment delegates to RP1ClipAdapter and calls adapter.bind(scene).
    captured_requests: list[Any] = []
    bound_scenes: list[Any] = []

    class _FakeRP1ClipAdapter:
        def __init__(self, request: Any) -> None:
            captured_requests.append(request)

        def setup(self, context: Any) -> None:
            del context

        def reset(self, frame: Any) -> None:
            pass

        def bind(self, scene: Any) -> None:
            bound_scenes.append(scene)
            if scene is None:
                raise ValueError("Expected a finalized DexUni Scene")

        def close(self) -> None:
            return None

    monkeypatch.setattr(rp1_session_mod, "RP1ClipAdapter", _FakeRP1ClipAdapter)
    controller = provider.create_controller(composed_ready, artifacts=artifacts)
    assert len(captured_requests) == 1
    req = captured_requests[0]
    assert req.models["actor"] == actor
    assert req.resources == {
        "reference_clip": clip.resolve(),
        "reference_mjcf": mjcf.resolve(),
    }
    assert req.config["crate"] == "/crate"
    assert req.config["platform"] == "/platform"
    assert "reference_clip" not in req.config
    assert "reference_mjcf" not in req.config

    fake_robot = SimpleNamespace(joint_names=("j0",), link_names=("pelvis",), uid="rp1")
    with pytest.raises(ValueError, match="DexUni Scene"):
        controller.bind(fake_robot, sim=None)

    sentinel_scene = SimpleNamespace(name="dexuni_carrying_scene")
    fake_sim = SimpleNamespace(
        cfg=SimpleNamespace(physics_dt=0.005),
        _spawn_scene=SimpleNamespace(builder=SimpleNamespace(result=sentinel_scene)),
    )
    fake_robot.get_qpos = fake_robot.get_qvel = lambda: np.zeros(1)
    composed_ready.attach(fake_robot, sim=fake_sim, auto_prepare=False).close()
    assert bound_scenes == [None, sentinel_scene]
    assert captured_requests[-1].models["actor"] == actor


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
