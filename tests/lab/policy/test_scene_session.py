# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit and runtime tests for DirectSceneSession, scene validation, and demo dispatch."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from embodichain.demo_registry import DemoAssumptionSpec, DemoPresetSpec
from embodichain.lab.policy.scene_session import (
    DirectSceneSession,
    PreparedSceneArtifacts,
    SceneArtifactStatus,
    SceneBuildResult,
    SceneRunOptions,
    run_demo_playground,
    validate_scene_spec,
)
from embodichain.scene_registry import (
    SceneAnchorSpec,
    SceneArtifactSpec,
    SceneEntityDecl,
    SceneJointDecl,
    SceneRuntimeSpec,
    SceneSpec,
)


class _StaticFileSceneProvider:
    """Minimal SceneProvider for static dependency and digest tests."""

    def __init__(self, paths: dict[str, Path]) -> None:
        self._paths = paths

    def artifact_status(
        self, spec: SceneSpec, *, data_root: Path | None = None
    ) -> SceneArtifactStatus:
        root = data_root or Path(".")
        missing = tuple(k for k, p in self._paths.items() if not p.exists())
        return SceneArtifactStatus(
            ready=not missing, data_root=root, missing=missing, paths=self._paths
        )

    def prepare(
        self,
        spec: SceneSpec,
        *,
        data_root: Path | None = None,
        offline: bool = False,
    ) -> PreparedSceneArtifacts:
        del offline
        root = data_root or Path(".")
        return PreparedSceneArtifacts(data_root=root, paths=self._paths)

    def build_scene(
        self,
        spec: SceneSpec,
        *,
        artifacts: PreparedSceneArtifacts,
        options: SceneRunOptions,
    ) -> SceneBuildResult:
        del spec, artifacts, options
        return SceneBuildResult()


@pytest.mark.no_sim
def test_scene_run_options_render_and_presentation_defaults(tmp_path: Path) -> None:
    """Headless physics skips rendering and presentation unless screenshot/viewer is requested."""
    headless = SceneRunOptions(headless=True, simulate=True, steps=20)
    assert headless.mode == "headless"
    assert not headless.needs_rendering
    assert not headless.use_presentation

    headless_shot = SceneRunOptions(
        headless=True, screenshot_path=tmp_path / "shot.png"
    )
    assert headless_shot.needs_rendering
    assert headless_shot.use_presentation

    explicit_no_pres = SceneRunOptions(
        headless=True,
        screenshot_path=tmp_path / "shot.png",
        presentation=False,
    )
    assert explicit_no_pres.needs_rendering
    assert not explicit_no_pres.use_presentation

    explicit_renderer = SceneRunOptions(headless=True, renderer="hybrid")
    assert explicit_renderer.needs_rendering
    assert explicit_renderer.use_presentation

    explicit_no_render = SceneRunOptions(headless=True, renderer="no-render")
    assert not explicit_no_render.needs_rendering
    assert not explicit_no_render.use_presentation


@pytest.mark.no_sim
def test_validate_scene_spec_checks_usda_dependencies_and_up_axis(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Static validation detects missing relative USDA refs, path escapes, and Y-up headers."""
    scene_dir = tmp_path / "good_room"
    (scene_dir / "visual").mkdir(parents=True)
    (scene_dir / "visual" / "room.glb").write_bytes(b"glb-placeholder")
    good_usd = scene_dir / "room.usda"
    good_usd.write_text(
        '#usda 1.0\n(\n  upAxis = "Z"\n  metersPerUnit = 1\n)\n'
        'def Xform "Visual" (prepend references = @./visual/room.glb@) {}\n',
        encoding="utf-8",
    )

    spec = SceneSpec(
        scene_id="unit-good-room",
        title="Good Room",
        description="Valid USDA scene.",
        kind="usd",
        provider_path="tests.lab.policy.test_scene_session:_StaticFileSceneProvider",
        runtime=SceneRuntimeSpec(
            physics_backends=("newton",), default_physics_backend="newton"
        ),
        anchors=(SceneAnchorSpec(name="origin", pos=(0.0, 0.0, 0.0)),),
        entities=(
            SceneEntityDecl(uid="floor", kind="static_collider", body_type="static"),
        ),
        artifacts=SceneArtifactSpec(source="unit-test", license="Apache-2.0"),
    )
    monkeypatch.setattr(
        "embodichain.lab.policy.scene_session.resolve_scene_provider",
        lambda _spec: _StaticFileSceneProvider({"usd": good_usd}),
    )
    good_report = validate_scene_spec(spec, offline=True, runtime=False)
    assert good_report.passed

    bad_usd = scene_dir / "bad.usda"
    bad_usd.write_text(
        '#usda 1.0\n(\n  upAxis = "Y"\n  metersPerUnit = 0.01\n)\n'
        'def Xform "Missing" (prepend references = @./visual/missing.glb@) {}\n'
        'def Xform "Escape" (prepend references = @../../outside.glb@) {}\n',
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "embodichain.lab.policy.scene_session.resolve_scene_provider",
        lambda _spec: _StaticFileSceneProvider({"usd": bad_usd}),
    )
    bad_report = validate_scene_spec(spec, offline=True, runtime=False)
    assert not bad_report.passed
    dep_check = next(
        c for c in bad_report.checks if c["name"] == "static.relative_dependencies"
    )
    assert dep_check["status"] == "failed"
    assert "upAxis='Y'" in dep_check["message"]
    assert "metersPerUnit=0.01" in dep_check["message"]
    assert "missing.glb" in dep_check["message"]
    assert "escapes" in dep_check["message"]


@pytest.mark.no_sim
def test_validate_scene_spec_checks_urdf_meshes_and_joint_declarations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Static validation verifies URDF mesh paths and declared joint limits match."""
    mesh_dir = tmp_path / "meshes"
    mesh_dir.mkdir()
    (mesh_dir / "door.obj").write_text("v 0 0 0\n", encoding="utf-8")
    urdf = tmp_path / "appliance.urdf"
    urdf.write_text(
        """<robot name="appliance">
  <link name="base">
    <visual><geometry><mesh filename="meshes/door.obj"/></geometry></visual>
  </link>
  <link name="door"/>
  <joint name="door_hinge" type="revolute">
    <parent link="base"/><child link="door"/>
    <limit lower="0.0" upper="1.5" effort="10" velocity="1"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )

    spec = SceneSpec(
        scene_id="unit-appliance",
        title="Appliance",
        description="URDF articulation scene.",
        kind="fragment",
        provider_path="tests.lab.policy.test_scene_session:_StaticFileSceneProvider",
        entities=(
            SceneEntityDecl(
                uid="appliance",
                kind="articulation",
                source_asset="Appliance/appliance.urdf",
                joints=(
                    SceneJointDecl(
                        name="door_hinge",
                        joint_type="revolute",
                        limits=(0.0, 1.5),
                    ),
                ),
            ),
        ),
        artifacts=SceneArtifactSpec(source="unit-test", license="Apache-2.0"),
    )
    monkeypatch.setattr(
        "embodichain.lab.policy.scene_session.resolve_scene_provider",
        lambda _spec: _StaticFileSceneProvider({"appliance": urdf}),
    )
    assert validate_scene_spec(spec, offline=True, runtime=False).passed

    # Mismatched joint limit must fail static validation.
    wrong_limit_spec = SceneSpec(
        scene_id="unit-appliance-bad",
        title="Appliance Bad",
        description="Mismatched joint limit.",
        kind="fragment",
        provider_path="tests.lab.policy.test_scene_session:_StaticFileSceneProvider",
        entities=(
            SceneEntityDecl(
                uid="appliance",
                kind="articulation",
                source_asset="Appliance/appliance.urdf",
                joints=(
                    SceneJointDecl(
                        name="door_hinge",
                        joint_type="revolute",
                        limits=(0.0, 3.0),
                    ),
                ),
            ),
        ),
        artifacts=SceneArtifactSpec(source="unit-test", license="Apache-2.0"),
    )
    bad = validate_scene_spec(wrong_limit_spec, offline=True, runtime=False)
    assert not bad.passed
    assert any("differ from declared" in c["message"] for c in bad.checks)


@pytest.mark.no_sim
def test_run_demo_playground_rejects_invalidated_assumption_before_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """run_demo_playground fails before invoking simulation when an assumption breaks."""
    demo = DemoPresetSpec(
        demo_id="unit-step-demo",
        title="Unit Step Demo",
        description="Guarded height assumption.",
        scene_id="kitchen-appliance-workcell",
        physics_backend="newton",
        assumptions=(
            DemoAssumptionSpec(
                name="platform_height_m",
                expected=0.48,
                tolerance=1e-3,
                invalidation_reason="Must re-qualify reference clip.",
            ),
        ),
    )
    called = False

    def _never_run(*args: Any, **kwargs: Any) -> None:
        nonlocal called
        called = True
        raise AssertionError("Simulation must not launch on invalidated assumption")

    monkeypatch.setattr(
        "embodichain.lab.policy.scene_session.run_scene_playground", _never_run
    )
    with pytest.raises(ValueError, match="platform_height_m"):
        run_demo_playground(
            demo,
            scene_overrides={"platform_height_m": 0.65},
            scene_options=SceneRunOptions(headless=True),
        )
    assert not called


@pytest.mark.no_sim
def test_direct_scene_session_accepts_scene_id_string() -> None:
    """DirectSceneSession resolves a registered scene ID string lazily without starting sim."""
    session = DirectSceneSession(
        "kitchen-appliance-workcell",
        options=SceneRunOptions(headless=True),
        provider=_StaticFileSceneProvider({}),
    )
    assert session.spec.scene_id == "kitchen-appliance-workcell"
    assert session.physics_backend == "newton"
    assert session.sim is None
    session.close()


@pytest.mark.no_sim
def test_validate_scene_spec_checks_options_offline_and_forwards_viser_config() -> None:
    """Static validation checks scene options before prepare, and Viser options forward cleanly."""
    from embodichain.lab.policy.scene_session import _build_scene_sim_cfg
    from embodichain.scene_registry import get_scene_spec

    with pytest.raises(ValueError, match="difficulty"):
        validate_scene_spec(
            "locomotion-terrain-course",
            offline=True,
            runtime=False,
            options=SceneRunOptions(headless=True, scene_overrides={"difficulty": 2.0}),
        )
    with pytest.raises(ValueError, match="presentation pack"):
        validate_scene_spec(
            "locomotion-terrain-course",
            offline=True,
            runtime=False,
            options=SceneRunOptions(headless=True, presentation_pack="unknown-pack"),
        )

    spec = get_scene_spec("locomotion-terrain-course")
    sim_cfg = _build_scene_sim_cfg(
        spec,
        physics_backend="newton",
        options=SceneRunOptions(
            viser=True,
            num_envs=2,
            viser_env_ids=[1],
            viser_fps=3.0,
            viser_image_fps=1.0,
            viser_soft_body_fps=0.5,
        ),
    )
    assert sim_cfg.visualization is not None
    assert sim_cfg.visualization.env_ids == [1]
    assert sim_cfg.visualization.scene_fps == pytest.approx(3.0)
    assert sim_cfg.visualization.sensor_image_fps == pytest.approx(1.0)
    assert sim_cfg.visualization.soft_body_fps == pytest.approx(0.5)


@pytest.mark.no_sim
def test_usd_reset_check_detects_articulation_drift_and_missing_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """USD check_deterministic_reset compares full per-env orientation/qpos and marks missing snapshots unverified."""
    from types import SimpleNamespace

    from embodichain.lab.sim.scene import EntityState, SceneState

    usd_spec = SceneSpec(
        scene_id="unit-usd-artic",
        title="Unit USD Artic",
        description="USD articulated scene.",
        kind="usd",
        provider_path="tests.lab.policy.test_scene_session:_StaticFileSceneProvider",
        runtime=SceneRuntimeSpec(
            physics_backends=("newton",), default_physics_backend="newton"
        ),
        anchors=(SceneAnchorSpec(name="origin", pos=(0.0, 0.0, 0.0)),),
        entities=(SceneEntityDecl(uid="door", kind="articulation"),),
        artifacts=SceneArtifactSpec(source="unit-test", license="Apache-2.0"),
    )
    session = DirectSceneSession(
        usd_spec,
        options=SceneRunOptions(headless=True, num_envs=2),
        provider=_StaticFileSceneProvider({}),
    )
    session._sim = SimpleNamespace(
        num_envs=2,
        update=lambda step=1: None,
        get_rigid_object_uid_list=lambda: [],
        get_articulation_uid_list=lambda: ["door"],
        get_visual_object_uid_list=lambda: [],
        get_articulation=lambda _u: SimpleNamespace(joint_names=("door_hinge",)),
    )
    session._build = SceneBuildResult(usd_cfg=SimpleNamespace(name="unit"))
    session._initial_state = None
    monkeypatch.setattr(session, "reset", lambda: True)

    row_env0 = EntityState(
        uid="door",
        kind="articulation",
        body_type=None,
        pose=(0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0),
        velocity=(0.0,) * 6,
        joint_names=("door_hinge",),
        qpos=(0.2,),
        qvel=(0.0,),
        target_qpos=(0.2,),
        target_qvel=(0.0,),
        qf=(0.0,),
    )
    row_env1_first = EntityState(
        uid="door",
        kind="articulation",
        body_type=None,
        pose=(0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0),
        velocity=(0.0,) * 6,
        joint_names=("door_hinge",),
        qpos=(0.2,),
        qvel=(0.0,),
        target_qpos=(0.2,),
        target_qvel=(0.0,),
        qf=(0.0,),
    )
    row_env1_second = EntityState(
        uid="door",
        kind="articulation",
        body_type=None,
        pose=(0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0),
        velocity=(0.0,) * 6,
        joint_names=("door_hinge",),
        qpos=(1.2,),  # 1 rad door drift in second env only
        qvel=(0.0,),
        target_qpos=(1.2,),
        target_qvel=(0.0,),
        qf=(0.0,),
    )
    snaps = iter(
        [
            SceneState(
                env_ids=(0, 1),
                batches=((row_env0,), (row_env1_first,)),
                physics_backend="newton",
                _owner=session._sim,
                _topology=(),
            ),
            SceneState(
                env_ids=(0, 1),
                batches=((row_env0,), (row_env1_second,)),
                physics_backend="newton",
                _owner=session._sim,
                _topology=(),
            ),
        ]
    )
    monkeypatch.setattr(session, "_capture_physical_state", lambda: next(snaps))

    passed, checks = session.check_deterministic_reset(steps=5)
    assert passed is False
    assert checks[0]["status"] == "failed"
    assert checks[0]["metrics"]["max_qpos_diff"] == pytest.approx(1.0)
    assert "env1:door" in checks[0]["message"]

    # Changing ONLY qvel, ONLY target_qpos, or ONLY root velocity in env 1 must also fail.
    for field_name, changed_value, metric_key in (
        ("qvel", (1.0,), "max_qvel_diff"),
        ("target_qpos", (0.7,), "max_target_qpos_diff"),
        ("velocity", (0.0, 0.0, 0.5, 0.0, 0.0, 0.0), "max_vel_diff"),
    ):
        row_env1_drifted = replace(row_env1_first, **{field_name: changed_value})
        drift_snaps = iter(
            [
                SceneState(
                    env_ids=(0, 1),
                    batches=((row_env0,), (row_env1_first,)),
                    physics_backend="newton",
                    _owner=session._sim,
                    _topology=(),
                ),
                SceneState(
                    env_ids=(0, 1),
                    batches=((row_env0,), (row_env1_drifted,)),
                    physics_backend="newton",
                    _owner=session._sim,
                    _topology=(),
                ),
            ]
        )
        monkeypatch.setattr(
            session, "_capture_physical_state", lambda: next(drift_snaps)
        )
        drift_passed, drift_checks = session.check_deterministic_reset(steps=5)
        assert drift_passed is False
        assert drift_checks[0]["status"] == "failed"
        assert drift_checks[0]["metrics"][metric_key] > 0.1
        assert "env1:door" in drift_checks[0]["message"]

    # Missing snapshot must leave check unverified, not passed.
    monkeypatch.setattr(session, "_capture_physical_state", lambda: None)
    passed_none, checks_none = session.check_deterministic_reset(steps=5)
    assert passed_none is False
    assert checks_none[0]["status"] == "unverified"


@pytest.mark.no_sim
def test_direct_scene_session_cleans_up_sim_when_initial_snapshot_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If _capture_physical_state raises during start, _close_after_failure runs and references clear."""
    import embodichain.lab.sim as sim_pkg

    closed_with: list[BaseException] = []

    class _FakeSim:
        num_envs = 1

        def __init__(self, cfg: Any, requires_native_renderer: bool = False) -> None:
            del cfg, requires_native_renderer

        def prepare(self) -> None:
            pass

        def _close_after_failure(self, err: BaseException) -> None:
            closed_with.append(err)

    monkeypatch.setattr(sim_pkg, "SimulationManager", _FakeSim)
    session = DirectSceneSession(
        "locomotion-terrain-course",
        options=SceneRunOptions(headless=True),
        provider=_StaticFileSceneProvider({}),
    )

    def _boom() -> None:
        raise ValueError("non-finite rigid state")

    monkeypatch.setattr(session, "_capture_physical_state", _boom)
    with pytest.raises(ValueError, match="non-finite rigid state"):
        with session:
            pass
    assert len(closed_with) == 1
    assert session.sim is None
    assert session._build is None
    assert session._initial_state is None


@pytest.mark.no_sim
def test_validate_scene_spec_preserves_explicit_check_reset_false(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """validate_scene_spec honors check_reset=False and leaves reset-dependent evidence unverified."""
    from types import SimpleNamespace

    from embodichain.lab.policy.scene_session import ScenePlaygroundResult

    captured_opts: list[SceneRunOptions] = []

    class _FakeSession:
        def __init__(
            self, spec: Any, *, options: SceneRunOptions, **kwargs: Any
        ) -> None:
            del kwargs
            self._spec = spec
            self._options = options
            self._build = SceneBuildResult()
            self.sim = SimpleNamespace(num_envs=options.num_envs)
            captured_opts.append(options)

        def __enter__(self) -> _FakeSession:
            return self

        def __exit__(self, *args: Any) -> None:
            pass

        def _capture_physical_state(self) -> Any:
            return SimpleNamespace(batches=((), ()))

        def run(self) -> ScenePlaygroundResult:
            return ScenePlaygroundResult(
                scene_id=self._spec.scene_id,
                kind=self._spec.kind,
                mode="headless",
                physics_backend="default",
                reason="physics steps reached",
                physics_steps=self._options.steps or 0,
                resets=0,
                entities=(),
                checks=(),
                deterministic_reset_passed=None,
            )

    monkeypatch.setattr(
        "embodichain.lab.policy.scene_session.DirectSceneSession", _FakeSession
    )
    report = validate_scene_spec(
        "locomotion-terrain-course",
        offline=True,
        runtime=True,
        num_envs=2,
        options=SceneRunOptions(
            headless=True,
            physics_backend="default",
            steps=3,
            num_envs=2,
            check_reset=False,
        ),
    )
    assert captured_opts[0].check_reset is False
    assert report.runtime_result is not None
    assert report.runtime_result.physics_steps == 3
    assert report.runtime_result.resets == 0
    assert report.evidence_observed.get("physical_stepping") == "verified"
    assert "rl_readiness" not in report.evidence_observed
    by_name = {c["name"]: c["status"] for c in report.checks}
    assert by_name["runtime.physical_stepping"] == "passed"
    assert by_name["scene.deterministic_reset"] == "unverified"
    assert by_name["runtime.multi_env_rl_readiness"] == "unverified"


@pytest.mark.no_sim
def test_validate_scene_spec_gensim_export_respects_editable_flag(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Portable non-editable scenes pass --check-gensim-export while editable scenes require SceneExportImporter."""
    from embodichain.lab.sim.cfg import RigidObjectCfg
    from embodichain.lab.sim.scene import SceneFragment
    from embodichain.lab.sim.scene.provider import export_fragment_to_gensim
    from embodichain.lab.sim.shapes import CubeCfg

    class _NonTableExportProvider(_StaticFileSceneProvider):
        def export_editable_gensim(
            self,
            spec: SceneSpec,
            *,
            artifacts: PreparedSceneArtifacts,
            options: Any,
            output_dir: Path,
        ) -> Path:
            del artifacts, options
            frag = SceneFragment(
                [
                    RigidObjectCfg(
                        uid="workbench",
                        shape=CubeCfg(size=[1.0, 0.8, 0.8]),
                        body_type="static",
                        init_pos=(0.0, 0.0, 0.4),
                    ),
                    RigidObjectCfg(
                        uid="peg",
                        shape=CubeCfg(size=[0.04, 0.04, 0.08]),
                        body_type="dynamic",
                        init_pos=(0.0, 0.0, 0.85),
                    ),
                ]
            )
            return export_fragment_to_gensim(
                spec,
                frag,
                output_dir=output_dir,
                support_uid="workbench",
                parent_by_uid={"peg": "workbench"},
            )

    base_kwargs = dict(
        title="Workbench Export",
        description="Non-table portable scene.",
        kind="fragment",
        provider_path="tests.lab.policy.test_scene_session:_StaticFileSceneProvider",
        runtime=SceneRuntimeSpec(
            physics_backends=("newton",), default_physics_backend="newton"
        ),
        anchors=(SceneAnchorSpec(name="robot_mount", pos=(0.0, -0.6, 0.0)),),
        entities=(
            SceneEntityDecl(uid="workbench", kind="rigid", body_type="static"),
            SceneEntityDecl(uid="peg", kind="rigid", body_type="dynamic"),
        ),
        artifacts=SceneArtifactSpec(source="unit-test", license="Apache-2.0"),
    )
    portable_spec = SceneSpec(
        scene_id="unit-portable-wb",
        supports_editable_gensim=False,
        **base_kwargs,
    )
    editable_spec = SceneSpec(
        scene_id="unit-editable-wb-bad",
        supports_editable_gensim=True,
        **base_kwargs,
    )
    monkeypatch.setattr(
        "embodichain.lab.policy.scene_session.resolve_scene_provider",
        lambda _spec: _NonTableExportProvider({}),
    )

    portable_report = validate_scene_spec(
        portable_spec, offline=True, runtime=False, check_gensim_export=True
    )
    assert portable_report.passed is True
    p_check = next(
        c
        for c in portable_report.checks
        if c["name"] == "contract.gensim_export_roundtrip"
    )
    assert p_check["status"] == "passed"
    assert p_check["metrics"]["editable_editor_verified"] == 0.0
    assert "portable" in p_check["message"]

    editable_report = validate_scene_spec(
        editable_spec, offline=True, runtime=False, check_gensim_export=True
    )
    assert editable_report.passed is False
    e_check = next(
        c
        for c in editable_report.checks
        if c["name"] == "contract.gensim_export_roundtrip"
    )
    assert e_check["status"] == "failed"
    assert "table" in e_check["message"]


@pytest.mark.no_sim
def test_direct_scene_session_reports_resolved_build_anchors_in_result_and_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DirectSceneSession.run() overlays resolved build anchors onto catalog anchors in result and saved JSON."""
    import json

    import embodichain.lab.sim as sim_pkg
    from embodichain.lab.sim.scene import SceneBuildOptions, resolve_scene_provider
    from embodichain.scene_registry import get_scene_spec

    spec = get_scene_spec("locomotion-terrain-course")
    provider = resolve_scene_provider(spec)
    flat_params = {"terrain_type": "flat", "obstacle_density": 0.0}
    expected_build = provider.build_scene(
        spec,
        artifacts=provider.prepare(spec, offline=True),
        options=SceneBuildOptions(
            physics_backend="default",
            seed=0,
            params=flat_params,
            include_presentation=False,
            needs_rendering=False,
        ),
    )

    class _FakeSim:
        num_envs = 2
        simulation_time = 0.0
        physics_backend = "default"
        visualization_runtime = None

        def __init__(self, cfg: Any, requires_native_renderer: bool = False) -> None:
            del cfg, requires_native_renderer

        def add_rigid_object(self, cfg: Any) -> None:
            del cfg

        def add_light(self, cfg: Any) -> None:
            del cfg

        def prepare(self) -> None:
            pass

        def update(self, step: int = 1) -> None:
            self.simulation_time += 0.005 * step

        def get_rigid_object_uid_list(self) -> list[str]:
            return []

        def get_articulation_uid_list(self) -> list[str]:
            return []

        def get_robot_uid_list(self) -> list[str]:
            return []

        def get_rigid_object_group_uid_list(self) -> list[str]:
            return []

        def get_deformable_object_uid_list(self) -> list[str]:
            return []

        def get_visual_object_uid_list(self) -> list[str]:
            return []

        def _close_after_failure(self, err: BaseException) -> None:
            del err

        def close(self) -> None:
            pass

    monkeypatch.setattr(sim_pkg, "SimulationManager", _FakeSim)
    report_path = tmp_path / "flat_scene_report.json"
    opts = SceneRunOptions(
        headless=True,
        simulate=True,
        steps=4,
        num_envs=2,
        physics_backend="default",
        sim_device="cpu",
        check_reset=False,
        scene_overrides=flat_params,
        report_path=report_path,
        offline=True,
    )
    with DirectSceneSession(spec, options=opts, provider=provider) as session:
        monkeypatch.setattr(session, "_capture_physical_state", lambda: None)
        result = session.run()

    saved = json.loads(report_path.read_text(encoding="utf-8"))
    for anchor_name in ("robot_spawn_origin", "goal_pad"):
        expected_pos = list(expected_build.anchors[anchor_name].pos)
        assert result.anchors[anchor_name]["pos"] == pytest.approx(
            expected_pos, abs=1e-5
        )
        assert saved["anchors"][anchor_name]["pos"] == pytest.approx(
            expected_pos, abs=1e-5
        )
        assert result.anchors[anchor_name]["pos"][:2] == pytest.approx([0.0, 0.0])


@pytest.mark.requires_sim
class TestDirectSceneSessionRuntime:
    """Real SimulationManager verification of fragment stepping and deterministic reset."""

    def test_primitive_fragment_scene_steps_and_resets_deterministically(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """DirectSceneSession steps, restores state cleanly, and closes exactly once."""
        from embodichain.lab.sim.cfg import RigidBodyPhysicsCfg, RigidObjectCfg
        from embodichain.lab.sim.scene import SceneFragment
        from embodichain.lab.sim.shapes import CubeCfg

        class _PrimitiveProvider:
            def artifact_status(
                self, spec: SceneSpec, *, data_root: Path | None = None
            ) -> SceneArtifactStatus:
                return SceneArtifactStatus(ready=True, data_root=data_root or tmp_path)

            def prepare(
                self,
                spec: SceneSpec,
                *,
                data_root: Path | None = None,
                offline: bool = False,
            ) -> PreparedSceneArtifacts:
                return PreparedSceneArtifacts(data_root=data_root or tmp_path)

            def build_scene(
                self,
                spec: SceneSpec,
                *,
                artifacts: PreparedSceneArtifacts,
                options: SceneRunOptions,
            ) -> SceneBuildResult:
                del artifacts, options
                fragment = SceneFragment(
                    [
                        RigidObjectCfg(
                            uid="table",
                            shape=CubeCfg(size=[1.0, 1.0, 0.2]),
                            body_type="static",
                            init_pos=(0.0, 0.0, 0.1),
                        ),
                        RigidObjectCfg(
                            uid="block",
                            shape=CubeCfg(size=[0.06, 0.06, 0.06]),
                            body_type="dynamic",
                            init_pos=(0.0, 0.0, 0.25),
                            attrs=RigidBodyPhysicsCfg.from_dict(
                                {"mass_props": {"mass": 0.1}}
                            ),
                        ),
                    ],
                    anchors={a.name: a.to_matrix() for a in spec.anchors},
                )
                return SceneBuildResult(fragment=fragment)

        spec = SceneSpec(
            scene_id="unit-primitive-tabletop",
            title="Unit Primitive Tabletop",
            description="Minimal physical fragment for deterministic reset testing.",
            kind="fragment",
            provider_path="tests.lab.policy.test_scene_session:_PrimitiveProvider",
            runtime=SceneRuntimeSpec(
                physics_backends=("default",),
                default_physics_backend="default",
                enable_ground_plane=True,
                default_physics_dt=0.01,
            ),
            anchors=(SceneAnchorSpec(name="robot_mount", pos=(0.0, -0.6, 0.0)),),
            entities=(
                SceneEntityDecl(uid="table", kind="rigid", body_type="static"),
                SceneEntityDecl(
                    uid="block", kind="rigid", body_type="dynamic", mass_kg=0.1
                ),
            ),
            artifacts=SceneArtifactSpec(source="unit-test", license="Apache-2.0"),
        )
        report_file = tmp_path / "scene_report.json"
        opts = SceneRunOptions(
            headless=True,
            simulate=True,
            steps=15,
            physics_backend="default",
            sim_device="cpu",
            check_reset=True,
            report_path=report_file,
        )
        with DirectSceneSession(
            spec, options=opts, provider=_PrimitiveProvider()
        ) as session:
            result = session.run()
            assert result.scene_id == "unit-primitive-tabletop"
            assert result.physics_steps == 30  # 15 steps before reset + 15 after
            assert result.resets == 1
            assert result.deterministic_reset_passed is True
            assert report_file.is_file()
            assert {e["uid"] for e in result.entities} >= {"table", "block"}
        # Second close is a safe no-op.
        session.close()
        assert session.sim is None
