# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Unit and runtime tests for DirectSceneSession, scene validation, and demo dispatch."""

from __future__ import annotations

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
