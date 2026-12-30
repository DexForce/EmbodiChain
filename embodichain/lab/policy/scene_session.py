# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Direct simulation session, qualification, and demo dispatch for scenes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from copy import deepcopy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from embodichain.demo_registry import (
    DemoPresetSpec,
    get_demo_spec,
    load_demo_manifest,
    validate_demo_preset,
)
from embodichain.lab.sim.scene.provider import (
    GenSimEditableSceneProvider,
    PreparedSceneArtifacts,
    SceneArtifactStatus,
    SceneBuildOptions,
    SceneBuildResult,
    SceneProvider,
    SceneTerrainData,
    resolve_scene_provider,
)
from embodichain.scene_registry import (
    SceneSpec,
    check_scene_compatibility,
    get_scene_spec,
    load_scene_manifest,
)
from embodichain.utils import configclass

if TYPE_CHECKING:
    from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
    from embodichain.lab.sim.scene import SceneState

    from .playground import PlaygroundResult
    from .provider import PlaygroundRunOptions

__all__ = [
    "DirectSceneSession",
    "PreparedSceneArtifacts",
    "SceneArtifactStatus",
    "SceneBuildOptions",
    "SceneBuildResult",
    "ScenePlaygroundResult",
    "SceneProvider",
    "SceneRunOptions",
    "SceneTerrainData",
    "SceneValidationReport",
    "resolve_scene_provider",
    "run_demo_playground",
    "run_scene_playground",
    "validate_scene_spec",
]

_USDA_ASSET_REF_RE = re.compile(r"@([^@\r\n]+)@")
_USDA_UP_AXIS_RE = re.compile(r'upAxis\s*=\s*"([^"]+)"')
_USDA_METERS_RE = re.compile(r"metersPerUnit\s*=\s*([0-9eE.+\-]+)")


@configclass
class SceneRunOptions:
    """Execution options for independent scene preview, stepping, and checks."""

    viewer: bool = True
    viser: bool = False
    web: bool = False
    headless: bool = False
    simulate: bool = False
    steps: int | None = None
    seed: int | None = None
    physics_backend: str | None = None
    sim_device: str | None = None
    gpu_id: int = 0
    renderer: str | None = None
    presentation: bool | None = None
    presentation_pack: str | None = None
    num_envs: int = 1
    check_reset: bool | None = None
    report_path: Path | None = None
    screenshot_path: Path | None = None
    resolution: tuple[int, int] = (1280, 720)
    output_dir: Path | None = None
    data_root: Path | None = None
    offline: bool = False
    auto_prepare: bool = True
    viser_host: str = "127.0.0.1"
    viser_port: int = 8080
    viser_fps: float | None = None
    viser_image_fps: float | None = None
    viser_soft_body_fps: float | None = None
    viser_env_ids: tuple[int | str, ...] | list[int | str] | None = None
    web_port: int | None = None
    web_fps: float | None = None
    scene_overrides: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.web and self.viser:
            raise ValueError("--web and --viser cannot be combined.")
        if self.headless and (self.viewer and not self.viser):
            self.viewer = False
        if self.web:
            self.viewer = True
            self.headless = False
        elif self.viser:
            self.viewer = False
            self.headless = True
        for attr in ("report_path", "screenshot_path", "output_dir", "data_root"):
            value = getattr(self, attr)
            if value is not None and not isinstance(value, Path):
                setattr(self, attr, Path(value).expanduser())
        if len(self.resolution) != 2 or any(
            type(v) is not int or v <= 0 for v in self.resolution
        ):
            raise ValueError("resolution must contain two positive integers.")
        self.resolution = (int(self.resolution[0]), int(self.resolution[1]))
        if self.steps is not None and (type(self.steps) is not int or self.steps <= 0):
            raise ValueError("steps must be a positive integer.")
        if type(self.num_envs) is not int or self.num_envs <= 0:
            raise ValueError("num_envs must be a positive integer.")
        if not isinstance(self.scene_overrides, dict):
            self.scene_overrides = dict(self.scene_overrides)

    def to_build_options(
        self, *, physics_backend: str | None = None
    ) -> SceneBuildOptions:
        """Convert runtime run options into policy-free :class:`SceneBuildOptions`."""
        return SceneBuildOptions(
            physics_backend=physics_backend or self.physics_backend,
            seed=self.seed,
            params=dict(self.scene_overrides),
            include_presentation=self.use_presentation,
            presentation_pack=self.presentation_pack,
            needs_rendering=self.needs_rendering,
            num_envs=self.num_envs,
        )

    @property
    def mode(self) -> str:
        """Return normalized presentation mode label."""
        if self.viser:
            return "viser"
        if self.web:
            return "web"
        if self.viewer and not self.headless:
            return "viewer"
        return "headless"

    @property
    def needs_rendering(self) -> bool:
        """Return whether World creation must reserve a native or browser renderer."""
        explicit_renderer = self.renderer not in (None, "auto", "no-render")
        return (
            (self.viewer and not self.headless)
            or self.viser
            or self.web
            or self.screenshot_path is not None
            or explicit_renderer
        )

    @property
    def use_presentation(self) -> bool:
        """Return whether render-only presentation assets should be loaded."""
        if self.presentation is not None:
            return self.presentation
        return self.needs_rendering


@dataclass(frozen=True)
class ScenePlaygroundResult:
    """Normalized inspection, stepping, and reset summary for a scene session."""

    scene_id: str
    kind: str
    mode: str
    physics_backend: str
    reason: str
    physics_steps: int = 0
    simulation_time: float = 0.0
    resets: int = 0
    entities: tuple[Mapping[str, Any], ...] = ()
    anchors: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    checks: tuple[Mapping[str, Any], ...] = ()
    deterministic_reset_passed: bool | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    report_path: Path | None = None
    screenshot_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize into JSON-compatible primitives."""
        return {
            "format": "embodichain.scene-playground/v1",
            "scene_id": self.scene_id,
            "kind": self.kind,
            "mode": self.mode,
            "physics_backend": self.physics_backend,
            "reason": self.reason,
            "physics_steps": self.physics_steps,
            "simulation_time": self.simulation_time,
            "resets": self.resets,
            "entities": [dict(item) for item in self.entities],
            "anchors": {key: dict(val) for key, val in self.anchors.items()},
            "checks": [dict(item) for item in self.checks],
            "deterministic_reset_passed": self.deterministic_reset_passed,
            "metadata": deepcopy(dict(self.metadata)),
            "report_path": None if self.report_path is None else str(self.report_path),
            "screenshot_path": (
                None if self.screenshot_path is None else str(self.screenshot_path)
            ),
        }


@dataclass(frozen=True)
class SceneValidationReport:
    """Static and optional runtime qualification report for one scene."""

    scene_id: str
    passed: bool
    checks: tuple[Mapping[str, Any], ...]
    warnings: tuple[str, ...] = ()
    evidence_observed: Mapping[str, str] = field(default_factory=dict)
    runtime_result: ScenePlaygroundResult | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize into JSON-compatible primitives."""
        return {
            "format": "embodichain.scene-validation/v1",
            "scene_id": self.scene_id,
            "passed": self.passed,
            "checks": [dict(item) for item in self.checks],
            "warnings": list(self.warnings),
            "evidence_observed": dict(self.evidence_observed),
            "runtime_result": (
                None if self.runtime_result is None else self.runtime_result.to_dict()
            ),
        }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _inspect_usda_dependencies(path: Path) -> tuple[list[str], list[str]]:
    """Verify Z-up metre headers and relative asset references in a .usda file."""
    errors: list[str] = []
    warnings: list[str] = []
    text = path.read_text(encoding="utf-8", errors="replace")
    up_match = _USDA_UP_AXIS_RE.search(text)
    if up_match is not None and up_match.group(1) != "Z":
        errors.append(
            f"{path.name} declares upAxis={up_match.group(1)!r}, expected 'Z'."
        )
    meters_match = _USDA_METERS_RE.search(text)
    if meters_match is not None:
        meters = float(meters_match.group(1))
        if not math.isclose(meters, 1.0, abs_tol=1e-6):
            errors.append(f"{path.name} declares metersPerUnit={meters}, expected 1.0.")
    root = path.parent.resolve()
    for ref in _USDA_ASSET_REF_RE.findall(text):
        cleaned = ref.strip()
        if not cleaned or "://" in cleaned:
            continue
        ref_path = Path(cleaned)
        if ref_path.is_absolute():
            warnings.append(
                f"{path.name} contains absolute asset reference {cleaned!r}."
            )
            continue
        target = (root / ref_path).resolve()
        if not target.is_relative_to(root):
            errors.append(
                f"{path.name} asset reference {cleaned!r} escapes scene directory {root}."
            )
        elif not target.exists():
            errors.append(
                f"{path.name} references missing relative asset {cleaned!r} ({target})."
            )
    return errors, warnings


def _inspect_urdf_dependencies(
    path: Path, expected_joints: Sequence[Any]
) -> tuple[list[str], list[str]]:
    """Verify relative mesh dependencies and declared joints inside a URDF file."""
    errors: list[str] = []
    warnings: list[str] = []
    root_dir = path.parent.resolve()
    tree = ET.parse(path)
    robot_elem = tree.getroot()
    for mesh_elem in robot_elem.iter("mesh"):
        filename = mesh_elem.get("filename")
        if not filename or filename.startswith("package://"):
            continue
        mesh_path = Path(filename)
        if mesh_path.is_absolute():
            warnings.append(f"{path.name} references absolute mesh {filename!r}.")
            continue
        resolved = (root_dir / mesh_path).resolve()
        if not resolved.is_relative_to(root_dir):
            errors.append(
                f"{path.name} mesh reference {filename!r} escapes {root_dir}."
            )
        elif not resolved.is_file():
            errors.append(f"{path.name} references missing mesh {filename!r}.")

    urdf_joints: dict[str, tuple[str, tuple[float, float] | None]] = {}
    for joint_elem in robot_elem.findall("joint"):
        name = joint_elem.get("name")
        jtype = joint_elem.get("type")
        if not name or not jtype:
            continue
        limit_elem = joint_elem.find("limit")
        limits: tuple[float, float] | None = None
        if (
            limit_elem is not None
            and limit_elem.get("lower") is not None
            and limit_elem.get("upper") is not None
        ):
            limits = (
                float(limit_elem.get("lower", 0.0)),
                float(limit_elem.get("upper", 0.0)),
            )
        urdf_joints[name] = (jtype, limits)

    for declared in expected_joints:
        if declared.name not in urdf_joints:
            errors.append(f"{path.name} is missing declared joint {declared.name!r}.")
            continue
        actual_type, actual_limits = urdf_joints[declared.name]
        if actual_type != declared.joint_type:
            errors.append(
                f"{path.name} joint {declared.name!r} has type {actual_type!r}, "
                f"declared {declared.joint_type!r}."
            )
        if declared.limits is not None and actual_limits is not None:
            if not (
                math.isclose(declared.limits[0], actual_limits[0], abs_tol=1e-4)
                and math.isclose(declared.limits[1], actual_limits[1], abs_tol=1e-4)
            ):
                errors.append(
                    f"{path.name} joint {declared.name!r} limits {actual_limits} "
                    f"differ from declared {declared.limits}."
                )
    return errors, warnings


def _inspect_portable_export_dependencies(config_path: Path) -> list[str]:
    errors: list[str] = []
    export_root = config_path.parent.resolve()
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    for section in ("background", "rigid_object"):
        for item in payload.get(section, ()):
            fpath = item.get("shape", {}).get("fpath")
            if not isinstance(fpath, str) or not fpath:
                continue
            ref = Path(fpath)
            if ref.is_absolute():
                errors.append(
                    f"{config_path.name} asset {fpath!r} must be relative to {export_root}."
                )
                continue
            target = (export_root / ref).resolve()
            if not target.is_relative_to(export_root):
                errors.append(
                    f"{config_path.name} asset {fpath!r} escapes export root {export_root}."
                )
            elif not target.is_file():
                errors.append(f"{config_path.name} references missing asset {fpath!r}.")
    for item in payload.get("articulation", ()):
        for field_name in ("fpath", "proxy_glb_fpath"):
            fpath = item.get(field_name)
            if not isinstance(fpath, str) or not fpath:
                continue
            ref = Path(fpath)
            if ref.is_absolute():
                errors.append(
                    f"{config_path.name} articulation {field_name} {fpath!r} "
                    f"must be relative to {export_root}."
                )
                continue
            target = (export_root / ref).resolve()
            if not target.is_relative_to(export_root):
                errors.append(
                    f"{config_path.name} articulation {field_name} {fpath!r} "
                    f"escapes export root {export_root}."
                )
            elif not target.is_file():
                errors.append(
                    f"{config_path.name} articulation {field_name} references "
                    f"missing asset {fpath!r}."
                )
    return errors


def _build_scene_sim_cfg(
    spec: SceneSpec, *, physics_backend: str, options: SceneRunOptions
) -> SimulationManagerCfg:
    import torch

    from embodichain.lab.sim import SimulationManagerCfg
    from embodichain.lab.sim.cfg import (
        DefaultPhysicsCfg,
        NewtonPhysicsCfg,
        RenderCfg,
    )

    sim_device = options.sim_device
    if sim_device is None:
        if physics_backend == "newton" and torch.cuda.is_available():
            sim_device = f"cuda:{options.gpu_id}"
        else:
            sim_device = "cpu"
    elif sim_device == "gpu":
        sim_device = f"cuda:{options.gpu_id}"

    physics_dt = spec.runtime.default_physics_dt
    physics_cfg = (
        NewtonPhysicsCfg(physics_dt=physics_dt)
        if physics_backend == "newton"
        else DefaultPhysicsCfg(physics_dt=physics_dt)
    )

    if options.renderer is not None:
        renderer = options.renderer
    elif options.needs_rendering:
        renderer = "hybrid"
    else:
        renderer = "auto"

    visualization = None
    if options.viser or options.web:
        from embodichain.lab.visualization.cfg import VisualizationCfg
        from embodichain.lab.visualization.cli import visualization_cfg_from_args

        vis_defaults = VisualizationCfg()
        vis_args = argparse.Namespace(
            web=options.web,
            viser=options.viser,
            web_port=options.web_port,
            web_fps=options.web_fps,
            viser_host=options.viser_host,
            viser_port=options.viser_port,
            viser_fps=(
                vis_defaults.scene_fps
                if options.viser_fps is None
                else options.viser_fps
            ),
            viser_image_fps=(
                vis_defaults.sensor_image_fps
                if options.viser_image_fps is None
                else options.viser_image_fps
            ),
            viser_soft_body_fps=(
                vis_defaults.soft_body_fps
                if options.viser_soft_body_fps is None
                else options.viser_soft_body_fps
            ),
            viser_env_ids=(
                [0] if options.viser_env_ids is None else list(options.viser_env_ids)
            ),
        )
        visualization = visualization_cfg_from_args(vis_args)

    kwargs: dict[str, Any] = {
        "headless": options.headless or not options.viewer or options.viser,
        "sim_device": sim_device,
        "gpu_id": options.gpu_id,
        "physics_cfg": physics_cfg,
        "render_cfg": RenderCfg(renderer=renderer),
        "enable_ground_plane": spec.runtime.enable_ground_plane,
        "num_envs": options.num_envs,
    }
    if visualization is not None:
        kwargs["visualization"] = visualization
    return SimulationManagerCfg(**kwargs)


def _describe_live_entities(
    sim: SimulationManager, imported: Mapping[str, Any] | None
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    if imported is not None:
        from embodichain.lab.scripts._scene_preview import describe_import

        for entry in describe_import(imported):
            uid = str(entry.get("uid") or entry.get("source_key"))
            seen.add(uid)
            rows.append(entry)
    for kind, getter in (
        ("rigid_object", "get_rigid_object_uid_list"),
        ("articulation", "get_articulation_uid_list"),
        ("visual_object", "get_visual_object_uid_list"),
    ):
        fn = getattr(sim, getter, None)
        if not callable(fn):
            continue
        for uid in fn():
            if uid in seen:
                continue
            seen.add(uid)
            item: dict[str, Any] = {"uid": uid, "type": kind}
            if kind == "articulation":
                art = sim.get_articulation(uid)
                if art is not None and hasattr(art, "joint_names"):
                    item["joint_names"] = list(art.joint_names)
            elif kind == "rigid_object":
                obj = sim.get_rigid_object(uid)
                if obj is not None and hasattr(obj, "cfg"):
                    item["body_type"] = getattr(obj.cfg, "body_type", None)
            rows.append(item)
    return rows


def _write_json_report(
    report_path: Path | None, payload: Mapping[str, Any]
) -> Path | None:
    if report_path is None:
        return None
    resolved = report_path.expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    tmp = resolved.with_name(resolved.name + ".in_progress")
    try:
        tmp.write_text(
            json.dumps(dict(payload), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        tmp.replace(resolved)
    finally:
        tmp.unlink(missing_ok=True)
    return resolved


class DirectSceneSession(AbstractContextManager):
    """Host-owned SimulationManager session for reusable scenes.

    Owns World creation, explicit render demand, scene preparation, physics
    stepping, deterministic state reset, optional offscreen screenshot capture,
    and exact-once World teardown.
    """

    def __init__(
        self,
        spec: str | SceneSpec,
        *,
        options: SceneRunOptions | None = None,
        provider: SceneProvider | None = None,
        artifacts: PreparedSceneArtifacts | None = None,
    ) -> None:
        resolved_spec = spec if isinstance(spec, SceneSpec) else get_scene_spec(spec)
        self._spec = resolved_spec
        self._options = options if options is not None else SceneRunOptions()
        self._provider = provider or resolve_scene_provider(resolved_spec)
        self._artifacts = artifacts
        self._physics_backend = (
            self._options.physics_backend
            or resolved_spec.runtime.default_physics_backend
        )
        compat = check_scene_compatibility(
            resolved_spec,
            physics_backend=self._physics_backend,
            require_multi_env=self._options.num_envs > 1,
            presentation_pack=self._options.presentation_pack,
            params=self._options.scene_overrides or None,
            mode=self._options.mode,
        )
        if not compat.compatible:
            raise ValueError("; ".join(compat.reasons))

        self._sim: SimulationManager | None = None
        self._build: SceneBuildResult | None = None
        self._imported: Mapping[str, Any] | None = None
        self._initial_state: SceneState | None = None
        self._usd_entry_path: Path | None = None
        self._usd_entry_digest: str | None = None
        self._physics_steps = 0
        self._resets = 0
        self._closed = False

    @property
    def spec(self) -> SceneSpec:
        """Return the active :class:`SceneSpec`."""
        return self._spec

    @property
    def physics_backend(self) -> str:
        """Return the resolved physics backend name."""
        return self._physics_backend

    @property
    def sim(self) -> SimulationManager | None:
        """Return the active :class:`SimulationManager` once started."""
        return self._sim

    def __enter__(self) -> DirectSceneSession:
        self.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def _ensure_artifacts(self) -> PreparedSceneArtifacts:
        if self._artifacts is not None:
            return self._artifacts
        offline = self._options.offline or not self._options.auto_prepare
        prepare_fn = self._provider.prepare
        try:
            self._artifacts = prepare_fn(
                self._spec,
                data_root=self._options.data_root,
                offline=offline,
                include_presentation=self._options.use_presentation,
                presentation_pack=self._options.presentation_pack,
                params=self._options.scene_overrides,
            )  # type: ignore[call-arg]
        except TypeError:
            try:
                self._artifacts = prepare_fn(
                    self._spec,
                    data_root=self._options.data_root,
                    offline=offline,
                    include_presentation=self._options.use_presentation,
                )  # type: ignore[call-arg]
            except TypeError:
                self._artifacts = prepare_fn(
                    self._spec,
                    data_root=self._options.data_root,
                    offline=offline,
                )
        return self._artifacts

    def _capture_physical_state(self) -> SceneState | None:
        if self._sim is None or self._spec.runtime.visual_only:
            return None
        from embodichain.lab.sim.scene import SceneView, capture_state

        physical_uids = list(self._sim.get_rigid_object_uid_list()) + list(
            self._sim.get_articulation_uid_list()
        )
        if not physical_uids:
            return None
        env_ids = tuple(range(self._sim.num_envs))
        view = SceneView(self._sim, env_ids=env_ids)
        return capture_state(view)

    def _create_world(self) -> None:
        from embodichain.lab.sim import SimulationManager
        from embodichain.lab.sim.scene import declare_fragment

        artifacts = self._ensure_artifacts()
        build_opts = self._options.to_build_options(
            physics_backend=self._physics_backend
        )
        build = self._provider.build_scene(
            self._spec, artifacts=artifacts, options=build_opts
        )
        sim_cfg = _build_scene_sim_cfg(
            self._spec,
            physics_backend=self._physics_backend,
            options=self._options,
        )
        sim = SimulationManager(
            sim_cfg, requires_native_renderer=self._options.needs_rendering
        )
        imported: Mapping[str, Any] | None = None
        try:
            if build.usd_cfg is not None:
                usd_file = Path(build.usd_cfg.source.file_path).expanduser().resolve()
                digest = _sha256_file(usd_file)
                if (
                    self._usd_entry_digest is not None
                    and digest != self._usd_entry_digest
                ):
                    raise ValueError(
                        f"USD scene source {usd_file} changed during session; "
                        "restart the session for the updated file."
                    )
                self._usd_entry_path = usd_file
                self._usd_entry_digest = digest
                imported = sim.add_usd(build.usd_cfg)
            if build.fragment is not None:
                declare_fragment(sim, build.fragment)
            if self._options.use_presentation:
                if build.presentation_fragment is not None:
                    declare_fragment(sim, build.presentation_fragment)
                for light_cfg in build.lights:
                    sim.add_light(light_cfg)
            sim.prepare()
            if self._options.needs_rendering:
                sim.sync_render_state()
            self._sim = sim
            self._build = build
            self._imported = imported
            if build.usd_cfg is None:
                self._initial_state = self._capture_physical_state()
            else:
                self._initial_state = None
        except BaseException as error:
            self._sim = None
            self._build = None
            self._imported = None
            self._initial_state = None
            sim._close_after_failure(error)
            raise

    def start(self) -> None:
        """Prepare assets and initialize the owned SimulationManager."""
        if self._closed:
            raise RuntimeError("DirectSceneSession is closed.")
        if self._sim is not None:
            return
        self._create_world()

    def step(self, steps: int = 1) -> None:
        """Advance physics by ``steps`` simulation ticks."""
        if steps <= 0:
            raise ValueError("steps must be positive.")
        if self._sim is None:
            self.start()
        assert self._sim is not None
        self._sim.update(step=steps)
        self._physics_steps += steps

    def reset(self) -> bool:
        """Deterministically reset the scene to its initial physical state.

        Fragment/procedural/hybrid scenes restore the captured :class:`SceneState`
        in place and verify round-trip fidelity via :func:`compare_states`. USD
        scenes recreate their owned World cleanly after verifying the source file
        digest has not drifted.

        Returns:
            ``True`` when the reset completed and passed verification.
        """
        if self._sim is None:
            self.start()
            return True
        self._resets += 1
        if (
            self._initial_state is not None
            and self._build is not None
            and self._build.usd_cfg is None
        ):
            from embodichain.lab.sim.scene import (
                SceneView,
                capture_state,
                compare_states,
                restore_state,
            )

            view = SceneView(self._sim, env_ids=tuple(range(self._sim.num_envs)))
            restore_state(view, self._initial_state)
            report = compare_states(self._initial_state, capture_state(view))
            return report.passed

        old_sim = self._sim
        self._sim = None
        self._imported = None
        old_sim.close()
        self._create_world()
        return True

    def check_deterministic_reset(
        self, *, steps: int = 20
    ) -> tuple[bool, list[dict[str, Any]]]:
        """Step, reset, and repeat to verify deterministic physical restoration."""
        if self._sim is None:
            self.start()
        if self._spec.runtime.visual_only:
            return (
                True,
                [
                    {
                        "name": "scene.deterministic_reset",
                        "status": "unverified",
                        "message": "Visual-only scene has no physical state to step or reset.",
                        "metrics": {},
                    }
                ],
            )
        from embodichain.lab.sim.scene import compare_states

        checks: list[dict[str, Any]] = []
        if (
            self._initial_state is not None
            and self._build is not None
            and self._build.usd_cfg is None
        ):
            self.step(steps)
            first_after = self._capture_physical_state()
            restored_ok = self.reset()
            after_reset = self._capture_physical_state()
            restore_report = (
                compare_states(self._initial_state, after_reset)
                if after_reset is not None
                else None
            )
            self.step(steps)
            second_after = self._capture_physical_state()
            if restore_report is not None:
                for chk in restore_report.checks:
                    checks.append(
                        {
                            "name": chk.name,
                            "status": chk.status,
                            "message": chk.message,
                            "metrics": dict(chk.metrics),
                        }
                    )
            repeat_passed = False
            if first_after is not None and second_after is not None:
                pose_tol_m = 5e-4
                quat_tol = 5e-3
                qpos_tol = 1e-3
                same_topology = len(first_after.batches) == len(second_after.batches)
                max_pose_diff = 0.0
                max_quat_diff = 0.0
                max_qpos_diff = 0.0
                diverged: list[str] = []
                if same_topology:
                    for b1, b2 in zip(
                        first_after.batches, second_after.batches, strict=True
                    ):
                        if len(b1) != len(b2):
                            same_topology = False
                            break
                        for r1, r2 in zip(b1, b2, strict=True):
                            if r1.uid != r2.uid or r1.joint_names != r2.joint_names:
                                same_topology = False
                                break
                            p_diff = max(
                                abs(a - b)
                                for a, b in zip(r1.pose[:3], r2.pose[:3], strict=True)
                            )
                            q2 = r2.pose[3:]
                            if (
                                sum(a * b for a, b in zip(r1.pose[3:], q2, strict=True))
                                < 0.0
                            ):
                                q2 = tuple(-v for v in q2)
                            q_diff = max(
                                abs(a - b) for a, b in zip(r1.pose[3:], q2, strict=True)
                            )
                            j_diff = max(
                                (
                                    abs(a - b)
                                    for a, b in zip(r1.qpos, r2.qpos, strict=True)
                                ),
                                default=0.0,
                            )
                            max_pose_diff = max(max_pose_diff, p_diff)
                            max_quat_diff = max(max_quat_diff, q_diff)
                            max_qpos_diff = max(max_qpos_diff, j_diff)
                            if (
                                p_diff > pose_tol_m
                                or q_diff > quat_tol
                                or j_diff > qpos_tol
                            ):
                                diverged.append(r1.uid)
                repeat_passed = same_topology and not diverged
                checks.append(
                    {
                        "name": "scene.deterministic_repeat",
                        "status": "passed" if repeat_passed else "failed",
                        "message": (
                            f"Post-reset rollout reproduced poses within {pose_tol_m:g} m "
                            f"and joints within {qpos_tol:g} across {steps} steps."
                            if repeat_passed
                            else (
                                f"Post-reset rollout diverged on {diverged} "
                                f"(same_topology={same_topology}, max_pose_diff_m={max_pose_diff:.6f}, "
                                f"max_quat_diff={max_quat_diff:.6f}, max_qpos_diff={max_qpos_diff:.6f})."
                            )
                        ),
                        "metrics": {
                            "steps": float(steps),
                            "max_pose_diff_m": float(max_pose_diff),
                            "max_quat_diff": float(max_quat_diff),
                            "max_qpos_diff": float(max_qpos_diff),
                            "pose_tolerance_m": float(pose_tol_m),
                            "qpos_tolerance": float(qpos_tol),
                        },
                    }
                )
            passed = (
                restored_ok
                and (restore_report is not None and restore_report.passed)
                and repeat_passed
            )
            return passed, checks

        # USD scene reset recreates the owned SimulationManager.
        self.step(steps)
        first_entities = _describe_live_entities(self._sim, self._imported)
        first_state = self._capture_physical_state()
        restored_ok = self.reset()
        self.step(steps)
        second_entities = _describe_live_entities(self._sim, self._imported)
        second_state = self._capture_physical_state()

        if first_state is None or second_state is None:
            checks.append(
                {
                    "name": "scene.deterministic_reset",
                    "status": "unverified",
                    "message": (
                        "USD scene reset could not be verified because one or both "
                        "physical state snapshots were unavailable."
                    ),
                    "metrics": {
                        "entity_count": float(len(second_entities)),
                    },
                }
            )
            return False, checks

        pose_tol_m = 1e-4
        quat_tol = 1e-3
        vel_tol = 1e-3
        qpos_tol = 1e-3
        qvel_tol = 1e-3
        target_tol = 1e-3
        qf_tol = 1e-3
        same_topology = len(first_entities) == len(second_entities) and len(
            first_state.batches
        ) == len(second_state.batches)
        max_pose_diff = 0.0
        max_quat_diff = 0.0
        max_vel_diff = 0.0
        max_qpos_diff = 0.0
        max_qvel_diff = 0.0
        max_target_qpos_diff = 0.0
        max_target_qvel_diff = 0.0
        max_qf_diff = 0.0
        diverged: list[str] = []
        if same_topology:
            for env_idx, (b1, b2) in enumerate(
                zip(first_state.batches, second_state.batches, strict=True)
            ):
                if len(b1) != len(b2):
                    same_topology = False
                    break
                for r1, r2 in zip(b1, b2, strict=True):
                    if (
                        r1.kind != r2.kind
                        or r1.uid != r2.uid
                        or (r1.body_type or "") != (r2.body_type or "")
                        or r1.joint_names != r2.joint_names
                        or len(r1.velocity) != len(r2.velocity)
                        or len(r1.qpos) != len(r2.qpos)
                        or len(r1.qvel) != len(r2.qvel)
                        or len(r1.target_qpos) != len(r2.target_qpos)
                        or len(r1.target_qvel) != len(r2.target_qvel)
                        or len(r1.qf) != len(r2.qf)
                    ):
                        same_topology = False
                        break
                    p_diff = max(
                        abs(a - b)
                        for a, b in zip(r1.pose[:3], r2.pose[:3], strict=True)
                    )
                    q2 = r2.pose[3:]
                    if sum(a * b for a, b in zip(r1.pose[3:], q2, strict=True)) < 0.0:
                        q2 = tuple(-v for v in q2)
                    q_diff = max(
                        abs(a - b) for a, b in zip(r1.pose[3:], q2, strict=True)
                    )
                    v_diff = max(
                        (
                            abs(a - b)
                            for a, b in zip(r1.velocity, r2.velocity, strict=True)
                        ),
                        default=0.0,
                    )
                    j_diff = max(
                        (abs(a - b) for a, b in zip(r1.qpos, r2.qpos, strict=True)),
                        default=0.0,
                    )
                    qv_diff = max(
                        (abs(a - b) for a, b in zip(r1.qvel, r2.qvel, strict=True)),
                        default=0.0,
                    )
                    tq_diff = max(
                        (
                            abs(a - b)
                            for a, b in zip(r1.target_qpos, r2.target_qpos, strict=True)
                        ),
                        default=0.0,
                    )
                    tqv_diff = max(
                        (
                            abs(a - b)
                            for a, b in zip(r1.target_qvel, r2.target_qvel, strict=True)
                        ),
                        default=0.0,
                    )
                    qf_diff = max(
                        (abs(a - b) for a, b in zip(r1.qf, r2.qf, strict=True)),
                        default=0.0,
                    )
                    max_pose_diff = max(max_pose_diff, p_diff)
                    max_quat_diff = max(max_quat_diff, q_diff)
                    max_vel_diff = max(max_vel_diff, v_diff)
                    max_qpos_diff = max(max_qpos_diff, j_diff)
                    max_qvel_diff = max(max_qvel_diff, qv_diff)
                    max_target_qpos_diff = max(max_target_qpos_diff, tq_diff)
                    max_target_qvel_diff = max(max_target_qvel_diff, tqv_diff)
                    max_qf_diff = max(max_qf_diff, qf_diff)
                    if (
                        p_diff > pose_tol_m
                        or q_diff > quat_tol
                        or v_diff > vel_tol
                        or j_diff > qpos_tol
                        or qv_diff > qvel_tol
                        or tq_diff > target_tol
                        or tqv_diff > target_tol
                        or qf_diff > qf_tol
                    ):
                        diverged.append(f"env{env_idx}:{r1.uid}")
                if not same_topology:
                    break
        passed = restored_ok and same_topology and not diverged
        checks.append(
            {
                "name": "scene.deterministic_reset",
                "status": "passed" if passed else "failed",
                "message": (
                    "USD scene reload reproduced entity topology, poses, orientations, "
                    "velocities, articulation joints, and targets across all environments."
                    if passed
                    else (
                        f"USD scene reload diverged on {diverged} "
                        f"(same_topology={same_topology}, max_pose_diff_m={max_pose_diff:.6f}, "
                        f"max_quat_diff={max_quat_diff:.6f}, max_vel_diff={max_vel_diff:.6f}, "
                        f"max_qpos_diff={max_qpos_diff:.6f}, max_qvel_diff={max_qvel_diff:.6f}, "
                        f"max_target_qpos_diff={max_target_qpos_diff:.6f}, "
                        f"max_target_qvel_diff={max_target_qvel_diff:.6f}, "
                        f"max_qf_diff={max_qf_diff:.6f})."
                    )
                ),
                "metrics": {
                    "entity_count": float(len(second_entities)),
                    "max_pose_diff_m": float(max_pose_diff),
                    "max_quat_diff": float(max_quat_diff),
                    "max_vel_diff": float(max_vel_diff),
                    "max_qpos_diff": float(max_qpos_diff),
                    "max_qvel_diff": float(max_qvel_diff),
                    "max_target_qpos_diff": float(max_target_qpos_diff),
                    "max_target_qvel_diff": float(max_target_qvel_diff),
                    "max_qf_diff": float(max_qf_diff),
                    "pose_tolerance_m": float(pose_tol_m),
                    "qpos_tolerance": float(qpos_tol),
                },
            }
        )
        return passed, checks

    def run(
        self,
        *,
        simulate: bool | None = None,
        steps: int | None = None,
        check_reset: bool | None = None,
    ) -> ScenePlaygroundResult:
        """Run interactive display or headless inspection, stepping, and checks."""
        if self._sim is None:
            self.start()
        assert self._sim is not None

        opts = self._options
        effective_simulate = opts.simulate if simulate is None else simulate
        effective_steps = opts.steps if steps is None else steps
        effective_check_reset = (
            bool(opts.check_reset) if check_reset is None else check_reset
        )

        if effective_steps is not None and not effective_simulate:
            raise ValueError("steps requires simulate=True.")

        interactive = opts.mode in {"viewer", "viser", "web"}
        checks: list[dict[str, Any]] = []
        det_reset_passed: bool | None = None
        reason = "loaded"

        if interactive:
            from embodichain.lab.scripts._preview import _run_preview_loop
            from embodichain.lab.scripts._scene_preview import (
                PreviewControls,
                ReloadPreview,
                camera_view,
                install_native_controls,
            )

            running = effective_simulate
            while True:
                try:
                    assert self._sim is not None
                    runtime = self._sim.visualization_runtime
                    controls = PreviewControls(running)
                    if self._build and self._build.camera_eye_target is not None:
                        eye, target = self._build.camera_eye_target
                    else:
                        eye, target = camera_view(self._sim)
                    if runtime is not None:
                        runtime.publish_preview_camera(
                            eye=tuple(eye), target=tuple(target)
                        )
                    if opts.mode in {"viewer", "web"}:
                        if not self._sim.open_viewer():
                            raise RuntimeError(
                                "Could not open Playground scene viewport."
                            )
                        self._sim.viewer.set_look_at(list(eye), list(target), [0, 0, 1])
                        if opts.mode == "viewer":
                            install_native_controls(self._sim, controls)

                    def before_frame(_owner: SimulationManager) -> bool:
                        controls.update(runtime)
                        return False

                    def committed_step() -> None:
                        controls.after_step()
                        self._physics_steps += 1

                    _run_preview_loop(
                        self._sim,
                        None,
                        interactive=True,
                        max_steps=None,
                        advance_physics=controls.advance,
                        on_frame=before_frame,
                        after_step=committed_step,
                        should_stop=lambda: controls.stopped
                        or (
                            effective_steps is not None
                            and self._physics_steps >= effective_steps
                        ),
                        hold_during_simulation=False,
                        frame_interval=0.01,
                    )
                    reason = (
                        "steps reached"
                        if effective_steps is not None
                        and self._physics_steps >= effective_steps
                        else "viewer closed"
                    )
                    break
                except ReloadPreview:
                    self.reset()
                    running = False
        else:
            if effective_simulate:
                step_budget = effective_steps if effective_steps is not None else 60
                if effective_check_reset:
                    det_reset_passed, reset_checks = self.check_deterministic_reset(
                        steps=step_budget
                    )
                    checks.extend(reset_checks)
                    reason = (
                        "reset verified" if det_reset_passed else "reset check failed"
                    )
                else:
                    self.step(step_budget)
                    reason = "physics steps reached"
            elif effective_check_reset:
                det_reset_passed, reset_checks = self.check_deterministic_reset(
                    steps=20
                )
                checks.extend(reset_checks)
                reason = "reset verified" if det_reset_passed else "reset check failed"

        screenshot_written: Path | None = None
        if opts.screenshot_path is not None:
            from embodichain.lab.scripts._scene_preview import camera_view, screenshot

            assert self._sim is not None
            if self._build and self._build.camera_eye_target is not None:
                eye, target = self._build.camera_eye_target
            else:
                eye, target = camera_view(self._sim)
            shot_path = opts.screenshot_path.expanduser().resolve()
            screenshot(self._sim, shot_path, list(eye), list(target), opts.resolution)
            screenshot_written = shot_path

        assert self._sim is not None
        live_entities = tuple(_describe_live_entities(self._sim, self._imported))
        anchors = {anchor.name: anchor.to_dict() for anchor in self._spec.anchors}
        if self._build is not None and self._build.anchors:
            for anchor_name, anchor in self._build.anchors.items():
                anchors[anchor_name] = anchor.to_dict()
        report_target = opts.report_path
        if report_target is None and opts.output_dir is not None:
            report_target = (
                opts.output_dir.expanduser().resolve()
                / f"{self._spec.scene_id}_scene_report.json"
            )
        metadata = dict(self._build.metadata) if self._build is not None else {}
        metadata.setdefault("num_envs", int(self._sim.num_envs))
        if self._build is not None and self._build.fingerprint:
            metadata.setdefault("fingerprint", self._build.fingerprint)
        result = ScenePlaygroundResult(
            scene_id=self._spec.scene_id,
            kind=self._spec.kind,
            mode=opts.mode,
            physics_backend=self._physics_backend,
            reason=reason,
            physics_steps=self._physics_steps,
            simulation_time=float(self._sim.simulation_time),
            resets=self._resets,
            entities=live_entities,
            anchors=anchors,
            checks=tuple(checks),
            deterministic_reset_passed=det_reset_passed,
            metadata=metadata,
            report_path=report_target,
            screenshot_path=screenshot_written,
        )
        if report_target is not None:
            written = _write_json_report(report_target, result.to_dict())
            result = replace(result, report_path=written)
        return result

    def close(self) -> None:
        """Close the owned SimulationManager exactly once."""
        if self._closed:
            return
        self._closed = True
        if self._sim is not None:
            sim, self._sim = self._sim, None
            self._imported = None
            sim.close()


def validate_scene_spec(
    scene: str | SceneSpec,
    *,
    data_root: Path | None = None,
    offline: bool = True,
    runtime: bool = False,
    num_envs: int = 1,
    check_expansion: str | None = None,
    check_gym: bool = False,
    check_gensim_export: bool = False,
    options: SceneRunOptions | None = None,
) -> SceneValidationReport:
    """Verify static asset/metadata contracts, optional bridges, and live physics."""
    import tempfile

    spec = scene if isinstance(scene, SceneSpec) else get_scene_spec(scene)
    provider = resolve_scene_provider(spec)
    checks: list[dict[str, Any]] = []
    warnings: list[str] = []
    evidence_observed: dict[str, str] = {}

    if type(num_envs) is not int or num_envs <= 0:
        raise ValueError("num_envs must be a positive integer.")
    effective_num_envs = (
        num_envs if num_envs > 1 else (options.num_envs if options is not None else 1)
    )
    effective_backend = (
        options.physics_backend
        if options is not None and options.physics_backend is not None
        else spec.runtime.default_physics_backend
    )
    effective_params = dict(options.scene_overrides) if options is not None else {}
    effective_pack = options.presentation_pack if options is not None else None
    effective_use_presentation = (
        options.use_presentation if options is not None else False
    )

    compat = check_scene_compatibility(
        spec,
        physics_backend=effective_backend,
        require_multi_env=effective_num_envs > 1,
        presentation_pack=effective_pack,
        params=effective_params or None,
        mode=(options.mode if options is not None else None),
    )
    if not compat.compatible:
        raise ValueError("; ".join(compat.reasons))

    # 1. Coordinate & unit conventions.
    coord_ok = spec.runtime.coordinate_frame == "Z-up" and spec.runtime.units == "m"
    checks.append(
        {
            "name": "static.coordinate_convention",
            "status": "passed" if coord_ok else "failed",
            "message": f"coordinate_frame={spec.runtime.coordinate_frame}, units={spec.runtime.units}",
            "metrics": {},
        }
    )

    # 2. Stable entity IDs, colliders, masses, joints.
    entity_uids = [entity.uid for entity in spec.entities]
    unique_ok = len(set(entity_uids)) == len(entity_uids)
    checks.append(
        {
            "name": "static.entities_and_physics_metadata",
            "status": "passed" if unique_ok else "failed",
            "message": (
                f"{len(spec.entities)} declared entities "
                f"({sum(1 for e in spec.entities if e.has_collider)} with colliders, "
                f"{sum(len(e.joints) for e in spec.entities)} declared joints)"
            ),
            "metrics": {
                "entity_count": float(len(spec.entities)),
                "articulation_count": float(
                    sum(1 for e in spec.entities if e.kind == "articulation")
                ),
                "joint_count": float(sum(len(e.joints) for e in spec.entities)),
            },
        }
    )

    # 3. Anchor rigid transforms.
    anchor_errors: list[str] = []
    for anchor in spec.anchors:
        mat = anchor.to_matrix()
        if any(not math.isfinite(val) for row in mat for val in row):
            anchor_errors.append(f"Anchor {anchor.name!r} produced non-finite matrix.")
    checks.append(
        {
            "name": "static.anchors",
            "status": "passed" if not anchor_errors else "failed",
            "message": (
                f"{len(spec.anchors)} valid rigid anchors."
                if not anchor_errors
                else "; ".join(anchor_errors)
            ),
            "metrics": {"anchor_count": float(len(spec.anchors))},
        }
    )

    # 4. Source & license provenance.
    if spec.artifacts.license is None:
        warnings.append(
            f"Scene {spec.scene_id!r} explicitly leaves upstream asset license undeclared."
        )
    has_source = bool(spec.artifacts.source or spec.artifacts.attribution)
    checks.append(
        {
            "name": "static.source_and_license_metadata",
            "status": "passed" if has_source else "failed",
            "message": (
                f"source={spec.artifacts.source!r}, license={spec.artifacts.license!r}"
            ),
            "metrics": {},
        }
    )

    # 5. Relative dependencies & digests when local artifacts exist or are prepared.
    prepared: PreparedSceneArtifacts | None = None
    dep_errors: list[str] = []
    try:
        try:
            prepared = provider.prepare(
                spec,
                data_root=data_root,
                offline=offline,
                include_presentation=effective_use_presentation,
                presentation_pack=effective_pack,
                params=effective_params,
            )  # type: ignore[call-arg]
        except TypeError:
            try:
                prepared = provider.prepare(
                    spec,
                    data_root=data_root,
                    offline=offline,
                    include_presentation=effective_use_presentation,
                )  # type: ignore[call-arg]
            except TypeError:
                prepared = provider.prepare(spec, data_root=data_root, offline=offline)
    except (FileNotFoundError, ValueError) as exc:
        dep_errors.append(str(exc))

    if prepared is not None:
        joints_by_asset: dict[str, list[Any]] = {}
        for entity in spec.entities:
            if entity.source_asset and entity.joints:
                joints_by_asset[Path(entity.source_asset).name] = list(entity.joints)

        for key, path in prepared.paths.items():
            if not path.exists():
                dep_errors.append(f"Prepared artifact {key!r} missing at {path}.")
                continue
            if key in spec.artifacts.sha256:
                actual_sha = _sha256_file(path)
                expected_sha = spec.artifacts.sha256[key]
                if actual_sha != expected_sha:
                    dep_errors.append(
                        f"SHA-256 mismatch for {key!r}: expected {expected_sha}, got {actual_sha}."
                    )
            suffix = path.suffix.lower()
            if suffix == ".usda":
                errs, warns = _inspect_usda_dependencies(path)
                dep_errors.extend(errs)
                warnings.extend(warns)
            elif suffix == ".urdf":
                errs, warns = _inspect_urdf_dependencies(
                    path, joints_by_asset.get(path.name, ())
                )
                dep_errors.extend(errs)
                warnings.extend(warns)
            elif path.name == "scene_config.json":
                dep_errors.extend(_inspect_portable_export_dependencies(path))

    checks.append(
        {
            "name": "static.relative_dependencies",
            "status": "passed" if not dep_errors else "failed",
            "message": (
                f"Verified {len(prepared.paths)} prepared asset entries."
                if prepared is not None and not dep_errors
                else "; ".join(dep_errors)
            ),
            "metrics": {
                "artifact_count": float(len(prepared.paths) if prepared else 0)
            },
        }
    )

    # 6. Optional contract checks: Gym adapter, Expansion Engine, editable GenSim export.
    if check_gym and prepared is not None and not dep_errors:
        from embodichain.lab.sim.scene.gym_adapter import resolve_scene_for_gym

        try:
            gym_scene = resolve_scene_for_gym(
                spec,
                physics_backend=effective_backend,
                seed=options.seed if options is not None else spec.runtime.default_seed,
                params=effective_params or None,
                include_presentation=effective_use_presentation,
                presentation_pack=effective_pack,
                data_root=data_root,
                offline=offline,
                num_envs=effective_num_envs,
            )
            gym_ok = bool(gym_scene.simulation) and (
                set(gym_scene.anchors) >= {a.name for a in spec.anchors}
            )
            checks.append(
                {
                    "name": "contract.gym_adapter",
                    "status": "passed" if gym_ok else "failed",
                    "message": (
                        f"Resolved Gym simulation sections {sorted(gym_scene.simulation)} "
                        f"with {len(gym_scene.anchors)} anchors."
                    ),
                    "metrics": {
                        "section_count": float(len(gym_scene.simulation)),
                        "anchor_count": float(len(gym_scene.anchors)),
                    },
                }
            )
        except Exception as exc:
            checks.append(
                {
                    "name": "contract.gym_adapter",
                    "status": "failed",
                    "message": str(exc),
                    "metrics": {},
                }
            )

    if check_expansion is not None and prepared is not None and not dep_errors:
        from embodichain.lab.sim.scene.expansion_bridge import prepare_scene_expansion

        try:
            requested_preset = None if check_expansion == "auto" else check_expansion
            bundle = prepare_scene_expansion(
                spec,
                preset_id=requested_preset,
                seed=(
                    options.seed
                    if options is not None and options.seed is not None
                    else (spec.runtime.default_seed or 0)
                ),
                scene_seed=options.seed if options is not None else None,
                candidate_count=4,
                params=effective_params or None,
                physics_backend=effective_backend,
                data_root=data_root,
                offline=offline,
            )
            variants = tuple(getattr(bundle.candidate_source, "variants", ()))
            if not variants and hasattr(bundle.candidate_source, "__len__"):
                variants = tuple(
                    bundle.candidate_source[i]
                    for i in range(len(bundle.candidate_source))
                )
            exp_ok = len(variants) > 0
            checks.append(
                {
                    "name": "contract.expansion",
                    "status": "passed" if exp_ok else "failed",
                    "message": (
                        f"Generated {len(variants)} expansion variants for preset "
                        f"{bundle.preset_id!r}."
                    ),
                    "metrics": {"variant_count": float(len(variants))},
                }
            )
        except Exception as exc:
            checks.append(
                {
                    "name": "contract.expansion",
                    "status": "failed",
                    "message": str(exc),
                    "metrics": {},
                }
            )

    if check_gensim_export and prepared is not None and not dep_errors:
        from embodichain.lab.sim.scene.providers import (
            GenSimSceneProvider,
            load_gensim_scene_spec,
        )

        if not isinstance(provider, GenSimEditableSceneProvider):
            checks.append(
                {
                    "name": "contract.gensim_export_roundtrip",
                    "status": "failed",
                    "message": (
                        f"Scene {spec.scene_id!r} provider does not implement "
                        "GenSimEditableSceneProvider."
                    ),
                    "metrics": {},
                }
            )
        else:
            try:
                with tempfile.TemporaryDirectory(
                    prefix="embodichain_gensim_check_"
                ) as tmp_root:
                    export_dir = Path(tmp_root) / "scene_export"
                    build_opts = SceneBuildOptions(
                        physics_backend=effective_backend,
                        seed=(
                            options.seed
                            if options is not None
                            else spec.runtime.default_seed
                        ),
                        params=effective_params,
                        include_presentation=False,
                        needs_rendering=False,
                    )
                    written_dir = provider.export_editable_gensim(
                        spec,
                        artifacts=prepared,
                        options=build_opts,
                        output_dir=export_dir,
                    )
                    cfg_path = written_dir / "scene_config.json"
                    export_errs = (
                        _inspect_portable_export_dependencies(cfg_path)
                        if cfg_path.is_file()
                        else [f"Missing {cfg_path}"]
                    )
                    from embodichain.lab.sim.scene.providers import (
                        _verify_gensim_editor_import,
                    )

                    editor_ok, editor_err = _verify_gensim_editor_import(written_dir)
                    if spec.supports_editable_gensim and not editor_ok:
                        export_errs.append(
                            f"GenSim editor import failed: {editor_err or 'unknown error'}"
                        )
                    reloaded_spec = load_gensim_scene_spec(written_dir)
                    gs_provider = GenSimSceneProvider()
                    gs_artifacts = gs_provider.prepare(reloaded_spec, offline=True)
                    gs_build = gs_provider.build_scene(
                        reloaded_spec,
                        artifacts=gs_artifacts,
                        options=SceneBuildOptions(
                            physics_backend=effective_backend,
                            needs_rendering=False,
                        ),
                    )
                    editor_required_ok = editor_ok or not spec.supports_editable_gensim
                    roundtrip_ok = (
                        not export_errs
                        and editor_required_ok
                        and gs_build.fragment is not None
                    )
                    if roundtrip_ok and editor_ok:
                        rt_msg = (
                            f"Exported editable GenSim bundle ({len(reloaded_spec.entities)} "
                            "entities) verified by SceneExportImporter and GenSimSceneProvider."
                        )
                    elif roundtrip_ok:
                        rt_msg = (
                            f"Exported portable GenSim bundle ({len(reloaded_spec.entities)} "
                            "entities) verified by GenSimSceneProvider "
                            f"(non-editable in SceneExportImporter: {editor_err})."
                        )
                    else:
                        rt_msg = "; ".join(
                            export_errs or ["Re-import returned empty fragment."]
                        )
                    checks.append(
                        {
                            "name": "contract.gensim_export_roundtrip",
                            "status": "passed" if roundtrip_ok else "failed",
                            "message": rt_msg,
                            "metrics": {
                                "exported_entity_count": float(
                                    len(reloaded_spec.entities)
                                ),
                                "supports_editable_gensim": (
                                    1.0 if spec.supports_editable_gensim else 0.0
                                ),
                                "editable_editor_verified": (1.0 if editor_ok else 0.0),
                            },
                        }
                    )
            except Exception as exc:
                checks.append(
                    {
                        "name": "contract.gensim_export_roundtrip",
                        "status": "failed",
                        "message": str(exc),
                        "metrics": {},
                    }
                )

    runtime_result: ScenePlaygroundResult | None = None
    if runtime and prepared is not None and not dep_errors:
        base_opts = options if options is not None else SceneRunOptions(headless=True)
        run_opts = replace(
            base_opts,
            headless=True,
            viewer=False,
            viser=False,
            web=False,
            num_envs=effective_num_envs,
            simulate=not spec.runtime.visual_only,
            steps=(
                None
                if spec.runtime.visual_only
                else (base_opts.steps if base_opts.steps is not None else 40)
            ),
            check_reset=(
                False
                if spec.runtime.visual_only
                else (
                    True
                    if base_opts.check_reset is None
                    else bool(base_opts.check_reset)
                )
            ),
            data_root=data_root if data_root is not None else base_opts.data_root,
            offline=offline,
            auto_prepare=not offline,
        )
        with DirectSceneSession(
            spec, options=run_opts, provider=provider, artifacts=prepared
        ) as session:
            runtime_result = session.run()
            assert session.sim is not None

            # Verify live entity presence & articulation joint matching for non-USD builds.
            live_by_uid = {str(row.get("uid")): row for row in runtime_result.entities}
            missing_live: list[str] = []
            missing_joints: list[str] = []
            is_usd_build = spec.kind == "usd" or (
                session._build is not None and session._build.usd_cfg is not None
            )
            if not is_usd_build and not effective_params:
                for entity in spec.entities:
                    if entity.kind == "visual" and not run_opts.use_presentation:
                        continue
                    if entity.uid not in live_by_uid:
                        missing_live.append(entity.uid)
                        continue
                    if entity.joints:
                        live_joints = set(
                            live_by_uid[entity.uid].get("joint_names") or ()
                        )
                        for joint in entity.joints:
                            if joint.name not in live_joints:
                                missing_joints.append(f"{entity.uid}.{joint.name}")

            # Verify finite live physical state after stepping across all envs.
            state_finite = True
            max_speed = 0.0
            batch_count = 0
            if not spec.runtime.visual_only:
                snap = session._capture_physical_state()
                if snap is not None:
                    batch_count = len(snap.batches)
                    for batch in snap.batches:
                        for row in batch:
                            vals = (
                                *row.pose,
                                *row.velocity,
                                *row.qpos,
                                *row.qvel,
                            )
                            if any(not math.isfinite(v) for v in vals):
                                state_finite = False
                            if row.velocity:
                                speed = math.sqrt(sum(v * v for v in row.velocity[:3]))
                                max_speed = max(max_speed, speed)

            checks.append(
                {
                    "name": "runtime.entities_and_joints",
                    "status": (
                        "passed"
                        if not missing_live and not missing_joints
                        else "failed"
                    ),
                    "message": (
                        f"Matched {len(runtime_result.entities)} live simulation entities."
                        if not missing_live and not missing_joints
                        else f"missing_entities={missing_live}, missing_joints={missing_joints}"
                    ),
                    "metrics": {
                        "live_entity_count": float(len(runtime_result.entities))
                    },
                }
            )
            if not spec.runtime.visual_only:
                stepping_ok = state_finite and max_speed < 50.0
                checks.append(
                    {
                        "name": "runtime.physical_stepping",
                        "status": "passed" if stepping_ok else "failed",
                        "message": (
                            f"Stepped {runtime_result.physics_steps} ticks cleanly "
                            f"across {effective_num_envs} env(s) "
                            f"(max_linear_speed={max_speed:.4f} m/s)."
                        ),
                        "metrics": {
                            "num_envs": float(effective_num_envs),
                            "physics_steps": float(runtime_result.physics_steps),
                            "max_linear_speed_mps": float(max_speed),
                        },
                    }
                )
                checks.extend(dict(item) for item in runtime_result.checks)
                if not run_opts.check_reset:
                    checks.append(
                        {
                            "name": "scene.deterministic_reset",
                            "status": "unverified",
                            "message": (
                                "Deterministic reset verification was skipped by caller "
                                "(--no-check-reset / check_reset=False)."
                            ),
                            "metrics": {},
                        }
                    )
                reset_verified = bool(
                    run_opts.check_reset and runtime_result.deterministic_reset_passed
                )
                reset_unverified = (not run_opts.check_reset) or any(
                    item.get("name") == "scene.deterministic_reset"
                    and item.get("status") == "unverified"
                    for item in runtime_result.checks
                )
                if stepping_ok:
                    evidence_observed["physical_stepping"] = "verified"
                if effective_num_envs > 1:
                    batches_ok = stepping_ok and batch_count == effective_num_envs
                    if batches_ok and reset_verified:
                        multi_status = "passed"
                        multi_msg = (
                            f"Verified batched stepping and reset across "
                            f"{effective_num_envs} parallel environments."
                        )
                        evidence_observed["rl_readiness"] = "verified"
                    elif batches_ok and reset_unverified:
                        multi_status = "unverified"
                        multi_msg = (
                            f"Stepped {effective_num_envs} parallel environments cleanly, "
                            "but reset verification was skipped or unavailable so RL readiness "
                            "remains unverified."
                        )
                    else:
                        multi_status = "failed"
                        multi_msg = (
                            f"Multi-env check failed (expected {effective_num_envs} "
                            f"batches, observed {batch_count}, "
                            f"reset_verified={reset_verified})."
                        )
                    checks.append(
                        {
                            "name": "runtime.multi_env_rl_readiness",
                            "status": multi_status,
                            "message": multi_msg,
                            "metrics": {
                                "num_envs": float(effective_num_envs),
                                "observed_batches": float(batch_count),
                            },
                        }
                    )
            if runtime_result.screenshot_path is not None:
                shot_ok = (
                    runtime_result.screenshot_path.is_file()
                    and runtime_result.screenshot_path.stat().st_size > 0
                )
                checks.append(
                    {
                        "name": "runtime.rendering_screenshot",
                        "status": "passed" if shot_ok else "failed",
                        "message": f"Captured screenshot {runtime_result.screenshot_path}.",
                        "metrics": {},
                    }
                )
                if shot_ok:
                    evidence_observed["rendering"] = "verified"

    overall_passed = bool(checks) and all(
        item["status"] in {"passed", "unverified"} for item in checks
    )
    if runtime and not spec.runtime.visual_only and runtime_result is None:
        overall_passed = False

    report = SceneValidationReport(
        scene_id=spec.scene_id,
        passed=overall_passed,
        checks=tuple(checks),
        warnings=tuple(warnings),
        evidence_observed=evidence_observed,
        runtime_result=runtime_result,
    )
    if options is not None and options.report_path is not None:
        _write_json_report(options.report_path, report.to_dict())
    return report


def run_scene_playground(
    scene: str | SceneSpec | None = None,
    *,
    manifest: str | Path | None = None,
    gensim: str | Path | None = None,
    options: SceneRunOptions | None = None,
) -> ScenePlaygroundResult:
    """Open, inspect, step, and optionally validate a reusable scene."""
    provided = sum(x is not None for x in (scene, manifest, gensim))
    if provided > 1:
        raise ValueError("Specify only one of scene, manifest, or gensim.")
    if gensim is not None:
        from embodichain.lab.sim.scene.providers import load_gensim_scene_spec

        spec = load_gensim_scene_spec(gensim)
    elif manifest is not None:
        spec = load_scene_manifest(manifest)
    elif isinstance(scene, SceneSpec):
        spec = scene
    elif isinstance(scene, str):
        spec = get_scene_spec(scene)
    else:
        raise ValueError(
            "Specify a registered scene ID, a scene manifest path, or a GenSim path."
        )

    with DirectSceneSession(spec, options=options) as session:
        return session.run()


def run_demo_playground(
    demo: str | DemoPresetSpec | None = None,
    *,
    manifest: str | Path | None = None,
    physics_backend: str | None = None,
    policy_overrides: Mapping[str, Any] | None = None,
    scene_overrides: Mapping[str, Any] | None = None,
    policy_options: PlaygroundRunOptions | None = None,
    scene_options: SceneRunOptions | None = None,
) -> PlaygroundResult | ScenePlaygroundResult:
    """Validate assumptions and launch a saved Playground demo preset."""
    if demo is not None and manifest is not None:
        raise ValueError("Specify either demo or manifest, not both.")
    if manifest is not None:
        spec = load_demo_manifest(manifest)
    elif isinstance(demo, DemoPresetSpec):
        spec = demo
    elif isinstance(demo, str):
        spec = get_demo_spec(demo)
    else:
        raise ValueError("Specify a registered demo ID or demo manifest path.")

    effective_backend = (
        physics_backend if physics_backend is not None else spec.physics_backend
    )
    mode: str | None = None
    if spec.policy_id is not None:
        if scene_options is not None and scene_options.viser:
            mode = "viser"
        elif policy_options is not None:
            if policy_options.web:
                mode = "web"
            elif policy_options.viewer and not policy_options.headless:
                mode = "viewer"
            else:
                mode = "headless"
    elif spec.scene_id is not None and scene_options is not None:
        mode = scene_options.mode

    validation = validate_demo_preset(
        spec,
        physics_backend=effective_backend,
        policy_overrides=policy_overrides,
        scene_overrides=scene_overrides,
        mode=mode,
    )
    if not validation.valid:
        raise ValueError(
            f"Demo preset {spec.demo_id!r} failed validation: "
            + "; ".join(validation.reasons)
        )

    if spec.policy_id is not None:
        from .playground import run_playground
        from .provider import PlaygroundRunOptions

        merged_policy_overrides = {
            **deepcopy(dict(spec.policy_overrides)),
            **deepcopy(dict(policy_overrides or {})),
        }
        opts = (
            deepcopy(policy_options)
            if policy_options is not None
            else PlaygroundRunOptions()
        )
        if opts.scenario is None and spec.scenario is not None:
            opts.scenario = spec.scenario
        if opts.physics_backend is None and effective_backend is not None:
            opts.physics_backend = effective_backend
        if opts.seed is None and spec.seed is not None:
            opts.seed = spec.seed
        return run_playground(
            robot=spec.robot_id,
            policy=spec.policy_id,
            variant=spec.variant,
            policy_overrides=merged_policy_overrides or None,
            options=opts,
        )

    assert spec.scene_id is not None
    opts = deepcopy(scene_options) if scene_options is not None else SceneRunOptions()
    if opts.physics_backend is None and effective_backend is not None:
        opts.physics_backend = effective_backend
    if opts.seed is None and spec.seed is not None:
        opts.seed = spec.seed
    defaults = spec.runtime_defaults
    if not opts.simulate and defaults.get("simulate") is True:
        opts.simulate = True
    if opts.steps is None and defaults.get("steps") is not None and opts.simulate:
        opts.steps = int(defaults["steps"])
    if opts.presentation is None and spec.presentation == "none":
        opts.presentation = False
    merged_scene_overrides = {
        **deepcopy(dict(spec.scene_overrides)),
        **deepcopy(dict(scene_overrides or {})),
    }
    opts.scene_overrides = merged_scene_overrides
    return run_scene_playground(spec.scene_id, options=opts)
