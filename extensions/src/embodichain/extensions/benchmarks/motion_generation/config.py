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

"""Declarative YAML configuration for Motion Generation Benchmark suites."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import MISSING, asdict, field
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import yaml

from embodichain.utils.configclass import (
    _validate as _configclass_validate,
    configclass,
)

from .contracts import (
    AlgorithmRole,
    AttachedSphere,
    ExecutionMode,
    MeshObstacle,
    PrimitiveObstacle,
    SceneSpec,
    ToleranceSpec,
    VALID_MODALITIES,
    json_safe_value,
)
from .robots import builtin_robot_spec, canonical_robot_id

__all__ = [
    "MethodSpec",
    "SuiteSpec",
    "TrackSpec",
    "available_builtin_suites",
    "default_methods_for_robot",
    "default_steps_per_goal_for_robot",
    "load_suite",
    "method_execution_protocol_sha256",
    "method_execution_protocol_signature",
    "parse_scene_spec",
    "stable_config_sha256",
]

_CORPUS_SIGNATURE_VERSION = 2
_VALID_TRACK_MODALITIES: tuple[str, ...] = (*VALID_MODALITIES, "mixed")

_SUITES_DIR = Path(__file__).parent / "suites"
_VALID_TRACK_KINDS = frozenset(
    {
        "reaching",
        "multi_waypoint",
        "tight_limits",
        "hold_stability",
        "dynamic_switch",
        "unreachable",
    }
)


def stable_config_sha256(payload: Any) -> str:
    """Return a deterministic SHA-256 hex digest of a JSON-convertible object."""
    raw = json.dumps(
        json_safe_value(payload), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def default_steps_per_goal_for_robot(robot_id: str | Any) -> int:
    """Nominal per-goal control-step horizon scaled to the robot's static nominal joint speed."""
    if isinstance(robot_id, str):
        vel_limits = builtin_robot_spec(robot_id).velocity_limit_rad_s
    else:
        vel_limits = robot_id.velocity_limit_rad_s
    min_vel = min(vel_limits)
    # Reference 2.0 rad/s arms use 75 steps (3.75 s at 20 Hz); scale proportionally for slower arms (e.g. W1).
    scale = max(1.0, 2.0 / max(min_vel, 0.1))
    return int(math.ceil(75.0 * scale))


def parse_scene_spec(data: Mapping[str, Any] | None) -> SceneSpec | None:
    """Parse an optional ``SceneSpec`` mapping from YAML or JSON."""
    if data is None:
        return None
    primitives = tuple(
        PrimitiveObstacle(
            id=str(item["id"]),
            kind=item["kind"],
            position_m=tuple(float(v) for v in item["position_m"]),  # type: ignore[arg-type]
            dimensions_m=tuple(float(v) for v in item["dimensions_m"]),
            quaternion_xyzw=tuple(
                float(v) for v in item.get("quaternion_xyzw", (0.0, 0.0, 0.0, 1.0))
            ),  # type: ignore[arg-type]
        )
        for item in data.get("primitives", ())
    )
    meshes = tuple(
        MeshObstacle(
            id=str(item["id"]),
            mesh_path=str(item["mesh_path"]),
            position_m=tuple(float(v) for v in item["position_m"]),  # type: ignore[arg-type]
            quaternion_xyzw=tuple(
                float(v) for v in item.get("quaternion_xyzw", (0.0, 0.0, 0.0, 1.0))
            ),  # type: ignore[arg-type]
            scale=tuple(float(v) for v in item.get("scale", (1.0, 1.0, 1.0))),  # type: ignore[arg-type]
        )
        for item in data.get("meshes", ())
    )
    attached = tuple(
        AttachedSphere(
            frame_index=int(item["frame_index"]),
            center_local_m=tuple(float(v) for v in item["center_local_m"]),  # type: ignore[arg-type]
            radius_m=float(item["radius_m"]),
        )
        for item in data.get("attached_spheres", ())
    )
    return SceneSpec(
        scene_id=str(data["scene_id"]),
        primitives=primitives,
        meshes=meshes,
        attached_spheres=attached,
        esdf_path=str(data["esdf_path"]) if data.get("esdf_path") else None,
    )


@configclass
class MethodSpec:
    """One configured offline planner or online reactive controller."""

    id: str = MISSING  # type: ignore[assignment]
    adapter: str = MISSING  # type: ignore[assignment]
    mode: ExecutionMode = MISSING  # type: ignore[assignment]
    role: AlgorithmRole = "candidate"
    enabled: bool = True
    params: dict[str, Any] = field(default_factory=dict)

    def _check_invariants(self) -> None:
        if not self.id or not self.adapter:
            raise ValueError("MethodSpec requires non-empty id and adapter")
        if self.mode not in ("offline", "online"):
            raise ValueError(
                f"MethodSpec mode must be offline or online (got {self.mode!r})"
            )
        if self.role not in ("candidate", "baseline", "diagnostic"):
            raise ValueError(f"Invalid MethodSpec role: {self.role!r}")

    def __post_init__(self) -> None:
        if MISSING in (self.id, self.adapter, self.mode):
            return
        self._check_invariants()

    def validate(self) -> None:
        _configclass_validate(self)
        self._check_invariants()


@configclass
class TrackSpec:
    """Declarative case-generation parameters for one benchmark track."""

    id: str = MISSING  # type: ignore[assignment]
    kind: str = MISSING  # type: ignore[assignment]
    batch_size: int = 8
    batches_per_stratum: int = 1
    modalities: tuple[str, ...] = VALID_MODALITIES
    goal_counts: tuple[int, ...] = (1,)
    strata: tuple[str, ...] = ("interior",)
    limit_scales: tuple[float, ...] = (1.0,)
    include_single_joint_tight: bool = False
    stop_at_waypoints: bool = False
    hold_duration_s: float = 0.0
    switch_step: int | None = None
    modes: tuple[ExecutionMode, ...] = ("offline", "online")
    scene: SceneSpec | None = None

    def _check_invariants(self) -> None:
        if not self.id or self.kind not in _VALID_TRACK_KINDS:
            raise ValueError(
                f"TrackSpec kind must be one of {sorted(_VALID_TRACK_KINDS)} (got {self.kind!r})"
            )
        if self.batch_size < 1 or self.batches_per_stratum < 1:
            raise ValueError("batch_size and batches_per_stratum must be >= 1")
        if not self.modalities or any(
            m not in _VALID_TRACK_MODALITIES for m in self.modalities
        ):
            raise ValueError(f"Invalid track modalities: {self.modalities}")
        if not self.goal_counts or any(k < 1 for k in self.goal_counts):
            raise ValueError("goal_counts must contain integers >= 1")
        if not self.modes or any(m not in ("offline", "online") for m in self.modes):
            raise ValueError(f"Invalid track modes: {self.modes}")
        if len(set(self.modalities)) != len(self.modalities):
            raise ValueError(
                f"Duplicate track modalities are not allowed: {self.modalities}"
            )
        if len(set(self.goal_counts)) != len(self.goal_counts):
            raise ValueError(
                f"Duplicate track goal_counts are not allowed: {self.goal_counts}"
            )
        if len(set(self.strata)) != len(self.strata):
            raise ValueError(f"Duplicate track strata are not allowed: {self.strata}")
        if len(set(self.limit_scales)) != len(self.limit_scales):
            raise ValueError(
                f"Duplicate track limit_scales are not allowed: {self.limit_scales}"
            )
        if len(set(self.modes)) != len(self.modes):
            raise ValueError(f"Duplicate track modes are not allowed: {self.modes}")

    def __post_init__(self) -> None:
        if MISSING in (self.id, self.kind):
            return
        self._check_invariants()

    def validate(self) -> None:
        _configclass_validate(self)
        self._check_invariants()


@configclass
class SuiteSpec:
    """Complete benchmark suite configuration for one robot."""

    name: str = MISSING  # type: ignore[assignment]
    robot_id: str = MISSING  # type: ignore[assignment]
    seed: int = 2026
    description: str = ""
    tolerances: ToleranceSpec = field(default_factory=ToleranceSpec)
    online_max_steps_per_goal: int = 80
    online_sample_dt_s: float | None = None
    warmup_cases: int = 1
    tracks: tuple[TrackSpec, ...] = ()
    methods: tuple[MethodSpec, ...] = ()

    def _check_invariants(self) -> None:
        if not self.name:
            raise ValueError("SuiteSpec requires a non-empty name")
        self.robot_id = canonical_robot_id(self.robot_id)
        if self.online_max_steps_per_goal < 1:
            raise ValueError("online_max_steps_per_goal must be >= 1")
        if self.online_sample_dt_s is not None and (
            not math.isfinite(self.online_sample_dt_s) or self.online_sample_dt_s <= 0.0
        ):
            raise ValueError("online_sample_dt_s must be positive and finite")
        if not self.tracks:
            raise ValueError(f"Suite {self.name!r} defines no tracks")
        for t in self.tracks:
            t.validate()
        for m in self.methods:
            m.validate()
        track_ids = [t.id for t in self.tracks]
        if len(track_ids) != len(set(track_ids)):
            raise ValueError(f"Suite {self.name!r} has duplicate track IDs")
        method_ids = [m.id for m in self.methods]
        if len(method_ids) != len(set(method_ids)):
            raise ValueError(f"Suite {self.name!r} has duplicate method IDs")

    def __post_init__(self) -> None:
        if MISSING in (self.name, self.robot_id):
            return
        self._check_invariants()

    def validate(self) -> None:
        _configclass_validate(self)
        self._check_invariants()

    @property
    def corpus_signature(self) -> dict[str, Any]:
        """Planner- and execution-budget-independent input signature governing generated cases."""
        return {
            "schema_version": _CORPUS_SIGNATURE_VERSION,
            "name": self.name,
            "robot_id": self.robot_id,
            "seed": self.seed,
            "tolerances": asdict(self.tolerances),
            "tracks": [asdict(t) for t in self.tracks],
        }

    @property
    def corpus_sha256(self) -> str:
        return stable_config_sha256(self.corpus_signature)

    @property
    def execution_signature(self) -> dict[str, Any]:
        """Suite-level execution & scoring protocol signature (independent of method weights)."""
        return {
            "schema_version": 1,
            "robot_id": self.robot_id,
            "tolerances": asdict(self.tolerances),
            "online_max_steps_per_goal": self.online_max_steps_per_goal,
            "online_sample_dt_s": self.online_sample_dt_s,
        }

    @property
    def execution_protocol_sha256(self) -> str:
        return stable_config_sha256(self.execution_signature)

    def mode_execution_signature(self, mode: ExecutionMode) -> dict[str, Any]:
        """Mode-scoped suite execution & scoring protocol signature."""
        sig: dict[str, Any] = {
            "schema_version": 2,
            "robot_id": self.robot_id,
            "mode": mode,
            "tolerances": asdict(self.tolerances),
        }
        if mode == "online":
            sig["online_max_steps_per_goal"] = self.online_max_steps_per_goal
            sig["online_sample_dt_s"] = self.online_sample_dt_s
        return sig

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> SuiteSpec:
        tol_raw = raw.get("tolerances", {})
        if not isinstance(tol_raw, Mapping):
            raise TypeError("tolerances must be a mapping")
        tolerances = ToleranceSpec(**{str(k): float(v) for k, v in tol_raw.items()})

        tracks_raw = raw.get("tracks", ())
        if not isinstance(tracks_raw, Sequence):
            raise TypeError("tracks must be a list of track mappings")
        tracks: list[TrackSpec] = []
        for item in tracks_raw:
            if not isinstance(item, Mapping):
                raise TypeError("Each track entry must be a mapping")
            d = dict(item)
            scene = parse_scene_spec(d.pop("scene", None))
            for tup_key in (
                "modalities",
                "goal_counts",
                "strata",
                "limit_scales",
                "modes",
            ):
                if (
                    tup_key in d
                    and isinstance(d[tup_key], Sequence)
                    and not isinstance(d[tup_key], str)
                ):
                    d[tup_key] = tuple(d[tup_key])
            tracks.append(TrackSpec(**d, scene=scene))

        methods_raw = raw.get("methods", None)
        if methods_raw is None:
            methods = default_methods_for_robot(str(raw["robot_id"]))
        else:
            parsed_m: list[MethodSpec] = []
            for item in methods_raw:
                if not isinstance(item, Mapping):
                    raise TypeError("Each method entry must be a mapping")
                md = dict(item)
                md["params"] = dict(md.get("params", {}))
                parsed_m.append(MethodSpec(**md))
            methods = tuple(parsed_m)

        return cls(
            name=str(raw["name"]),
            robot_id=str(raw["robot_id"]),
            seed=int(raw.get("seed", 2026)),
            description=str(raw.get("description", "")),
            tolerances=tolerances,
            online_max_steps_per_goal=int(raw.get("online_max_steps_per_goal", 80)),
            online_sample_dt_s=(
                float(raw["online_sample_dt_s"])
                if raw.get("online_sample_dt_s") is not None
                else None
            ),
            warmup_cases=int(raw.get("warmup_cases", 1)),
            tracks=tuple(tracks),
            methods=methods,
        )


_ARTIFACT_ONLY_PARAM_KEYS: frozenset[str] = frozenset(
    {
        "bundle_path",
        "cache_dir",
        "pretrained",
        "format",
        "resolved_format",
        "compile",
        "compiled",
        "compile_fallback",
        "local_files_only",
        "use_research_runtime",
        "warmup_iterations",
    }
)


def method_execution_protocol_signature(
    suite: SuiteSpec, spec: MethodSpec
) -> dict[str, Any]:
    """Effective execution & scoring protocol for ``(suite, spec)``, excluding model artifact paths."""
    exec_params = {
        str(k): v
        for k, v in spec.params.items()
        if str(k) not in _ARTIFACT_ONLY_PARAM_KEYS
    }
    if spec.mode == "offline":
        exec_params["sample_dt"] = float(spec.params.get("sample_dt", 0.01))
        if spec.adapter in ("nmg_offline", "nmg_nominal"):
            default_retime = "none" if spec.adapter == "nmg_nominal" else "diff_toppra"
            exec_params["retime"] = str(spec.params.get("retime", default_retime))
            exec_params["steps_per_goal"] = int(
                spec.params.get(
                    "steps_per_goal",
                    default_steps_per_goal_for_robot(suite.robot_id),
                )
            )
            exec_params["condition_rollout_on_limits"] = bool(
                spec.params.get("condition_rollout_on_limits", False)
            )
        elif spec.adapter == "curobo":
            from .planners.curobo import _static_curobo_sphere_source

            exec_params.pop("steps_per_goal", None)
            use_precal = bool(spec.params.get("use_precalibrated_spheres", True))
            force_autogen = bool(spec.params.get("auto_gen_force", False))
            num_spheres = (
                int(spec.params["num_spheres"])
                if spec.params.get("num_spheres") is not None
                else None
            )
            sphere_density = float(spec.params.get("sphere_density", 0.1))
            surface_radius = float(spec.params.get("surface_radius", 0.005))
            auto_gen_iterations = int(spec.params.get("auto_gen_iterations", 100))
            collision_sphere_buffer = float(
                spec.params.get("collision_sphere_buffer", 0.0)
            )
            exec_params["use_precalibrated_spheres"] = use_precal
            exec_params["auto_gen_force"] = force_autogen
            exec_params["num_spheres"] = num_spheres
            exec_params["sphere_density"] = sphere_density
            exec_params["surface_radius"] = surface_radius
            exec_params["auto_gen_iterations"] = auto_gen_iterations
            exec_params["collision_sphere_buffer"] = collision_sphere_buffer
            exec_params["curobo_sphere_source"] = str(
                spec.params.get("curobo_sphere_source")
                or _static_curobo_sphere_source(
                    canonical_robot_id(suite.robot_id),
                    use_precalibrated_spheres=use_precal,
                    auto_gen_force=force_autogen,
                    num_spheres=num_spheres,
                    sphere_density=sphere_density,
                    surface_radius=surface_radius,
                    auto_gen_iterations=auto_gen_iterations,
                )
            )
        else:
            exec_params.pop("steps_per_goal", None)
    else:
        exec_params.pop("steps_per_goal", None)
    return {
        "suite_execution": suite.mode_execution_signature(spec.mode),
        "adapter": spec.adapter,
        "mode": spec.mode,
        "execution_params": exec_params,
    }


def method_execution_protocol_sha256(suite: SuiteSpec, spec: MethodSpec) -> str:
    """Deterministic SHA-256 digest of the effective execution protocol for ``(suite, spec)``."""
    return stable_config_sha256(method_execution_protocol_signature(suite, spec))


def default_methods_for_robot(robot_id: str) -> tuple[MethodSpec, ...]:
    """Standard dual-mode comparison roster (Offline Planners + Online Controllers)."""
    cid = canonical_robot_id(robot_id)
    pretrained_robots = {"franka", "piper", "ur5", "tianji_left"}
    steps_per_goal = default_steps_per_goal_for_robot(cid)
    nmg_params: dict[str, Any] = (
        {"pretrained": cid, "steps_per_goal": steps_per_goal}
        if cid in pretrained_robots
        else {"steps_per_goal": steps_per_goal}
    )
    return (
        MethodSpec(
            id="toppra",
            adapter="toppra",
            mode="offline",
            role="baseline",
        ),
        MethodSpec(
            id="curobo",
            adapter="curobo",
            mode="offline",
            role="baseline",
        ),
        MethodSpec(
            id="nmg_offline",
            adapter="nmg_offline",
            mode="offline",
            role="candidate",
            params={**nmg_params, "retime": "diff_toppra"},
        ),
        MethodSpec(
            id="dls_servo",
            adapter="dls_servo",
            mode="online",
            role="baseline",
        ),
        MethodSpec(
            id="nmg_online",
            adapter="nmg_online",
            mode="online",
            role="candidate",
            params=dict(nmg_params),
        ),
    )


def available_builtin_suites() -> tuple[str, ...]:
    """Return sorted names of installed YAML suites."""
    if not _SUITES_DIR.is_dir():
        return ()
    return tuple(sorted(p.stem for p in _SUITES_DIR.glob("*.yaml")))


def load_suite(suite: str | Path) -> list[SuiteSpec]:
    """Load one suite (or a multi-suite bundle YAML) by builtin name or file path."""
    if isinstance(suite, Path) or Path(str(suite)).is_file():
        path = Path(suite).resolve(strict=True)
    else:
        candidate = _SUITES_DIR / f"{suite}.yaml"
        if not candidate.is_file():
            raise ValueError(
                f"Unknown suite {suite!r}; available builtin suites: {available_builtin_suites()}"
            )
        path = candidate
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"Suite YAML {path} must contain a mapping")
    if "suites" in data:
        entries = data["suites"]
        if not isinstance(entries, Sequence) or not entries:
            raise ValueError(
                f"Multi-suite YAML {path} requires a non-empty 'suites' list"
            )
        out: list[SuiteSpec] = []
        for entry in entries:
            if isinstance(entry, str):
                out.extend(load_suite(entry))
            elif isinstance(entry, Mapping):
                out.append(SuiteSpec.from_dict(entry))
            else:
                raise TypeError("Multi-suite entry must be a suite name or mapping")
        return out
    return [SuiteSpec.from_dict(data)]
