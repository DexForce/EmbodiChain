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

"""Execute frozen grasp candidates or a full physical evaluation suite."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass
from functools import cache, partial
from importlib.metadata import version
import multiprocessing
import time
from copy import copy
import hashlib
import json
import math
import os
import sys
import tempfile
import xml.etree.ElementTree as ET
from itertools import islice, product
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict
from uuid import uuid4

import numpy as np
import yaml

from embodichain.robot_registry import (
    _validate_gripper_command,
    _validate_gripper_drive_value,
    _validate_gripper_transform,
    resolve_gripper_defaults,
)

from .metrics import _RETENTION_TIMES, summarize
from ._dexuni_collision import MAX_HULLS
from ._objects import _DEFAULT_PHYSICS, _suite_asset_root, suite_objects
from ._reporting import (
    _PROTOCOL_VERSION,
    _export_trials,
    _visual_report,
    _write_report,
    _write_visual_report,
)

__all__ = ["main"]

if TYPE_CHECKING:
    from embodichain.lab.sim.affordance.grasp.grasp_validation import GraspValidator

_RUN_CANDIDATES = 256
_RUN_WORKERS = 6
_ANTIPODAL_SAMPLES = 10_000
_MIN_OPENING_WIDTH_M = 0.001
_DEXUNI_COUPLING = "auto"
_DEXUNI_DRIVE_FIELDS = ("stiffness", "damping", "max_effort")
_PHYSICS_DT_S = 0.01
_HOLD_STEPS = 40
_DISTURBANCE_LEG_STEPS = 20
_DISTURBANCE_LEG_S = _DISTURBANCE_LEG_STEPS * _PHYSICS_DT_S
_BASE_PROTOCOL = dict(
    lift_m=0.10,
    clearance_m=0.02,
    hold_s=_HOLD_STEPS * _PHYSICS_DT_S,
    physics_dt_s=_PHYSICS_DT_S,
    solver_substeps=32,
)
_DISTURBANCE_PROTOCOL = dict(
    amplitude_m=0.03,
    leg_s=_DISTURBANCE_LEG_S,
    round_trip_axes=["+world_x", "+world_y"],
    command_peak_m_s2=10 / np.sqrt(3) * 0.03 / _DISTURBANCE_LEG_S**2,
)


def _physics_protocol(
    physics: str, pair_capacity: int | None = None, *, dexuni: dict | None = None
) -> dict:
    if physics == "newton":
        return dict(
            physics="newton",
            solver="dexuni",
            target_mesh_collision=dict(
                source="semantic_shape_or_visual_mesh",
                algorithm="visacd",
                max_hulls=MAX_HULLS,
            ),
            coupling=_DEXUNI_COUPLING,
            hand_collision_filter="negative_group",
            mujoco_multiccd=True,
            support_geometry="plane",
            contact_evidence="positive_impulse_or_nonpositive_signed_distance",
            **(dexuni or {}),
        )
    protocol = dict(
        physics="default",
        solver="default",
        mimic_coupling="hard",
        contact_evidence="positive_impulse",
    )
    if pair_capacity is not None:
        protocol["physx_found_lost_pairs_capacity"] = pair_capacity
    return protocol


def _close_wait_steps(config: dict) -> int:
    """Read the extra closed-target dwell in physics steps."""
    steps = config.get("close_wait_steps", 0)
    if type(steps) is not int or steps < 0:
        raise ValueError("close_wait_steps must be a nonnegative integer")
    return steps


def _enable_disturbance(config: dict) -> bool:
    enabled = config.get("enable_disturbance", True)
    if type(enabled) is not bool:
        raise ValueError("enable_disturbance must be a boolean")
    return enabled


def _save(path, value):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        json.dump(value, f, allow_nan=False)
    os.replace(f.name, path)


def _poses(values):
    poses = np.asarray(values, dtype=float)
    if len(poses) == 0:
        return np.empty((0, 4, 4))
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError("Expected an ordered list of 4x4 matrices")
    rot = poses[:, :3, :3]
    if not (
        np.isfinite(poses).all()
        and np.allclose(poses[:, 3], [0, 0, 0, 1])
        and np.allclose(rot.transpose(0, 2, 1) @ rot, np.eye(3), atol=1e-4)
        and np.allclose(np.linalg.det(rot), 1, atol=1e-4)
    ):
        raise ValueError("Expected finite rigid object_from_tcp matrices")
    return poses


class _SuiteLoader(yaml.SafeLoader):
    """Reject repeated names before YAML construction discards a calibration."""

    def compose_mapping_node(self, anchor: str | None) -> yaml.nodes.MappingNode:
        node = super().compose_mapping_node(anchor)
        names = set()
        for key, _ in node.value:
            if key.tag == "tag:yaml.org,2002:str":
                if key.value in names:
                    raise ValueError(
                        f"Duplicate suite key {key.value!r} at line {key.start_mark.line + 1}"
                    )
                names.add(key.value)
        return node


@cache
def _bundled_dexuni_settings() -> dict[str, dict]:
    """Use the packaged suite's hand settings for custom suites and single cases."""
    suite = yaml.load(
        Path(__file__).with_name("suite.yaml").read_text(), Loader=_SuiteLoader
    )
    return {
        name: hand["dexuni"]
        for name, hand in suite["grippers"].items()
        if "dexuni" in hand
    }


def _dexuni_settings(gripper: str, configured: dict) -> dict:
    """Resolve and validate the effective hand settings recorded in checkpoints."""
    if not isinstance(configured, dict):
        raise ValueError(f"{gripper}.dexuni must be a mapping")
    settings = _bundled_dexuni_settings().get(gripper, {}) | configured
    unknown = settings.keys() - {
        "solver_substeps",
        "pad_solref",
        "pad_condim",
        "pad_mu_torsional",
        "finger_mass_props",
        "collision_link_mass_scale",
        "link_masses_kg",
        *_DEXUNI_DRIVE_FIELDS,
    }
    if unknown:
        raise ValueError(f"Unsupported {gripper}.dexuni fields: {unknown}")
    result = {
        key: _validate_gripper_drive_value(f"{gripper}.dexuni.{key}", settings[key])
        for key in _DEXUNI_DRIVE_FIELDS
        if settings.get(key) is not None
    }
    substeps = settings.get("solver_substeps", _BASE_PROTOCOL["solver_substeps"])
    if type(substeps) is not int or substeps < 1:
        raise ValueError(f"{gripper}.dexuni.solver_substeps must be a positive integer")
    if substeps != _BASE_PROTOCOL["solver_substeps"]:
        result["solver_substeps"] = substeps
    solref = settings.get("pad_solref")
    if solref is not None:
        if (
            not isinstance(solref, (list, tuple))
            or len(solref) != 2
            or any(
                type(value) not in (int, float) or not math.isfinite(value)
                for value in solref
            )
            or not (
                all(value > 0 for value in solref)
                or all(value <= 0 for value in solref)
            )
        ):
            raise ValueError(
                f"{gripper}.dexuni.pad_solref requires two positive or two nonpositive finite numbers"
            )
        result["pad_solref"] = [float(value) for value in solref]
    condim = settings.get("pad_condim")
    if condim is not None:
        if type(condim) is not int or condim not in (1, 3, 4, 6):
            raise ValueError(f"{gripper}.dexuni.pad_condim must be 1, 3, 4, or 6")
        result["pad_condim"] = condim
    torsion = settings.get("pad_mu_torsional")
    if torsion is not None:
        if (
            type(torsion) not in (int, float)
            or not math.isfinite(torsion)
            or torsion < 0
        ):
            raise ValueError(
                f"{gripper}.dexuni.pad_mu_torsional must be finite and nonnegative"
            )
        result["pad_mu_torsional"] = float(torsion)
    finger = settings.get("finger_mass_props")
    if finger is not None:
        if not isinstance(finger, dict) or finger.keys() - {
            "mass_kg",
            "recompute_inertia",
        }:
            raise ValueError(
                f"{gripper}.dexuni.finger_mass_props expects mass_kg and recompute_inertia"
            )
        mass = finger.get("mass_kg")
        recompute = finger.get("recompute_inertia", True)
        if type(mass) not in (int, float) or not math.isfinite(mass) or mass <= 0:
            raise ValueError(
                f"{gripper}.dexuni.finger_mass_props.mass_kg must be finite and positive"
            )
        if type(recompute) is not bool:
            raise ValueError(
                f"{gripper}.dexuni.finger_mass_props.recompute_inertia must be a boolean"
            )
        result["finger_mass_props"] = {
            "mass_kg": float(mass),
            "recompute_inertia": recompute,
        }
    scale = settings.get("collision_link_mass_scale", 1.0)
    if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
        raise ValueError(
            f"{gripper}.dexuni.collision_link_mass_scale must be a finite positive number"
        )
    if scale != 1:
        result["collision_link_mass_scale"] = float(scale)
    masses = settings.get("link_masses_kg", {})
    if not isinstance(masses, dict) or any(
        not isinstance(link, str)
        or not link.strip()
        or type(mass) not in (int, float)
        or not math.isfinite(mass)
        or mass <= 0
        for link, mass in masses.items()
    ):
        raise ValueError(
            f"{gripper}.dexuni.link_masses_kg must map URDF link names to finite positive masses in kg"
        )
    if masses:
        result["link_masses_kg"] = {link: float(mass) for link, mass in masses.items()}
    return result


def _load_suite(path: Path) -> tuple[dict, Path, dict | None]:
    """Read a benchmark or the underlying suite of a visual-check preset."""
    suite = yaml.load(path.read_text(), Loader=_SuiteLoader)
    if "visual_check" not in suite:
        return suite, path.parent, None
    check = suite["visual_check"]
    if (
        set(suite) != {"visual_check"}
        or not isinstance(check, dict)
        or not {"suite", "objects"}
        <= check.keys()
        <= {"suite", "objects", "sample_count"}
    ):
        raise ValueError(
            "A visual_check preset accepts suite, objects and optional sample_count"
        )
    if not isinstance(check["suite"], str) or not check["suite"].strip():
        raise ValueError("visual_check.suite must be a path to a benchmark suite")
    check.setdefault("sample_count", 2000)
    if type(check["sample_count"]) is not int or check["sample_count"] < 1:
        raise ValueError("visual_check.sample_count must be a positive integer")
    if not isinstance(check["objects"], dict) or not check["objects"]:
        raise ValueError("visual_check.objects must map categories to model IDs")
    base = path.parent / check["suite"]
    suite = yaml.load(base.read_text(), Loader=_SuiteLoader)
    if "visual_check" in suite:
        raise ValueError("visual_check.suite must reference a benchmark suite")
    return suite, base.parent, check


def _run_candidate_limit(args: argparse.Namespace, visual: dict | None) -> int:
    if visual is not None:
        return 1
    limit = getattr(args, "candidate_limit", None)
    return _RUN_CANDIDATES if limit is None else limit


def _closing_settings(args: argparse.Namespace, generated: bool) -> dict:
    """External pose files keep their fixed-command contract."""
    if not generated:
        return dict(closing_mode="fixed", preload_ratio=0.0)
    from embodichain.lab.sim.affordance.grasp.config import (
        DEFAULT_PRELOAD_RATIO,
        _closing_policy,
    )

    ratio = getattr(args, "preload_ratio", None)
    return _closing_policy(
        getattr(args, "closing_mode", "open_length"),
        DEFAULT_PRELOAD_RATIO if ratio is None else ratio,
    )


def _trial_protocol(
    physics: str,
    close_wait_steps: int,
    enable_disturbance: bool,
    visual: dict | None,
    *,
    arena_limit: int,
    candidate_limit: int | None,
    generate_candidates: bool,
    closing: dict,
    pair_capacity: int | None = None,
    dexuni: dict | None = None,
) -> dict:
    protocol = dict(
        _BASE_PROTOCOL,
        version=_PROTOCOL_VERSION,
        close_wait_steps=close_wait_steps,
        enable_disturbance=enable_disturbance,
        arena_limit=arena_limit,
        candidate_limit=candidate_limit,
        **closing,
        **_physics_protocol(physics, pair_capacity, dexuni=dexuni),
    )
    if enable_disturbance:
        protocol.update(_DISTURBANCE_PROTOCOL)
    if visual is not None:
        return dict(
            protocol,
            mode="visual_check",
            num_envs=1,
            sample_count=visual["sample_count"],
        )
    if generate_candidates:
        protocol["sample_count"] = _ANTIPODAL_SAMPLES
    return protocol


class _GripperOptions(TypedDict, total=False):
    dexuni: dict
    gripper_urdf: str
    variant: str
    root_from_tcp: list[list[float]]
    stiffness: float
    max_effort: float
    open_qpos: dict[str, float]
    close_qpos: dict[str, float]


def _suite_grippers(
    raw: object, *, gripper_root: Path | None = None
) -> dict[str, _GripperOptions]:
    """Resolve each catalog variant and validate its TCP, drives and joint targets."""
    if not isinstance(raw, (dict, list)) or not raw:
        raise ValueError("grippers must be a nonempty list of IDs or a mapping by ID")
    entries = raw.items() if isinstance(raw, dict) else ((name, {}) for name in raw)
    grippers = {}
    for name, fields in entries:
        if not isinstance(name, str) or not name or name in grippers:
            raise ValueError("grippers must contain unique, nonempty catalog IDs")
        if not isinstance(fields, dict):
            raise ValueError(f"grippers.{name} must be a settings mapping")
        fields = fields.copy()
        use_catalog = fields.pop("use_catalog_urdf", False)
        if not isinstance(use_catalog, bool):
            raise ValueError(f"grippers.{name}.use_catalog_urdf must be a boolean")
        unknown = fields.keys() - {
            "dexuni",
            "variant",
            "root_from_tcp",
            "stiffness",
            "max_effort",
            "open_qpos",
            "close_qpos",
        }
        if unknown:
            raise ValueError(f"Unsupported grippers.{name} fields: {unknown}")
        options: _GripperOptions = {}
        if "variant" in fields and not isinstance(fields["variant"], str):
            raise ValueError(f"grippers.{name}.variant must be a catalog variant ID")
        defaults = resolve_gripper_defaults(name, variant=fields.get("variant"))
        for field, value in fields.items():
            try:
                if field == "dexuni":
                    _dexuni_settings(name, value)
                    options["dexuni"] = value
                elif field == "variant":
                    options["variant"] = value
                elif field == "stiffness":
                    options["stiffness"] = _validate_gripper_drive_value(field, value)
                elif field == "max_effort":
                    options["max_effort"] = _validate_gripper_drive_value(field, value)
                elif field in ("open_qpos", "close_qpos"):
                    options[field] = _validate_gripper_command(
                        value, defaults["control_parts"]["eef"]
                    )
                else:
                    options["root_from_tcp"] = [
                        list(row) for row in _validate_gripper_transform(value)
                    ]
            except (TypeError, ValueError) as exc:
                raise ValueError(f"grippers.{name}.{field}: {exc}") from exc
        if gripper_root is not None and not use_catalog:
            options["gripper_urdf"] = str(
                (gripper_root / name / f"{name}.urdf").resolve(strict=True)
            )
        grippers[name] = options
    return grippers


def _generate(
    v,
    mesh,
    defaults,
    root_from_tcp,
    seed,
    direction,
    *,
    sample_count: int = _ANTIPODAL_SAMPLES,
    candidate_limit: int,
    collision_threshold=0.0,
):
    import torch
    from embodichain.lab.sim.utility.gripper_geometry import (
        build_gripper_collision_geometry,
        grasp_generator_parameters,
    )
    from embodichain.toolkits.graspkit.pg_grasp import (
        AntipodalGraspPoseGenerator,
        AntipodalGraspPoseGeneratorCfg,
        GraspAnnotationCfg,
        ParallelJawGraspCollisionCfg,
    )

    gen = AntipodalGraspPoseGenerator(
        **grasp_generator_parameters(defaults),
        algorithm_cfg=AntipodalGraspPoseGeneratorCfg(
            sample_count=sample_count, max_candidates=candidate_limit
        ),
        collision_geometry=build_gripper_collision_geometry(
            defaults | {"joint_commands": v.cfg.joint_commands},
            root_from_tcp=root_from_tcp,
        ),
        collision_cfg=ParallelJawGraspCollisionCfg(
            collision_threshold=collision_threshold
        ),
        annotation_cfg=GraspAnnotationCfg(disk_cache=False),
    )
    vertices, faces = mesh
    np.random.seed(seed)
    torch.manual_seed(seed)
    pose = v.initial
    diagnostics = []
    poses, widths, cost = gen.get_grasp_candidates(
        mesh_vertices=vertices[0],
        mesh_triangles=faces[0],
        obj_poses=pose[None],
        approach_direction=torch.as_tensor(
            direction, device=vertices.device, dtype=vertices.dtype
        ),
        diagnostics=diagnostics,
    )[0]
    order = torch.argsort(cost, stable=True)
    order = order[torch.isfinite(cost[order])]
    local = (torch.linalg.inv(pose) @ poses[order]).cpu().tolist()
    candidates = [
        dict(T_object_tcp=pose, cost=c, opening_m=w)
        for pose, c, w in zip(
            local, cost[order].cpu().tolist(), widths[order].cpu().tolist()
        )
    ]
    return candidates, diagnostics[0]


def _asset_config(value, root, digests):
    if isinstance(value, list):
        return [_asset_config(v, root, digests) for v in value]
    if not isinstance(value, dict):
        return value
    result = {}
    for key, item in value.items():
        if key in ("fpath", "file_path") and isinstance(item, str):
            local = root / item
            if local.is_file():
                with local.open("rb") as stream:
                    digests[str(local.resolve())] = hashlib.file_digest(
                        stream, "sha256"
                    ).hexdigest()
                item = str(local.resolve())
        result[key] = _asset_config(item, root, digests)
    return result


def _packaged_hand_files(urdf: Path) -> dict[str, str]:
    """Fingerprint the actual URDF and collision meshes used by the two stages."""
    meshes = ET.parse(urdf).iterfind(".//collision/geometry/mesh")
    paths = {urdf.parent / mesh.attrib["filename"] for mesh in meshes}
    paths.add(urdf)
    digests = {}
    for path in paths:
        with path.open("rb") as stream:
            digests[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    return digests


def _run_case(spec, method, source, root, out, args):
    """Freeze the ranked candidates, then test one pending rank per physical arena."""
    from embodichain.lab.sim.cfg import RigidObjectCfg

    enable_disturbance = _enable_disturbance(spec)
    spec = dict(spec, enable_disturbance=enable_disturbance)
    # Only effective DexUni settings enter the fingerprint.
    configured = spec.pop("dexuni", {})
    dexuni = (
        _dexuni_settings(spec["gripper"], configured)
        if args.physics == "newton"
        else {}
    )
    meta = {
        key: spec[key] for key in ("object", "category", "gripper", "seed", "placement")
    }
    case = dict(
        meta,
        physics=args.physics,
        algorithm=method,
        candidate_source="antipodal" if source is None else "external",
        case_config=spec | ({"dexuni": configured} if configured else {}),
        count=0,
        trials=[],
    )
    digests = {}
    rigid = _asset_config(spec["rigid"], root, digests)
    variant = spec.get("variant")
    defaults = resolve_gripper_defaults(spec["gripper"], variant=variant)
    if source is None:
        # Share the sampling floor across hands and fingerprint it before resume.
        defaults = defaults | {"min_opening_width": _MIN_OPENING_WIDTH_M}
    root_from_tcp = spec.get("root_from_tcp")
    close_wait_steps = _close_wait_steps(spec)
    visual = spec.get("visual_check") if args.command == "run" else None
    candidate_limit = (
        _run_candidate_limit(args, visual) if args.command == "run" else None
    )
    gripper_urdf = None
    gripper_files = {}
    if "gripper_urdf" in spec:
        gripper_urdf = (root / Path(spec["gripper_urdf"]).expanduser()).resolve(
            strict=True
        )
        gripper_files = _packaged_hand_files(gripper_urdf)
        defaults.update(
            fpath=str(gripper_urdf),
            source_sha256=gripper_files[str(gripper_urdf)],
            mesh_paths={},
            extract_subtree=False,
        )
    pair_capacity = getattr(args, "physx_found_lost_pairs_capacity", None)
    protocol = {
        "version": _PROTOCOL_VERSION,
        "candidate_limit": candidate_limit,
        "arena_limit": args.num_envs,
        # Include the effective integration resolution even without a hand override.
        "solver_substeps": _BASE_PROTOCOL["solver_substeps"],
        **_physics_protocol(args.physics, pair_capacity, dexuni=dexuni),
        "gripper_defaults": defaults,
        "dexsim": version("dexsim-engine"),
        "object_files": digests,
        "newton": version("newton"),
    }
    if gripper_urdf is not None:
        protocol["gripper_files"] = gripper_files
    closing = _closing_settings(args, source is None)
    # Only width-based closing adds a preload policy to the checkpoint key.
    if closing["closing_mode"] == "open_length":
        protocol.update(closing)
    case["protocol"] = _trial_protocol(
        args.physics,
        close_wait_steps,
        enable_disturbance,
        visual,
        arena_limit=args.num_envs,
        candidate_limit=candidate_limit,
        generate_candidates=source is None,
        closing=closing,
        pair_capacity=pair_capacity,
        dexuni=dexuni,
    )
    case["provenance"] = protocol
    checkpoint_spec = {
        key: value
        for key, value in spec.items()
        if key not in _DEXUNI_DRIVE_FIELDS or key not in dexuni
    }
    if args.command == "run" and "open_qpos" in spec:
        # A suite spelling out its catalog targets can reuse its earlier trials.
        for field, command in (("open_qpos", "open"), ("close_qpos", "grasp")):
            if spec.get(field) == defaults["joint_commands"][command]:
                del checkpoint_spec[field]
    encoded = json.dumps(
        [protocol, checkpoint_spec, method, source, args.command],
        sort_keys=True,
        allow_nan=False,
    ).encode()
    name = hashlib.sha256(encoded).hexdigest()
    path = out / (name + ".json")
    # Keep the invocation out of the fingerprint so explicit --resume can
    # still load compatible checkpoints, including ones predating this tag.
    if (args.resume or getattr(args, "retry", False)) and path.is_file():
        saved = json.loads(path.read_text())
        if args.resume or saved.get("invocation_id") == args.invocation_id:
            if saved.get("finished"):
                return saved
            case = saved
            # Legacy fixed checkpoints predate the explicit closing settings.
            case["protocol"].update(closing)
    if hasattr(args, "invocation_id"):
        case["invocation_id"] = args.invocation_id
    options = dict(
        gripper=spec["gripper"],
        variant=variant,
        gripper_urdf=gripper_urdf,
        physics=args.physics,
        headless=args.headless,
        rotation_shift_deg=spec.get("rotation_shift_deg"),
        root_from_tcp=root_from_tcp,
        stiffness=spec.get("stiffness"),
        max_effort=spec.get("max_effort"),
        open_qpos=spec.get("open_qpos"),
        close_qpos=spec.get("close_qpos"),
        close_wait_steps=close_wait_steps,
        enable_disturbance=enable_disturbance,
        disturbance_leg_steps=_DISTURBANCE_LEG_STEPS,
        hold_steps=_HOLD_STEPS,
    )
    if args.physics == "newton":
        options["dexuni"] = configured
    try:
        options["object_cfg"] = RigidObjectCfg.from_dict(rigid)
        return _evaluate_case(case, source, options, defaults, path, args)
    except Exception as exc:
        if args.command != "run" or "poses" not in case:
            raise
        # Keep all observations available at the point of failure. Each complete
        # batch is already checkpointed; the next attempt can resume its ranks.
        return dict(case, finished=False, error=str(exc) or type(exc).__name__)


def _make_validator(
    options: dict,
    *,
    num_envs: int,
    pair_capacity: int | None,
    settle_on_init: bool = True,
) -> GraspValidator:
    """Apply the benchmark solver and collision settings for the selected backend."""
    from embodichain.lab.sim.affordance.grasp.grasp_validation import GraspValidator

    options = options.copy()
    configured = options.pop("dexuni", {})
    if options.get("physics") == "newton":
        from ._dexuni_collision import (
            prepare_dexuni_collision,
            prepare_dexuni_hand_collision,
        )

        overrides = _dexuni_settings(options["gripper"], configured)
        finger = overrides.get("finger_mass_props", {})
        options.update(
            {key: overrides[key] for key in _DEXUNI_DRIVE_FIELDS if key in overrides}
        )
        options = dict(
            options,
            physics_config={
                "num_substeps": overrides.get(
                    "solver_substeps", _BASE_PROTOCOL["solver_substeps"]
                ),
                "solver_cfg": {
                    "solver_type": "dexuni",
                    "coupling": _DEXUNI_COUPLING,
                    "mujoco_options": {
                        "separate_worlds": True,
                        "enable_multiccd": True,
                    },
                },
            },
            # Each arena has its own Newton world. Keep the hand's collision
            # group when replicating, so its fingers can react to the target.
            arena_collision_policy="shared",
            use_plane_support=True,
            prepare_hand_collision=partial(
                prepare_dexuni_hand_collision,
                pad_solref=(
                    tuple(overrides["pad_solref"])
                    if "pad_solref" in overrides
                    else None
                ),
                pad_condim=overrides.get("pad_condim"),
                pad_mu_torsional=overrides.get("pad_mu_torsional"),
                finger_mass_kg=finger.get("mass_kg"),
                recompute_finger_inertia=finger.get("recompute_inertia", True),
                link_masses_kg=overrides.get("link_masses_kg"),
                collision_link_mass_scale=overrides.get(
                    "collision_link_mass_scale", 1.0
                ),
            ),
            prepare_target_collision=prepare_dexuni_collision,
        )
    if pair_capacity is not None:
        import dexsim
        from embodichain.lab.sim.cfg.physics import GPUMemoryCfg

        # PhysX snapshots these process-local settings when constructing the
        # World. Backend activation later installs its defaults for the next
        # World, so repeat this for both candidate generation and validation.
        memory = GPUMemoryCfg(found_lost_pairs_capacity=pair_capacity)
        dexsim.set_physics_gpu_memory_config(**memory.to_dict())
    validator = GraspValidator(
        num_envs=num_envs, settle_on_init=settle_on_init, **options
    )
    if pair_capacity is not None:
        try:
            scene = json.loads(validator.sim.get_physics_scene().dump_scene_config())
            applied = scene["scene_desc"]["PxSceneDesc"]["gpuDynamicsConfig"][
                "foundLostPairsCapacity"
            ]
            if applied != pair_capacity:
                raise RuntimeError(
                    f"PhysX applied found/lost pair capacity {applied}, requested {pair_capacity}"
                )
        except BaseException:
            validator.close()
            raise
    return validator


def _record_solver_backend(case: dict, validator: GraspValidator, stage: str) -> None:
    """Record the native route and verify the hand can react to the target."""
    if case["physics"] == "newton":
        diagnostics = validator.sim.spawn_result.get_solver_diagnostics()
        features = diagnostics["features"]
        backend = features["backend"]
        reason = diagnostics.get("ownership_reason")
        case.setdefault("solver_backends", {})[stage] = backend
        case.setdefault("solver_ownership_reasons", {})[stage] = reason
        if (
            backend == "coupled"
            and features["mujoco_joint_count"] > 0
            and features["vbd_dynamic_body_count"] > 0
            and not features["two_way_coupling_enabled"]
        ):
            raise ValueError(
                f"DexUni selected one-way contact between the hand and target ({reason}). "
                "Grasp validation requires contact forces on both bodies."
            )


def _rest_height_m(vertices, pose) -> float:
    """Project the scaled, object-local surface onto arena Z above the support at zero."""
    height = float((vertices @ pose[2, :3]).amax() + pose[2, 3])
    if not math.isfinite(height):
        raise ValueError("Nonfinite settled object height")
    return height


def _freeze_openings(
    validator: GraspValidator, case: dict, poses: np.ndarray
) -> np.ndarray:
    """Resolve tested TCPs and native commands together, before packing arenas."""
    import torch

    calibration = validator.calibration
    metadata = case["candidate_metadata"]
    widths = torch.tensor([row["opening_m"] for row in metadata], dtype=torch.float32)
    commands, gaps, valid = calibration.solve(widths, case["protocol"]["preload_ratio"])
    # Replays consume frozen poses and commands directly, bypassing validate().
    if calibration.is_hinged:
        poses = poses @ calibration.tcp_offsets(widths).numpy()
    case["joint_names"] = list(calibration.joint_names)
    case["calibration_fingerprint"] = calibration.fingerprint
    for row, command, gap, accepted in zip(
        metadata, commands.tolist(), gaps.tolist(), valid.tolist(), strict=True
    ):
        row["close_qpos"] = command if accepted else None
        row["target_gap"] = gap if accepted else None
        if not math.isfinite(row["opening_m"]):
            row["opening_m"] = None  # Keep nonfinite rejected widths JSON-safe.
    return poses


def _completed_trials(case: dict) -> dict[int, dict]:
    """Keep observed ranks and reject infeasible openings before allocating arenas."""
    completed = {r["rank"]: r for r in case["trials"] if r["status"] == "ok"}
    if case["protocol"]["closing_mode"] == "open_length":
        for rank, row in enumerate(case["candidate_metadata"], 1):
            if row["close_qpos"] is None:
                # Consume the original rank without inventing physical evidence.
                completed[rank] = dict(
                    rank=rank,
                    trial_id=f"{case['trial_id_prefix']}/{rank}",
                    status="ok",
                    success=False,
                    failure_stage="opening",
                    reason="open_length outside the calibrated gripping range",
                    close_left_contact=None,
                    close_right_contact=None,
                    lift_success=None,
                    disturbance=None,
                    hold=None,
                    retention=dict.fromkeys(_RETENTION_TIMES),
                )
    return completed


def _evaluate_case(case, source, options, defaults, path, args):
    import psutil
    import torch

    spec = case["case_config"]
    pair_capacity = case["protocol"].get("physx_found_lost_pairs_capacity")
    label = f"{spec['category']} / {spec['object']} with {spec['gripper']}"
    clock = time.perf_counter()
    process = psutil.Process()
    initial_rss = process.memory_info().rss
    device = torch.device("cuda:0")
    initial_gpu = torch.cuda.memory_allocated(device)
    if source is None or len(source):
        torch.cuda.init()
        torch.cuda.reset_peak_memory_stats(device)
    validator = None
    try:
        frozen_candidates = "poses" in case
        if frozen_candidates:
            poses = _poses(case["poses"])
        else:
            candidates = source
            if candidates is None:
                # Only one settled pose and one semantic mesh enter the generator.
                validator = _make_validator(
                    options, num_envs=1, pair_capacity=pair_capacity
                )
                _record_solver_backend(case, validator, "generation")
                mesh = validator.obj.get_semantic_mesh([0])
                case["initial"] = validator.initial.cpu().tolist()
                if "min_rest_height_m" in spec:
                    height = _rest_height_m(mesh[0][0], validator.initial)
                    case["rest_height_m"] = height
                    minimum = spec["min_rest_height_m"]
                    if height <= minimum:
                        reason = f"Rest height {height:.6f} m <= {minimum:g} m"
                        print(f"Excluding {label}: {reason}", flush=True)
                        case.update(
                            finished=True,
                            exclusion_reason=reason,
                            trial_id_prefix=path.stem,
                        )
                        _save(path, case)
                        return case
                if not args.headless:
                    print(f"Generating grasp candidates for {label}", flush=True)
                candidates, case["generation"] = _generate(
                    validator,
                    mesh,
                    defaults,
                    options["root_from_tcp"],
                    spec["seed"],
                    spec.get("approach_direction", [0, 0, -1]),
                    sample_count=case["protocol"]["sample_count"],
                    candidate_limit=case["protocol"]["candidate_limit"],
                    collision_threshold=spec.get("collision_threshold", 0.0),
                )
                del mesh
            candidates = candidates[: case["protocol"]["candidate_limit"]]
            poses = _poses([c["T_object_tcp"] for c in candidates])
            case.update(
                count=len(poses),
                trial_id_prefix=path.stem,
                candidate_metadata=[
                    {k: v for k, v in c.items() if k != "T_object_tcp"}
                    for c in candidates
                ],
            )
            if len(poses) and case["protocol"]["closing_mode"] == "open_length":
                poses = _freeze_openings(validator, case, poses)
            case["poses"] = poses.tolist()
        completed = _completed_trials(case)
        if not frozen_candidates or len(completed) == len(poses):
            case["trials"] = [completed[rank] for rank in sorted(completed)]
        if not frozen_candidates:
            _save(path, case)
        pending = [rank for rank in range(1, len(poses) + 1) if rank not in completed]
        arena_count = min(len(pending), args.num_envs)
        if arena_count:
            if validator is not None and arena_count > 1:
                validator.close()
                validator = None
            if validator is None:
                frozen = case.get("initial")
                if frozen is not None:
                    # The recorded resting transform includes the configured rotation.
                    options["rotation_shift_deg"] = None
                validator = _make_validator(
                    options,
                    num_envs=arena_count,
                    pair_capacity=pair_capacity,
                    settle_on_init=frozen is None,
                )
                if frozen is not None:
                    validator.restore_placement(np.asarray(frozen))
                else:
                    case["initial"] = validator.initial.cpu().tolist()
                    _save(path, case)
            _record_solver_backend(case, validator, "validation")
            print(
                f"{label}: {len(pending)} pending grasps, {arena_count} arenas",
                flush=True,
            )
            _validate_ranks(
                validator,
                poses,
                pending,
                completed,
                arena_count,
                case,
                path,
                label if not args.headless else None,
            )
        elif not args.headless and not len(poses):
            print(f"No grasp candidates for {label}. Skipping playback.", flush=True)
        case["finished"] = len(completed) == len(poses) and all(
            r["status"] == "ok" for r in completed.values()
        )
        case["performance"] = {
            "validation_arenas": arena_count,
            "cost_time_ms": 1000 * (time.perf_counter() - clock),
            "cpu_delta_mb": (process.memory_info().rss - initial_rss) / 2**20,
            "gpu_delta_mb": (torch.cuda.memory_allocated(device) - initial_gpu) / 2**20,
            "peak_gpu_mb": (
                torch.cuda.max_memory_allocated(device) / 2**20
                if validator is not None
                else 0.0
            ),
        }
        _save(path, case)
        return case
    finally:
        if validator is not None:
            validator.close()


def _validate_ranks(
    validator, poses, pending, completed, arena_count, case, path, label
):
    """Reuse a case's arena replicas across batches and checkpoint real ranks."""
    import torch

    use_opening = case["protocol"]["closing_mode"] == "open_length"
    if use_opening and case["joint_names"] != list(validator.cfg.control_parts["eef"]):
        raise ValueError("Frozen grasp commands do not match the validation hand.")
    for start in range(0, len(pending), arena_count):
        if start:
            validator.restore_placement(validator.initial)
        batch = pending[start : start + arena_count]
        if label is not None:
            print(
                f"Viewing {label} (candidate {batch[0]})",
                flush=True,
            )
        indices = np.asarray(batch + [batch[-1]] * (arena_count - len(batch))) - 1
        if use_opening:
            commands = torch.tensor(
                [case["candidate_metadata"][i]["close_qpos"] for i in indices],
                dtype=torch.float32,
            )
            results = validator._validate_targets(poses[indices], commands)
        else:
            results = validator.validate(poses[indices])
        if label is not None:
            trial = results[0]
            if trial["status"] != "ok":
                outcome = trial.get("reason", trial["status"])
            elif trial["success"]:
                outcome = "success"
            else:
                outcome = f"failed during {trial['failure_stage']}"
            print(f"{label} candidate {batch[0]}: {outcome}", flush=True)
        for rank, result in zip(batch, results[: len(batch)], strict=True):
            completed[rank] = dict(result, rank=rank, trial_id=f"{path.stem}/{rank}")
        case["trials"] = [completed[rank] for rank in sorted(completed)]
        _save(path, case)


@dataclass
class _CaseRun:
    """Parent-owned inputs and observations retained until the last attempt."""

    index: int
    spec: dict
    method: str
    source: list[dict] | None
    args: argparse.Namespace
    case: dict
    can_retry: bool


def _case_runs(jobs, args, visual) -> Iterator[_CaseRun]:
    """Load external candidates only when a worker is ready for their case."""
    limit = _run_candidate_limit(args, visual)
    invocation_id = uuid4().hex
    for index, (spec, method, pose_file) in enumerate(jobs):
        source = None
        if pose_file is not None:
            with pose_file.open() as stream:
                lines = (line for line in stream if line.strip())
                source = [
                    json.loads(line) for line in islice(lines, min(limit, sys.maxsize))
                ]
        if visual is not None:
            print(
                f"Visual check {index + 1}/{len(jobs)}: {spec['gripper']} / {spec['category']} / {spec['object']}",
                flush=True,
            )
        case = dict(
            spec,
            algorithm=method,
            candidate_source="antipodal" if source is None else "external",
            count=0,
            trials=[],
        )
        case_args = copy(args)
        case_args.invocation_id = invocation_id
        case_args.retry = False
        yield _CaseRun(index, spec, method, source, case_args, case, visual is None)


def _run_individual(jobs, root, args, visual) -> Iterator[dict]:
    """Schedule independent cases and resume each interrupted case once."""
    worker_count = min(args.workers, len(jobs))
    runs = _case_runs(jobs, args, visual)
    # One persistent spawned executor per slot: a native solver crash can
    # break that executor without terminating any other in-flight simulations.
    pools: dict[int, ProcessPoolExecutor] = {}
    pending: dict[Future, tuple[int, _CaseRun]] = {}
    context = multiprocessing.get_context("spawn")

    def submit(slot: int, run: _CaseRun) -> None:
        if slot not in pools:
            pools[slot] = ProcessPoolExecutor(max_workers=1, mp_context=context)
        try:
            future = pools[slot].submit(
                _run_case, run.spec, run.method, run.source, root, args.output, run.args
            )
        except BrokenProcessPool as exc:
            # A process can also die while idle, before submit returns a future.
            future = Future()
            future.set_exception(exc)
        pending[future] = (slot, run)

    try:
        for slot in range(worker_count):
            submit(slot, next(runs))
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                slot, run = pending.pop(future)
                try:
                    run.case = future.result()
                except Exception as exc:
                    if isinstance(exc, BrokenProcessPool):
                        pools.pop(slot).shutdown()
                    run.case = dict(
                        run.case, finished=False, error=str(exc) or type(exc).__name__
                    )
                if not run.case["finished"]:
                    reason = run.case.get("error")
                    if not reason:
                        observed = sum(t["status"] == "ok" for t in run.case["trials"])
                        reason = f"missing observations for {run.case['count'] - observed}/{run.case['count']} ranks"
                    print(
                        f"{run.spec['gripper']} / {run.spec['object']}: {reason}",
                        flush=True,
                    )
                    if run.can_retry:
                        run.can_retry = False
                        run.args.retry = True
                        submit(slot, run)
                        continue
                if worker_count > 1:
                    run.case["_suite_index"] = run.index
                yield run.case
                next_run = next(runs, None)
                if next_run is not None:
                    submit(slot, next_run)
    finally:
        for pool in pools.values():
            pool.shutdown(wait=True, cancel_futures=True)


def main(argv: list[str] | None = None) -> None:
    """Dispatch single-case validation or a crossed object/hand benchmark."""
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    validate = sub.add_parser("validate")
    validate.add_argument("--case", type=Path, required=True)
    validate.add_argument("--poses", type=Path, required=True)
    run = sub.add_parser("run")
    inputs = run.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--suite", type=Path, help="Run a benchmark or visual-check YAML."
    )
    inputs.add_argument(
        "--dextrove-root",
        type=Path,
        help="Run the bundled grippers on every compatible object in a DexTrove subset download.",
    )
    run.add_argument(
        "--preflight-only",
        action="store_true",
        help="Write the DexTrove object inventory and exit before grasp trials.",
    )
    run.add_argument(
        "--closing-mode",
        choices=("open_length", "fixed"),
        default="open_length",
        help=(
            "Close on each generated contact width (default) or use the fixed hand "
            "command. External poses always use fixed commands."
        ),
    )
    run.add_argument(
        "--preload-ratio",
        type=float,
        help=(
            "Fraction of the measured open gap to subtract from generated contact "
            "widths in open_length mode (0 to 1, default 0.1)."
        ),
    )
    run.add_argument(
        "--close-wait-steps",
        type=int,
        help="Override the suite's dwell after the closing ramp and before lift.",
    )
    run.add_argument(
        "--candidate-limit",
        type=int,
        help=(
            f"Maximum ranked candidates tested per case (default {_RUN_CANDIDATES}, "
            "or 1 for visual checks). Applies to generated and supplied candidates. "
            "--num-envs controls the number tested simultaneously."
        ),
    )
    run.add_argument(
        "--workers",
        type=int,
        help=(
            f"Maximum concurrent case processes (default {_RUN_WORKERS} headless, 1 for playback). Each worker uses "
            "up to --num-envs arenas on the same GPU. Multiple workers require headless mode."
        ),
    )
    run.add_argument(
        "--physx-found-lost-pairs-capacity",
        type=int,
        metavar="N",
        help="Set the GPU broad-phase found/lost pair capacity per scene with --physics default (PhysX).",
    )
    for p in (run, validate):
        p.add_argument(
            "--physics",
            choices=("default", "newton"),
            default=_DEFAULT_PHYSICS,
            help="Use Newton with the DexUni solver by default. Pass --physics default to use PhysX.",
        )
        p.add_argument(
            "--num-envs",
            type=int,
            default=1 if p is validate else None,
            help=(
                f"Maximum simultaneous candidate arenas per pair (default {_RUN_CANDIDATES}, "
                "or 1 for visual checks)."
                if p is run
                else "Maximum simultaneous candidate arenas (default 1)."
            ),
        )
        p.add_argument(
            "--headless",
            action=argparse.BooleanOptionalAction,
            default=True if p is validate else None,
            help="Show the native window with --no-headless. Visual-check presets show it by default.",
        )
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.num_envs is not None and args.num_envs < 1:
        parser.error("--num-envs must be positive")
    if (
        args.command == "run"
        and args.candidate_limit is not None
        and args.candidate_limit < 1
    ):
        parser.error("--candidate-limit must be positive")
    if args.command == "run" and args.physx_found_lost_pairs_capacity is not None:
        if args.physics != "default":
            parser.error("--physx-found-lost-pairs-capacity requires --physics default")
        if not 1 <= args.physx_found_lost_pairs_capacity <= 2**32 - 1:
            parser.error(
                "--physx-found-lost-pairs-capacity must be between 1 and 4294967295"
            )
    if args.command == "run" and args.workers is not None and args.workers < 1:
        parser.error("--workers must be positive")
    if args.command == "run" and args.preflight_only and args.dextrove_root is None:
        parser.error("--preflight-only requires --dextrove-root")
    if (
        args.command == "run"
        and args.preload_ratio is not None
        and not 0 <= args.preload_ratio <= 1
    ):
        parser.error("--preload-ratio must be between 0 and 1")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.command == "validate":
        spec = yaml.load(args.case.read_text(), Loader=_SuiteLoader)
        if args.physics != "newton" and "dexuni" in spec:
            _dexuni_settings(spec["gripper"], spec["dexuni"])
        spec.setdefault("category", spec.pop("family", spec["object"]))
        spec.pop("object_holdout", None)
        if "root_from_contact_frame" in spec:
            parser.error("root_from_contact_frame is supplied by the gripper catalog")
        if spec.keys() & {"default_physics", "mimic_compliance"}:
            parser.error(
                "Remove the mimic settings from the case YAML. PhysX uses hard coupling automatically."
            )
        poses = [
            json.loads(line)
            for line in args.poses.read_text().splitlines()
            if line.strip()
        ]
        case = _run_case(
            dict(seed=0, placement="default") | spec,
            "external",
            poses,
            args.case.parent,
            args.output,
            args,
        )
        print(args.output / (case["trial_id_prefix"] + ".json"))
        if not case["finished"]:
            raise SystemExit("Incomplete observations; retry using --resume")
        return
    suite, root, visual = _load_suite(
        args.suite or Path(__file__).with_name("suite.yaml")
    )
    if args.num_envs is None:
        args.num_envs = 1 if visual is not None else _RUN_CANDIDATES
    if args.headless is None:
        args.headless = visual is None
    if args.workers is None:
        args.workers = _RUN_WORKERS if args.headless else 1
    if args.workers > 1 and not args.headless:
        parser.error(
            "Multiple workers require --headless. Use --workers 1 for playback."
        )
    if visual is not None and args.num_envs != 1:
        parser.error("A visual check runs in a single arena; use --num-envs 1")
    if visual is not None and args.candidate_limit not in (None, 1):
        parser.error("A visual check tests one candidate; use --candidate-limit 1")
    args.candidate_limit = _run_candidate_limit(args, visual)
    if args.close_wait_steps is not None:
        suite["close_wait_steps"] = args.close_wait_steps
    close_wait_steps = _close_wait_steps(suite)
    enable_disturbance = _enable_disturbance(suite)
    collision_threshold = suite.get("collision_threshold", 0.0)
    min_height = suite.get("min_rest_height_m", 0.0)
    if (
        type(min_height) not in (int, float)
        or not math.isfinite(min_height)
        or min_height < 0
    ):
        raise ValueError("min_rest_height_m must be finite and nonnegative")
    if type(collision_threshold) not in (int, float) or not math.isfinite(
        collision_threshold
    ):
        raise ValueError("collision_threshold must be a finite number in metres")
    seeds = suite.get("seeds", [0])
    algorithms = suite.get("algorithms", {"antipodal": None})
    dextrove = None
    if args.dextrove_root is not None:
        from ._dextrove import dextrove_objects

        dataset_root = args.dextrove_root.expanduser().resolve()
        print(
            f"Checking DexTrove assets in {dataset_root} ({args.physics})", flush=True
        )
        objects, records = dextrove_objects(
            dataset_root,
            physics=args.physics,
            rigid=suite["dextrove_rigid"],
            output=args.output,
        )
        inventory_path = args.output / "dextrove_inventory.json"
        gripper_count = len(suite["grippers"])
        planned = len(objects) * gripper_count * len(seeds) * len(algorithms)
        dextrove = dict(
            dataset_root=str(dataset_root),
            physics=args.physics,
            discovered=len(records),
            eligible=len(objects),
            excluded=len(records) - len(objects),
            grippers=gripper_count,
            planned_cases=planned,
            inventory=inventory_path.name,
        )
        _save(inventory_path, dict(dextrove, objects=records))
        print(
            f"{len(objects)}/{len(records)} objects eligible, {dextrove['excluded']} excluded. "
            f"{planned} planned cases. Inventory: {inventory_path}",
            flush=True,
        )
        if not objects:
            raise SystemExit("No compatible DexTrove objects were found")
        if args.preflight_only:
            return
    else:
        objects = suite_objects(
            suite,
            root,
            physics=args.physics,
            representatives=visual["objects"] if visual is not None else None,
        )
    gripper_root = suite.get("gripper_root")
    grippers = _suite_grippers(
        suite["grippers"],
        gripper_root=(
            _suite_asset_root(gripper_root, root) if gripper_root is not None else None
        ),
    )
    hand_settings = {}
    if args.physics == "newton":
        for name, options in grippers.items():
            effective = _dexuni_settings(name, options.get("dexuni", {}))
            if effective:
                hand_settings[name] = effective
    methods = list(algorithms)
    jobs = []
    started = time.perf_counter()
    for entries in (
        [(o["category"], o["id"]) for o in objects],
        seeds,
        methods,
    ):
        if not entries or len(set(entries)) != len(entries):
            raise ValueError("Suite axes must be nonempty and unique")
    if visual is not None:
        seeds, methods = seeds[:1], methods[:1]
    for obj, hand, seed, method in product(objects, grippers, seeds, methods):
        placements = list(obj.get("placements", {"default": {}}).items())
        if not placements:
            raise ValueError(f"At least one placement is required for {obj['id']}")
        if visual is not None:
            placements = placements[:1]
        for placement, overrides in placements:
            spec = dict(
                object=obj["id"],
                category=obj["category"],
                gripper=hand,
                seed=seed,
                placement=placement,
                enable_disturbance=enable_disturbance,
                rigid=obj["rigid"] | overrides,
                **grippers[hand],
            )
            if close_wait_steps:
                spec["close_wait_steps"] = close_wait_steps
            if visual is not None:
                spec["visual_check"] = {"sample_count": visual["sample_count"]}
            if "rotation_shift_deg" in obj:
                spec["rotation_shift_deg"] = obj["rotation_shift_deg"]
            spec["approach_direction"] = obj.get("approach_direction", [0, 0, -1])
            table = algorithms[method]
            source = None
            if table is not None:
                filename = table.format(
                    object=obj["id"],
                    category=obj["category"],
                    gripper=hand,
                    seed=seed,
                    placement=placement,
                )
                source = root / filename
            else:
                if collision_threshold != 0.0:
                    spec["collision_threshold"] = float(collision_threshold)
                if min_height:
                    spec["min_rest_height_m"] = float(min_height)
            jobs.append((spec, method, source))
    inventory = [None] * len(jobs)
    cases = _export_trials(
        args.output, _run_individual(jobs, root, args, visual), inventory
    )
    generated = any(algorithms[method] is None for method in methods)
    protocol = _trial_protocol(
        args.physics,
        close_wait_steps,
        enable_disturbance,
        visual,
        pair_capacity=args.physx_found_lost_pairs_capacity,
        arena_limit=args.num_envs,
        candidate_limit=args.candidate_limit,
        generate_candidates=generated,
        closing=_closing_settings(args, generated),
        dexuni={"gripper_overrides": hand_settings},
    )
    if min_height and generated:
        protocol["min_rest_height_m"] = min_height
    if visual is not None:
        report = _visual_report(cases, protocol)
        report["workers"] = min(args.workers, len(jobs))
        report["wall_s"] = time.perf_counter() - started
        _save(args.output / "report.json", report)
        _write_visual_report(args.output, report)
        print(args.output / "report.md")
        if not report["complete"]:
            raise SystemExit("Incomplete visual checks; retry using --resume")
        return
    report = summarize(cases)
    report["workers"] = min(args.workers, len(jobs))
    report["protocol"] = protocol
    if dextrove is not None:
        report["dextrove"] = dextrove
    elapsed = time.perf_counter() - started
    report["wall_s"] = elapsed
    report["case_inventory"] = inventory
    report["attempts"] = sum(case["attempts"] for case in inventory)
    _save(args.output / "report.json", report)
    _write_report(args.output, report)
    print(args.output / "report.json")
    if not report["complete"]:
        raise SystemExit("Incomplete observations; retry using --resume")
