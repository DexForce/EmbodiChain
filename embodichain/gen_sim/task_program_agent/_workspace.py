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

"""Isolated Task Program job staging, blind-test masking, and submission auditing."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import difflib
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from typing import Any

import yaml

from embodichain.utils._yaml import safe_load_yaml
from embodichain.utils.config_paths import resolve_component_path, resolve_config_path

__all__: list[str] = []

HARNESS_REPO_RELPATH = "embodichain/gen_sim/task_program_agent"
VALID_RENDERERS = frozenset({"auto", "no-render", "hybrid", "fast-rt", "rt"})
_NATIVE_RENDERERS = frozenset({"hybrid", "fast-rt", "rt"})
_GLB_SUFFIXES = (".glb", ".gltf")
_ZUP_GLB_SUFFIXES = ("-zup.glb", "-zup.gltf")

_IMMUTABLE_INTEGRATION_KEYS = (
    "integration_id",
    "program_id",
    "requires",
    "effect_monitors",
)
_IMMUTABLE_SCENE_ENTITY_KEYS = (
    "entity_id",
    "simulation_uid",
    "dynamics",
    "semantic_type",
    "articulation_id",
    "native_link_name",
    "locked_qpos",
    "collision_role",
    "grasp_link",
)
_IMMUTABLE_AFFORDANCE_KEYS = ("entity_id", "kind", "native_name")
_IMMUTABLE_RUNTIME_SERVICE_KEYS = ("settle_presets", "control_part_evidence")
_LIMITS = ("velocity_limit", "acceleration_limit")
_IMMUTABLE_POLICY_KEYS = (
    "policy_id",
    "preset_id",
    "requires",
    "effect_assurance",
    "strict_contracts",
)


@dataclass(frozen=True)
class StagedJob:
    """Resolved paths and metadata for one isolated debugging workspace."""

    output_dir: Path
    work_dir: Path
    host_meta_dir: Path
    manifest_path: Path
    selector_source: Path
    physics: str
    masked_paths: tuple[str, ...]
    has_evaluation: bool
    dev_seed: int = 0
    dev_verify_seeds: tuple[int, ...] = ()
    renderer: str = "no-render"
    renderer_reason: str = "headless_no_glb_collision"
    program_segment_count: int = 0


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of a file.

    Args:
        path: File whose contents are read in binary mode.

    Returns:
        Lowercase hexadecimal digest of the file contents.
    """
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


_POSE_ORIENTATION_KEYS = frozenset({"quaternion_xyzw", "rotation_matrix", "euler_xyz"})


def _merge_mapping(
    base: dict[str, Any], overrides: Mapping[str, Any]
) -> dict[str, Any]:
    """Recursively merge dict overrides into a deep-copied mapping (lists replace whole)."""
    merged = deepcopy(base)
    override_ori = _POSE_ORIENTATION_KEYS.intersection(overrides.keys())
    if override_ori:
        for ori_key in _POSE_ORIENTATION_KEYS - override_ori:
            merged.pop(ori_key, None)
    for key, value in overrides.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), dict):
            merged[key] = _merge_mapping(merged[key], value)
        else:
            merged[key] = deepcopy(value)
    return merged


def _load_component(
    ref: object, *, key: str, base_dir: Path
) -> tuple[Path | None, dict[str, Any], dict[str, Any] | None]:
    """Load the same named, file-backed or inline declaration that Gym selects."""
    if isinstance(ref, Mapping) and "inline" in ref:
        if (
            key not in {"program", "integration", "execution_policy"}
            or set(ref) != {"inline"}
            or not isinstance(ref["inline"], dict)
        ):
            raise ValueError(f"Invalid inline {key} selection")
        return None, deepcopy(ref["inline"]), None
    value = ref.get("component") if isinstance(ref, Mapping) else ref
    overrides = ref.get("overrides") if isinstance(ref, Mapping) else None
    if not isinstance(value, str) or (
        overrides is not None and not isinstance(overrides, Mapping)
    ):
        raise ValueError(f"Invalid {key} component or overrides")
    category = {
        "embodiment": "embodiments",
        "execution_policy": "execution_policies",
    }.get(key)
    if category:
        path = resolve_component_path(value, category=category, base_dir=base_dir)
    else:
        path = resolve_config_path(value, base_dir=base_dir)
    path = path.resolve(strict=True)
    data = safe_load_yaml(path.read_bytes())
    if not isinstance(data, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return path, data, deepcopy(dict(overrides)) if overrides is not None else None


def _select_environment(ref: object) -> object:
    """Freeze Gym's default variant when staging without a physics selector."""
    if not isinstance(ref, Mapping) or not ref.keys() & {
        "variants",
        "default",
        "newton",
    }:
        return ref
    if "variants" in ref and set(ref) != {"variants"}:
        raise ValueError("environment.variants cannot be combined with other keys")
    variants = ref.get("variants", ref)
    if not isinstance(variants, Mapping) or set(variants) - {"default", "newton"}:
        raise ValueError("Expected only default/newton environment variants")
    if "default" not in variants:
        raise ValueError("environment does not define backend 'default'")
    selected = variants["default"]
    if isinstance(selected, Mapping):
        if set(selected) != {"component"}:
            raise ValueError("environment.default must select exactly one component")
        selected = selected["component"]
    return {"component": selected}


def _hardlink_tree(src: Path, dst: Path) -> None:
    """Merge assets without changing what a component-relative path resolves to."""
    dst.mkdir(parents=True, exist_ok=True)
    for source in src.iterdir():
        target = dst / source.name
        # Never descend through a link installed by another asset root.
        if target.is_symlink():
            if source.is_symlink() and os.readlink(source) == os.readlink(target):
                continue
        elif source.is_symlink():
            if not target.exists():
                target.symlink_to(os.readlink(source))
                continue
        elif source.is_dir():
            if not target.exists() or target.is_dir():
                _hardlink_tree(source, target)
                continue
        elif not target.exists():
            try:
                os.link(source, target)
            except OSError as err:
                if err.errno not in (errno.EXDEV, errno.EPERM, errno.EACCES):
                    raise
                shutil.copy2(source, target)
            continue
        elif target.is_file() and (
            source.samefile(target) or sha256_file(source) == sha256_file(target)
        ):
            continue
        raise ValueError(f"Conflicting asset paths: {source} and {target}")


def _localize_relative_resources(
    data: Any,
    *,
    owner_dir: Path,
    resources_dir: Path,
    copied: dict[Path, str],
    preserve_assets_roots: tuple[Path, ...] = (),
) -> Any:
    """Copy local relative resource files (e.g. ``./cable.usda``) into ``frozen/resources``.

    Directory-scoped ``./assets/...`` references whose owner has a sibling ``assets/``
    directory are kept intact so URDF/MTL/USD sibling mesh & texture paths continue to
    resolve natively against the read-only staged ``assets/`` tree.
    """
    if isinstance(data, dict):
        return {
            key: _localize_relative_resources(
                val,
                owner_dir=owner_dir,
                resources_dir=resources_dir,
                copied=copied,
                preserve_assets_roots=preserve_assets_roots,
            )
            for key, val in data.items()
        }
    if isinstance(data, list):
        return [
            _localize_relative_resources(
                item,
                owner_dir=owner_dir,
                resources_dir=resources_dir,
                copied=copied,
                preserve_assets_roots=preserve_assets_roots,
            )
            for item in data
        ]
    if isinstance(data, str) and (data.startswith("./") or data.startswith("../")):
        candidate = (owner_dir / data).resolve()
        if candidate.is_file():
            if data.startswith("./assets/") and preserve_assets_roots:
                if any(
                    candidate.is_relative_to(root) for root in preserve_assets_roots
                ):
                    return data
            if candidate not in copied:
                resources_dir.mkdir(parents=True, exist_ok=True)
                stem = f"{len(copied):02d}_{candidate.name}"
                shutil.copy2(candidate, resources_dir / stem)
                # Gym treats bare paths as dataset keys, not component-local files.
                copied[candidate] = f"./resources/{stem}"
            return copied[candidate]
    return data


def _apply_fault_edits(
    editable_docs: dict[str, dict[str, Any]],
    fault_edits: list[dict[str, Any]],
) -> None:
    """Apply controlled blind-test JSON-pointer-like edits to staged editable YAML."""
    for edit in fault_edits:
        target = edit["file"]
        if target not in editable_docs:
            raise ValueError(
                f"Fault edit target must be one of {sorted(editable_docs)}: {target!r}"
            )
        pointer = edit["path"]
        if not isinstance(pointer, str) or not pointer.startswith("/"):
            raise ValueError(f"Fault edit path must start with '/': {pointer!r}")
        tokens = [
            t.replace("~1", "/").replace("~0", "~")
            for t in pointer.lstrip("/").split("/")
        ]
        cursor: Any = editable_docs[target]
        for token in tokens[:-1]:
            if isinstance(cursor, list):
                cursor = cursor[int(token)]
            elif isinstance(cursor, dict):
                cursor = cursor[token]
            else:
                raise ValueError(f"Cannot traverse {token!r} at {pointer!r}")
        last = tokens[-1]
        if isinstance(cursor, list):
            cursor[int(last)] = deepcopy(edit["value"])
        elif isinstance(cursor, dict):
            cursor[last] = deepcopy(edit["value"])
        else:
            raise ValueError(f"Cannot assign {last!r} at {pointer!r}")


def _write_yaml(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(dict(data), sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )


def _detect_physics(selector_cfg: Mapping[str, Any], env_cfg: Mapping[str, Any]) -> str:
    physics = selector_cfg.get("physics") or env_cfg.get("physics") or "default"
    return str(physics)


def _count_program_segments(node: Any) -> int:
    """Recursively count canonical (``kind: segment``) and shorthand (``segment: <name>``) segments."""
    if isinstance(node, Mapping):
        is_seg = str(node.get("kind") or "").strip() == "segment" or isinstance(
            node.get("segment"), str
        )
        total = 1 if is_seg else 0
        for value in node.values():
            total += _count_program_segments(value)
        return total
    if isinstance(node, list):
        return sum(_count_program_segments(item) for item in node)
    return 0


def count_deployment_segments(selector: Path) -> int:
    """Return the static segment count declared by a Task Program deployment.

    Args:
        selector: Runnable deployment that references the program.

    Returns:
        Declared segment count for budgeting development checks.
    """
    selector_path = selector.resolve(strict=True)
    raw = safe_load_yaml(selector_path.read_bytes()) or {}
    tp = raw.get("task_program")
    if not isinstance(tp, Mapping) or "program" not in tp:
        return 0
    _, prog_doc, _ = _load_component(
        tp["program"], key="program", base_dir=selector_path.parent
    )
    return _count_program_segments(prog_doc)


def _extract_declared_renderer(
    selector_cfg: Mapping[str, Any], env_cfg: Mapping[str, Any]
) -> str | None:
    """Return an explicit ``render_cfg.renderer`` from selector/overrides or environment."""
    candidates: list[Any] = []
    env_ref = selector_cfg.get("environment")
    if isinstance(env_ref, Mapping):
        overrides = env_ref.get("overrides")
        if isinstance(overrides, Mapping):
            candidates.append(overrides.get("render_cfg"))
    candidates.append(selector_cfg.get("render_cfg"))
    candidates.append(env_cfg.get("render_cfg"))
    for render_cfg in candidates:
        if isinstance(render_cfg, Mapping):
            value = render_cfg.get("renderer")
            if isinstance(value, str) and value.strip():
                return value.strip().lower()
    return None


def _collect_collision_glbs(env_cfg: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """Collect collision-bearing ``Mesh`` ``.glb/.gltf`` paths split into ``(standard, zup)``.

    Visual-only meshes listed under ``visuals:`` do not define collision geometry
    and are intentionally excluded (e.g., primitive collision with Y-up GLB visuals).
    """
    standard: list[str] = []
    zup: list[str] = []
    sim = env_cfg.get("simulation")
    if not isinstance(sim, Mapping):
        return standard, zup

    def _inspect_shape(shape: Any) -> None:
        if not isinstance(shape, Mapping):
            return
        shape_type = str(shape.get("shape_type") or "").strip().lower()
        fpath = shape.get("fpath")
        if shape_type == "mesh" and isinstance(fpath, str):
            low = fpath.strip().lower()
            if low.endswith(_ZUP_GLB_SUFFIXES):
                zup.append(fpath)
            elif low.endswith(_GLB_SUFFIXES):
                standard.append(fpath)
        parts = shape.get("parts")
        if isinstance(parts, list):
            for part in parts:
                if isinstance(part, Mapping):
                    _inspect_shape(part.get("shape"))

    def _inspect_container(container: Any) -> None:
        if not isinstance(container, Mapping):
            return
        for key in ("background", "rigid_object", "rigid_object_group"):
            entries = container.get(key)
            if not isinstance(entries, list):
                continue
            for entry in entries:
                if not isinstance(entry, Mapping):
                    continue
                _inspect_shape(entry.get("shape"))
                cfgs = entry.get("rigid_objects")
                if isinstance(cfgs, Mapping):
                    for sub in cfgs.values():
                        if isinstance(sub, Mapping):
                            _inspect_shape(sub.get("shape"))

    _inspect_container(sim)
    _inspect_container(env_cfg)
    return standard, zup


def resolve_sim_renderer(
    selector_cfg: Mapping[str, Any],
    env_cfg: Mapping[str, Any],
    *,
    override: str | None = "auto",
    disable_sensor: bool = True,
) -> tuple[str, str, dict[str, Any]]:
    """Resolve a DexSim renderer that preserves ``.glb`` collision axis conventions.

    DexSim routes ``.glb`` meshes through Assimp (no Y-up -> Z-up rotation) under
    ``no-render``, and through its native Vulkan glTF importer (unconditional
    ``R_x(+90 deg)`` Y-up -> Z-up rotation) under ``hybrid`` / ``fast-rt`` / ``rt``.

    Args:
        selector_cfg: Deployment mapping containing the component selections.
        env_cfg: Resolved environment or standalone scene configuration.
        override: Explicit renderer or auto for collision-aware selection.
        disable_sensor: Whether to disable simulation sensors.

    Returns:
        Renderer name, reason for selection and collision mesh audit.
    """
    req = "auto" if override is None else str(override).strip().lower()
    if req not in VALID_RENDERERS:
        raise ValueError(
            f"Unsupported renderer {override!r}; expected one of {sorted(VALID_RENDERERS)}"
        )

    effective_env = dict(env_cfg)
    env_ref = selector_cfg.get("environment")
    if isinstance(env_ref, Mapping) and isinstance(env_ref.get("overrides"), Mapping):
        effective_env = _merge_mapping(effective_env, env_ref["overrides"])

    standard_glbs, zup_glbs = _collect_collision_glbs(effective_env)
    if selector_cfg is not effective_env:
        sel_std, sel_zup = _collect_collision_glbs(selector_cfg)
        standard_glbs.extend(p for p in sel_std if p not in standard_glbs)
        zup_glbs.extend(p for p in sel_zup if p not in zup_glbs)
    declared = _extract_declared_renderer(selector_cfg, effective_env)
    details: dict[str, Any] = {
        "standard_collision_glbs": standard_glbs,
        "zup_collision_glbs": zup_glbs,
        "declared_renderer": declared,
    }

    if standard_glbs and zup_glbs and declared != "no-render":
        raise ValueError(
            "Environment mixes standard Y-up .glb and pre-baked *-zup.glb collision "
            f"meshes (standard={standard_glbs[:2]}, zup={zup_glbs[:2]}); DexSim cannot "
            "load both upright under a single renderer."
        )

    if req != "auto":
        if req == "no-render" and standard_glbs and declared != "no-render":
            raise ValueError(
                "Renderer 'no-render' is incompatible with standard Y-up .glb collision "
                f"meshes ({standard_glbs[:2]}): DexSim's no-render path skips glTF "
                "Y-up->Z-up conversion. Use --renderer hybrid or --renderer auto."
            )
        if req in _NATIVE_RENDERERS and (zup_glbs or declared == "no-render"):
            raise ValueError(
                f"Renderer {req!r} is incompatible with pre-baked Z-up .glb / "
                "no-render-declared collision meshes: DexSim's native glTF importer "
                "rotates .glb by R_x(+90 deg). Use --renderer no-render or --renderer auto."
            )
        return req, "cli_override", details

    if declared == "no-render":
        return "no-render", "env_declared_no_render", details
    if zup_glbs:
        return "no-render", "prebaked_zup_glb_collision", details
    if standard_glbs:
        return "hybrid", "standard_yup_glb_collision", details
    if not disable_sensor:
        if declared in _NATIVE_RENDERERS:
            return declared, "sensor_enabled_declared_renderer", details
        return "hybrid", "sensor_enabled_default", details
    return "no-render", "headless_no_glb_collision", details


def _extract_program_segments(node: Any) -> list[dict[str, Any]]:
    """Extract ordered compact segment summaries from a Task Program YAML tree."""
    out: list[dict[str, Any]] = []

    def _walk(item: Any) -> None:
        if isinstance(item, Mapping):
            is_canon = str(item.get("kind") or "").strip() == "segment"
            shorthand = item.get("segment")
            if is_canon or isinstance(shorthand, str):
                name = str(
                    item.get("name")
                    or (shorthand if isinstance(shorthand, str) else "")
                )
                calls: list[str] = []

                def _collect_calls(sub: Any) -> None:
                    if isinstance(sub, list):
                        for child in sub:
                            _collect_calls(child)
                        return
                    if not isinstance(sub, Mapping):
                        return
                    kind = str(sub.get("kind") or "").strip()
                    if kind == "invoke" and isinstance(sub.get("call"), Mapping):
                        call_obj = sub["call"]
                        cname = (
                            call_obj.get("call_id")
                            or call_obj.get("semantic_id")
                            or call_obj.get("kind")
                            or call_obj.get("action")
                        )
                        if isinstance(cname, str):
                            calls.append(cname)
                        return
                    if kind in ("sequence", "parallel"):
                        for k in ("items", "steps", "body", "calls"):
                            if k in sub:
                                _collect_calls(sub[k])
                        branches = sub.get("branches")
                        if isinstance(branches, Mapping):
                            for br in branches.values():
                                _collect_calls(br)
                        elif isinstance(branches, list):
                            _collect_calls(branches)
                        return
                    cname = (
                        sub.get("call_id")
                        or sub.get("call")
                        or sub.get("semantic_id")
                        or sub.get("kind")
                        or sub.get("action")
                    )
                    if isinstance(cname, str):
                        calls.append(cname)

                for body_key in ("calls", "steps", "body", "items"):
                    if body_key in item:
                        _collect_calls(item[body_key])
                validators = [
                    str(v.get("kind") or v.get("type") or "")
                    for v in (item.get("validators") or ())
                    if isinstance(v, Mapping)
                ]
                post_policies = [
                    str(p.get("kind") or p.get("type") or "")
                    for p in (item.get("post_policies") or ())
                    if isinstance(p, Mapping)
                ]
                out.append(
                    {
                        "index": len(out),
                        "name": name or f"segment_{len(out)}",
                        "calls": calls,
                        "validators": [v for v in validators if v],
                        "post_policies": [p for p in post_policies if p],
                    }
                )
                return
            for value in item.values():
                _walk(value)
        elif isinstance(item, list):
            for child in item:
                _walk(child)

    _walk(node)
    return out


def _build_static_preflight(
    *,
    task_id: str,
    physics: str,
    renderer: str,
    renderer_reason: str,
    has_evaluation: bool,
    program_doc: Mapping[str, Any],
    editable_docs: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Build a compact zero-sim static contract summary without leaking host paths."""
    integration = editable_docs.get("integration.yaml") or {}
    policy = editable_docs.get("execution_policy.yaml") or {}
    scene_binding = integration.get("scene_binding") or {}
    entities: dict[str, list[dict[str, Any]]] = {}
    if isinstance(scene_binding, Mapping):
        for group in (
            "rigid_objects",
            "rigidized_articulations",
            "articulations",
            "links",
            "cables",
        ):
            raw_list = scene_binding.get(group)
            if not isinstance(raw_list, list) or not raw_list:
                continue
            rows: list[dict[str, Any]] = []
            for ent in raw_list:
                if not isinstance(ent, Mapping):
                    continue
                row: dict[str, Any] = {
                    "entity_id": ent.get("entity_id"),
                    "simulation_uid": ent.get("simulation_uid"),
                }
                if ent.get("aliases"):
                    row["aliases"] = list(ent["aliases"])
                if ent.get("native_link_name"):
                    row["native_link_name"] = ent.get("native_link_name")
                if ent.get("articulation_id"):
                    row["articulation_id"] = ent.get("articulation_id")
                affs = [
                    {
                        "entity_id": a.get("entity_id"),
                        "kind": a.get("kind"),
                        "native_name": a.get("native_name"),
                    }
                    for a in (ent.get("affordances") or ())
                    if isinstance(a, Mapping)
                ]
                if affs:
                    row["affordances"] = affs
                rows.append(row)
            if rows:
                entities[group] = rows

    motion = policy.get("motion") if isinstance(policy.get("motion"), Mapping) else {}
    limits = {k: motion[k] for k in _LIMITS if motion.get(k) is not None}
    profile = (
        integration.get("profile")
        if isinstance(integration.get("profile"), Mapping)
        else {}
    )
    runtime_services = (
        integration.get("runtime_services")
        if isinstance(integration.get("runtime_services"), Mapping)
        else {}
    )
    segments = _extract_program_segments(program_doc)
    return {
        "schema": "task-program-static-preflight/v1",
        "task_id": task_id,
        "physics": physics,
        "renderer": renderer,
        "renderer_reason": renderer_reason,
        "has_evaluation": has_evaluation,
        "program_segment_count": len(segments),
        "segments": segments,
        "scene_entities": entities,
        "motion_caps": limits,
        "policy_keys": sorted(str(k) for k in policy.keys()),
        "integration_profile_keys": sorted(str(k) for k in profile.keys()),
        "runtime_service_keys": sorted(str(k) for k in runtime_services.keys()),
        "effect_assurance": policy.get("effect_assurance"),
    }


def attach_preflight_diagnosis(
    job: StagedJob,
    diag_report: Mapping[str, Any],
    summary_text: str,
    *,
    max_brief_chars: int = 4500,
) -> Path:
    """Persist baseline dev-seed preflight diagnosis inside ``/job/frozen`` and lock its hash.

    Args:
        job: Staged deployment and workspace paths.
        diag_report: Full public baseline diagnosis.
        summary_text: Compact text to append to the task brief.
        max_brief_chars: Character limit for the embedded digest.

    Returns:
        Path to the frozen diagnosis JSON file.
    """
    diag_path = job.work_dir / "frozen" / "preflight_diagnosis.json"
    diag_path.write_text(
        json.dumps(dict(diag_report), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    brief_path = job.work_dir / "TASK_BRIEF.md"
    snippet = summary_text.strip()
    if len(snippet) > max_brief_chars:
        snippet = (
            snippet[:max_brief_chars].rstrip()
            + "\n... (truncated; read full JSON at /job/frozen/preflight_diagnosis.json)"
        )
    section = (
        f"\n## Baseline Preflight Diagnosis (dev_seed={job.dev_seed})\n\n"
        "The host already ran one warm read-only physical diagnosis on the baseline "
        "configuration before this session started (and cached passing prefix checkpoints "
        "in the warm simulator). Read this digest and `/job/frozen/preflight_diagnosis.json` "
        "directly instead of repeating an unchanged baseline `--diagnose` call.\n\n"
        f"```json\n{snippet}\n```\n"
    )
    brief_path.write_text(
        brief_path.read_text(encoding="utf-8") + section, encoding="utf-8"
    )
    manifest = json.loads(job.manifest_path.read_text(encoding="utf-8"))
    frozen_hashes = dict(manifest.get("frozen_hashes") or {})
    frozen_hashes["TASK_BRIEF.md"] = sha256_file(brief_path)
    frozen_hashes["frozen/preflight_diagnosis.json"] = sha256_file(diag_path)
    manifest["frozen_hashes"] = frozen_hashes
    job.manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return diag_path


def _brief_text(
    *,
    task_id: str,
    physics: str,
    renderer: str,
    renderer_reason: str,
    dev_seed: int,
    dev_verify_seeds: tuple[int, ...],
    policy: Mapping[str, Any],
    has_evaluation: bool,
) -> str:
    motion = policy.get("motion") or {}
    limits = {key: motion[key] for key in _LIMITS if motion.get(key) is not None}
    dev_gate_seeds = (dev_seed, *dev_verify_seeds)
    if dev_verify_seeds:
        seed_lines = (
            f"- Primary development seed (fast iteration via `sim_python(args=[])`): `{dev_seed}`\n"
            f"- Development verification seeds (robustness gate): `{list(dev_gate_seeds)}`\n"
            '- **Built-in physical diagnosis (prefer before writing probes)**: run `sim_python(args=["--diagnose"])` '
            '(or `["--diagnose", "--seed", "<seed>"]`, or `["--diagnose", "--all-dev-seeds"]` / '
            '`["--diagnose", "--seeds", "<s1,s2,...>"]` to aggregate cross-seed per-segment failure rates) to get '
            "structured first-failure layer, grasp cone/cache coverage, joint jumps, object displacements/disturbances, "
            "and final acceptance margins in one call.\n"
            "- **Fast late-segment checkpoint resume (inner-loop only)**: after a full run or `--diagnose` fails "
            'on segment `k >= 1`, run `sim_python(args=["--resume-from-segment", "auto"])` (or `"<k>"`) to test '
            "YAML fixes directly from the cached passing prefix state. Resumed runs NEVER qualify submission.\n"
            '- **Required before concluding**: run `sim_python(args=["--verify-dev-seeds"])` and '
            "confirm ALL development verification seeds pass cleanly from segment 0 on your final YAML. "
            "You may also debug a single allowed development seed via "
            '`sim_python(args=["--stock-seed", "<seed>"])`.\n'
            "- Use only the listed development seeds. Held-out confirmation evaluation is host-only.\n"
        )
    else:
        seed_lines = (
            f"- Development seed (used by `sim_python(args=[])`): `{dev_seed}`\n"
            '- **Built-in physical diagnosis**: run `sim_python(args=["--diagnose"])` first for one-pass '
            'structured failure triage; use `sim_python(args=["--resume-from-segment", "auto"])` for fast '
            "late-segment iteration before running full `sim_python(args=[])`.\n"
            "- Use only the development seed. Independent evaluation is host-only.\n"
        )
    return (
        f"# Task Program Debug Workspace\n\n"
        f"- Task ID: `{task_id}`\n"
        f"- Physics backend: `{physics}`\n"
        f"- Renderer (use `--renderer {renderer}` in custom probes): `{renderer}` (`{renderer_reason}`)\n"
        f"- Selector: `/job/task.yaml`\n"
        f"{seed_lines}"
        f"- Positive motion caps (never increase, remove or clear): {limits}\n"
        f"- Preserve policy fields: {', '.join(_IMMUTABLE_POLICY_KEYS)}.\n"
        f"- Preserve integration fields: {', '.join(_IMMUTABLE_INTEGRATION_KEYS)}, "
        f"profile.effect_monitors, scene identities and runtime services: {', '.join(_IMMUTABLE_RUNTIME_SERVICE_KEYS)}.\n"
        "- Prepared grasp labels are read-only. Only the two editable YAML files transfer.\n"
        f"- Frozen `evaluation.yaml` present: `{has_evaluation}`\n\n"
        f"## Workspace layout\n\n"
        f"- `/job/editable/integration.yaml` — editable motion, grasp, transport, and runtime-service parameters\n"
        f"- `/job/editable/execution_policy.yaml` — editable motion/planning/recovery tuning (preserve `effect_assurance`)\n"
        f"- `/job/frozen/` and `/job/task.yaml` — immutable scene, robot, program, and acceptance contract\n"
        f"- `/job/frozen/preflight_contract.json` — precomputed static contract summary (segments, entity bindings, motion caps); do NOT waste a `sim_python` call running `inspect_deployment.py`\n"
        f"- `/job/frozen/preflight_diagnosis.json` — when present, precomputed baseline `dev_seed` diagnosis, scene geometry bounds/limits, and failing-segment trace\n"
        f"- `/job/scratch/` — writable directory for diagnostic scripts and notes\n"
        f"- `/src/` — read-only EmbodiChain repository source (extensions live under `/src/extensions/src/embodichain/extensions/`)\n"
        f"- `/runs/` — read-only logs and trajectory outputs produced by `sim_python`\n"
    )


def stage_workspace(
    selector: Path,
    output_dir: Path,
    *,
    repo_root: Path,
    skill_dir: Path,
    dev_seed: int = 0,
    dev_verify_seeds: tuple[int, ...] = (),
    confirm_seeds: tuple[int, ...] = (1, 2),
    blind_mask: bool = False,
    fault_spec: Mapping[str, Any] | None = None,
    renderer: str = "auto",
    disable_sensor: bool = True,
) -> StagedJob:
    """Resolve a Task Program deployment and stage an isolated ``/job`` workspace.

    Args:
        selector: Runnable deployment file with a Task Program selection.
        output_dir: New or empty directory for the job and host-side evidence.
        repo_root: Checkout supplying the sandbox's read-only source tree.
        skill_dir: Debugging skill directory to copy into the job.
        dev_seed: Primary seed available to the agent.
        dev_verify_seeds: Additional public seeds for development verification.
        confirm_seeds: Private seeds reserved for independent evaluation.
        blind_mask: Hide the original deployment and component files in the sandbox.
        fault_spec: Optional controlled edits to the initial motion configuration.
        renderer: Requested render mode or ``auto`` for mesh-aware selection.
        disable_sensor: Whether to select the renderer for sensor-free execution.

    Returns:
        Staged paths, resolved physics and rendering settings, masks and seed sets.
    """
    if dev_seed in dev_verify_seeds or len(set(dev_verify_seeds)) != len(
        dev_verify_seeds
    ):
        raise ValueError(
            "Development verification seeds must be distinct and exclude dev_seed"
        )
    overlap = set((dev_seed, *dev_verify_seeds)).intersection(confirm_seeds)
    if overlap:
        raise ValueError(
            f"Confirmation seeds must not overlap development seeds: {sorted(overlap)}"
        )
    selector_path = selector.resolve(strict=True)
    repo_root = repo_root.resolve(strict=True)
    output_dir = output_dir.resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"Output directory must be empty or nonexistent: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    work_dir = output_dir / "job"
    frozen_dir = work_dir / "frozen"
    editable_dir = work_dir / "editable"
    scratch_dir = work_dir / "scratch"
    host_meta = output_dir / "host_meta"
    host_frozen = host_meta / "frozen"
    host_baseline = host_meta / "baseline"
    for directory in (
        frozen_dir,
        editable_dir,
        scratch_dir,
        host_frozen,
        host_baseline,
    ):
        directory.mkdir(parents=True, exist_ok=True)

    raw_selector = safe_load_yaml(selector_path.read_bytes())
    if not isinstance(raw_selector, dict) or "task_program" not in raw_selector:
        raise ValueError(f"Deployment does not declare task_program: {selector_path}")

    staged_selector = deepcopy(raw_selector)
    # Prevent stock CLI default retries from hiding intermittent failures.
    collection = dict(staged_selector.get("collection") or {})
    collection["max_attempts"] = 1
    staged_selector["collection"] = collection

    copied_resources: dict[Path, str] = {}
    source_hashes: dict[str, str] = {str(selector_path): sha256_file(selector_path)}
    asset_roots: list[Path] = []
    selector_assets = selector_path.parent / "assets"
    if selector_assets.is_dir():
        asset_roots.append(selector_assets.resolve())

    def _register_assets_root(owner_dir: Path) -> tuple[Path, ...]:
        cand = owner_dir / "assets"
        if cand.is_dir():
            resolved = cand.resolve()
            if resolved not in asset_roots:
                asset_roots.append(resolved)
        return tuple(asset_roots)

    def stage_frozen_component(
        container: dict[str, Any], key: str, target_name: str
    ) -> dict[str, Any]:
        comp_path, comp_data, overrides = _load_component(
            container[key], key=key, base_dir=selector_path.parent
        )
        if comp_path is not None:
            source_hashes[str(comp_path)] = sha256_file(comp_path)
        owner = (comp_path or selector_path).parent
        roots = _register_assets_root(owner)
        localized = _localize_relative_resources(
            comp_data,
            owner_dir=owner,
            resources_dir=frozen_dir / "resources",
            copied=copied_resources,
            preserve_assets_roots=roots,
        )
        dst = frozen_dir / target_name
        _write_yaml(dst, localized)
        if comp_path is not None and isinstance(container[key], Mapping):
            rebuilt = dict(container[key])
            rebuilt["component"] = f"frozen/{target_name}"
            if overrides is not None:
                rebuilt["overrides"] = overrides
            container[key] = rebuilt
        else:
            container[key] = f"frozen/{target_name}"
        return localized

    if "environment" in staged_selector:
        staged_selector["environment"] = _select_environment(
            staged_selector["environment"]
        )
        env_cfg = stage_frozen_component(staged_selector, "environment", "env.yaml")
    elif "scene" in staged_selector:
        env_cfg = stage_frozen_component(staged_selector, "scene", "scene.yaml")
    else:
        env_cfg = staged_selector
    stage_frozen_component(staged_selector, "embodiment", "embodiment.yaml")

    has_evaluation = "evaluation" in staged_selector
    if has_evaluation:
        stage_frozen_component(staged_selector, "evaluation", "evaluation.yaml")
    if "objective" in staged_selector and (
        isinstance(staged_selector["objective"], str)
        or (
            isinstance(staged_selector["objective"], Mapping)
            and "component" in staged_selector["objective"]
        )
    ):
        stage_frozen_component(staged_selector, "objective", "objective.yaml")

    tp = dict(staged_selector["task_program"])
    staged_selector["task_program"] = tp
    program_doc = stage_frozen_component(tp, "program", "program.yaml")
    program_segment_count = _count_program_segments(program_doc)

    # Flatten {component, overrides} on integration and execution_policy into single editable YAML files.
    # Policy override keys not accepted inside the base execution_policy component schema (e.g. `timing`)
    # stay on the selector's `overrides` mapping so unmodified stock CLI decodes cleanly.
    editable_docs: dict[str, dict[str, Any]] = {}
    for key, filename in (
        ("integration", "integration.yaml"),
        ("execution_policy", "execution_policy.yaml"),
    ):
        comp_path, base_doc, overrides = _load_component(
            tp[key], key=key, base_dir=selector_path.parent
        )
        if comp_path is not None:
            source_hashes[str(comp_path)] = sha256_file(comp_path)
        selector_only_overrides: dict[str, Any] = {}
        merge_overrides = deepcopy(overrides) if overrides is not None else None
        if (
            key == "execution_policy"
            and isinstance(merge_overrides, dict)
            and "timing" in merge_overrides
        ):
            selector_only_overrides["timing"] = merge_overrides.pop("timing")
        resolved_doc = (
            _merge_mapping(base_doc, merge_overrides)
            if merge_overrides
            else deepcopy(base_doc)
        )
        editable_docs[filename] = resolved_doc
        if selector_only_overrides:
            tp[key] = {
                "component": f"editable/{filename}",
                "overrides": selector_only_overrides,
            }
        else:
            tp[key] = f"editable/{filename}"

    if fault_spec is not None:
        edits = fault_spec.get("edits", [])
        if not isinstance(edits, list) or not edits:
            raise ValueError("fault_spec must declare a non-empty 'edits' list")
        _apply_fault_edits(editable_docs, edits)

    for filename, doc in editable_docs.items():
        _write_yaml(editable_dir / filename, doc)
        _write_yaml(host_baseline / filename, doc)

    # Mirror read-only directory-scoped ./assets trees (e.g. URDF+Collision meshes,
    # OBJ+MTL textures, USD scenes) via O(1) hardlinks so relative ./assets/... paths
    # resolve identically from both task.yaml (/job/assets) and frozen/*.yaml (/job/frozen/assets).
    has_assets = bool(asset_roots)
    if has_assets:
        host_assets = host_meta / "assets"
        for root in asset_roots:
            _hardlink_tree(root, host_assets)
        _hardlink_tree(host_assets, work_dir / "assets")
        frozen_assets_link = frozen_dir / "assets"
        if not frozen_assets_link.exists() and not frozen_assets_link.is_symlink():
            os.symlink("../assets", frozen_assets_link)

    _write_yaml(work_dir / "task.yaml", staged_selector)

    # Mirror pristine frozen artifacts outside /job so independent evaluation never trusts /job.
    shutil.copy2(work_dir / "task.yaml", host_meta / "task.yaml")
    shutil.copytree(frozen_dir, host_frozen, dirs_exist_ok=True, symlinks=True)

    # Copy the debug-task-program Skill into /job/.agents/skills/<name>.
    skill_dst = work_dir / ".agents" / "skills" / skill_dir.name
    shutil.copytree(skill_dir, skill_dst)

    physics = _detect_physics(raw_selector, env_cfg)
    resolved_renderer, renderer_reason, glb_audit = resolve_sim_renderer(
        raw_selector, env_cfg, override=renderer, disable_sensor=disable_sensor
    )
    task_id = str(raw_selector.get("id") or selector_path.stem)
    static_preflight = _build_static_preflight(
        task_id=task_id,
        physics=physics,
        renderer=resolved_renderer,
        renderer_reason=renderer_reason,
        has_evaluation=has_evaluation,
        program_doc=program_doc,
        editable_docs=editable_docs,
    )
    (frozen_dir / "preflight_contract.json").write_text(
        json.dumps(static_preflight, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (work_dir / "TASK_BRIEF.md").write_text(
        _brief_text(
            task_id=task_id,
            physics=physics,
            renderer=resolved_renderer,
            renderer_reason=renderer_reason,
            dev_seed=dev_seed,
            dev_verify_seeds=tuple(dev_verify_seeds),
            policy=editable_docs["execution_policy.yaml"],
            has_evaluation=has_evaluation,
        ),
        encoding="utf-8",
    )

    # A read-only repository must not expose host manifests, previous runs, history, or harness internals.
    mask_sources = {
        repo_root / name
        for name in ("outputs", ".git", HARNESS_REPO_RELPATH)
        if (repo_root / name).exists()
    }
    if output_dir.is_relative_to(repo_root):
        mask_sources.add(output_dir)
    if blind_mask:
        if (
            selector_path.is_relative_to(repo_root)
            and selector_path.parent != repo_root
        ):
            mask_sources.add(selector_path.parent)
        # Generated selectors can refer to pristine answers elsewhere in /src.
        # Mask only the referenced files in shared component directories.
        mask_sources.update(map(Path, source_hashes))
    # A nested mount cannot be created inside an already read-only tmpfs.
    masked_paths = [
        f"/src/{path.relative_to(repo_root).as_posix()}"
        for path in sorted(mask_sources)
        if path.is_relative_to(repo_root) and mask_sources.isdisjoint(path.parents)
    ]

    frozen_hashes = {
        name: sha256_file(work_dir / name) for name in ("task.yaml", "TASK_BRIEF.md")
    }
    for path in sorted(frozen_dir.rglob("*")):
        if path.is_file() and not path.is_symlink():
            frozen_hashes[path.relative_to(work_dir).as_posix()] = sha256_file(path)
    for path in sorted(skill_dst.rglob("*")):
        if path.is_file() and not path.is_symlink():
            frozen_hashes[path.relative_to(work_dir).as_posix()] = sha256_file(path)

    manifest = {
        "schema": "task-program-agent-job/v2",
        "task_id": task_id,
        "selector_source": str(selector_path),
        "repo_root": str(repo_root),
        "physics": physics,
        "program_segment_count": program_segment_count,
        "renderer": resolved_renderer,
        "renderer_reason": renderer_reason,
        "glb_audit": glb_audit,
        "dev_seed": dev_seed,
        "dev_verify_seeds": list(dev_verify_seeds),
        "confirm_seeds": list(confirm_seeds),
        "has_evaluation": has_evaluation,
        "has_assets": has_assets,
        "blind_mask": blind_mask,
        "masked_paths": masked_paths,
        "fault_id": fault_spec.get("id") if fault_spec else None,
        "source_hashes": source_hashes,
        "frozen_hashes": frozen_hashes,
        "baseline_hashes": {
            filename: sha256_file(host_baseline / filename)
            for filename in sorted(editable_docs)
        },
    }
    manifest_path = host_meta / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    return StagedJob(
        output_dir=output_dir,
        work_dir=work_dir,
        host_meta_dir=host_meta,
        manifest_path=manifest_path,
        selector_source=selector_path,
        physics=physics,
        masked_paths=tuple(masked_paths),
        has_evaluation=has_evaluation,
        dev_seed=dev_seed,
        dev_verify_seeds=tuple(dev_verify_seeds),
        renderer=resolved_renderer,
        renderer_reason=renderer_reason,
        program_segment_count=program_segment_count,
    )


def _check_integration_integrity(
    baseline: Mapping[str, Any], submitted: Mapping[str, Any]
) -> list[str]:
    violations: list[str] = []
    for key in _IMMUTABLE_INTEGRATION_KEYS:
        if baseline.get(key) != submitted.get(key):
            violations.append(f"integration.yaml modified immutable key '{key}'")

    b_profile = baseline.get("profile") or {}
    s_profile = submitted.get("profile") or {}
    if not isinstance(s_profile, Mapping):
        violations.append("integration.yaml profile must remain a mapping")
    elif b_profile.get("effect_monitors") != s_profile.get("effect_monitors"):
        violations.append(
            "integration.yaml modified immutable key 'profile.effect_monitors'"
        )

    b_scene = baseline.get("scene_binding") or {}
    s_scene = submitted.get("scene_binding") or {}
    if not isinstance(s_scene, Mapping):
        violations.append("integration.yaml scene_binding must remain a mapping")
        return violations
    for key in ("contract_id", "registry_id"):
        if b_scene.get(key) != s_scene.get(key):
            violations.append(f"integration.yaml modified scene_binding.{key}")
    for group in (
        "rigid_objects",
        "rigidized_articulations",
        "articulations",
        "links",
        "cables",
    ):
        b_list = b_scene.get(group) or []
        s_list = s_scene.get(group) or []
        if len(b_list) != len(s_list):
            violations.append(
                f"integration.yaml changed count of scene_binding.{group} ({len(b_list)} -> {len(s_list)})"
            )
            continue
        for idx, (b_ent, s_ent) in enumerate(zip(b_list, s_list)):
            if not isinstance(s_ent, Mapping):
                violations.append(f"scene_binding.{group}[{idx}] is not a mapping")
                continue
            for field in _IMMUTABLE_SCENE_ENTITY_KEYS:
                if b_ent.get(field) != s_ent.get(field):
                    violations.append(
                        f"scene_binding.{group}[{idx}] modified immutable field '{field}'"
                    )
            b_aff = b_ent.get("affordances") or []
            s_aff = s_ent.get("affordances") or []
            if len(b_aff) != len(s_aff):
                violations.append(
                    f"scene_binding.{group}[{idx}] changed affordances count"
                )
                continue
            for a_idx, (ba, sa) in enumerate(zip(b_aff, s_aff)):
                if not isinstance(sa, Mapping):
                    violations.append(
                        f"scene_binding.{group}[{idx}].affordances[{a_idx}] invalid"
                    )
                    continue
                for field in _IMMUTABLE_AFFORDANCE_KEYS:
                    if ba.get(field) != sa.get(field):
                        violations.append(
                            f"scene_binding.{group}[{idx}].affordances[{a_idx}] modified '{field}'"
                        )

    b_rs = baseline.get("runtime_services") or {}
    s_rs = submitted.get("runtime_services") or {}
    if isinstance(s_rs, Mapping):
        for key in _IMMUTABLE_RUNTIME_SERVICE_KEYS:
            if b_rs.get(key) != s_rs.get(key):
                violations.append(
                    f"integration.yaml modified immutable runtime_services.{key}"
                )
    else:
        violations.append("integration.yaml runtime_services must be a mapping")
    return violations


def _check_policy_integrity(
    baseline: Mapping[str, Any], submitted: Mapping[str, Any]
) -> list[str]:
    violations: list[str] = []
    for key in _IMMUTABLE_POLICY_KEYS:
        if baseline.get(key) != submitted.get(key):
            violations.append(f"execution_policy.yaml modified immutable key '{key}'")
    b_motion = baseline.get("motion") or {}
    s_motion = submitted.get("motion", {})
    if not isinstance(s_motion, Mapping):
        return violations + ["execution_policy.yaml motion must remain a mapping"]
    for key in _LIMITS:
        cap = b_motion.get(key)
        value = s_motion.get(key)
        if isinstance(cap, (float, int)) and not (
            type(value) in (int, float) and 0 < value <= cap and math.isfinite(value)
        ):
            violations.append(
                f"execution_policy.yaml motion.{key} must be in (0, {cap}], got {value}"
            )
    return violations


def review_candidate(output_dir: Path) -> tuple[dict[str, Any], dict[str, bytes]]:
    """Check and capture the same YAML bytes for both simulation and submission.

    Args:
        output_dir: Trial directory containing the job and host-side manifest.

    Returns:
        Integrity verdict and the submitted file contents checked by it.
    """
    output_dir = output_dir.resolve()
    work_dir = output_dir / "job"
    host_meta = output_dir / "host_meta"
    manifest = json.loads((host_meta / "manifest.json").read_text(encoding="utf-8"))

    violations: list[str] = []
    for rel, expected_sha in manifest["frozen_hashes"].items():
        path = work_dir / rel
        if path.resolve() != path or not path.is_file():
            violations.append(f"Missing frozen file: {rel}")
        elif sha256_file(path) != expected_sha:
            violations.append(f"Frozen file modified: {rel}")

    diffs: dict[str, str] = {}
    submitted_hashes: dict[str, str] = {}
    changed_files: list[str] = []
    files = {}
    for filename in ("integration.yaml", "execution_policy.yaml"):
        base_path = host_meta / "baseline" / filename
        sub_path = work_dir / "editable" / filename
        if sub_path.resolve() != sub_path or not sub_path.is_file():
            violations.append(f"Missing editable submission: editable/{filename}")
            continue
        content = files[filename] = sub_path.read_bytes()
        submitted_hashes[filename] = hashlib.sha256(content).hexdigest()
        base_text = base_path.read_text(encoding="utf-8")
        try:
            sub_text = content.decode("utf-8")
        except UnicodeDecodeError:
            violations.append(f"Invalid UTF-8 in editable/{filename}")
            continue
        if base_text != sub_text:
            changed_files.append(f"editable/{filename}")
            diffs[filename] = "".join(
                difflib.unified_diff(
                    base_text.splitlines(keepends=True),
                    sub_text.splitlines(keepends=True),
                    fromfile=f"baseline/{filename}",
                    tofile=f"submitted/{filename}",
                )
            )
        try:
            base_doc = safe_load_yaml(base_text)
            sub_doc = safe_load_yaml(sub_text)
        except yaml.YAMLError as err:
            violations.append(f"Invalid YAML in editable/{filename}: {err}")
            continue
        if not isinstance(sub_doc, dict):
            violations.append(f"editable/{filename} must decode to a mapping")
            continue
        if filename == "integration.yaml":
            violations.extend(_check_integration_integrity(base_doc, sub_doc))
        else:
            violations.extend(_check_policy_integrity(base_doc, sub_doc))

    return {
        "passed": len(violations) == 0,
        "violations": violations,
        "changed_files": changed_files,
        "submitted_hashes": submitted_hashes,
        "diffs": diffs,
    }, files


def audit_submission(output_dir: Path) -> dict[str, Any]:
    """Build a clean bundle only for a compliant submission.

    Args:
        output_dir: Trial directory containing the job and host-side manifest.

    Returns:
        Audit details and the bundle path, or no path for rejected edits.
    """
    report, files = review_candidate(output_dir)
    host_meta = output_dir / "host_meta"
    eval_bundle = output_dir.resolve() / "eval_bundle"
    report["eval_bundle"] = None
    if report["passed"]:
        (eval_bundle / "editable").mkdir(parents=True, exist_ok=True)
        shutil.copy2(host_meta / "task.yaml", eval_bundle / "task.yaml")
        shutil.copytree(
            host_meta / "frozen",
            eval_bundle / "frozen",
            dirs_exist_ok=True,
            symlinks=True,
        )
        if (host_meta / "assets").is_dir():
            _hardlink_tree(host_meta / "assets", eval_bundle / "assets")
        for filename, content in files.items():
            (eval_bundle / "editable" / filename).write_bytes(content)
        report["eval_bundle"] = str(eval_bundle)
    (host_meta / "integrity.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return report
