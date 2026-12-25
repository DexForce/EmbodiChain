# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Lossless YAML migration helpers for concise Task Program configurations."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from .authoring import REGISTERED_CALL_SHORTHANDS

__all__ = [
    "dump_concise_yaml",
    "migrate_deployment_dict",
    "migrate_integration_dict",
    "migrate_program_dict",
]

_REVERSE_CALL_SHORTHANDS: dict[str, str] = {
    call_id: alias for alias, call_id in REGISTERED_CALL_SHORTHANDS.items()
}

_STANDARD_CALL_TO_SKILL_KIND: dict[str, str] = {
    "pick": "pick_up",
    "place": "place",
    "hand_over": "hand_over",
    "move_held_object": "move_held_object",
    "simulation.move_held_object": "move_held_object",
    "simulation.articulation_link_slide": "slide",
    "simulation.park": "move_joints",
    "simulation.move_end_effector": "move_end_effector",
    "simulation.pour": "pour",
    "simulation.axis_align": "axis_align",
    "simulation.coordinated_transport": "coordinated_pickment",
    "simulation.push_object": "push_object",
    "simulation.press": "press",
    "simulation.twist": "twist",
    "simulation.open_door": "open_door",
    "simulation.place_relative": "place",
    "simulation.kinematic_joint_replay": "move_joints",
    "simulation.joint_trajectory_phase": "move_joints",
    "simulation.cable_pickup": "pick_up",
    "simulation.cable_place": "place",
    "simulation.material_slice": "move_end_effector",
}

_COMPACT_DICT_KEYSETS: tuple[frozenset[str], ...] = (
    frozenset({"step", "target", "grip", "interpolation"}),
    frozenset({"steps", "feedback"}),
    frozenset({"first", "last", "weight"}),
    frozenset({"position_tolerance_m", "rotation_tolerance_rad"}),
)


class _ConciseYamlDumper(yaml.SafeDumper):
    """Readable YAML dumper with flow numeric lists and no anchor aliases."""

    def ignore_aliases(self, data: object) -> bool:
        return True


def _is_short_scalar(value: object) -> bool:
    return isinstance(value, (int, float, bool, type(None))) or (
        isinstance(value, str) and len(value) <= 32 and "\n" not in value
    )


def _is_scalar_list(seq: list[object]) -> bool:
    return bool(seq) and len(seq) <= 64 and all(_is_short_scalar(x) for x in seq)


def _is_compact_dict(mapping: dict[object, object]) -> bool:
    if not mapping or len(mapping) > 4:
        return False
    keys = set(mapping)
    if any(keys <= allowed for allowed in _COMPACT_DICT_KEYSETS):
        return all(
            _is_short_scalar(v) or (isinstance(v, list) and _is_scalar_list(v))
            for v in mapping.values()
        )
    return False


def _represent_list(dumper: yaml.SafeDumper, data: list[object]) -> yaml.Node:
    flow = _is_scalar_list(data) or (
        len(data) == 1 and isinstance(data[0], list) and _is_scalar_list(data[0])
    )
    return dumper.represent_sequence("tag:yaml.org,2002:seq", data, flow_style=flow)


def _represent_dict(dumper: yaml.SafeDumper, data: dict[object, object]) -> yaml.Node:
    return dumper.represent_mapping(
        "tag:yaml.org,2002:map", data, flow_style=_is_compact_dict(data)
    )


_ConciseYamlDumper.add_representer(list, _represent_list)
_ConciseYamlDumper.add_representer(dict, _represent_dict)


def dump_concise_yaml(data: object) -> str:
    """Serialize a Task Program configuration mapping to readable concise YAML.

    Args:
        data: YAML-serializable mapping or object.

    Returns:
        Formatted YAML string ending in a single newline with no trailing spaces.
    """
    rendered = yaml.dump(
        data,
        Dumper=_ConciseYamlDumper,
        sort_keys=False,
        allow_unicode=True,
        width=320,
    )
    return "\n".join(line.rstrip() for line in rendered.splitlines()) + "\n"


def _is_identity_quat(value: object) -> bool:
    if not isinstance(value, list) or len(value) != 4:
        return False
    return (
        all(type(v) in (int, float) for v in value)
        and float(value[0]) == 0.0
        and float(value[1]) == 0.0
        and float(value[2]) == 0.0
        and float(value[3]) == 1.0
    )


def _simplify_pose(entry: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(entry)
    if _is_identity_quat(out.get("quaternion_xyzw")):
        out.pop("quaternion_xyzw")
    return out


def _simplify_target(entry: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(entry)
    kind = out.get("kind")
    if kind == "pose":
        out.pop("kind", None)
        if out.get("frame") == "world":
            out.pop("frame")
        out = _simplify_pose(out)
    elif kind == "scene_relative":
        out.pop("kind", None)
        if out.get("frame") == "parent":
            out.pop("frame")
        out = _simplify_pose(out)
    elif kind == "cyclic_pose":
        out.pop("kind", None)
        if isinstance(out.get("values"), list):
            out["values"] = [
                _simplify_pose(v) if isinstance(v, dict) else v for v in out["values"]
            ]
    elif kind is None:
        if "values" in out and isinstance(out["values"], list):
            out["values"] = [
                _simplify_pose(v) if isinstance(v, dict) else v for v in out["values"]
            ]
        elif "entity" in out and "position" in out:
            if out.get("frame") == "parent":
                out.pop("frame")
            out = _simplify_pose(out)
        elif "position" in out:
            if out.get("frame") == "world":
                out.pop("frame")
            out = _simplify_pose(out)
    return out


def _simplify_target_ref(value: object) -> object:
    if (
        isinstance(value, dict)
        and value.get("kind") == "target_ref"
        and set(value) == {"kind", "target"}
        and isinstance(value["target"], str)
    ):
        return value["target"]
    return value


def _simplify_policy_item(item: object) -> object:
    if not isinstance(item, dict):
        return deepcopy(item)
    out = deepcopy(item)
    if "kind" in out:
        kind = out.pop("kind")
        if "at" in out:
            out["at"] = _simplify_target_ref(out["at"])
        if kind == "wait_stable" and out.get("preset") == "rigid_object":
            out.pop("preset")
        return {kind: out}
    if len(out) == 1:
        kind, fields = next(iter(out.items()))
        if isinstance(fields, dict):
            fields = dict(fields)
            if "at" in fields:
                fields["at"] = _simplify_target_ref(fields["at"])
            if kind == "wait_stable" and fields.get("preset") == "rigid_object":
                fields.pop("preset")
            return {kind: fields}
    return out


def _simplify_call(call: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(call)
    kind = out.pop("kind", None)
    if kind is None:
        return out
    if "at" in out:
        out["at"] = _simplify_target_ref(out["at"])
    if "final_target" in out:
        out["final_target"] = _simplify_target_ref(out["final_target"])
    if out.get("resources") == {}:
        out.pop("resources")
    if kind == "registered":
        call_id = out.get("call_id")
        args = out.get("arguments", {})
        resources = out.get("resources")
        if (
            isinstance(call_id, str)
            and call_id in _REVERSE_CALL_SHORTHANDS
            and isinstance(args, dict)
            and "resources" not in args
            and "kind" not in args
        ):
            alias = _REVERSE_CALL_SHORTHANDS[call_id]
            body = dict(args)
            if resources:
                body["resources"] = resources
            return {alias: body}
        if args == {}:
            out.pop("arguments", None)
        return {"registered": out}
    return {kind: out}


def _simplify_node(node: object) -> object:
    if isinstance(node, list):
        items = [_simplify_node(i) for i in node]
        return items[0] if len(items) == 1 else items
    if not isinstance(node, dict):
        return deepcopy(node)
    out = deepcopy(node)
    kind = out.get("kind")

    if kind is None:
        if "segment" in out:
            seg: dict[str, Any] = {"segment": out["segment"]}
            if "instruction" in out:
                seg["instruction"] = out["instruction"]
            seg["steps"] = _simplify_node(out["steps"])
            if "contract" in out:
                seg["contract"] = out["contract"]
            if "post" in out:
                seg["post"] = [_simplify_policy_item(p) for p in out["post"]]
            if "validators" in out:
                seg["validators"] = [
                    _simplify_policy_item(v) for v in out["validators"]
                ]
            return seg
        if len(out) == 1:
            name, fields = next(iter(out.items()))
            if isinstance(fields, dict):
                if name == "repeat":
                    return {
                        "repeat": {
                            "count": fields["count"],
                            "body": _simplify_node(fields["body"]),
                        }
                    }
                if name == "sequence":
                    items = [_simplify_node(i) for i in fields["items"]]
                    return items if len(items) > 1 else {"sequence": {"items": items}}
                if name == "parallel":
                    return {
                        "parallel": {
                            "branches": [_simplify_node(b) for b in fields["branches"]],
                            "barrier": fields["barrier"],
                        }
                    }
                return _simplify_call({"kind": name, **fields})
        return out

    if kind == "sequence":
        items = [_simplify_node(i) for i in out["items"]]
        return items if len(items) > 1 else {"sequence": {"items": items}}
    if kind == "repeat":
        return {
            "repeat": {
                "count": out["count"],
                "body": _simplify_node(out["body"]),
            }
        }
    if kind == "segment":
        seg = {"segment": out["name"]}
        if "instruction" in out:
            seg["instruction"] = out["instruction"]
        seg["steps"] = _simplify_node(out["steps"])
        if "contract" in out:
            seg["contract"] = out["contract"]
        if "post" in out:
            seg["post"] = [_simplify_policy_item(p) for p in out["post"]]
        if "validators" in out:
            seg["validators"] = [_simplify_policy_item(v) for v in out["validators"]]
        return seg
    if kind == "invoke":
        return _simplify_call(out["call"])
    if kind == "parallel":
        return {
            "parallel": {
                "branches": [_simplify_node(b) for b in out["branches"]],
                "barrier": out["barrier"],
            }
        }
    return out


def migrate_program_dict(doc: Mapping[str, object]) -> dict[str, Any]:
    """Rewrite a Task Program declaration into concise shorthand form.

    Args:
        doc: Decoded YAML/JSON mapping for ``program.yaml``.

    Returns:
        New simplified mapping preserving exact compiled AST semantics.
    """
    out: dict[str, Any] = {"program_id": doc["program_id"]}
    if "instruction" in doc and doc["instruction"] is not None:
        out["instruction"] = doc["instruction"]
    targets = doc.get("targets")
    if isinstance(targets, Mapping) and targets:
        out["targets"] = {
            k: _simplify_target(dict(v)) if isinstance(v, Mapping) else deepcopy(v)
            for k, v in targets.items()
        }
    out["program"] = _simplify_node(doc["program"])
    if "rewards" in doc and doc["rewards"] is not None:
        out["rewards"] = deepcopy(doc["rewards"])
    return out


def _clean_scene_binding(
    sb: Mapping[str, object], *, program_id: str
) -> dict[str, Any]:
    out = deepcopy(dict(sb))
    out.pop("contract_id", None)
    if out.get("registry_id") == f"{program_id}_scene":
        out.pop("registry_id")
    for sec in ("rigid_objects", "articulations", "rigidized_articulations", "cables"):
        if sec in out:
            items = out[sec]
            if items == []:
                out.pop(sec)
            elif isinstance(items, list):
                cleaned: list[Any] = []
                for item in items:
                    if isinstance(item, dict):
                        c = deepcopy(item)
                        if c.get("simulation_uid") == c.get("entity_id"):
                            c.pop("simulation_uid", None)
                        if sec == "rigid_objects" and isinstance(
                            c.get("affordances"), list
                        ):
                            entity_id = c.get("entity_id")
                            remaining_affs = []
                            has_trivial_grasp = False
                            for aff in c["affordances"]:
                                if (
                                    isinstance(aff, dict)
                                    and aff.get("kind") == "antipodal_grasp"
                                    and aff.get("entity_id") == f"{entity_id}_grasp"
                                    and set(aff) <= {"entity_id", "kind"}
                                ):
                                    has_trivial_grasp = True
                                else:
                                    remaining_affs.append(aff)
                            if has_trivial_grasp:
                                c["graspable"] = True
                                if remaining_affs:
                                    c["affordances"] = remaining_affs
                                else:
                                    c.pop("affordances", None)
                        cleaned.append(c)
                    else:
                        cleaned.append(item)
                out[sec] = cleaned
    if out.get("links") == []:
        out.pop("links")
    return out


def migrate_integration_dict(
    doc: Mapping[str, object],
    *,
    program_calls: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Rewrite a Task Program integration declaration into concise form.

    Args:
        doc: Decoded YAML/JSON mapping for ``integration.yaml``.
        program_calls: Optional canonical semantic call IDs referenced by the
            paired program, enabling safe omission of auto-registered stateless
            ``park`` lowerers and empty default ``skill_options`` entries.

    Returns:
        New simplified integration mapping preserving semantic bindings.
    """
    out = deepcopy(dict(doc))
    program_id = str(out["program_id"])

    if out.get("integration_id") == f"{program_id}_integration":
        out.pop("integration_id", None)

    req = out.get("requires")
    if isinstance(req, dict):
        req = deepcopy(req)
        req.pop("scene_contract", None)
        if req:
            out["requires"] = req
        else:
            out.pop("requires", None)

    if isinstance(out.get("scene_binding"), dict):
        out["scene_binding"] = _clean_scene_binding(
            out["scene_binding"], program_id=program_id
        )

    # Drop stateless {kind: park} lowerer when paired program calls simulation.park
    rs = out.get("runtime_services")
    if isinstance(rs, dict) and "simulation.park" in program_calls:
        lowerers = rs.get("registered_semantic_lowerers")
        if isinstance(lowerers, list):
            kept = [
                item
                for item in lowerers
                if not (
                    isinstance(item, dict)
                    and set(item) == {"kind"}
                    and item["kind"] == "park"
                )
            ]
            if kept:
                rs["registered_semantic_lowerers"] = kept
            else:
                rs.pop("registered_semantic_lowerers", None)
            if not rs:
                out.pop("runtime_services", None)

    prof = out.get("profile")
    if isinstance(prof, dict):
        prof = deepcopy(prof)
        if "action_options" in prof and "skill_options" not in prof:
            prof["skill_options"] = prof.pop("action_options")
        opts = prof.get("skill_options")
        if isinstance(opts, dict):
            new_opts: dict[str, Any] = {}
            for key, entry in opts.items():
                short_key = _REVERSE_CALL_SHORTHANDS.get(key, key)
                canonical = REGISTERED_CALL_SHORTHANDS.get(short_key, short_key)
                if isinstance(entry, dict):
                    e = deepcopy(entry)
                    if (
                        "kind" in e
                        and canonical in _STANDARD_CALL_TO_SKILL_KIND
                        and e["kind"] == _STANDARD_CALL_TO_SKILL_KIND[canonical]
                    ):
                        e.pop("kind")
                    # Omit empty default skill_options entries when the paired
                    # program invokes the call (incremental auto-fill restores it).
                    if e == {} and canonical in program_calls:
                        continue
                    new_opts[short_key] = e
                else:
                    new_opts[short_key] = entry
            if new_opts:
                prof["skill_options"] = new_opts
            else:
                prof.pop("skill_options", None)

        mons = prof.get("effect_monitors")
        if isinstance(mons, dict):
            new_mons: dict[str, Any] = {}
            for key, entry in mons.items():
                short_key = _REVERSE_CALL_SHORTHANDS.get(key, key)
                if (
                    isinstance(entry, dict)
                    and entry.get("monitor_id") == "builtin.composite_effect"
                    and str(entry.get("revision")) == "1"
                ):
                    if entry.get("params"):
                        new_mons[short_key] = {"params": deepcopy(entry["params"])}
                    else:
                        new_mons[short_key] = {}
                else:
                    new_mons[short_key] = deepcopy(entry)
            prof["effect_monitors"] = new_mons

        if prof:
            out["profile"] = prof
        else:
            out.pop("profile", None)

    ordered: dict[str, Any] = {}
    for key in (
        "integration_id",
        "program_id",
        "requires",
        "scene_binding",
        "profile",
        "runtime_services",
        "asset_requirements",
    ):
        if key in out:
            ordered[key] = out[key]
    for key, val in out.items():
        if key not in ordered:
            ordered[key] = val
    return ordered


def _shorten_official_component(
    ref: str, *, base_dir: Path, category: str, official_names: frozenset[str]
) -> str:
    from embodichain.utils.config_paths import resolve_component_path

    try:
        resolved = resolve_component_path(
            ref, category=category, base_dir=base_dir
        ).resolve()
    except FileNotFoundError:
        return ref
    stem = resolved.stem
    if stem in official_names:
        official_path = resolve_component_path(stem, category=category).resolve()
        if resolved == official_path:
            return stem
    return ref


def migrate_deployment_dict(
    doc: Mapping[str, object],
    *,
    base_dir: Path,
    program_calls: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Rewrite a runnable ``task.<embodiment>.yaml`` deployment into concise form.

    Args:
        doc: Decoded YAML/JSON mapping for the runnable deployment.
        base_dir: Directory containing the deployment file.
        program_calls: Optional canonical semantic call IDs referenced by the
            paired program for simplifying inline integrations.

    Returns:
        New simplified deployment mapping using named official components.
    """
    from embodichain.utils.config_paths import list_official_components

    official_embodiments = frozenset(list_official_components("embodiments"))
    official_policies = frozenset(list_official_components("execution_policies"))

    out = deepcopy(dict(doc))
    emb = out.get("embodiment")
    if isinstance(emb, dict) and isinstance(emb.get("component"), str):
        short = _shorten_official_component(
            emb["component"],
            base_dir=base_dir,
            category="embodiments",
            official_names=official_embodiments,
        )
        if set(emb) == {"component"}:
            out["embodiment"] = short
        else:
            emb["component"] = short
    elif isinstance(emb, str):
        out["embodiment"] = _shorten_official_component(
            emb,
            base_dir=base_dir,
            category="embodiments",
            official_names=official_embodiments,
        )

    tp = out.get("task_program")
    if isinstance(tp, dict):
        pol = tp.get("execution_policy")
        if isinstance(pol, str):
            tp["execution_policy"] = _shorten_official_component(
                pol,
                base_dir=base_dir,
                category="execution_policies",
                official_names=official_policies,
            )
        elif isinstance(pol, dict) and isinstance(pol.get("component"), str):
            short_pol = _shorten_official_component(
                pol["component"],
                base_dir=base_dir,
                category="execution_policies",
                official_names=official_policies,
            )
            if set(pol) == {"component"}:
                tp["execution_policy"] = short_pol
            else:
                pol["component"] = short_pol

        prog = tp.get("program")
        if isinstance(prog, dict) and isinstance(prog.get("inline"), dict):
            prog["inline"] = migrate_program_dict(prog["inline"])
        integ = tp.get("integration")
        if isinstance(integ, dict) and isinstance(integ.get("inline"), dict):
            integ["inline"] = migrate_integration_dict(
                integ["inline"], program_calls=program_calls
            )
    return out
