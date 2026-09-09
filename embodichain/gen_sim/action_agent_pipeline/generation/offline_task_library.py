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

from __future__ import annotations

import ast
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shlex
from typing import Any

from embodichain.gen_sim.action_agent_pipeline.generation.robot_profiles import (
    resolve_robot_profile,
)
from embodichain.gen_sim.action_agent_pipeline.runtime.graph_compiler import (
    compile_agent_graph_spec,
)

__all__ = ["build_offline_task_library", "load_task_catalog", "extract_graphs"]

_SCHEMA = "offline_task_library_v1"
_ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_GRAPH = re.compile(r"Task agent output(?: \(precomputed\))?:\s*```json\s*")
_SUCCESS = re.compile(
    r"Task success after execution:\s*(\d+)/(\d+) environments succeeded"
)
_SUMMARY_KEYS = {
    "robot_profile",
    "normalized_meshes",
    "body_scaled_meshes",
    "task_route",
}


def _hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _text(value: str) -> str:
    return " ".join(value.split())


def load_task_catalog(path: Path) -> dict[str, dict[str, str]]:
    """Read literal task descriptions without importing/executing the app."""
    catalog: dict[str, dict[str, str]] = defaultdict(dict)
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {"TASK_DESCRIPTIONS": "zh", "TASK_DESCRIPTIONS_EN": "en"}
    for node in tree.body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id in names
        ):
            for index, description in ast.literal_eval(node.value).items():
                if not (
                    isinstance(index, tuple)
                    and len(index) == 2
                    and all(isinstance(i, int) and i >= 0 for i in index)
                ):
                    raise ValueError(
                        "Task catalog indices must be nonnegative integer pairs."
                    )
                if not isinstance(description, str):
                    raise ValueError("Task descriptions must be strings.")
                catalog[f"task{index[0]}_{index[1]}"][
                    names[node.target.id]
                ] = description
    if not catalog:
        raise ValueError("No literal task catalog found.")
    return dict(catalog)


def extract_graphs(text: str) -> Iterator[dict[str, Any]]:
    """Recover complete graph JSON blocks and per-block outcome evidence."""
    text = _ANSI.sub("", text).replace("\x00", "")
    matches = list(_GRAPH.finditer(text))
    for index, match in enumerate(matches):
        stop = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        record: dict[str, Any] = {"line": text.count("\n", 0, match.start()) + 1}
        try:
            graph, length = json.JSONDecoder().raw_decode(text[match.end() : stop])
            if (
                not isinstance(graph, dict)
                or not isinstance(graph.get("nodes"), list)
                or not isinstance(graph.get("edges"), list)
            ):
                raise ValueError("Expected a graph object with nodes and edges.")
            _hash(graph)  # Reject non-finite JSON numbers.
        except (ValueError, TypeError) as exc:
            yield {**record, "error": f"invalid_graph_json: {exc}"}
            continue
        end = match.end() + length
        record["end_line"] = text.count("\n", 0, end) + 1
        record["graph"] = graph
        prefix = text[: match.start()]
        record["summary"] = _summary_before(prefix)
        record["command_robot"] = _command_profile(prefix)
        suffix = text[end:stop]
        # A later command must not contribute its result to this graph.
        suffix = re.split(r"^\$ ", suffix, maxsplit=1, flags=re.M)[0]
        record["success_counts"] = [
            [int(a), int(b)] for a, b in _SUCCESS.findall(suffix)
        ]
        yield record


def _summary_before(text: str) -> dict[str, Any]:
    markers = list(re.finditer(r"^Generation summary:\s*$", text, re.M))
    if not markers:
        return {}
    start = markers[-1].end()
    # Never inherit metadata from a previous generation in the same log.
    if re.search(
        r"^\$ .*\.cli\.(?:generate_action_agent_config|run_agent_pipeline)\b",
        text[start:],
        re.M,
    ):
        return {}
    summary = {}
    for line in text[start:].lstrip("\n").splitlines():
        if not line.startswith("  "):
            break
        key, sep, value = line.strip().partition(": ")
        if sep and key in _SUMMARY_KEYS:
            try:
                summary[key] = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                pass
    return summary


def _command_profile(text: str) -> str | None:
    commands = re.findall(
        r"^\$ (.*\.cli\.(?:run_agent|generate_action_agent_config|run_agent_pipeline)\b.*)$",
        text,
        re.M,
    )
    for command in reversed(commands):
        try:
            args = shlex.split(command)
        except ValueError:
            continue
        for index, arg in enumerate(args):
            if arg == "--robot-profile" and index + 1 < len(args):
                return _canonical_robot(args[index + 1])
            if arg.startswith("--robot-profile="):
                return _canonical_robot(arg.split("=", 1)[1])
    return None


def _canonical_robot(value: str) -> str:
    try:
        return resolve_robot_profile(value).id
    except ValueError:
        return value


def _section(text: str, name: str) -> str:
    match = re.search(rf"^## {re.escape(name)}\s*\n(.*?)(?=^## |\Z)", text, re.M | re.S)
    return match.group(1).strip() if match else ""


def _field(text: str, name: str) -> str:
    match = re.search(rf"^{re.escape(name)}: (.*)$", text, re.M)
    return match.group(1).strip() if match else ""


def _mesh_path(value: str) -> str:
    value = value.replace("\\", "/")
    if "/gym_export/" in value:
        return value.rsplit("/gym_export/", 1)[1]
    if "/mesh_assets/" in value:
        return "mesh_assets/" + value.rsplit("/mesh_assets/", 1)[1]
    return value


def _scene_record(
    root: Path, task: str, descriptions: Mapping[str, str]
) -> dict[str, Any]:
    path = root / task / "gym_export" / "gym_config.json"
    result: dict[str, Any] = {
        "task": task,
        "descriptions": dict(descriptions),
        "config_path": path.as_posix(),
        "errors": [],
    }
    try:
        config = json.loads(path.read_text(encoding="utf-8"))
        snapshot = deepcopy(config)
        meshes = {}
        uids = {}
        for section in ("background", "rigid_object"):
            for obj in snapshot.get(section, []):
                fpath = obj.get("shape", {}).get("fpath")
                if not fpath:
                    continue
                mesh = Path(fpath)
                mesh = (mesh if mesh.is_absolute() else path.parent / mesh).resolve()
                relative = mesh.relative_to(path.parent.resolve()).as_posix()
                obj["shape"]["fpath"] = relative
                meshes[relative] = _file_hash(mesh)
                uids[relative] = obj["uid"]
        if not meshes:
            raise ValueError("No source meshes found.")
        result.update(
            meshes=meshes,
            source_uids=uids,
            config_snapshot=snapshot,
            scene_fingerprint=_hash({"config": snapshot, "meshes": meshes}),
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result["errors"].append(str(exc))
    return result


def _object_references(graph: Any) -> set[str]:
    refs = set()
    if isinstance(graph, dict):
        for key, value in graph.items():
            if key == "obj_name" and isinstance(value, str):
                refs.add(value)
            refs.update(_object_references(value))
    elif isinstance(graph, list):
        for value in graph:
            refs.update(_object_references(value))
    return refs


def _assess(
    record: dict[str, Any],
    description: str,
    scene_text: str,
    scenes: Mapping[str, dict[str, Any]],
) -> dict[str, Any]:
    reasons = []
    summary = record["summary"]
    normalized = summary.get("normalized_meshes", [])
    baked = summary.get("body_scaled_meshes", [])
    if not isinstance(normalized, list):
        normalized = []
    if not isinstance(baked, list):
        baked = []
    normalized = [item for item in normalized if isinstance(item, dict)]
    baked = [item for item in baked if isinstance(item, dict)]
    historical_meshes = {
        _mesh_path(str(m["source_path"])): m["source_sha256"]
        for m in normalized
        if "source_path" in m and "source_sha256" in m
    }
    possible = [
        task
        for task, scene in scenes.items()
        if _text(description) in {_text(v) for v in scene["descriptions"].values()}
    ]
    matched = [
        task
        for task in possible
        if not scenes[task]["errors"] and historical_meshes == scenes[task]["meshes"]
    ]
    task = (
        matched[0] if len(matched) == 1 else possible[0] if len(possible) == 1 else None
    )
    if not possible:
        reasons.append("unknown_task_description")
    elif task is None:
        reasons.append("ambiguous_task")
    if not historical_meshes:
        reasons.append("missing_historical_mesh_fingerprints")
    elif len(matched) != 1:
        reasons.append("source_mesh_set_or_content_mismatch")
    if scene_text:
        reasons.append("scene_edit_requested")
    robot = summary.get("robot_profile", {})
    robot = robot if isinstance(robot, dict) else {}
    profile_id = None
    try:
        value = robot.get("id") or record["command_robot"]
        if not value:
            raise ValueError("Robot identity not recorded")
        profile = resolve_robot_profile(value)
        profile_id = profile.id
        if (
            record["command_robot"]
            and resolve_robot_profile(record["command_robot"]).id != profile_id
        ):
            reasons.append("robot_profile_conflict")
        if robot.get("agent_arm_slots") is None:
            reasons.append("missing_historical_arm_mapping")
        elif robot["agent_arm_slots"] != profile.summary()["agent_arm_slots"]:
            reasons.append("robot_arm_mapping_changed")
    except (ValueError, TypeError):
        reasons.append("unknown_robot_profile")
    normalized_to_source = {
        str(m.get("normalized_path")): _mesh_path(str(m.get("source_path")))
        for m in normalized
    }
    runtime_to_source = {
        str(m["uid"]): normalized_to_source[str(m.get("source_path"))]
        for m in baked
        if "uid" in m and str(m.get("source_path")) in normalized_to_source
    }
    refs = _object_references(record["graph"])
    if not runtime_to_source:
        reasons.append("missing_runtime_object_mapping")
    elif refs - runtime_to_source.keys():
        reasons.append("unresolved_graph_object_reference")
    if task and not scenes[task]["errors"]:
        if any(
            source not in scenes[task]["meshes"]
            for source in runtime_to_source.values()
        ):
            reasons.append("runtime_object_not_in_current_scene")
    try:
        # Compiles and normalizes using the current runtime; never calls graph.run.
        compile_agent_graph_spec(record["graph"])
        schema_valid = True
    except (ValueError, TypeError, KeyError, AttributeError, IndexError) as exc:
        schema_valid = False
        reasons.append("current_graph_schema_rejected")
        record["validation_error"] = str(exc)
    geometry_recipe = {
        "normalized_meshes": sorted(
            [
                {
                    "path": _mesh_path(str(m.get("source_path"))),
                    "sha256": m.get("source_sha256"),
                    "transform": m.get("transform"),
                    "policy": m.get("policy_version"),
                }
                for m in normalized
            ],
            key=lambda m: m["path"],
        ),
        "body_scaled_meshes": sorted(
            [
                {
                    k: m.get(k)
                    for k in (
                        "uid",
                        "section",
                        "body_scale",
                        "glb_scale",
                        "policy_version",
                    )
                }
                for m in baked
            ],
            key=lambda m: str(m["uid"]),
        ),
        "scene_description": scene_text,
    }
    return {
        "task_id": task,
        "possible_task_ids": possible,
        "robot_profile": profile_id,
        "robot_summary": robot,
        "status": "asset_matched_candidate" if not reasons else "needs_review",
        "reasons": reasons,
        "graph_schema_valid": schema_valid,
        "matched_scene_fingerprint": (
            scenes[task].get("scene_fingerprint") if task and task in matched else None
        ),
        "historical_scene_fingerprint": (
            _hash(geometry_recipe) if historical_meshes else None
        ),
        "historical_geometry": geometry_recipe,
        "object_references": sorted(refs),
        "runtime_to_source_mesh": runtime_to_source,
        "initial_pose_match": "unverified_no_historical_config_snapshot",
        "runtime_ready": False,
    }


def build_offline_task_library(
    *, log_root: Path, scene_root: Path, task_catalog: Path, output_dir: Path
) -> dict[str, Any]:
    """Extract and deduplicate history into an auditable offline candidate library.

    Output must be new/empty. Candidate matching verifies the exact source mesh
    inventory, task text, semantic arm mapping, runtime object references, and
    current graph schema. Historical poses and current robot feasibility remain
    unverified. No LLM requests or simulator execution are performed.
    """
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Output directory must be empty: {output_dir}")
    catalog = load_task_catalog(task_catalog)
    scenes = {
        task: _scene_record(scene_root, task, descriptions)
        for task, descriptions in sorted(catalog.items())
    }
    logs = sorted(log_root.glob("*/log.md"))
    if not logs:
        raise ValueError(f"No historical log.md files under {log_root}")
    entries: dict[str, dict[str, Any]] = {}
    graphs = {}
    diagnostics = []
    graph_count = 0
    invalid_count = 0
    input_manifest = []
    for path in logs:
        raw = path.read_bytes()
        log_hash = hashlib.sha256(raw).hexdigest()
        text = _ANSI.sub("", raw.decode("utf-8", errors="replace")).replace("\x00", "")
        description = _section(text, "Task description")
        scene_text = _section(text, "Scene description")
        provenance = {
            "log": path.relative_to(log_root).as_posix(),
            "log_sha256": log_hash,
            "timestamp": _field(text, "Timestamp"),
            "mode": _field(text, "mode"),
            "outcome": _field(text, "Outcome"),
            "task_description": description,
            "scene_description": scene_text,
        }
        input_manifest.append({"path": provenance["log"], "sha256": log_hash})
        found = False
        for record in extract_graphs(text):
            found = True
            graph_count += 1
            if "error" in record:
                invalid_count += 1
                diagnostics.append(
                    {**provenance, "line": record["line"], "reason": record["error"]}
                )
                continue
            graph_hash = _hash(record["graph"])
            assessment = _assess(record, description, scene_text, scenes)
            entry_id = _hash(
                {
                    "task": assessment["task_id"]
                    or assessment["possible_task_ids"]
                    or description,
                    "scene": assessment["historical_scene_fingerprint"] or log_hash,
                    "robot": [
                        assessment["robot_profile"],
                        assessment["robot_summary"],
                        record["command_robot"] or assessment["robot_profile"],
                    ],
                    "qualification": assessment["reasons"],
                    "graph": graph_hash,
                }
            )
            evidence = {
                **provenance,
                "command_robot": record["command_robot"],
                **{k: record[k] for k in ("line", "end_line", "success_counts")},
            }
            if entry_id not in entries:
                entries[entry_id] = {
                    "id": entry_id,
                    **assessment,
                    "graph_sha256": graph_hash,
                    "graph_path": f"graphs/{graph_hash}.json",
                    "observations": [],
                }
                if "validation_error" in record:
                    entries[entry_id]["validation_error"] = record["validation_error"]
            entries[entry_id]["observations"].append(evidence)
            graphs[graph_hash] = record["graph"]
        if not found:
            diagnostics.append({**provenance, "reason": "no_graph_block"})
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in entries.values():
        counts = [
            pair
            for observation in entry["observations"]
            for pair in observation["success_counts"]
        ]
        entry["historical_execution"] = {
            "reported_successes": sum(pair[0] for pair in counts),
            "reported_environments": sum(pair[1] for pair in counts),
            "reports": len(counts),
            "note": "Logged observations may include repeated runs; not an independent benchmark.",
        }
        entry["historical_execution"]["status"] = (
            "success_observed"
            if entry["historical_execution"]["reported_successes"] > 0
            else "only_failures_observed" if counts else "no_success_report"
        )
        if entry["status"] == "asset_matched_candidate":
            groups[
                f'{entry["task_id"]}/{entry["matched_scene_fingerprint"]}/{entry["robot_profile"]}'
            ].append(entry)
    selections = []
    for group, variants in sorted(groups.items()):

        def rank(entry: dict[str, Any]) -> tuple[Any, ...]:
            evidence = entry["historical_execution"]
            rate = (
                evidence["reported_successes"] / evidence["reported_environments"]
                if evidence["reported_environments"]
                else -1
            )
            return (
                rate,
                evidence["reported_successes"],
                max(o["timestamp"] for o in entry["observations"]),
                entry["id"],
            )

        selected = max(variants, key=rank)
        selections.append(
            {
                "group": group,
                "task_id": selected["task_id"],
                "robot_profile": selected["robot_profile"],
                "scene_fingerprint": selected["matched_scene_fingerprint"],
                "preferred_candidate": selected["id"],
                "variants": sorted(v["id"] for v in variants),
                "runtime_ready": False,
            }
        )
    manifest = {
        "schema_version": _SCHEMA,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "log_root": log_root.resolve().as_posix(),
        "scene_root": scene_root.resolve().as_posix(),
        "catalog_path": task_catalog.resolve().as_posix(),
        "catalog_sha256": _file_hash(task_catalog),
        "counts": {
            "logs": len(logs),
            "graph_blocks": graph_count,
            "invalid_graph_blocks": invalid_count,
            "unique_graphs": len(graphs),
            "deduplicated_entries": len(entries),
            "asset_matched_candidates": sum(
                e["status"] == "asset_matched_candidate" for e in entries.values()
            ),
            "selected_task_robot_groups": len(selections),
        },
        "limitations": [
            "Source mesh identity is verified; historical initial poses are not available.",
            "Historical success does not establish compatibility with the current robot configuration or runtime.",
            "No candidate is automatically activated or converted into task_spec_cache responses.",
        ],
        "inputs": input_manifest,
        "scenes": scenes,
        "selections": selections,
        "entries": sorted(entries.values(), key=lambda e: e["id"]),
        "diagnostics": diagnostics,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "graphs").mkdir(exist_ok=True)
    (output_dir / "scenes").mkdir(exist_ok=True)
    for graph_hash, graph in sorted(graphs.items()):
        _write_json(output_dir / "graphs" / f"{graph_hash}.json", graph)
    for task, scene in scenes.items():
        _write_json(output_dir / "scenes" / f"{task}.json", scene)
    _write_json(output_dir / "index.json", manifest)
    (output_dir / "REPORT.md").write_text(_report(manifest), encoding="utf-8")
    return manifest


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _report(manifest: dict[str, Any]) -> str:
    counts = manifest["counts"]
    lines = [
        "# 历史动作图离线任务库",
        "",
        f"生成时间（UTC）：{manifest['created_at']}",
        "",
        f"扫描 {counts['logs']} 份日志，发现 {counts['graph_blocks']} 段动作图，其中 {counts['invalid_graph_blocks']} 段 JSON 不完整或无效。",
        f"去重后有 {counts['unique_graphs']} 份图、{counts['deduplicated_entries']} 个任务/历史场景/机器人/图版本条目。",
        f"其中 {counts['asset_matched_candidates']} 个条目通过源网格、对象映射、机器人身份和当前图格式筛选。",
        "",
        "候选的初始位姿一致性、当前机械臂可达性和执行成功率仍需验证；本库未自动接入运行，也未写入任务解析缓存。",
        "日志中的 completed 不作为任务成功依据；排序仅使用各图之后明确记录的 Task success after execution 计数，其次参考时间。",
        "",
        "## 按任务与机器人筛选",
        "",
        "| 任务 | 说明 | UR5 候选 | UR10 候选 | Franka 候选 | 待复核条目 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for task, scene in manifest["scenes"].items():
        entries = [e for e in manifest["entries"] if e["task_id"] == task]
        values = [
            sum(
                e["status"] == "asset_matched_candidate" and e["robot_profile"] == p
                for e in entries
            )
            for p in ("dual_ur5", "dual_ur10", "dual_franka")
        ]
        description = scene["descriptions"].get("zh", "").replace("|", "\\|")
        lines.append(
            f"| {task} | {description} | {' | '.join(map(str, values))} | {sum(e['status'] != 'asset_matched_candidate' for e in entries)} |"
        )
    reasons = Counter(reason for e in manifest["entries"] for reason in e["reasons"])
    lines.extend(["", "## 待复核原因（一个条目可能有多个原因）", ""])
    lines.extend(f"- `{reason}`：{count}" for reason, count in reasons.most_common())
    lines.extend(
        [
            "",
            "## 每组优先复核的候选",
            "",
            "| 任务 | 机器人 | 图文件 | 历史成功/总环境报告数 | 执行证据 |",
            "|---|---|---|---:|---|",
        ]
    )
    by_id = {e["id"]: e for e in manifest["entries"]}
    for selection in manifest["selections"]:
        entry = by_id[selection["preferred_candidate"]]
        execution = entry["historical_execution"]
        lines.append(
            f"| {entry['task_id']} | {entry['robot_profile']} | [JSON]({entry['graph_path']}) | {execution['reported_successes']}/{execution['reported_environments']} | {execution['status']} |"
        )
    lines.extend(
        [
            "",
            "## 文件说明",
            "",
            "- `index.json`：全部条目、筛选依据、来源日志/行号/哈希、历史成功计数和候选索引。",
            "- `graphs/`：按内容哈希去重的原始图 JSON，未改写动作或位置参数。",
            "- `scenes/`：当前预置场景配置快照和源网格 SHA-256。实际网格引用现有 scenes 目录。",
            "- 任务文本不同的记录不会自动做语义合并；相同描述的任务优先以网格指纹消歧。",
            "- 相同图出现在不同机器人、缩放/变换或场景编辑记录中时，保留独立条目。",
            "- 运行某份图前需准备与之匹配的完整配置并校验；仅把 JSON 指向旧 agent_config 不能证明兼容。",
            "",
        ]
    )
    return "\n".join(lines)
