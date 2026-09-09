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
from collections.abc import Mapping
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from types import SimpleNamespace
from typing import Any, Iterator

from embodichain.gen_sim.action_agent_pipeline.generation.action_agent_config import (
    generate_action_agent_config_from_project,
)
from embodichain.gen_sim.action_agent_pipeline.generation.offline_task_library import (
    _scene_record,
    _hash,
    extract_graphs,
)
from embodichain.gen_sim.action_agent_pipeline.generation.robot_profiles import (
    resolve_robot_profile,
)
from embodichain.gen_sim.action_agent_pipeline.generation.task_spec_cache import (
    TaskSpecCache,
)
from embodichain.gen_sim.action_agent_pipeline.runtime.graph_compiler import (
    compile_agent_graph_from_file,
)

__all__ = ["recover_task_responses", "migrate_offline_task_cache"]


def recover_task_responses(
    library: Path, manifest: Mapping[str, Any], entry: Mapping[str, Any]
) -> dict[str, Any]:
    """Recover semantic inputs, never historical poses, offsets or robot configs."""
    if entry["status"] != "asset_matched_candidate":
        raise ValueError("Only asset-matched historical candidates can be migrated.")
    scene = manifest["scenes"][entry["task_id"]]
    current = _scene_record(
        Path(manifest["scene_root"]), entry["task_id"], scene["descriptions"]
    )
    if current.get("scene_fingerprint") != entry["matched_scene_fingerprint"]:
        raise ValueError(
            "Current scene no longer matches the offline library snapshot."
        )
    graph = json.loads((library / entry["graph_path"]).read_text(encoding="utf-8"))
    if _hash(graph) != entry["graph_sha256"]:
        raise ValueError("Historical graph digest mismatch.")
    summary = None
    origin = None
    for observation in entry["observations"]:
        log = Path(manifest["log_root"]) / observation["log"]
        raw = log.read_bytes()
        if hashlib.sha256(raw).hexdigest() != observation["log_sha256"]:
            raise ValueError(f"Historical log changed: {log}")
        text = re.sub(
            r"\x1b\[[0-?]*[ -/]*[@-~]", "", raw.decode("utf-8", errors="replace")
        ).replace("\x00", "")
        record = next(
            (r for r in extract_graphs(text) if r["line"] == observation["line"]), None
        )
        if (
            not record
            or "error" in record
            or _hash(record["graph"]) != entry["graph_sha256"]
        ):
            raise ValueError("Historical graph provenance mismatch.")
        prefix = "\n".join(text.splitlines()[: observation["line"] - 1])
        if "Generation summary:" not in prefix:
            continue
        summary = {}
        for line in (
            prefix.rsplit("Generation summary:", 1)[-1].strip("\n").splitlines()
        ):
            if not line.startswith("  "):
                break
            key, sep, value = line.strip().partition(": ")
            if not sep:
                continue
            try:
                summary[key] = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                summary[key] = value
        origin = {k: observation[k] for k in ("log", "log_sha256", "line", "end_line")}
        break
    if summary is None:
        raise ValueError("No recoverable generation summary.")
    uid = {
        runtime: scene["source_uids"][mesh]
        for runtime, mesh in entry["runtime_to_source_mesh"].items()
    }
    route = summary["task_route"]["route"]
    picks = {
        a["target_object"]["obj_name"]: a["robot_name"].replace("_arm", "")
        for edge in graph["edges"]
        for a in (edge.get("left_arm_action"), edge.get("right_arm_action"))
        if a and a["atomic_action_class"] == "PickUp"
    }
    if route == "object_manipulation":
        if summary["mode"] == "coordinated_pickment":
            spec = {
                "manipulations": [
                    {
                        "intent": "coordinated_pickment",
                        "moved_object": uid[summary["moved_object"]],
                        "reference_object": "self",
                        "goal_relation": summary["relation"],
                        "arm": "auto",
                        "direction": summary["direction"],
                        "terminal_behavior": summary["terminal_behavior"],
                        "orientation_goal": summary["orientation_goal"],
                        "orientation_axis": summary["orientation_axis"],
                        "payloads": [
                            {"object": uid[p], "arm": picks[p], "slot": picks[p]}
                            for p in summary["payloads"]
                        ],
                    }
                ]
            }
        else:
            spec = {
                "manipulations": [
                    {
                        "intent": p["intent"],
                        "moved_object": uid[p["moved_object"]],
                        "reference_object": uid[p["reference_object"]],
                        "goal_relation": p["relation"],
                        "arm": p["active_arm"].replace("_arm", ""),
                        "orientation_goal": p["orientation_goal"],
                        "orientation_axis": p["orientation_axis"],
                        "hover_height": p.get("hover_height", 0.1),
                    }
                    for p in summary["manipulations"]
                ]
            }
    elif route == "stacking":
        order = [uid[p] for p in summary["bottom_to_top"]]
        spec = {
            "objects": order,
            "bottom_to_top": order,
            "stack_mode": summary["stack_mode"],
            "order_by": summary["order_by"],
            "anchor": (
                {"type": "object", "object": uid[summary["anchor_object"]]}
                if summary["anchor"] == "object"
                else summary["anchor"]
            ),
        }
    elif route == "arrangement_line":
        if summary["spatial_direction"] not in {"left_to_right", "right_to_left"}:
            raise ValueError("Unsupported historical arrangement direction.")
        placements = sorted(
            summary["placements"],
            key=lambda p: p["slot_index"],
            reverse=summary["spatial_direction"] == "left_to_right",
        )
        spec = {
            "objects": [uid[p["object"]] for p in placements],
            "object_categories": {uid[p["object"]]: p["category"] for p in placements},
            "category_order": summary["category_order"],
            "order_by": summary["order_by"],
            "order_direction": summary["order_direction"],
            "line_axis": summary["axis"],
            "anchor": summary["anchor"],
        }
    else:
        raise ValueError(f"Unsupported historical route: {route}")
    return {
        "responses": {"task_router": deepcopy(summary["task_route"]), route: spec},
        "provenance": {
            "source": "offline_history_semantic_reconstruction",
            "entry_id": entry["id"],
            "task_id": entry["task_id"],
            "scene_fingerprint": entry["matched_scene_fingerprint"],
            "graph_sha256": entry["graph_sha256"],
            "origin": origin,
            "historical_robot": entry["robot_profile"],
            "note": "Source object IDs and semantic intent recovered; historical geometry and robot parameters discarded.",
        },
    }


@contextmanager
def _cache_directory(directory: Path) -> Iterator[None]:
    keys = ("EMBODICHAIN_TASK_SPEC_CACHE_DIR", "EMBODICHAIN_TASK_SPEC_CACHE")
    old = {key: os.environ.get(key) for key in keys}
    os.environ[keys[0]] = str(directory)
    os.environ[keys[1]] = "on"
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _generation_kwargs(scene: Path) -> dict[str, Any]:
    # Match the CLI used by Gradio, including automatic Prompt2Scene alignment.
    from embodichain.gen_sim.action_agent_pipeline.cli.generate_action_agent_config import (
        _resolve_source_alignment,
        _resolve_source_scene_body_scale_mode,
    )

    args = SimpleNamespace(
        gym_project=str(scene),
        source_scene_body_scale_mode=None,
        preserve_source_target_body_scale=False,
        preserve_source_scene_geometry=None,
        load_source_meshes_directly=None,
        source_scene_z_rotation_degrees=None,
        source_mesh_x_rotation_degrees=None,
    )
    return {
        **_resolve_source_alignment(args),
        "source_scene_body_scale_mode": _resolve_source_scene_body_scale_mode(args),
    }


def _validate_generated(paths: Any, profile: str) -> dict[str, Any]:
    from embodichain.lab.sim.cfg import RobotCfg

    compile_agent_graph_from_file(paths.task_graph)
    config = json.loads(paths.gym_config.read_text())
    robot = RobotCfg.from_dict(config["robot"])
    selected = resolve_robot_profile(profile)
    extensions = config["env"]["extensions"]
    if (
        extensions["agent_robot_profile"] != selected.id
        or extensions["agent_arm_slots"] != selected.summary()["agent_arm_slots"]
    ):
        raise ValueError("Generated robot profile or arm mapping mismatch.")
    for slot in selected.agent_arm_slots.values():
        if (
            slot["arm"] not in robot.control_parts
            or slot["eef"] not in robot.control_parts
        ):
            raise ValueError(
                "Generated robot is missing an arm or gripper control part."
            )
    return {
        "gym_config": str(paths.gym_config),
        "agent_config": str(paths.agent_config),
        "task_graph": str(paths.task_graph),
        "mode": paths.summary.get("mode"),
    }


def migrate_offline_task_cache(
    *,
    library: Path,
    output_dir: Path,
    cache_dir: Path,
    profiles: tuple[str, ...] = ("dual_ur5", "dual_ur10", "dual_franka"),
) -> dict[str, Any]:
    """Validate recovered semantics for all profiles/languages before publication.

    The live API is never used. Current geometry/config generation and graph
    compilation run in full; this is not a simulation-success certification.
    Existing matching cache files are backed up before replacement.
    """
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError("Migration output must be a new or empty directory.")
    profiles = tuple(resolve_robot_profile(p).id for p in profiles)
    if not profiles or len(set(profiles)) != len(profiles):
        raise ValueError("Robot profiles must be nonempty and unique.")
    manifest = json.loads((library / "index.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != "offline_task_library_v1":
        raise ValueError("Unsupported library schema.")
    output_dir.mkdir(parents=True, exist_ok=True)
    staging_cache = output_dir / "staging_cache"
    rows = []
    recovered = {}
    errors = {}
    published = []
    for task, scene_record in sorted(manifest["scenes"].items()):
        candidates = [
            e
            for e in manifest["entries"]
            if e["task_id"] == task and e["status"] == "asset_matched_candidate"
        ]
        if not candidates:
            errors[task] = "No matched candidate"
            continue

        def rank(e):
            h = e["historical_execution"]
            return (
                h["reported_successes"] > 0,
                h["reported_successes"] / max(h["reported_environments"], 1),
                h["reported_successes"],
                e["id"],
            )

        try:
            recovered[task] = recover_task_responses(
                library, manifest, max(candidates, key=rank)
            )
        except (ValueError, KeyError, TypeError, OSError) as exc:
            errors[task] = str(exc)
            continue
        scene = Path(manifest["scene_root"]) / task / "gym_export"
        kwargs = _generation_kwargs(scene)
        task_rows = []
        with _cache_directory(staging_cache):
            for language, description in sorted(scene_record["descriptions"].items()):
                for profile in profiles:
                    row = {"task": task, "language": language, "robot": profile}
                    try:
                        paths = generate_action_agent_config_from_project(
                            scene,
                            output_dir / "configs" / task / profile / language,
                            task_name="current",
                            task_description=description,
                            robot_profile=profile,
                            task_spec_responses=recovered[task]["responses"],
                            task_spec_provenance=recovered[task]["provenance"],
                            **kwargs,
                        )
                        row.update(
                            _validate_generated(paths, profile), status="validated"
                        )
                    except Exception as exc:
                        row.update(
                            status="failed", error=f"{type(exc).__name__}: {exc}"
                        )
                    rows.append(row)
                    task_rows.append(row)
                    print(
                        json.dumps(
                            {
                                k: row[k]
                                for k in ("task", "language", "robot", "status")
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
        if not all(r["status"] == "validated" for r in task_rows):
            errors[task] = (
                "At least one robot/language configuration failed; task cache not published."
            )
            continue
        # Stage files include explicit provenance; publish only this verified task.
        staged = {}
        for path in staging_cache.glob("*.json"):
            entry = json.loads(path.read_text())
            if entry.get("provenance", {}).get("task_id") == task:
                entry["provenance"]["validated_profiles"] = list(profiles)
                entry["provenance"]["validated_languages"] = sorted(
                    scene_record["descriptions"]
                )
                entry["provenance"][
                    "validation"
                ] = "current_config_geometry_and_graph_compile"
                staged[path.stem] = entry
        expected = 2 * len(scene_record["descriptions"])
        if len(staged) != expected:
            errors[task] = (
                f"Expected {expected} staged cache entries, got {len(staged)}"
            )
            continue
        with _cache_directory(cache_dir):
            destination = TaskSpecCache(
                scene_dir=scene,
                source_config=json.loads((scene / "gym_config.json").read_text()),
            )
            for key in staged:
                existing = cache_dir / f"{key}.json"
                if existing.exists():
                    backup = output_dir / "cache_backup" / existing.name
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(existing, backup)
            destination.pending.update(staged)
            destination.commit()
            for key, entry in staged.items():
                if destination._read(key) != entry["response"]:
                    raise OSError(f"Failed to publish cache entry {key}")
            published.extend(staged)
            # Empty offline responses guarantee no API fallback in the live-cache pass.
            for row in task_rows:
                try:
                    paths = generate_action_agent_config_from_project(
                        scene,
                        Path(row["gym_config"]).parent,
                        task_name="current",
                        task_description=scene_record["descriptions"][row["language"]],
                        robot_profile=row["robot"],
                        task_spec_responses={},
                        overwrite=True,
                        **kwargs,
                    )
                    _validate_generated(paths, row["robot"])
                    row["live_cache_only"] = True
                except Exception as exc:
                    row["live_cache_only"] = False
                    row["live_cache_error"] = f"{type(exc).__name__}: {exc}"
            if not all(row.get("live_cache_only") for row in task_rows):
                for key in staged:
                    target = cache_dir / f"{key}.json"
                    backup = output_dir / "cache_backup" / target.name
                    if backup.exists():
                        temporary = target.with_suffix(".restore")
                        shutil.copy2(backup, temporary)
                        os.replace(temporary, target)
                    else:
                        target.unlink(missing_ok=True)
                published = [key for key in published if key not in staged]
                errors[task] = (
                    "Live-cache-only validation failed; task cache rolled back."
                )
        _write_report(
            output_dir, rows, errors, published, recovered, cache_dir, profiles
        )
    return _write_report(
        output_dir, rows, errors, published, recovered, cache_dir, profiles
    )


def _write_report(
    output: Path,
    rows: list,
    errors: dict,
    published: list,
    recovered: dict,
    cache_dir: Path,
    profiles: tuple,
) -> dict:
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "cache_dir": str(cache_dir),
        "profiles": list(profiles),
        "published_entries": sorted(published),
        "recovered": recovered,
        "rows": rows,
        "errors": errors,
        "simulation_tested": False,
        "config_passes": sum(r["status"] == "validated" for r in rows),
        "live_cache_only_passes": sum(r.get("live_cache_only", False) for r in rows),
    }
    (output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    lines = [
        "# 历史任务解析缓存迁移",
        "",
        f"生成时间：{report['created_at']}",
        "",
        f"发布缓存条目：{len(published)}；配置校验通过：{report['config_passes']}/{len(rows)}；正式缓存无 API 回退验证通过：{report['live_cache_only_passes']}/{len(rows)}。",
        "",
        "验证包含当前场景几何重算、配置生成、机器人控制部件/臂映射和动作图编译；不代表仿真执行成功。",
        "",
        "| Task | UR5（中/英） | UR10（中/英） | Franka（中/英） |",
        "|---|---|---|---|",
    ]
    for task in sorted(set(recovered) | set(errors)):
        cells = []
        for profile in profiles:
            cells.append(
                " / ".join(
                    (
                        "通过"
                        if any(
                            r["task"] == task
                            and r["robot"] == profile
                            and r["language"] == lang
                            and r.get("live_cache_only")
                            for r in rows
                        )
                        else "未通过"
                    )
                    for lang in ("zh", "en")
                )
            )
        lines.append(f"| {task} | {' | '.join(cells)} |")
    lines += ["", "## 未解决问题", ""] + [
        f"- {task}: {error}" for task, error in errors.items()
    ]
    lines += [
        "",
        "`report.json` 保留语义重建结果、来源、生成配置路径和逐项错误。已存在的缓存替换前保存在 `cache_backup/`。",
        "",
    ]
    (output / "REPORT.md").write_text("\n".join(lines))
    return report
