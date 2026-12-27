# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Robot-free RoboCasa365 MJCF-to-USD converter with CC BY 4.0 provenance."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any
import xml.etree.ElementTree as ET

__all__ = [
    "ROBOCASA_PRESET_TO_TASK",
    "ROBOT_NAME_PREFIXES",
    "prepare_robocasa_robot_free_scene",
    "strip_robot_from_mjcf",
]

ROBOCASA_PRESET_TO_TASK: Mapping[str, str] = {
    "open_microwave": "OpenMicrowave",
    "collect_washing": "CollectWashingSupplies",
    "set_bowls": "SetBowlsForSoup",
    "load_fridge": "LoadPreparedFood",
}

ROBOT_NAME_PREFIXES: tuple[str, ...] = (
    "robot0",
    "mobilebase0",
    "gripper0",
    "mount0",
)

_FALLBACK_ATTRIBUTION = """# RoboCasa365 Scene Assets Attribution

This converted robot-free scene bundle derives from public RoboCasa365
(NVIDIA / UT Austin) kitchen scene layouts and assets distributed under the
Creative Commons Attribution 4.0 International (CC BY 4.0) license.

Original robot bodies (`robot0`, `mobilebase0`, `gripper0`) were stripped prior
to MuJoCo-to-USD conversion so any EmbodiChain robot embodiment can be mounted
at the extracted `robot_mount_mobile` anchor.
"""


def _is_robot_identifier(name: str | None) -> bool:
    if not name:
        return False
    return any(
        name == prefix or name.startswith(f"{prefix}_")
        for prefix in ROBOT_NAME_PREFIXES
    )


def _parse_vec(raw: str | None, default: tuple[float, ...]) -> tuple[float, ...]:
    if not raw:
        return default
    parts = [float(token) for token in raw.split()]
    if len(parts) != len(default):
        return default
    return tuple(parts)


def strip_robot_from_mjcf(
    xml_root: ET.Element,
) -> tuple[ET.Element, dict[str, Any]]:
    """Strip PandaOmron/mobile-base robot subtrees from a RoboCasa MJCF tree.

    Args:
        xml_root: Parsed ``<mujoco>`` root element.

    Returns:
        ``(cleaned_root, summary)`` where ``cleaned_root`` is a deep copy with
        all ``robot0*`` / ``mobilebase0*`` / ``gripper0*`` bodies, joints,
        actuators, sensors, tendons, equalities, and contacts removed, and
        ``summary`` records the preserved robot spawn pose plus remaining
        articulated fixture joints and free bodies.
    """
    cleaned = deepcopy(xml_root)
    removed_bodies: set[str] = set()
    removed_joints: set[str] = set()
    removed_sites: set[str] = set()
    removed_geoms: set[str] = set()
    robot_spawn_pos: tuple[float, float, float] = (0.0, -1.2, 0.0)
    robot_spawn_quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    found_spawn = False

    def _collect_subtree_ids(node: ET.Element) -> None:
        for elem in node.iter():
            name = elem.get("name")
            if not name:
                continue
            if elem.tag == "body":
                removed_bodies.add(name)
            elif elem.tag == "joint":
                removed_joints.add(name)
            elif elem.tag == "site":
                removed_sites.add(name)
            elif elem.tag == "geom":
                removed_geoms.add(name)

    def _prune_bodies(parent: ET.Element) -> None:
        nonlocal robot_spawn_pos, robot_spawn_quat_wxyz, found_spawn
        for child in list(parent):
            if child.tag == "body" and _is_robot_identifier(child.get("name")):
                if not found_spawn:
                    pos = _parse_vec(child.get("pos"), (0.0, -1.2, 0.0))
                    quat = _parse_vec(child.get("quat"), (1.0, 0.0, 0.0, 0.0))
                    robot_spawn_pos = (pos[0], pos[1], 0.0)
                    robot_spawn_quat_wxyz = (quat[0], quat[1], quat[2], quat[3])
                    found_spawn = True
                _collect_subtree_ids(child)
                parent.remove(child)
            else:
                _prune_bodies(child)

    worldbody = cleaned.find("worldbody")
    if worldbody is not None:
        _prune_bodies(worldbody)
        # Also remove robot-owned cameras/sites directly attached under worldbody.
        for child in list(worldbody):
            if _is_robot_identifier(child.get("name")):
                _collect_subtree_ids(child)
                worldbody.remove(child)

    removed_all = removed_bodies | removed_joints | removed_sites | removed_geoms

    def _references_removed(elem: ET.Element) -> bool:
        for attr_val in elem.attrib.values():
            if attr_val in removed_all or _is_robot_identifier(attr_val):
                return True
        for sub in elem:
            if _references_removed(sub):
                return True
        return False

    removed_counts: dict[str, int] = {}
    for section_name in ("actuator", "sensor", "tendon", "equality", "contact"):
        section = cleaned.find(section_name)
        if section is None:
            continue
        count = 0
        for child in list(section):
            if _references_removed(child):
                section.remove(child)
                count += 1
        removed_counts[section_name] = count

    asset_section = cleaned.find("asset")
    removed_assets = 0
    if asset_section is not None:
        for child in list(asset_section):
            fname = child.get("file", "")
            cname = child.get("name", "")
            if (
                _is_robot_identifier(cname)
                or "/robosuite/" in fname
                or "robosuite/models/assets" in fname
            ):
                asset_section.remove(child)
                removed_assets += 1

    # Extract remaining kitchen joints and movable free bodies.
    remaining_joints: list[dict[str, Any]] = []
    remaining_free_bodies: list[dict[str, Any]] = []
    if worldbody is not None:
        for body in worldbody.iter("body"):
            bname = body.get("name") or ""
            for jnt in body.findall("joint"):
                jname = jnt.get("name") or ""
                jtype = jnt.get("type", "hinge")
                if jtype == "free":
                    pos = _parse_vec(body.get("pos"), (0.0, 0.0, 0.0))
                    remaining_free_bodies.append(
                        {"uid": bname, "joint": jname, "pos": list(pos)}
                    )
                else:
                    raw_range = jnt.get("range")
                    limits = (
                        [float(x) for x in raw_range.split()[:2]]
                        if raw_range and len(raw_range.split()) >= 2
                        else None
                    )
                    remaining_joints.append(
                        {
                            "name": jname,
                            "body": bname,
                            "joint_type": (
                                "prismatic" if jtype == "slide" else "revolute"
                            ),
                            "limits": limits,
                        }
                    )

    # Convert MJCF wxyz quat to xyzw for SceneAnchorSpec.
    qw, qx, qy, qz = robot_spawn_quat_wxyz
    summary: dict[str, Any] = {
        "removed_bodies": sorted(removed_bodies),
        "removed_joints": sorted(removed_joints),
        "removed_assets": removed_assets,
        "removed_section_items": removed_counts,
        "robot_spawn_pos": list(robot_spawn_pos),
        "robot_spawn_quat_xyzw": [qx, qy, qz, qw],
        "remaining_joints": remaining_joints,
        "remaining_free_bodies": remaining_free_bodies,
    }
    return cleaned, summary


def _find_examples_robocasa_dir() -> Path | None:
    """Locate ``examples/sim/robocasa365`` in the repository checkout if present."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        candidate = parent / "examples" / "sim" / "robocasa365"
        if (candidate / "_sources.py").is_file() and (
            candidate / "_prepare.py"
        ).is_file():
            return candidate
    return None


def _load_module_from_path(name: str, file_path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from {file_path}.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _scene_cache_dir(data_root: Path, preset: str) -> Path:
    return data_root / "robocasa365_scenes" / f"v1-{preset}"


def _find_converter_python(robocasa_cache_root: Path, sources_mod: Any) -> Path:
    # Reuse any pre-installed converter-py312 venv inside the robocasa365 cache
    # to avoid re-creating venvs when already provisioned.
    for candidate in sorted(robocasa_cache_root.glob("v1-*/converter-py*/bin/python")):
        if candidate.is_file():
            return candidate.resolve()
    bundle_cache = robocasa_cache_root / sources_mod._BUNDLE_VERSION
    bundle_cache.mkdir(parents=True, exist_ok=True)
    return sources_mod._converter(bundle_cache)


def prepare_robocasa_robot_free_scene(
    preset: str,
    *,
    data_root: Path,
    offline: bool = False,
) -> dict[str, Any]:
    """Ensure a robot-free RoboCasa365 USD bundle exists under ``data_root``.

    Preserves upstream ``ATTRIBUTION.md`` and ``LICENSES/`` (CC BY 4.0) beside
    the converted ``KitchenScene.usdc`` and ``scene_meta.json``.
    """
    if preset not in ROBOCASA_PRESET_TO_TASK:
        raise ValueError(
            f"Unknown RoboCasa365 preset {preset!r}. "
            f"Supported: {sorted(ROBOCASA_PRESET_TO_TASK)}."
        )
    task = ROBOCASA_PRESET_TO_TASK[preset]
    output = _scene_cache_dir(data_root, preset)
    usd_path = output / "KitchenScene.usdc"
    meta_path = output / "scene_meta.json"
    if usd_path.is_file() and meta_path.is_file():
        return {
            "usd_path": usd_path.resolve(),
            "meta_path": meta_path.resolve(),
            "meta": json.loads(meta_path.read_text(encoding="utf-8")),
            "attribution_path": (output / "ATTRIBUTION.md").resolve(),
        }

    if offline:
        raise FileNotFoundError(
            f"Robot-free RoboCasa365 scene {preset!r} is not cached at {output}. "
            "Run 'embodichain playground scene prepare robocasa-kitchen "
            f'--scene-params \'{{"task_preset":"{preset}"}}\'\' without --offline.'
        )

    examples_dir = _find_examples_robocasa_dir()
    if examples_dir is None:
        raise FileNotFoundError(
            "Could not locate examples/sim/robocasa365 pinned source index "
            f"needed to download RoboCasa365 task {task!r}."
        )

    import mujoco as mj
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor

    sources_mod = _load_module_from_path(
        "_embodichain_robocasa_sources", examples_dir / "_sources.py"
    )
    prepare_mod = _load_module_from_path(
        "_embodichain_robocasa_prepare", examples_dir / "_prepare.py"
    )

    robocasa_root = data_root / "robocasa365"
    bundle_cache = robocasa_root / sources_mod._BUNDLE_VERSION
    bundle_cache.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)

    task_spec = sources_mod._TASKS[task]
    converter_python = _find_converter_python(robocasa_root, sources_mod)

    with (
        tempfile.TemporaryDirectory(dir=output.parent) as tmp_dir,
        ThreadPoolExecutor(max_workers=8) as pool,
    ):
        working = Path(tmp_dir)
        members: dict[str, bytes] = {}
        groups = list(sources_mod._range_groups(task_spec["members"]))
        for payloads in pool.map(
            lambda group: dict(sources_mod._read_range(task_spec, group)), groups
        ):
            members.update(payloads)

        xml_raw, ep_meta, states, _actions = prepare_mod._read_episode(
            members.__getitem__, task_spec["episode"], task
        )
        cleaned_xml, strip_summary = strip_robot_from_mjcf(xml_raw)

        # Resolve only remaining non-robot asset references from RoboCasa cache.
        files = {
            "/".join(prepare_mod._source_asset(filename))
            for node in cleaned_xml.iter()
            if (filename := node.get("file")) is not None
        }
        assets_dir = bundle_cache / "assets"
        assets_dir.mkdir(parents=True, exist_ok=True)
        sources_mod._cache_assets(files, assets_dir, working / "staging", pool)

        prepare_mod._resolve_source_files(
            cleaned_xml, assets_dir / "robocasa", assets_dir / "robosuite"
        )
        cleaned_xml.set("model", "KitchenScene")
        prepare_mod._serialise_multi_joint_bodies(cleaned_xml)
        for material in cleaned_xml.iter("material"):
            for attr in ("metallic", "shininess"):
                value = material.get(attr)
                if value is not None and float(value) != -1:
                    material.set(attr, str(np.clip(float(value), 0.0, 1.0)))
        prepare_mod._prepare_textures(cleaned_xml, working)

        source_xml = working / "kitchen_scene.xml"
        ET.ElementTree(cleaned_xml).write(source_xml, encoding="unicode")
        bundle = working / "bundle"
        subprocess.run(
            [
                str(converter_python.absolute()),
                "-I",
                "-m",
                "mujoco_usd_converter",
                str(source_xml),
                str(bundle),
                "--no-layer-structure",
                "--no-openpbr",
            ],
            check=True,
        )
        converted_model = mj.MjModel.from_xml_path(str(source_xml))
        converted_usd = bundle / "KitchenScene.usdc"
        prepare_mod._normalise_usd(converted_usd, converted_model)

        # Compute accurate world positions of fixtures and free objects via mj_forward.
        mj_data = mj.MjData(converted_model)
        mj.mj_forward(converted_model, mj_data)
        free_bodies_world: list[dict[str, Any]] = []
        for idx, jtype in enumerate(converted_model.jnt_type):
            if int(jtype) == int(mj.mjtJoint.mjJNT_FREE):
                body_id = int(converted_model.jnt_bodyid[idx])
                bname = converted_model.body(body_id).name
                pos = mj_data.xpos[body_id].tolist()
                w, x, y, z = map(float, mj_data.xquat[body_id])
                free_bodies_world.append(
                    {"uid": bname, "pos": pos, "quat_xyzw": [x, y, z, w]}
                )

        # Compute fixture target point if available for camera framing.
        fixture_refs = ep_meta.get("fixture_refs", {})
        focus_pos = [0.0, 0.0, 0.9]
        for ref_name in fixture_refs.values():
            if not isinstance(ref_name, str):
                continue
            for bid in range(1, converted_model.nbody):
                if converted_model.body(bid).name.startswith(ref_name):
                    focus_pos = mj_data.xpos[bid].tolist()
                    break

        spawn_pos = strip_summary["robot_spawn_pos"]
        spawn_quat = strip_summary["robot_spawn_quat_xyzw"]
        # Frame camera slightly behind and above the robot mount looking toward focus.
        cam_eye = [
            float(spawn_pos[0]) + 1.15,
            float(spawn_pos[1]) - 1.35,
            1.85,
        ]
        cam_target = [
            float(focus_pos[0]),
            float(focus_pos[1]),
            max(0.85, float(focus_pos[2])),
        ]

        scene_meta = {
            "schema": "embodichain.robocasa-scene/v1",
            "preset": preset,
            "task": task,
            "episode": int(task_spec["episode"]),
            "archive_sha256": str(task_spec["sha256"]),
            "layout_id": ep_meta.get("layout_id"),
            "style_id": ep_meta.get("style_id"),
            "instruction": ep_meta.get("lang"),
            "license": "CC-BY-4.0",
            "robot_stripped": True,
            "removed_body_count": len(strip_summary["removed_bodies"]),
            "anchors": {
                "robot_mount_mobile": {
                    "pos": spawn_pos,
                    "quat_xyzw": spawn_quat,
                    "role": "robot_mount",
                },
                "fixture_focus": {
                    "pos": focus_pos,
                    "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
                    "role": "workspace",
                },
                "camera_overview": {
                    "pos": cam_eye,
                    "quat_xyzw": [0.0, 0.0, 0.0, 1.0],
                    "role": "camera_view",
                },
            },
            "camera_eye": cam_eye,
            "camera_target": cam_target,
            "joints": strip_summary["remaining_joints"],
            "free_bodies": free_bodies_world,
        }
        (bundle / "scene_meta.json").write_text(
            json.dumps(scene_meta, indent=2) + "\n", encoding="utf-8"
        )
        attr_src = examples_dir / "ATTRIBUTION.md"
        if attr_src.is_file():
            shutil.copyfile(attr_src, bundle / "ATTRIBUTION.md")
        else:
            (bundle / "ATTRIBUTION.md").write_text(
                _FALLBACK_ATTRIBUTION, encoding="utf-8"
            )
        licenses_src = examples_dir / "LICENSES"
        if licenses_src.is_dir():
            shutil.copytree(licenses_src, bundle / "LICENSES")
        if output.exists():
            shutil.rmtree(output)
        os.rename(bundle, output)

    return {
        "usd_path": usd_path.resolve(),
        "meta_path": meta_path.resolve(),
        "meta": json.loads(meta_path.read_text(encoding="utf-8")),
        "attribution_path": (output / "ATTRIBUTION.md").resolve(),
    }
