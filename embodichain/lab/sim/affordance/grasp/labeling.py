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

"""Generate object-local TCP poses for a mesh and a parallel-jaw gripper URDF.

Drop the object into stable table placements, sample antipodal candidates from
upper-hemisphere approach directions and test them in parallel with GraspValidator.
Pose NMS retains distinct successful grasps as object-local 4×4 TCP transforms.
Both formats include opening widths in metres and the tested closing commands.
Full evidence adds placements, directions and hold and disturbance measurements.
"""

from __future__ import annotations

from collections.abc import Callable
import fcntl
import hashlib
from itertools import islice
import json
import math
import time
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import torch

from embodichain.lab.sim.cfg import RigidObjectCfg
from embodichain.lab.sim.utility._gripper_setup import _resolve_hand
from embodichain.lab.sim.cfg.gripper import ParallelJawGripperCfg
from embodichain.lab.sim.affordance.grasp.grasp_validation import GraspValidator
from embodichain.lab.sim.utility.gripper_geometry import (
    build_gripper_collision_geometry,
    grasp_generator_parameters,
)
from embodichain.robot_registry import resolve_gripper_defaults
from embodichain.toolkits.graspkit.pg_grasp import (
    AntipodalGraspPoseGenerator,
    AntipodalGraspPoseGeneratorCfg,
    GraspAnnotationCfg,
    ParallelJawGraspCollisionCfg,
)
from .cache import _authored_label_mask, _compact_fields, _target_digest
from .config import (
    DEFAULT_PRELOAD_RATIO,
    VALIDATION_REVISION,
    GraspSamplingCfg,
    _closing_policy,
    _normalize_validation_directions,
    _validation_physics_config,
)

__all__ = ["label_grasps"]


def _label_scene_inputs(
    config: dict, mesh_path: Path, urdf: Path
) -> tuple[RigidObjectCfg, str | ParallelJawGripperCfg, dict]:
    """Build the validator's target, hand and trial settings for labeling or replay."""
    hand, options = _resolve_hand(config["gripper"], urdf)
    if "validation_physics_config" in config:
        options["physics_config"] = config["validation_physics_config"]
    rigid = dict(config.get("rigid", {}))
    if (
        rigid.get("body_type", "dynamic") != "dynamic"
        or rigid.get("source") is not None
        or rigid.get("semantic_shape") is not None
    ):
        raise ValueError(
            "Labels require a dynamic target using the given mesh for sampling and simulation"
        )
    shape = dict(rigid.pop("shape", {}), fpath=str(mesh_path), shape_type="Mesh")
    rigid.setdefault("init_pos", (0.0, 0.0, 0.25))
    obj = RigidObjectCfg.from_dict(
        dict(rigid, shape=shape, body_type="dynamic", uid="target")
    )
    return (
        obj,
        hand,
        dict(
            gripper_urdf=urdf,
            physics=config.get("physics", "default"),
            close_wait_steps=config.get("close_wait_steps", 60),
            enable_disturbance=config.get("enable_disturbance", True),
            **options,
        ),
    )


def _generator(v, urdf, sampling, clearance, *, generator_settings=None):
    settings = generator_settings or {}
    hand = v.cfg
    description = {
        name: getattr(hand, name)
        for name in (
            "model_id",
            "root_link",
            "collision_links",
            "default_root_from_tcp",
            "root_from_contact_frame",
            "joint_commands",
            "control_parts",
            "qpos_limits",
            "min_opening_width",
            "max_opening_width",
        )
    }
    geometry = build_gripper_collision_geometry(
        description | {"fpath": str(urdf)},
        point_spacing=settings.get("point_spacing", 0.012),
    )
    algorithm = dict(
        sample_count=sampling.sample_count,
        max_candidates=sampling.candidates_per_direction,
        approach_direction_samples=1,
        approach_alignment_angle=math.radians(sampling.approach_tolerance_deg),
    )
    algorithm.update(settings.get("algorithm", {}))
    return AntipodalGraspPoseGenerator(
        **grasp_generator_parameters(description),
        collision_geometry=geometry,
        algorithm_cfg=AntipodalGraspPoseGeneratorCfg(**algorithm),
        collision_cfg=ParallelJawGraspCollisionCfg(
            **(settings.get("collision", {}) | {"collision_threshold": clearance})
        ),
        annotation_cfg=GraspAnnotationCfg(disk_cache=False),
    )


def _directions(rng, count, requested: object = None) -> torch.Tensor:
    if requested is not None:
        return torch.from_numpy(_normalize_validation_directions(requested))
    # u points from the grasp towards the upper hemisphere; -u is hand travel.
    z = rng.uniform(0, 1, count)
    phi = rng.uniform(0, 2 * np.pi, count)
    r = np.sqrt(1 - z**2)
    return -torch.tensor(
        np.stack((r * np.cos(phi), r * np.sin(phi), z), axis=1), dtype=torch.float32
    )


def _drop_rotations(cfg, rng):
    if cfg.support_up_axis is None:
        return Rotation.random(cfg.max_drops, random_state=rng).as_matrix()
    up = np.asarray(cfg.support_up_axis, dtype=float)
    up = up / np.linalg.norm(up)
    x, y, z = np.eye(3)
    targets = (z, x, -z)
    alignments = Rotation.concatenate(
        [Rotation.align_vectors(target[None], up[None])[0] for target in targets]
    )
    align = alignments[np.arange(cfg.max_drops) % len(targets)]
    yaw, spin = rng.uniform(-np.pi, np.pi, size=(2, cfg.max_drops, 1))
    tilt = rng.uniform(-0.12, 0.12, size=(cfg.max_drops, 1))
    return (
        Rotation.from_rotvec(yaw * z)
        * Rotation.from_rotvec(tilt * y)
        * align
        * Rotation.from_rotvec(spin * up)
    ).as_matrix()


def _support_modes(poses, centers, vertices, up_axis):
    # The table normal is world +Z. Its object-frame coordinates are row 2 of R.
    normals = poses[:, 2, :3].double()
    vertices = vertices.cpu().double()
    diameter = (vertices.amax(0) - vertices.amin(0)).norm().item()
    modes, regions = [], []
    representatives = []
    if up_axis is not None:
        up = torch.nn.functional.normalize(
            torch.as_tensor(up_axis, dtype=normals.dtype), dim=0
        )
    for normal, center in zip(normals, centers, strict=True):
        region = next(
            (
                i
                for i, (n, c) in enumerate(representatives)
                if n @ normal >= math.cos(math.radians(20))
                and (center - c).norm() <= max(0.002, diameter * 0.12)
            ),
            len(representatives),
        )
        if region == len(representatives):
            representatives.append((normal, center))
        if up_axis is None:
            mode = f"support_{region}"
        else:
            cosine = float(normal @ up)
            mode = "side_lying"
            if abs(cosine) >= math.cos(math.pi / 4):
                mode = "upright" if cosine > 0 else "inverted"
        modes.append(mode)
        regions.append(region)
    return modes, regions


def _placements(v, cfg, rng):
    rotations = _drop_rotations(cfg, rng)
    batch_size = v.sim.num_envs
    batches = [
        v.drop_objects(
            rotations[i : i + batch_size],
            cfg.drop_height_m,
            return_support_centers=True,
        )
        for i in range(0, len(rotations), batch_size)
    ]
    settled, centers = (torch.cat(field) for field in zip(*batches, strict=True))
    if not len(settled):
        raise RuntimeError(
            f"No supported, stable placement after {len(rotations)} drops"
        )
    vertices, _ = v.obj.get_semantic_mesh([0])
    modes, regions = _support_modes(settled, centers, vertices[0], cfg.support_up_axis)
    settled_rotations = settled[:, :3, :3].numpy()
    quats = Rotation.from_matrix(settled_rotations).as_quat()
    # Measure yaw with the same object-fixed tangent for every pose in a region.
    # Choosing its least vertical basis axis keeps the horizontal projection nonzero.
    regions = np.asarray(regions)
    _, first = np.unique(regions, return_index=True)
    tangent = np.abs(settled_rotations[first, 2]).argmin(axis=1)[regions]
    headings = settled_rotations[np.arange(len(settled)), :2, tangent]
    headings /= np.linalg.norm(headings, axis=1, keepdims=True)
    nearest_yaw = np.full(len(quats), -1.0)
    nearest = np.zeros(len(quats))
    threshold = math.cos(math.radians(cfg.min_rotation_deg) / 2)
    selected, mode_counts, region_counts = [], {}, {}
    candidates = list(range(len(settled)))
    while candidates and len(selected) < cfg.stable_poses:
        # Allocate one placement per mode before adding support regions and yaw variants.
        index = min(
            candidates,
            key=lambda i: (
                mode_counts.get(modes[i], 0),
                region_counts.get(regions[i], 0),
                nearest_yaw[i],
                nearest[i],
                i,
            ),
        )
        selected.append(index)
        mode_counts[modes[index]] = mode_counts.get(modes[index], 0) + 1
        region_counts[regions[index]] = region_counts.get(regions[index], 0) + 1
        same_region = regions == regions[index]
        nearest_yaw[same_region] = np.maximum(
            nearest_yaw[same_region], headings[same_region] @ headings[index]
        )
        similarity = np.abs(quats @ quats[index])
        nearest = np.maximum(nearest, similarity)
        candidates = [i for i in candidates if i != index and nearest[i] <= threshold]
    print(
        f"Retained {len(selected)} placements from {len(settled)}/{len(rotations)} stable drops: {mode_counts}",
        flush=True,
    )
    return dict(
        placements=settled[selected],
        support_mode=[modes[i] for i in selected],
        support_region=torch.tensor([regions[i] for i in selected]),
        support_normal_object=settled[selected, 2, :3],
        support_center_object=centers[selected],
        settled_drops=len(settled),
        drop_attempts=len(rotations),
    )


def _candidates(gen, mesh, placement, direction):
    vertices, triangles = mesh
    pose = placement.to(vertices)
    world, widths, costs = gen.get_grasp_candidates(
        mesh_vertices=vertices,
        mesh_triangles=triangles,
        obj_poses=pose[None],
        approach_direction=direction.to(vertices),
    )[0]
    keep = (
        torch.isfinite(costs)
        & torch.isfinite(widths)
        & (widths > 0)
        & torch.isfinite(world).all(dim=(1, 2))
    )
    local = torch.linalg.inv(pose) @ world[keep]
    count = len(local)
    return dict(
        poses=local.cpu(),
        widths=widths[keep].cpu(),
        costs=costs[keep].cpu(),
        tested=torch.zeros(count, dtype=torch.bool),
        arena_index=torch.full((count,), -1, dtype=torch.long),
        success=torch.zeros(count, dtype=torch.bool),
        failure_stage=torch.full((count,), -1, dtype=torch.int8),
        hold=torch.full((count, len(_QUALITY_FIELDS)), float("nan")),
        disturbance=torch.full((count, len(_QUALITY_FIELDS)), float("nan")),
    )


def _save(path, value):
    with NamedTemporaryFile(dir=path.parent, suffix=".pt", delete=False) as stream:
        temp = Path(stream.name)
        try:
            torch.save(value, stream)
            stream.flush()
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)


def _fingerprint(config, mesh, urdf, num_envs):
    hand = config["gripper"]
    defaults = (
        resolve_gripper_defaults(hand["model"], variant=hand.get("variant"))
        if "model" in hand
        else None
    )
    identity = [
        VALIDATION_REVISION,
        config,
        defaults,
        num_envs,
        version("dexsim-engine"),
    ]
    digest = hashlib.sha256(json.dumps(identity, sort_keys=True).encode())
    # Native hand contact geometry may change independently of the URDF.
    files = {mesh, urdf}
    for node in ET.parse(urdf).iterfind(".//collision/geometry/mesh"):
        files.add((urdf.parent / node.attrib["filename"]).resolve())
    for file in sorted(files):
        with file.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    return digest.hexdigest()


_QUALITY_FIELDS = ("slip_mm", "rotation_deg", "bilateral_fraction")
_FAILURE_STAGES = ("passed", "lift", "disturbance", "hold", "opening")


def _trial_targets(v, groups, policy):
    """Resolve once in stable trial order, before packing the available arenas."""
    names = list(v.cfg.control_parts["eef"])
    header = dict(policy, joint_names=names)
    counts = [len(group["widths"]) for _, _, group, _ in groups]
    if policy["closing_mode"] == "fixed":
        closed = torch.tensor(
            [v.cfg.joint_commands["grasp"][name] for name in names], dtype=torch.float32
        )
        for count, (_, _, group, _) in zip(counts, groups, strict=True):
            group["close_qpos"] = closed.expand(count, -1)
        return header

    calibration = v.calibration
    if list(calibration.joint_names) != names:
        raise ValueError(
            "Opening calibration does not match the native hand joint order."
        )
    g_min, g_max = calibration.gaps[[-1, 0]].tolist()
    header.update(
        calibration_fingerprint=calibration.fingerprint,
        gap_range=[g_min, g_max],
    )
    widths = torch.cat([group["widths"] for _, _, group, _ in groups])
    ratio = policy["preload_ratio"]
    commands, gaps, valid = calibration.solve(widths, ratio)
    for (_, _, group, path), command, gap, accepted in zip(
        groups,
        commands.split(counts),
        gaps.split(counts),
        valid.split(counts),
        strict=True,
    ):
        # Clone slices so saving a single checkpoint never writes the entire table.
        group["close_qpos"] = command.clone()
        group["target_gap"] = gap.clone()
        group["saturated"] = accepted & (group["widths"] - ratio * g_max < g_min)
        if not accepted.all():
            group["tested"][~accepted] = True
            group["success"][~accepted] = False
            group["failure_stage"][~accepted] = _FAILURE_STAGES.index("opening")
            _save(path, group)
    return header


def _validate_groups(v, placements, groups):
    # Store only CPU row references between simulations. Indexing both transforms
    # with the same reference keeps candidate and placement paired through retries.
    work = (
        (g, row)
        for g, (_, _, group, _) in enumerate(groups)
        for row in torch.where(~group["tested"])[0].tolist()
    )
    missing = real = slots = 0
    while batch := list(islice(work, v.sim.num_envs)):
        padded = batch + [batch[-1]] * (v.sim.num_envs - len(batch))
        poses = torch.stack([groups[g][2]["poses"][row] for g, row in padded])
        closed = torch.stack([groups[g][2]["close_qpos"][row] for g, row in padded])
        v.restore_placement(placements[[groups[g][0] for g, _ in padded]])
        results = v._validate_targets(poses.numpy(), closed)
        real += len(batch)
        slots += len(padded)
        for arena, ((g, row), result) in enumerate(
            zip(batch, results[: len(batch)], strict=True)
        ):
            group = groups[g][2]
            if result["status"] != "ok":
                missing += 1
                continue
            group["arena_index"][row] = arena
            group["tested"][row] = True
            group["success"][row] = result["success"]
            group["failure_stage"][row] = _FAILURE_STAGES.index(
                result["failure_stage"] or "passed"
            )
            for phase in ("hold", "disturbance"):
                window = result[phase]
                if window is not None:
                    group[phase][row] = torch.tensor(
                        [window[key] for key in _QUALITY_FIELDS]
                    )
        for g in sorted({g for g, _ in batch}):
            _, _, group, path = groups[g]
            _save(path, group)
    return dict(missing=missing, real_trials=real, arena_slots=slots)


def _paired_nms_sources(poses, passed, ordered, sampling):
    """Map each tested group onto one representative, including swapped TCP axes."""
    # The trial table is CPU resident. Bound the broad phase to spatial neighbors
    # of a single representative instead of allocating an all-pairs pose matrix.
    positions = poses[::2, :3, 3].numpy().astype(np.float64)
    source = np.full(len(positions), -1, dtype=np.int64)
    swapped = np.zeros(len(source), dtype=bool)
    sides = passed.numpy()
    complete = sides.all(axis=1)
    candidates = ordered.numpy()
    candidates = candidates[sides.any(axis=1)[candidates]]
    if not len(candidates):
        return torch.from_numpy(source), torch.from_numpy(swapped)

    tree = cKDTree(positions)
    quats = Rotation.from_matrix(poses[:, :3, :3].numpy()).as_quat().reshape(-1, 2, 4)
    cos_half_angle = math.cos(math.radians(sampling.nms_angle_deg) / 2)
    radius = sampling.nms_distance_m
    # Within each pass class, lower-cost candidates win and ties retain trial order.
    for ref in np.concatenate(
        (candidates[complete[candidates]], candidates[~complete[candidates]])
    ):
        if source[ref] != -1:
            continue
        source[ref] = ref
        neighbors = np.asarray(
            tree.query_ball_point(positions[ref], radius), dtype=np.intp
        )
        neighbors = neighbors[source[neighbors] == -1]
        offsets = positions[neighbors] - positions[ref]
        neighbors = neighbors[np.einsum("ij,ij->i", offsets, offsets) < radius**2]
        if not len(neighbors):
            continue
        # Compare each original rotation to both calibrated rotations of the reference.
        # A mapping is valid only if it covers every independently successful side.
        dots = np.abs(quats[neighbors, 0] @ quats[ref].T)
        direct = (dots[:, 0] > cos_half_angle) & (~sides[neighbors] | sides[ref]).all(
            axis=1
        )
        reverse = (dots[:, 1] > cos_half_angle) & (
            ~sides[neighbors] | sides[ref, ::-1]
        ).all(axis=1)
        source[neighbors[direct | reverse]] = ref
        swapped[neighbors] = reverse & (~direct | (dots[:, 1] > dots[:, 0]))
    return torch.from_numpy(source), torch.from_numpy(swapped)


def _paired_trials(group, calibration=None, candidate_transform=None, *, retract=0.0):
    """Generate both sides at one grasp point before freezing the tested TCPs."""
    poses = group["poses"]
    hinged = calibration is not None and calibration.is_hinged
    if hinged:
        # An offset TCP orbits the contact point during mirroring and roll.
        contact_from_tcp = calibration.contact_from_tcp.to(poses)
        poses = poses @ torch.linalg.inv(contact_from_tcp)
    if candidate_transform is not None:
        poses = candidate_transform(poses)
    paired = {
        name: value.repeat_interleave(2, dim=0)
        for name, value in (group | {"poses": poses}).items()
    }
    paired["poses"][1::2, :3, :2] *= -1
    if hinged:
        paired["contact_pose"] = paired["poses"]
        delta = calibration.contact_offsets(group["widths"])
        paired["poses"] = (
            paired["contact_pose"]
            @ delta.repeat_interleave(2, dim=0)
            @ contact_from_tcp
        )
    if retract:
        # HandOver backs off along each corrected TCP without moving the sample
        # used to decide which end of the object the hand can grasp.
        paired["poses"][:, :3, 3] -= retract * paired["poses"][:, :3, 2]
    return paired


def _label_representatives(trials, sampling):
    """Keep the exact TCP, width and trial identity of each retained label."""
    label_ids = torch.full_like(trials["candidate_index"], -1)
    passed = trials["success"].reshape(-1, 2)
    ordered = trials["costs"][::2].argsort(stable=True)
    source, swapped = _paired_nms_sources(
        trials.get("contact_pose", trials["poses"]), passed, ordered, sampling
    )
    retained = ordered[source[ordered] == ordered]
    rows = 2 * retained[:, None] + torch.arange(2)
    representatives = rows[passed[retained]]
    label_ids[representatives] = torch.arange(len(representatives))
    pairs = label_ids[rows]
    successful, side = torch.where(passed)
    mapped_side = side ^ swapped[successful].long()
    label_ids[2 * successful + side] = label_ids[2 * source[successful] + mapped_side]
    return representatives, label_ids, pairs


def _labels(groups, placements, directions, sampling, physics):
    # Keep the trial table in stable (placement, direction, candidate) order,
    # independent of the arena count and checkpoint boundaries.
    trials = {
        field: torch.cat([group[field] for _, _, group, _ in groups])
        for field in (
            "poses",
            "widths",
            "costs",
            "arena_index",
            "success",
            "failure_stage",
            "hold",
            "disturbance",
        )
    }
    if "contact_pose" in groups[0][2]:
        trials["contact_pose"] = torch.cat(
            [group["contact_pose"] for _, _, group, _ in groups]
        )
    trials["object_pose_index"] = torch.cat(
        [torch.full((len(g["poses"]),), p, dtype=torch.long) for p, _, g, _ in groups]
    )
    trials["direction_index"] = torch.cat(
        [torch.full((len(g["poses"]),), d, dtype=torch.long) for _, d, g, _ in groups]
    )
    trials["candidate_index"] = torch.cat(
        [torch.arange(len(g["poses"])) for _, _, g, _ in groups]
    )
    trials["tcp_variant"] = trials["candidate_index"] % 2
    trials["candidate_index"] //= 2
    representatives, trials["label_index"], pairs = _label_representatives(
        trials, sampling
    )
    labels = dict(
        variant_pairs=pairs,
        grasp_pose=trials["poses"][representatives],
        open_length=trials["widths"][representatives],
        object_pose=placements,
        object_pose_index=trials["object_pose_index"][representatives],
        approach_direction_world=directions[trials["direction_index"][representatives]],
        representative_trial_index=representatives,
        trials=trials,
        directions_world=directions,
        quality_fields=list(_QUALITY_FIELDS),
        failure_stages=list(_FAILURE_STAGES),
        physics=physics,
    )
    if "contact_pose" in trials:
        labels["contact_pose"] = trials["contact_pose"][representatives]
    labels["authored_mask"] = _authored_label_mask(labels)
    for name in ("close_qpos", "target_gap", "saturated"):
        if name in groups[0][2]:
            trials[name] = torch.cat([group[name] for _, _, group, _ in groups])
            labels[name] = trials[name][representatives]
    return labels


def _support_coverage(labels, modes):
    """Count NMS representatives by the placement of their actual trial."""
    trials = labels["trials"]
    tested = trials["object_pose_index"]
    per_placement = torch.stack(
        [
            torch.bincount(rows, minlength=len(modes))
            for rows in (tested, tested[trials["success"]], labels["object_pose_index"])
        ],
        dim=1,
    )
    coverage = {}
    for mode, (total, passed, kept) in zip(modes, per_placement.tolist(), strict=True):
        counts = coverage.setdefault(
            mode, dict(placements=0, trials=0, passed=0, labels=0)
        )
        counts["placements"] += 1
        counts["trials"] += total
        counts["passed"] += passed
        counts["labels"] += kept
    return coverage


def label_grasps(
    config: dict,
    sampling: GraspSamplingCfg,
    mesh_path: Path,
    urdf: Path,
    output: Path,
    checkpoints: Path,
    num_envs: int,
    resume: bool = False,
    *,
    save_evidence: bool = True,
    generator_settings: dict | None = None,
    candidate_transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
    tcp_symmetry: str = "z_roll_180",
) -> None:
    """Validate sampled TCPs and write object-local grasp poses to a PyTorch file.

    Args:
        config: Resolved object, gripper and physics settings.
        sampling: Sampling budgets and NMS thresholds.
        mesh_path: Target geometry file.
        urdf: Standalone hand model.
        output: Destination label file.
        checkpoints: Working directory for placements and completed trials.
        num_envs: Maximum number of simultaneous physical trials.
        resume: Continue compatible checkpoints.
        save_evidence: Include placements and trial measurements. Both formats
            include widths, tested closing commands and paired label indices.
        generator_settings: Effective mounted generator settings, when available.
        candidate_transform: Invocation-specific adjustment before validation.
            For a single hinged jaw it acts about the sampled contact frame.
        tcp_symmetry: Legacy keyword. Both accepted values generate paired trials.
    """
    if tcp_symmetry not in ("none", "z_roll_180"):
        raise ValueError("tcp_symmetry must be 'none' or 'z_roll_180'.")
    output.parent.mkdir(parents=True, exist_ok=True)
    checkpoints.mkdir(parents=True, exist_ok=True)
    with (checkpoints / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _validate_and_save(
            config,
            sampling,
            mesh_path,
            urdf,
            output,
            checkpoints,
            num_envs,
            resume,
            save_evidence,
            generator_settings,
            candidate_transform,
        )


def _validate_and_save(
    config,
    sampling,
    mesh_path,
    urdf,
    output,
    checkpoints,
    num_envs,
    resume,
    save_evidence,
    generator_settings,
    candidate_transform,
):
    started = time.perf_counter()
    policy = _closing_policy(
        config.get("closing_mode", "open_length"),
        config.get("preload_ratio", DEFAULT_PRELOAD_RATIO),
    )
    config = config | policy
    physics_config = _validation_physics_config(
        config.get("physics", "default"), config.get("validation_physics_config")
    )
    if physics_config is not None:
        config["validation_physics_config"] = physics_config
    obj, hand, options = _label_scene_inputs(config, mesh_path, urdf)
    inputs = config | {
        "sampling": sampling.to_dict(),
        "tcp_symmetry": "z_roll_180",
        "generator": generator_settings,
    }
    fingerprint = _fingerprint(inputs, mesh_path, urdf, num_envs)
    manifest = checkpoints / "placements.pt"
    state = None
    if manifest.exists():
        if not resume:
            raise FileExistsError(
                f"Use --resume or choose a fresh output: {checkpoints}"
            )
        state = torch.load(manifest, map_location="cpu", weights_only=True)
        if state["fingerprint"] != fingerprint:
            raise ValueError(
                "Inputs or sampling configuration changed; choose a fresh output"
            )
    resumed = state is not None
    if output.exists():
        if state is not None:
            completed = torch.load(
                output, map_location="cpu", weights_only=True, mmap=True
            )
            has_evidence = "trials" in completed
            if has_evidence != save_evidence:
                raise FileExistsError(
                    f"Completed output {output} uses a different format. "
                    "Choose a fresh --output to save the requested format."
                )
            print(f"Already completed: {output}")
            return
        raise FileExistsError(output)
    placement_seed, direction_seed, geometry_seed = np.random.SeedSequence(
        sampling.seed
    ).spawn(3)
    physics = options["physics"]

    def scene(size):
        return GraspValidator(obj, hand, num_envs=size, settle_on_init=False, **options)

    v = None
    try:
        if state is None:
            drop_size = min(num_envs, sampling.max_drops)
            v = scene(drop_size)
            state = _placements(v, sampling, np.random.default_rng(placement_seed))
            state.update(
                fingerprint=fingerprint,
                directions=_directions(
                    np.random.default_rng(direction_seed),
                    sampling.directions,
                    config.get("validation_approach_directions"),
                ),
            )
            _save(manifest, state)
            if drop_size != num_envs:
                v.close()
                v = None
        if v is None:
            v = scene(num_envs)
        calibration = v.calibration if policy["closing_mode"] == "open_length" else None
        if calibration is not None:
            if "calibration_fingerprint" not in state:
                state["calibration_fingerprint"] = calibration.fingerprint
                _save(manifest, state)
            elif state["calibration_fingerprint"] != calibration.fingerprint:
                raise ValueError(
                    "Hand collision calibration changed; choose a fresh output."
                )
        placements, directions = state["placements"], state["directions"]
        seed = int(geometry_seed.generate_state(1)[0])
        np.random.seed(seed)
        torch.manual_seed(seed)
        gen = _generator(
            v,
            urdf,
            sampling,
            config.get("collision_threshold", 0.005),
            generator_settings=generator_settings,
        )
        vertices, triangles = v.obj.get_semantic_mesh([0])
        mesh = vertices[0], triangles[0]
        groups = []
        for p, placement in enumerate(placements):
            for d, direction in enumerate(directions):
                path = checkpoints / f"placement-{p}-direction-{d}.pt"
                if path.exists():
                    group = torch.load(path, map_location="cpu", weights_only=True)
                else:
                    # Per-group streams make partial candidate-generation resumes reproducible.
                    group_seed = int(
                        np.random.SeedSequence([seed, p, d]).generate_state(1)[0]
                    )
                    np.random.seed(group_seed)
                    torch.manual_seed(group_seed)
                    group = _candidates(gen, mesh, placement, direction)
                    group = _paired_trials(
                        group,
                        calibration,
                        candidate_transform,
                        retract=config.get("grasp_retract_distance", 0.0),
                    )
                    _save(path, group)
                groups.append((p, d, group, path))
        header = _trial_targets(v, groups, policy)
        stats = _validate_groups(v, placements, groups)
        if stats["missing"]:
            raise RuntimeError(
                f"{stats['missing']} trials lack complete observations; retry with --resume"
            )
        labels = _labels(groups, placements, directions, sampling, physics)
        labels.update(header)
        labels.update(
            {
                key: state[key]
                for key in (
                    "support_mode",
                    "support_region",
                    "support_normal_object",
                    "support_center_object",
                    "settled_drops",
                    "drop_attempts",
                )
            }
        )
        stats.update(
            support_coverage=_support_coverage(labels, state["support_mode"]),
            elapsed_s=time.perf_counter() - started,
            resumed=resumed,
            drop_arenas=min(sampling.max_drops, num_envs),
            trial_arenas=num_envs,
        )
        labels.update(
            run_stats=stats,
            root_from_tcp=v.root_tcp.detach().cpu(),
            engine_version=version("dexsim-engine"),
            sampling=sampling.to_dict(),
        )
        if policy["closing_mode"] == "open_length":
            # Standalone runs have a checkpoint fingerprint but no planning key.
            labels["target_digest"] = _target_digest(
                config.get("label_key", fingerprint), labels
            )
        compact = {
            name: labels[name]
            for name in _compact_fields(policy["closing_mode"], labels)
        }
        _save(output, labels if save_evidence else compact)
        elapsed = time.perf_counter() - started
        count = len(labels["grasp_pose"])
        print(f"Support coverage: {json.dumps(stats['support_coverage'])}")
        print(
            f"Saved {count} grasp labels to {output} in {elapsed:.3f} s "
            f"({count / elapsed:.2f} labels/s); "
            f"used {stats['real_trials']}/{stats['arena_slots']} arena slots",
            flush=True,
        )
    finally:
        if v is not None:
            v.close()
