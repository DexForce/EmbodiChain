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

"""Generate, validate and browse side and top grasps with a Revo1 right hand.

Run with --geometry-only for an FK preview, --headless for batch export, or
--replay DIR to inspect a previously exported run without simulating again.
All input meshes must use metres with Z pointing up.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

import numpy as np
import trimesh

if TYPE_CHECKING:
    from embodichain.toolkits.graspkit.dex_grasp import DexterousHandCfg

__all__ = ["main"]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--object", choices=("cylinder", "box", "cube"), default="cylinder"
    )
    source.add_argument("--mesh", type=Path, help="Custom object mesh, in metres")
    source.add_argument("--replay", type=Path, help="Read a previous output directory")
    parser.add_argument("--urdf", type=Path, help="Local Revo1 right hand URDF")
    parser.add_argument(
        "--count", type=int, default=96, help="Number of grasp proposals"
    )
    parser.add_argument("--seed", type=int, default=19)
    parser.add_argument(
        "--open-preshapes",
        type=int,
        default=8,
        help="Maximum number of thumb-base angles to sample with open fingers",
    )
    parser.add_argument(
        "--mu", type=float, default=0.8, help="Hand and object friction in simulation"
    )
    parser.add_argument("--mass", type=float, default=0.1, help="Object mass in kg")
    parser.add_argument(
        "--preload-ratio",
        type=float,
        default=0.1,
        help="Scale Revo1 finger preload, limited by remaining travel. "
        "At 0.1, nominal active offsets are [0.12, 0, 0.105, 0.03, 0, 0] rad",
    )
    parser.add_argument(
        "--num-envs", type=int, default=8, help="Parallel validation arenas"
    )
    parser.add_argument("--geometry-only", action="store_true", help="Skip simulation")
    parser.add_argument(
        "--headless", action="store_true", help="Skip the Viser browser"
    )
    parser.add_argument("--port", type=int, default=8080, help="Local Viser port")
    parser.add_argument("--out", type=Path, help="Output directory for this run")
    args = parser.parse_args()
    if args.replay and (args.headless or args.out or args.geometry_only):
        parser.error(
            "--replay opens an existing run in Viser and takes no generation options"
        )
    if args.open_preshapes < 1 or args.count < 1:
        parser.error("Require positive --open-preshapes and --count")
    if (
        args.num_envs < 1
        or not 0 <= args.mu < np.inf
        or not 0 < args.mass < np.inf
        or not 0 <= args.preload_ratio <= 1
    ):
        parser.error(
            "Require positive --num-envs and --mass, nonnegative --mu and --preload-ratio in [0, 1]"
        )
    if args.out is None:
        name = args.mesh.stem if args.mesh else args.object
        args.out = (
            Path("outputs/dexterous_grasps")
            / name
            / ("geometry" if args.geometry_only else "validation")
        )
    if not args.replay and args.geometry_only and (args.out / "validated.npz").exists():
        parser.error(
            "Choose a fresh --out for geometry-only export to avoid mixing it with old validation data"
        )
    return args


def _mesh(args: argparse.Namespace) -> trimesh.Trimesh:
    if args.mesh:
        return trimesh.load_mesh(args.mesh)
    if args.object == "cube":
        return trimesh.creation.box(extents=(0.044,) * 3)
    if args.object == "box":
        return trimesh.creation.box(extents=(0.04, 0.035, 0.14))
    return trimesh.creation.cylinder(radius=0.022, height=0.14, sections=32)


def _validate(
    args: argparse.Namespace,
    mesh: trimesh.Trimesh,
    urdf: Path,
    hand: DexterousHandCfg,
    commands: dict[str, np.ndarray],
    metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run the full experiment, keeping the same row order through the last batch."""
    from embodichain.lab.sim.affordance.grasp.grasp_validation import GraspValidator
    from embodichain.lab.sim.cfg import RigidBodyPhysicsCfg, RigidObjectCfg
    from embodichain.lab.sim.shapes import MeshCfg, MeshCollisionCfg

    collision = (
        MeshCollisionCfg()
        if mesh.is_convex
        else MeshCollisionCfg(
            approximation="convex_decomposition",
            max_hulls=16,
            acd_method="coacd",
        )
    )
    obj = RigidObjectCfg(
        uid="object",
        shape=MeshCfg(
            vertices=np.asarray(mesh.vertices),
            triangles=np.asarray(mesh.faces),
            collision=collision,
        ),
        init_pos=[0.0, 0.0, float(-mesh.bounds[0, 2]) + 0.001],
        attrs=RigidBodyPhysicsCfg.from_dict(
            {
                "mass_props": {"mass": args.mass},
                # Match the freely moving body in the mounted-arm example.
                "rigid_props": {
                    "min_position_iters": 16,
                    "min_velocity_iters": 4,
                    "angular_damping": 0.2,
                    "linear_damping": 0.2,
                },
                "material_props": {
                    "static_friction": args.mu,
                    "dynamic_friction": args.mu,
                },
            }
        ),
    )
    n = len(commands["object_from_tcp"])
    batch_size = min(args.num_envs, n)
    drives = dict(stiffness=3.0, damping=0.06, max_effort=0.4, close_wait_steps=20)
    metadata["simulation"] = dict(
        physics="default",
        num_envs=batch_size,
        mass_kg=args.mass,
        friction=args.mu,
        object_collision=asdict(collision),
        init_pos=obj.init_pos,
        dt_s=0.01,
        drives=drives,
    )
    if not n:
        return []

    validator = GraspValidator.for_dexterous_hand(
        obj,
        hand_urdf=urdf,
        palm_link=hand.palm_link,
        joint_names=hand.joint_names,
        palm_from_tcp=hand.palm_from_tcp,
        palm_from_contact_frame=hand.palm_from_contact_frame,
        contact_groups=hand.contact_groups,
        num_envs=batch_size,
        friction=args.mu,
        **drives,
    )
    trials = []
    try:
        for start in range(0, n, batch_size):
            batch = slice(start, start + batch_size)
            trials.extend(
                validator.validate_joint_targets(
                    commands["object_from_tcp"][batch],
                    pregrasp_qpos=commands["pregrasp_qpos"][batch],
                    contact_qpos=commands["contact_qpos"][batch],
                    target_qpos=commands["target_qpos"][batch],
                    joint_names=hand.joint_names,
                    record_trajectory=True,
                )
            )
            print(f"Simulated {len(trials)}/{n}", flush=True)
    finally:
        validator.close()
    return trials


def _export(
    args: argparse.Namespace,
    metadata: dict[str, Any],
    common: dict[str, np.ndarray],
    commands: dict[str, np.ndarray],
    trials: list[dict[str, Any]],
) -> None:
    """Keep replay traces in the candidate archive and held measurements in the success set."""
    traces = {}
    verified = []
    held = []
    for i, (cid, trial) in enumerate(
        zip(commands["candidate_ids"], trials, strict=True)
    ):
        trial.update(candidate_id=int(cid), object_row=0)
        trajectory = trial.pop("trajectory", None)
        if trajectory:
            # Per-ID arrays allow partial traces and lazy playback of one row.
            prefix = f"trial_{int(cid)}_"
            trial["trajectory_prefix"] = prefix
            traces.update(
                {prefix + key: np.asarray(value) for key, value in trajectory.items()}
            )
        if trial["status"] == "ok" and trial["success"]:
            verified.append(i)
            held.append(trial["measured"]["hold"])

    args.out.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(args.out / "candidates.npz", **common, **commands, **traces)
    if not args.geometry_only:
        selected = {k: v[verified] for k, v in commands.items()}
        for key, source in (
            ("measured_qpos", "contact_qpos"),
            ("measured_qpos_full", "qpos_full"),
            ("object_from_tcp", "object_from_tcp"),
            ("object_from_palm", "object_from_palm"),
        ):
            name = key if key.startswith("measured") else f"measured_{key}"
            values = []
            for i, frame in zip(verified, held, strict=True):
                value = np.asarray(frame[key])
                if key == "measured_qpos_full":
                    names = trials[i]["full_joint_names"]
                    value = value[[names.index(j) for j in common["full_joint_names"]]]
                values.append(value)
            selected[name] = np.asarray(values).reshape(selected[source].shape)
        np.savez_compressed(args.out / "validated.npz", **common, **selected)
        clear = [
            t for t in trials if t["status"] == "ok" and not t["hand_support_contact"]
        ]
        lifted = [t for t in clear if t["lift_success"]]
        shaken = [t for t in lifted if (t["disturbance"] or {}).get("success")]
        print(
            f"Complete trials without hand-table contact {len(clear)} / lift {len(lifted)} / "
            f"disturbance {len(shaken)} / hold {len(verified)} of {len(trials)} candidates"
        )
    metadata["trials"] = trials
    (args.out / "trials.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n"
    )
    print(f"Wrote {args.out.resolve()}")


def _generate(args: argparse.Namespace) -> None:
    import torch

    from embodichain.extensions.robots.brainco.revo1.grasp import revo1_right_hand_cfg
    from embodichain.toolkits.graspkit.dex_grasp import (
        DexterousGraspPoseGenerator,
        DexterousGraspPoseGeneratorCfg,
    )

    mesh = _mesh(args)
    # To use a different hand, replace the URDF and its calibrated preset together.
    urdf = args.urdf
    if urdf is None:
        from embodichain.extensions.robots.brainco.revo1 import BrainCoRevo1Cfg

        urdf = Path(BrainCoRevo1Cfg.from_dict({"side": "right"}).fpath)
    urdf = urdf.resolve()
    hand = revo1_right_hand_cfg(open_preshapes=args.open_preshapes)
    algorithm = DexterousGraspPoseGeneratorCfg(
        proposal_count=args.count,
        max_candidates=args.count,
        seed=args.seed,
        side_axis=(0.0, 0.0, 1.0),
        include_top_down=True,
        approach_tolerance_deg=180.0,
        center_radius_m=0.018,
        # Match the validator's straight approach. In object coordinates
        # the table is at the mesh minimum. Reserve 2 mm for settling.
        approach_distance_m=0.08,
        support_plane=(0.0, 0.0, 1.0, -float(mesh.bounds[0, 2]) - 0.002),
    )
    hand.validate()
    algorithm.validate()
    generator = DexterousGraspPoseGenerator(
        hand_urdf=urdf, hand_cfg=hand, algorithm_cfg=algorithm
    )
    # Persist the resolved posture for each preshape_id, including FK anchors.
    hand.preshapes = generator.preshapes
    # World and object coordinates coincide during synthesis. Simulation places
    # the target on its support and takes the object-relative TCP transform.
    # Sample above the midpoint to leave space below the palm.
    direction = torch.tensor([0.0, 1.0, 0.0])
    upright = torch.tensor([0.0, 0.0, 1.0])
    rows = generator.get_grasp_candidates(
        mesh_vertices=np.asarray(mesh.vertices),
        mesh_triangles=np.asarray(mesh.faces),
        obj_poses=torch.eye(4)[None],
        approach_direction=direction,
        obj_longest_axis=upright,
        is_positive_part=True,
    )[0]
    common = dict(
        mesh_vertices=np.asarray(mesh.vertices),
        mesh_triangles=np.asarray(mesh.faces),
        joint_names=np.asarray(rows.joint_names),
        full_joint_names=np.asarray(rows.full_joint_names),
        link_names=np.asarray(rows.link_names),
    )
    commands = {
        name: getattr(rows, name).numpy()
        for name in (
            "candidate_ids",
            "object_from_tcp",
            "object_from_palm",
            "poses",
            "pregrasp_qpos",
            "qpos_full",
            "preshape_id",
            "top_down",
            "costs",
            "contact_points",
            "contact_hand_points",
            "contact_normals",
            "contact_mask",
            "contact_link_ids",
            "contact_gaps",
        )
    }
    commands.update(
        pregrasp_qpos_full=generator.expand_qpos(rows.pregrasp_qpos).numpy(),
        contact_qpos=rows.qpos.numpy(),
        target_qpos=generator.preload_targets(rows, ratio=args.preload_ratio).numpy(),
    )
    count = len(rows.qpos)
    geometric = rows.diagnostics.get("geometric", 0)
    print(
        f"Proposals {rows.diagnostics.get('proposed', 0)} / geometric {geometric} / "
        f"retained {count}\n{rows.diagnostics}",
        flush=True,
    )
    metadata = dict(
        argv=sys.argv,
        hand_urdf=str(urdf),
        hand_urdf_sha256=hashlib.sha256(urdf.read_bytes()).hexdigest(),
        hand=asdict(hand),
        algorithm=asdict(algorithm),
        sampling=dict(
            approach_direction=direction.tolist(),
            obj_longest_axis=upright.tolist(),
            is_positive_part=True,
        ),
        preload_ratio=args.preload_ratio,
        mesh=str(args.mesh.resolve()) if args.mesh else args.object,
        frames="A_from_B maps B into A. Mesh in object frame, Z up. Units m, rad.",
        diagnostics=rows.diagnostics,
    )
    if args.geometry_only:
        trials = [{"status": "unverified"} for _ in range(count)]
    else:
        trials = _validate(args, mesh, urdf, hand, commands, metadata)
    _export(args, metadata, common, commands, trials)


def main() -> None:
    """Sample a new object or browse a saved candidate archive."""
    args = _parse_args()
    if not args.replay:
        _generate(args)
    if not args.headless:
        if __package__:
            from ._dexterous_viewer import browse
        else:
            from _dexterous_viewer import browse

        browse(args.replay or args.out, args.port, args.urdf)


if __name__ == "__main__":
    main()
