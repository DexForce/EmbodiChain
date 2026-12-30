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

"""Replay the UR10 and six active Revo1 finger positions up to release."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from embodichain.extensions.robots import BrainCoRevo1Cfg, URRobotCfg
from embodichain.lab.sim import (
    SimulationManager,
    SimulationManagerCfg,
    VisualMaterialCfg,
)
from embodichain.lab.sim.cfg import (
    LightCfg,
    RenderCfg,
    RigidBodyPhysicsCfg,
    RigidObjectCfg,
)
from embodichain.lab.sim.shapes import CubeCfg, MeshCfg
from embodichain.lab.visualization import VisualizationCfg
from examples.sim.atomic_skill.support import _tutorial_physics_cfg

__all__ = []

_ASSETS = Path(__file__).resolve().with_name("assets")
_DEFAULT = _ASSETS / "grasp155.npz"


_SOLVER = {
    "coupling_options": ("mass_scale", "iterations", "proxy_relaxation"),
    "vbd_options": (
        "iterations",
        "rigid_avbd_contact_alpha",
        "friction_epsilon",
        "rigid_contact_stick_freeze_translation_eps",
    ),
}
_DRIVES = ("stiffness", "damping", "armature")


def _load_overrides(
    trajectory: Path, config: Path | None = None
) -> dict[str, float | int]:
    """Apply the tuned profile only to the two bundled cylinder recordings."""
    import yaml

    def read(path: Path) -> dict:
        profile = yaml.safe_load(path.read_text(encoding="utf-8"))
        print(f"Loaded physics profile {path}", flush=True)
        return profile

    overrides = {}
    if config is not None:
        profile = read(config)
        overrides = profile["overrides"]
        # Only trial reports store a delta against the recording's baseline.
        if "verdict" not in profile:
            return overrides
    if trajectory.resolve() in (_DEFAULT, _ASSETS / "grasp134.npz"):
        return read(_ASSETS / "revo1_cylinder_134_155.yaml")["overrides"] | overrides
    return overrides


def _configs(data, overrides=None):
    physics = _tutorial_physics_cfg("newton")
    physics.solver_cfg.update(
        coupling="two_way",
        joint_mode="dynamic",
        contact_mode="auto",
        vbd_options=dict(
            rigid_contact_history=True,
            rigid_avbd_contact_alpha=0.5,
            friction_epsilon=1e-4,
        ),
        collision_options=dict(contact_matching="latest"),
    )
    hand = BrainCoRevo1Cfg.from_dict({"side": "right"})
    mount = np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0.02], [0, 0, 0, 1]])
    mounted = dict(component_type="hand", urdf_path=hand.fpath, transform=mount)
    cfg = URRobotCfg.from_dict(
        {
            "robot_type": "ur10",
            "uid": "ur10_revo1",
            "urdf_cfg": {"components": [mounted]},
            "control_parts": hand.control_parts,
            "init_qpos_joint_names": data["joint_names"].tolist(),
            "init_qpos": data["q0"].tolist(),
            "root_props": {"fixed_base": True, "newton_mimic_solref": (0.001, 1.0)},
            "joint_drive_props": {
                "target_mode": {
                    "arm": "position_velocity",
                    "eef": "position_velocity",
                    "RIGHT_.*_PIP": "none",
                },
                "stiffness": {"arm": 1e5, "eef": 3.0},
                "damping": {"eef": 0.06},
                "max_effort": {"eef": 0.4},
            },
            "attrs": {"material_props": {"dynamic_friction": 0.8}},
        }
    )
    for key, value in (overrides or {}).items():
        group, _, name = key.partition(".")
        unit_interval = name in ("proxy_relaxation", "rigid_avbd_contact_alpha")
        allow_zero = unit_interval or name in (
            "armature",
            "rigid_contact_stick_freeze_translation_eps",
        )
        if (
            type(value) not in (float, int)
            or not np.isfinite(value)
            or value < 0
            or (unit_interval and value > 1)
            or (value == 0 and not allow_zero)
            or (key.endswith(("iterations", "num_substeps")) and type(value) is not int)
        ):
            raise ValueError(f"Invalid {key}={value}")
        if key == "num_substeps":
            physics.num_substeps = value
        elif (group == "eef" and name in _DRIVES) or key == "pip.armature":
            drives = cfg.joint_drive_props
            joints = "eef" if group == "eef" else "RIGHT_.*_PIP"
            setattr(drives, name, {**(getattr(drives, name) or {}), joints: value})
        elif name in _SOLVER.get(group, ()):
            physics.solver_cfg.setdefault(group, {})[name] = value
        else:
            raise ValueError(f"Unsupported override {key}")
    return physics, cfg


def _commands(data, cfg):
    # Resolve the recorded columns by joint name. A mounted URDF can reorder fingers.
    names = data["joint_names"][data["driven_joint_ids"]].tolist()
    active = cfg.control_parts["arm"] + cfg.control_parts["eef"]
    steps, targets = data["steps"], data["targets"]
    carry = int(data.get("carry", 288))  # First transport command in grasp #155.

    if (
        sorted(names) != sorted(active)
        or steps.ndim != 1
        or targets.shape != (len(steps), len(active))
        or not 0 < carry < len(steps) - 60
        or not (steps[carry:] == 1).all()
        or not np.isfinite(targets).all()
        or not np.isfinite(data["q0"]).all()
        or steps.dtype.kind not in "iu"
        or not (steps > 0).all()
    ):
        raise ValueError(
            "Expected finite joint commands, positive step counts and at least 61 carry ticks"
        )
    return names, steps, targets, carry


@contextmanager
def _scene(data, physics, cfg, *, headless=True):
    with SimulationManager(
        SimulationManagerCfg(
            headless=True,
            physics_cfg=physics,
            physics_dt=0.01,
            render_cfg=RenderCfg(renderer="no-render" if headless else "hybrid"),
            visualization=VisualizationCfg(backend="none"),
        )
    ) as sim:
        if not headless:
            sim.add_light(
                cfg=LightCfg(
                    uid="main_light",
                    light_type="sun",
                    intensity=5.0,
                    direction=(0.0, 0.0, -1.0),
                )
            )
        robot = sim.add_robot(cfg=cfg)
        sim.add_rigid_object(
            RigidObjectCfg(
                uid="table",
                shape=CubeCfg(size=[0.16, 0.44, 0.05]),
                init_pos=[0.55, 0.06, 0.155],
                body_type="static",
            )
        )
        obj = sim.add_rigid_object(
            RigidObjectCfg(
                uid="object",
                shape=MeshCfg(
                    vertices=data["vertices"],
                    triangles=data["triangles"],
                    visual_material=VisualMaterialCfg(
                        uid="orange", base_color=[1.0, 0.32, 0.035, 1.0]
                    ),
                ),
                init_pos=[0.55, 0.0, 0.251],
                attrs=RigidBodyPhysicsCfg.from_dict(
                    {
                        "mass_props": {"mass": 0.1},
                        "material_props": {"dynamic_friction": 0.8},
                    }
                ),
            )
        )
        sim.prepare()
        if not headless:
            sim.open_viewer()
            sim.viewer.set_look_at([1.11, 0.31, 0.49], [0.49, 0.045, 0.292], [0, 0, 1])
        yield sim, robot, obj


def _object_contacts(report, rows, obj_id):
    """Reduce the current robot–object rows before the query reuses its buffer."""
    pair = (rows < report.count_device) & (report.actor_ids == obj_id).any(dim=1)
    # VBD also reports separated candidates within the collision gap.
    distance = torch.where(pair, report.distance, torch.inf)
    return pair.sum(), (distance <= 0.0).sum(), distance.amin()


def _play(data, cfg, sim, robot, obj):
    names, steps, targets, carry = _commands(data, cfg)
    ids = [robot.joint_names.index(name) for name in names]
    robot.set_qpos(robot.get_qpos()[:, ids], joint_ids=ids)
    sim.update(step=40)
    initial_z = float(obj.get_local_pose()[0, 2])
    query = sim.spawn_result.create_contact_query(
        ["arena_0/object", "arena_0/ur10_revo1"],
        match="all",
        device=sim.device,
        capacity=256,
    )
    # A query covering all hand links can include robot self-contact.
    obj_id = next(a.actor_id for a in query.actors if a.path == "arena_0/object")
    rows = torch.arange(256, device=sim.device)
    # Keep the sampled state on the GPU until all commands have executed.
    frames = []
    for qpos, count in zip(
        torch.as_tensor(targets, device=sim.device).split(1),
        steps.tolist(),
        strict=True,
    ):
        robot.set_qpos(qpos, joint_ids=ids, clamp_target_qpos=False)
        sim.update(step=count)
        report = query.fetch_solver_report_async()
        frames.append(
            (
                obj.get_local_pose(to_matrix=True)[0].clone(),
                robot.get_link_pose("right_hand_base", to_matrix=True)[0].clone(),
                *_object_contacts(report, rows, obj_id),
                report.dropped_count_device.clone(),
                robot.get_qpos()[0].clone(),
                robot.get_qpos(target=True)[0, ids],
            )
        )
    poses, palms, candidates, contacts, min_distance, drops, joints, sent = (
        torch.stack(v).cpu().numpy() for v in zip(*frames)
    )
    if (
        drops.any()
        or not np.isfinite(min_distance[candidates > 0]).all()
        or not np.isfinite(joints).all()
        or not np.array_equal(sent, targets)
    ):
        raise RuntimeError(
            "Invalid or truncated contacts, invalid state or altered joint targets"
        )
    min_distance[candidates == 0] = np.nan
    penetration = np.fmax(-min_distance, 0.0)
    if not np.isfinite(poses).all() or not np.isfinite(palms).all():
        raise RuntimeError("Invalid cylinder or palm trajectory")
    relative = np.linalg.inv(palms) @ poses
    local = relative[:, :3, 3]
    rotations = relative[carry:, :3, :3] @ relative[carry - 1, :3, :3].T
    angles = np.arccos(np.clip((rotations.trace(axis1=1, axis2=2) - 1) / 2, -1, 1))
    slip = np.linalg.norm(local - local[carry - 1], axis=1)
    lift = poses[:, 2, 3] - initial_z
    touch = contacts > 0
    # At the final waypoint the hand is back near the table. Check the entire
    # transfer so touching a previously dropped object cannot count as success.
    missing = np.flatnonzero(~touch[carry:])
    failure = None
    if lift[carry - 1] <= 0.05 or not touch[carry - 1]:
        failure = "lift"
    elif missing.size:
        failure = "lost contact"
    elif slip[carry:].max() >= 0.05:
        failure = "excessive drift"
    metrics = dict(
        success=failure is None,
        failure=failure,
        loss=float(slip[carry:].max()),
        lift_m=float(lift[carry - 1]),
        peak_rotation_rad=float(angles.max()),
        first_missing_contact_s=float(missing[0] * 0.01) if missing.size else None,
        drift_060_m=float(slip[carry + 60]),
        candidate_contact_frames=int((candidates[carry:] > 0).sum()),
        contact_frames=int(touch[carry:].sum()),
        carry_frames=len(steps) - carry,
        peak_penetration_m=float(penetration[carry:].max()),
    )
    print(
        f"Lift {1000*metrics['lift_m']:.2f} mm, peak palm drift {1000*metrics['loss']:.2f} mm, "
        f"contact {metrics['contact_frames']}/{metrics['carry_frames']} frames. "
        f"Peak carry penetration {1000*metrics['peak_penetration_m']:.3f} mm. "
        f"Result: {failure or 'retained'}",
        flush=True,
    )
    trace = dict(
        poses=poses,
        palms=palms,
        candidate_contacts=candidates,
        contacts=contacts,
        min_distance_m=min_distance,
        peak_penetration_m=penetration,
        joints=joints,
        targets=sent,
        slip_m=slip,
        lift_m=lift,
    )
    return metrics, trace


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trajectory", type=Path, default=_DEFAULT)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument(
        "--config",
        type=Path,
        help="Replace the automatic profile with a physics YAML, or apply a tune-dexuni trial delta on top of it",
    )
    args = parser.parse_args()
    overrides = _load_overrides(args.trajectory, args.config)
    with np.load(args.trajectory) as data:
        physics, cfg = _configs(data, overrides)
        with _scene(data, physics, cfg, headless=args.headless) as (sim, robot, obj):
            _play(data, cfg, sim, robot, obj)


if __name__ == "__main__":
    _main()
