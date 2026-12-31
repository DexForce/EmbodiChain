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

"""GPU cuRobo V2 offline planner adapter with per-case limits, SceneSpec obstacles, and headless lifecycle."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import time
from typing import Any

import torch

from embodichain.compute.kinematics._masked_ik import _solve_masked_ik

from ..contracts import (
    MeshObstacle,
    MotionCase,
    OfflinePlanOutput,
    PrimitiveObstacle,
    SceneSpec,
)
from ..robots import build_sim_robot_cfg, quat_to_rotmat
from .base import OfflinePlanner

__all__ = ["CuroboOfflinePlanner"]


def _scene_cache_digest(scene: SceneSpec | None) -> str:
    """Return a canonical digest identifying static obstacle geometry in ``scene``."""
    if scene is None or (
        not scene.primitives and not scene.meshes and scene.esdf_path is None
    ):
        return "empty"
    if scene.esdf_path is not None and not scene.primitives and not scene.meshes:
        raise ValueError(
            "CuroboOfflinePlanner does not support external esdf_path without primitive/mesh obstacles."
        )
    payload = {
        "scene_id": scene.scene_id,
        "primitives": [
            {
                "id": p.id,
                "kind": p.kind,
                "position_m": [round(float(v), 7) for v in p.position_m],
                "quaternion_xyzw": [round(float(v), 7) for v in p.quaternion_xyzw],
                "dimensions_m": [round(float(v), 7) for v in p.dimensions_m],
            }
            for p in scene.primitives
        ],
        "meshes": [
            {
                "id": m.id,
                "mesh_path": m.mesh_path,
                "position_m": [round(float(v), 7) for v in m.position_m],
                "quaternion_xyzw": [round(float(v), 7) for v in m.quaternion_xyzw],
                "scale": [round(float(v), 7) for v in m.scale],
            }
            for m in scene.meshes
        ],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _pose_matrix_b1(
    position_m: tuple[float, float, float],
    quaternion_xyzw: tuple[float, float, float, float],
    ref_to_curobo_base: torch.Tensor,
) -> torch.Tensor:
    pose = torch.eye(4, dtype=torch.float32)
    pose[:3, :3] = quat_to_rotmat(torch.tensor(quaternion_xyzw, dtype=torch.float32))
    pose[:3, 3] = torch.tensor(position_m, dtype=torch.float32)
    projected = ref_to_curobo_base @ pose
    return projected.unsqueeze(0).contiguous()


def _primitive_to_shape_desc(prim: PrimitiveObstacle) -> Any:
    from embodichain.lab.sim.objects.rigid_object import (
        CollisionShapeDesc,
        RigidBodyShape,
    )

    identity = torch.eye(4, dtype=torch.float32)
    if prim.kind == "box":
        half = torch.tensor(
            [0.5 * float(d) for d in prim.dimensions_m], dtype=torch.float32
        )
        return CollisionShapeDesc(
            name=prim.id,
            shape_type=RigidBodyShape.BOX,
            local_pose=identity,
            half_extents=half,
        )
    if prim.kind == "sphere":
        return CollisionShapeDesc(
            name=prim.id,
            shape_type=RigidBodyShape.SPHERE,
            local_pose=identity,
            radius=float(prim.dimensions_m[0]),
        )
    if prim.kind == "cylinder":
        import trimesh

        radius = float(prim.dimensions_m[0])
        height = float(prim.dimensions_m[1])
        cyl = trimesh.creation.cylinder(radius=radius, height=height, sections=64)
        return CollisionShapeDesc(
            name=prim.id,
            shape_type=RigidBodyShape.CONVEX,
            local_pose=identity,
            vertices=torch.as_tensor(cyl.vertices, dtype=torch.float32),
            triangles=torch.as_tensor(cyl.faces, dtype=torch.int32),
        )
    raise ValueError(f"Unsupported PrimitiveObstacle kind {prim.kind!r}")


def _mesh_to_shape_desc(mesh_obs: MeshObstacle) -> Any:
    import trimesh
    from embodichain.lab.sim.objects.rigid_object import (
        CollisionShapeDesc,
        RigidBodyShape,
    )

    loaded = trimesh.load(mesh_obs.mesh_path, force="mesh")
    scale = torch.tensor(mesh_obs.scale, dtype=torch.float32).unsqueeze(0)
    verts = torch.as_tensor(loaded.vertices, dtype=torch.float32) * scale
    tris = torch.as_tensor(loaded.faces, dtype=torch.int32)
    return CollisionShapeDesc(
        name=mesh_obs.id,
        shape_type=RigidBodyShape.MESH,
        local_pose=torch.eye(4, dtype=torch.float32),
        vertices=verts,
        triangles=tris,
    )


def _build_curobo_scene_snapshots(
    scene: SceneSpec | None,
    *,
    ref_to_curobo_base: torch.Tensor,
) -> dict[str, Any] | None:
    """Convert ``SceneSpec`` obstacles into ``CollisionObjectSnapshot`` providers."""
    if scene is None or (not scene.primitives and not scene.meshes):
        return None

    from embodichain.lab.sim.scene.collision_sources import CollisionObjectSnapshot

    snapshots: dict[str, Any] = {}
    for prim in scene.primitives:
        shape = _primitive_to_shape_desc(prim)
        pose_b1 = _pose_matrix_b1(
            prim.position_m, prim.quaternion_xyzw, ref_to_curobo_base
        )
        snapshots[prim.id] = CollisionObjectSnapshot(
            shapes=(shape,),
            pose=pose_b1,
            provenance="benchmark_scene_spec_primitive",
        )
    for mesh_obs in scene.meshes:
        shape = _mesh_to_shape_desc(mesh_obs)
        pose_b1 = _pose_matrix_b1(
            mesh_obs.position_m, mesh_obs.quaternion_xyzw, ref_to_curobo_base
        )
        snapshots[mesh_obs.id] = CollisionObjectSnapshot(
            shapes=(shape,),
            pose=pose_b1,
            provenance="benchmark_scene_spec_mesh",
        )
    return snapshots or None


class CuroboOfflinePlanner(OfflinePlanner):
    """GPU cuRobo V2 offline planner via EmbodiChain headless SimulationManager."""

    def __init__(self, spec: Any, context: Any) -> None:
        super().__init__(spec, context)
        self._sim: Any = None
        self._sim_robot: Any = None
        self._sim_batch_size: int | None = None
        self._generators: dict[tuple[Any, ...], Any] = {}

    def availability(self) -> tuple[bool, str | None]:
        if self.context.device.type != "cuda" or not torch.cuda.is_available():
            return False, "cuRobo requires a CUDA device."
        if importlib.util.find_spec("curobo") is None:
            return False, "curobo package is not installed."
        return True, None

    def _destroy_sim(self) -> None:
        for gen in self._generators.values():
            if hasattr(gen, "close"):
                gen.close()
        self._generators.clear()
        if self._sim is not None:
            self._sim.close()
        self._sim = None
        self._sim_robot = None
        self._sim_batch_size = None

    def _ensure_sim(self, batch_size: int) -> Any:
        if self._sim is not None and self._sim_batch_size == batch_size:
            return self._sim_robot
        self._destroy_sim()

        from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
        from embodichain.lab.sim.cfg import DefaultPhysicsCfg

        self._sim = SimulationManager(
            SimulationManagerCfg(
                headless=True,
                sim_device=str(self.context.device),
                num_envs=batch_size,
                arena_space=2.0,
                physics_cfg=DefaultPhysicsCfg(),
            ),
            requires_native_renderer=False,
        )
        robot_cfg = build_sim_robot_cfg(self.context.robot)
        self._sim_robot = self._sim.add_robot(cfg=robot_cfg)
        self._sim.prepare()
        self._sim_batch_size = batch_size
        return self._sim_robot

    def _policy_ref_to_sim_world(
        self, robot: Any, device: torch.device
    ) -> torch.Tensor:
        """Return ``(B, 4, 4)`` transform mapping benchmark policy-reference poses to simulator-world poses."""
        part_base_world = (
            robot.get_control_part_base_pose("arm", to_matrix=True)
            .detach()
            .to(device=device, dtype=torch.float32)
        )
        off = self.context.robot.policy_reference_offset
        ref_offset = torch.eye(4, dtype=torch.float32, device=device)
        ref_offset[:3, :3] = quat_to_rotmat(
            torch.tensor(off[3:7], dtype=torch.float32, device=device)
        )
        ref_offset[:3, 3] = torch.tensor(off[:3], dtype=torch.float32, device=device)
        return torch.matmul(part_base_world, ref_offset.unsqueeze(0))

    def _policy_ref_to_curobo_base(self, robot: Any) -> torch.Tensor:
        """Transform from benchmark policy reference frame to cuRobo's URDF root frame."""
        sim_base = (
            robot.get_local_pose(to_matrix=True)[0].detach().to("cpu", torch.float32)
        )
        part_base = (
            robot.get_control_part_base_pose("arm", to_matrix=True)[0]
            .detach()
            .to("cpu", torch.float32)
        )
        off = self.context.robot.policy_reference_offset
        ref_offset = torch.eye(4, dtype=torch.float32)
        ref_offset[:3, :3] = quat_to_rotmat(torch.tensor(off[3:7], dtype=torch.float32))
        ref_offset[:3, 3] = torch.tensor(off[:3], dtype=torch.float32)
        return torch.linalg.inv(sim_base) @ part_base @ ref_offset

    def _get_generator(
        self,
        batch_size: int,
        vel_rad_s: tuple[float, ...],
        acc_rad_s2: tuple[float, ...],
        scene: SceneSpec | None,
    ) -> Any:
        robot = self._ensure_sim(batch_size)
        scene_digest = _scene_cache_digest(scene)
        key = (batch_size, scene_digest, *vel_rad_s, *acc_rad_s2)
        if key in self._generators:
            return self._generators[key]

        from embodichain.lab.sim.motion.motion_generator import (
            MotionGenCfg,
            MotionGenerator,
        )
        from embodichain.lab.sim.motion.planners import (
            CuroboAutoGenCfg,
            CuroboPlannerCfg,
            CuroboWorldCfg,
        )
        from embodichain.lab.sim.motion.planners.curobo.curobo_yaml import (
            _curobo_joint_limits,
        )

        defaults = _curobo_joint_limits(robot)
        active_ids = list(robot.active_joint_ids)
        controlled_ids = list(robot.get_joint_ids("arm"))

        max_v = [v if v > 0 else 0.2 for v in defaults["max_velocity"]]
        max_a = list(defaults["max_acceleration"])
        for col, j_id in enumerate(controlled_ids):
            idx = active_ids.index(j_id)
            max_v[idx] = float(vel_rad_s[col])
            max_a[idx] = float(acc_rad_s2[col])

        ref_to_base = self._policy_ref_to_curobo_base(robot)
        rigid_objects = _build_curobo_scene_snapshots(
            scene, ref_to_curobo_base=ref_to_base
        )

        params = self.spec.params
        world = CuroboWorldCfg(
            rigid_objects=rigid_objects,
            voxel_size=float(params.get("voxel_size", 0.01)),
            voxel_padding=float(params.get("voxel_padding", 0.1)),
            dynamic_obstacle_names=[],
            multi_env=False,
        )
        effective_cache_dir, matched_spheres, sphere_source = (
            _resolve_curobo_cache_and_spheres(
                self.context.robot.robot_id, robot, params
            )
        )
        self._resolved_runtime_info = {"curobo_sphere_source": sphere_source}
        planner_cfg = CuroboPlannerCfg(
            robot_uid=robot.uid,
            max_velocity=max_v,
            max_acceleration=max_a,
            world=world,
            auto_gen=CuroboAutoGenCfg(
                cache_dir=effective_cache_dir,
                num_spheres=(
                    int(params["num_spheres"])
                    if params.get("num_spheres") is not None
                    else None
                ),
                sphere_density=float(params.get("sphere_density", 0.1)),
                surface_radius=float(params.get("surface_radius", 0.005)),
                iterations=int(params.get("auto_gen_iterations", 100)),
                collision_sphere_buffer=float(
                    params.get("collision_sphere_buffer", 0.0)
                ),
                force=bool(params.get("auto_gen_force", False)),
            ),
            collision_activation_distance=float(
                params.get("collision_activation_distance", 0.03)
            ),
            position_tolerance=float(
                params.get(
                    "position_tolerance",
                    min(0.004, float(self.context.tolerances.position_m) * 0.8),
                )
            ),
            orientation_tolerance=float(
                params.get(
                    "orientation_tolerance",
                    min(0.04, float(self.context.tolerances.orientation_rad) * 0.8),
                )
            ),
            max_attempts=int(params.get("max_attempts", 4)),
            max_planning_time=float(params.get("max_planning_time", 3.0)),
            use_cuda_graph=bool(params.get("use_cuda_graph", True)),
            cuda_graph_fallback=bool(params.get("cuda_graph_fallback", True)),
            interpolation_dt=float(params.get("sample_dt", 0.01)),
            enable_timeopt=True,
            preserve_plan_samples=True,
            warmup_iterations=int(params.get("warmup_iterations", 1)),
        )
        gen = MotionGenerator(MotionGenCfg(planner_cfg=planner_cfg))
        if matched_spheres is not None:
            _seed_precalibrated_curobo_yaml(
                gen.planner, matched_spheres, control_part="arm"
            )
        self._generators[key] = gen
        return gen

    @property
    def runtime_info(self) -> dict[str, Any]:
        return dict(getattr(self, "_resolved_runtime_info", None) or {})

    def plan(self, case: MotionCase) -> OfflinePlanOutput:
        from embodichain.lab.sim.motion.motion_generator import MotionGenOptions
        from embodichain.lab.sim.motion.planners import (
            CuroboPlanOptions,
            MoveType,
            PlanState,
        )

        dev = self.context.device
        kin = self.context.kinematics
        c = case.to(device=dev, dtype=torch.float32)
        gen = self._get_generator(
            c.batch_size,
            c.limits.velocity_rad_s,
            c.limits.acceleration_rad_s2,
            c.scene,
        )
        all_pure_pose = all(m == "pose" for m in c.goal_modalities)
        move_type = MoveType.EEF_MOVE if all_pure_pose else MoveType.JOINT_MOVE
        gen.planner.prepare_backend(
            control_part="arm",
            batch_size=c.batch_size,
            move_type=move_type,
        )

        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()

        all_pure_joint = all(m == "joint" for m in c.goal_modalities)
        alive = torch.ones((c.batch_size,), dtype=torch.bool, device=dev)

        if all_pure_pose:
            world_from_ref = self._policy_ref_to_sim_world(self._sim_robot, dev)
            targets = []
            for k in range(c.num_goals):
                mat = (
                    torch.eye(4, dtype=torch.float32, device=dev)
                    .unsqueeze(0)
                    .expand(c.batch_size, 4, 4)
                    .clone()
                )
                mat[:, :3, 3] = c.goal_position[:, k]
                mat[:, :3, :3] = quat_to_rotmat(c.goal_quaternion[:, k])
                world_mat = torch.bmm(world_from_ref, mat)
                targets.append(PlanState(xpos=world_mat, move_type=MoveType.EEF_MOVE))
        elif all_pure_joint:
            targets = [
                PlanState(qpos=c.goal_qpos[:, k], move_type=MoveType.JOINT_MOVE)
                for k in range(c.num_goals)
            ]
        else:
            current = c.start_qpos.clone()
            targets = []
            for k, mod in enumerate(c.goal_modalities):
                if mod == "joint":
                    solved = c.goal_qpos[:, k]
                    ok = torch.isfinite(solved).all(dim=-1)
                else:
                    mat = (
                        torch.eye(4, dtype=torch.float32, device=dev)
                        .unsqueeze(0)
                        .expand(c.batch_size, 4, 4)
                        .clone()
                    )
                    mat[:, :3, 3] = c.goal_position[:, k]
                    mat[:, :3, :3] = quat_to_rotmat(c.goal_quaternion[:, k])
                    ok, solved = _solve_masked_ik(
                        mat,
                        current,
                        kin.lower,
                        kin.upper,
                        kin.forward_tcp_matrix,
                        mod,
                    )
                    # Retry colliding IK branches from perturbed seeds so cuRobo receives collision-free joint targets
                    from ..collision import evaluate_config_clearances

                    sc_ik, ec_ik = evaluate_config_clearances(
                        kin, solved, scene=c.scene
                    )
                    clr_ok = sc_ik >= 0.002
                    if ec_ik is not None:
                        clr_ok = clr_ok & (ec_ik >= 0.002)
                    if not bool((~ok | clr_ok).all().item()):
                        span_ik = kin.upper - kin.lower
                        gen_ik = torch.Generator(device=dev).manual_seed(
                            int(c.seed) + k * 97 + 13
                        )
                        for _ in range(4):
                            need_ik = ok & (~clr_ok)
                            if not bool(need_ik.any().item()):
                                break
                            seed_q = (
                                kin.lower
                                + (
                                    0.1
                                    + 0.8
                                    * torch.rand(
                                        current.shape,
                                        generator=gen_ik,
                                        device=dev,
                                        dtype=current.dtype,
                                    )
                                )
                                * span_ik
                            )
                            ok_alt, alt_q = _solve_masked_ik(
                                mat,
                                seed_q,
                                kin.lower,
                                kin.upper,
                                kin.forward_tcp_matrix,
                                mod,
                            )
                            sc_alt, ec_alt = evaluate_config_clearances(
                                kin, alt_q, scene=c.scene
                            )
                            alt_clr = sc_alt >= 0.002
                            if ec_alt is not None:
                                alt_clr = alt_clr & (ec_alt >= 0.002)
                            take_alt = need_ik & ok_alt & alt_clr
                            if bool(take_alt.any().item()):
                                solved = torch.where(
                                    take_alt.unsqueeze(-1), alt_q, solved
                                )
                                clr_ok = clr_ok | take_alt
                alive &= ok
                current = torch.where(alive.unsqueeze(-1), solved, c.start_qpos)
                targets.append(
                    PlanState(qpos=current.clone(), move_type=MoveType.JOINT_MOVE)
                )

        res = gen.generate(
            targets,
            MotionGenOptions(
                start_qpos=c.start_qpos,
                control_part="arm",
                plan_opts=CuroboPlanOptions(),
            ),
        )
        torch.cuda.synchronize(dev)
        wall_ms = (time.perf_counter() - t0) * 1e3

        pos = res.positions.to(device=dev, dtype=torch.float32)
        vel = (
            res.velocities.to(device=dev, dtype=torch.float32)
            if getattr(res, "velocities", None) is not None
            else None
        )
        dt = res.dt.to(device=dev, dtype=torch.float32)
        if dt.ndim == 1:
            dt = dt.unsqueeze(0).expand(c.batch_size, -1).clone()
        if dt.shape[1] > 0:
            dt = dt.clone()
            dt[:, 0] = 0.0

        rep_ok = res.success.to(device=dev, dtype=torch.bool) & alive
        if dt.shape[1] <= 1:
            valid_steps = torch.ones((c.batch_size,), dtype=torch.int64, device=dev)
        else:
            step_idx = torch.arange(
                2, dt.shape[1] + 1, dtype=torch.int64, device=dev
            ).unsqueeze(0)
            valid_steps = torch.where(
                dt[:, 1:] > 0.0, step_idx, torch.ones_like(step_idx)
            ).amax(dim=-1)

        return OfflinePlanOutput(
            positions=pos,
            velocities=vel,
            time_deltas=dt,
            valid_steps=valid_steps,
            reported_success=rep_ok,
            plan_wall_time_ms=wall_ms,
            timing_is_solved=True,
        )

    def close(self) -> None:
        self._destroy_sim()


def _load_curobo_sphere_catalog() -> dict[str, Any]:
    from pathlib import Path

    catalog_path = (
        Path(__file__).resolve().parent.parent
        / "data"
        / "curobo_collision_spheres.json"
    )
    if not catalog_path.is_file():
        return {}
    return json.loads(catalog_path.read_text(encoding="utf-8"))


_CUROBO_SPHERE_CATALOG_CACHE: dict[str, Any] | None = None


def _get_curobo_sphere_catalog() -> dict[str, Any]:
    global _CUROBO_SPHERE_CATALOG_CACHE
    if _CUROBO_SPHERE_CATALOG_CACHE is None:
        _CUROBO_SPHERE_CATALOG_CACHE = _load_curobo_sphere_catalog()
    return _CUROBO_SPHERE_CATALOG_CACHE


def _curobo_catalog_entry_tag(
    fit_params: dict[str, Any], collision_spheres: dict[str, Any]
) -> str:
    """Return a deterministic 16-hex digest for one pre-calibrated cuRobo sphere model."""
    payload = json.dumps(
        {"fit_params": fit_params, "collision_spheres": collision_spheres},
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def _static_curobo_sphere_source(
    robot_id: str,
    *,
    use_precalibrated_spheres: bool = True,
    auto_gen_force: bool = False,
    num_spheres: int | None = None,
    sphere_density: float = 0.1,
    surface_radius: float = 0.005,
    auto_gen_iterations: int = 100,
) -> str:
    """Predict the effective cuRobo sphere source without starting a simulator."""
    if not use_precalibrated_spheres or auto_gen_force:
        return "auto_fit"
    catalog = _get_curobo_sphere_catalog()
    entries = catalog.get("entries")
    if not isinstance(entries, dict):
        return "auto_fit"
    fit = catalog.get("fit_params", {})
    if (
        num_spheres != fit.get("num_spheres")
        or abs(float(sphere_density) - float(fit.get("sphere_density", 0.1))) > 1e-9
        or abs(float(surface_radius) - float(fit.get("surface_radius", 0.005))) > 1e-9
        or int(auto_gen_iterations) != int(fit.get("iterations", 100))
    ):
        return "auto_fit"
    entry = entries.get(robot_id)
    if not isinstance(entry, dict) or "collision_spheres" not in entry:
        return "auto_fit"
    tag = _curobo_catalog_entry_tag(fit, entry["collision_spheres"])
    return f"precalibrated:{tag}"


def _match_precalibrated_spheres(
    robot_id: str,
    sim_robot: Any,
    *,
    num_spheres: int | None,
    sphere_density: float,
    surface_radius: float,
    iterations: int,
) -> tuple[dict[str, list[dict[str, Any]]], str] | None:
    import copy

    catalog = _get_curobo_sphere_catalog()
    entries = catalog.get("entries")
    if not isinstance(entries, dict) or not entries:
        return None
    fit = catalog.get("fit_params", {})
    if (
        num_spheres != fit.get("num_spheres")
        or abs(float(sphere_density) - float(fit.get("sphere_density", 0.1))) > 1e-9
        or abs(float(surface_radius) - float(fit.get("surface_radius", 0.005))) > 1e-9
        or int(iterations) != int(fit.get("iterations", 100))
    ):
        return None

    actual_sigs: dict[str, tuple[int, int, list[int]]] = {}
    for link_name in sim_robot.get_link_names() or []:
        verts, faces = sim_robot.get_link_vert_face(link_name)
        if verts is None or faces is None or verts.numel() == 0 or faces.numel() == 0:
            continue
        v_cpu = verts.detach().to(device="cpu", dtype=torch.float64)
        vmin = torch.round(v_cpu.amin(dim=0) * 1e6).to(torch.int64).tolist()
        vmax = torch.round(v_cpu.amax(dim=0) * 1e6).to(torch.int64).tolist()
        actual_sigs[link_name] = (
            int(verts.shape[0]),
            int(faces.shape[0]),
            [*vmin, *vmax],
        )

    candidates: list[dict[str, Any]] = []
    if robot_id in entries:
        candidates.append(entries[robot_id])
    candidates.extend(ent for k, ent in entries.items() if k != robot_id)

    actual_keys = set(actual_sigs)
    for entry in candidates:
        exp_sigs = entry.get("link_mesh_signatures", {})
        if set(exp_sigs) != actual_keys:
            continue
        matched = True
        for lk, (nv, nf, bounds) in actual_sigs.items():
            exp = exp_sigs[lk]
            if (
                len(exp) != 8
                or nv != exp[0]
                or nf != exp[1]
                or any(abs(a - b) > 5 for a, b in zip(bounds, exp[2:], strict=True))
            ):
                matched = False
                break
        if matched:
            spheres = copy.deepcopy(entry["collision_spheres"])
            return spheres, _curobo_catalog_entry_tag(fit, spheres)
    return None


def _resolve_curobo_cache_and_spheres(
    robot_id: str,
    sim_robot: Any,
    params: Any,
) -> tuple[str, dict[str, list[dict[str, Any]]] | None, str]:
    """Choose an isolated cache namespace so warm auto-fit caches never override bundled spheres."""
    import os

    raw_cache = params.get("cache_dir")
    base_cache_dir = (
        str(raw_cache)
        if raw_cache is not None
        else os.path.join(
            os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")),
            "embodichain_curobo",
        )
    )
    use_precalibrated = bool(params.get("use_precalibrated_spheres", True))
    force_autogen = bool(params.get("auto_gen_force", False))
    num_spheres = (
        int(params["num_spheres"]) if params.get("num_spheres") is not None else None
    )
    sphere_density = float(params.get("sphere_density", 0.1))
    surface_radius = float(params.get("surface_radius", 0.005))
    iterations = int(params.get("auto_gen_iterations", 100))

    if use_precalibrated and not force_autogen:
        match = _match_precalibrated_spheres(
            robot_id,
            sim_robot,
            num_spheres=num_spheres,
            sphere_density=sphere_density,
            surface_radius=surface_radius,
            iterations=iterations,
        )
        if match is not None:
            spheres, tag = match
            return (
                os.path.join(base_cache_dir, f"precalibrated_{tag}"),
                spheres,
                f"precalibrated:{tag}",
            )

    return os.path.join(base_cache_dir, "auto_fit"), None, "auto_fit"


def _seed_precalibrated_curobo_yaml(
    curobo_planner: Any,
    collision_spheres: dict[str, list[dict[str, Any]]],
    *,
    control_part: str = "arm",
) -> bool:
    """Materialize and verify cached cuRobo robot YAML from pre-calibrated MorphIt spheres."""
    import os
    import tempfile

    from curobo._src.robot.parser.parser_urdf import UrdfRobotParser
    import yaml

    from embodichain.lab.sim.motion.planners.curobo.curobo_yaml import (
        _TCP_LINK,
        _curobo_joint_limits,
        _pose_matrix_to_list,
        _write_velocity_limited_urdf,
    )

    robot = getattr(curobo_planner, "robot", None)
    cfg = getattr(curobo_planner, "cfg", None)
    if robot is None or cfg is None or cfg.auto_gen.force or not collision_spheres:
        return False

    auto = cfg.auto_gen
    solvers = getattr(robot, "_solvers", None) or {}
    solver = solvers.get(control_part) if solvers else None
    tool_frame = getattr(solver, "end_link_name", None) if solver is not None else None
    if tool_frame is None:
        part_links = robot.get_control_part_link_names(control_part) or []
        if not part_links:
            return False
        tool_frame = part_links[-1]

    tool_frame_to_tcp = None
    if solver is not None:
        tcp_xpos = getattr(solver, "tcp_xpos", None)
        if tcp_xpos is not None:
            tool_frame_to_tcp = tcp_xpos.tolist()

    urdf_path = robot.cfg.fpath
    cache_dir = auto.cache_dir or os.path.join(
        os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")),
        "embodichain_curobo",
    )
    cache_key = curobo_planner._robot_yaml_cache_key(
        urdf_path, control_part, tool_frame, auto, tool_frame_to_tcp
    )
    cache_path = os.path.join(cache_dir, f"{cache_key}.yml")
    motion_urdf_path = os.path.splitext(cache_path)[0] + ".motion.urdf"
    if os.path.exists(cache_path) and os.path.exists(motion_urdf_path):
        try:
            with open(cache_path, encoding="utf-8") as fh:
                existing = yaml.safe_load(fh) or {}
            existing_spheres = (
                existing.get("robot_cfg", {})
                .get("kinematics", {})
                .get("collision_spheres")
            )
            if existing_spheres == collision_spheres:
                return True
        except Exception:  # noqa: BLE001
            pass

    limits = _curobo_joint_limits(
        robot, max_velocity=cfg.max_velocity, max_acceleration=cfg.max_acceleration
    )
    control_joints = set((robot.control_parts or {}).get(control_part, []))
    velocity_caps = dict(
        zip(
            (robot.joint_names[index] for index in robot.active_joint_ids),
            limits["max_velocity"],
        )
    )
    if any(velocity_caps.get(name) == 0 for name in control_joints):
        return False

    base_link: str | None = None
    try:
        parser = UrdfRobotParser(urdf_path, load_meshes=False, build_scene_graph=True)
        parser.build_link_parent()
        base_link = parser.root_link
    except Exception:  # noqa: BLE001
        base_link = None
    if base_link is None:
        link_names_fb = robot.get_link_names() or []
        base_link = getattr(robot.cfg, "base_link_name", None) or (
            link_names_fb[0] if link_names_fb else "base_link"
        )

    joint_names = list(robot.joint_names)
    init_qpos = list(robot.cfg.init_qpos) if robot.cfg.init_qpos is not None else []
    if len(init_qpos) != len(joint_names):
        try:
            init_qpos = robot.get_qpos()[0].detach().cpu().tolist()
        except Exception:  # noqa: BLE001
            init_qpos = [0.0] * len(joint_names)
    cspace_pairs = [
        (joint_names[index], float(init_qpos[index]))
        for index in robot.active_joint_ids
    ]
    cspace = {
        "joint_names": [j for j, _ in cspace_pairs],
        "default_joint_position": [v for _, v in cspace_pairs],
        "max_acceleration": limits["max_acceleration"],
        "max_jerk": 500.0,
        "cspace_distance_weight": [1.0] * len(cspace_pairs),
        "null_space_weight": [1.0] * len(cspace_pairs),
    }
    lock_joints = {
        jname: val for jname, val in cspace_pairs if jname not in control_joints
    }

    extra_links: dict[str, Any] = {}
    resolved_tool_frame = tool_frame
    if tool_frame_to_tcp is not None:
        if _TCP_LINK in (robot.get_link_names() or []):
            return False
        transform = torch.as_tensor(
            tool_frame_to_tcp, dtype=torch.float32, device="cpu"
        )
        if transform.shape != (4, 4) or not bool(torch.isfinite(transform).all()):
            return False
        extra_links[_TCP_LINK] = {
            "link_name": _TCP_LINK,
            "joint_name": f"{_TCP_LINK}_joint",
            "joint_type": "FIXED",
            "parent_link_name": tool_frame,
            "fixed_transform": _pose_matrix_to_list(transform),
            "link_mass": 0.0,
            "link_inertia": [0.0] * 6,
        }
        resolved_tool_frame = _TCP_LINK

    written_urdf = _write_velocity_limited_urdf(
        urdf_path,
        cache_path,
        {name: value if value > 0 else 1.0 for name, value in velocity_caps.items()},
    )
    collision_link_names = list(collision_spheres.keys())
    data: dict[str, Any] = {
        "robot_cfg": {
            "kinematics": {
                "format_version": 2.0,
                "base_link": base_link,
                "urdf_path": written_urdf,
                "asset_root_path": os.path.dirname(os.path.abspath(urdf_path)),
                "tool_frames": [resolved_tool_frame],
                "collision_link_names": collision_link_names,
                "collision_spheres": collision_spheres,
                "collision_sphere_buffer": float(auto.collision_sphere_buffer),
                "mesh_link_names": list(collision_link_names),
                "lock_joints": lock_joints or None,
                "cspace": cspace,
                "use_global_cumul": True,
            }
        }
    }
    if extra_links:
        data["robot_cfg"]["kinematics"]["extra_links"] = extra_links

    abs_dir = os.path.dirname(os.path.abspath(cache_path))
    os.makedirs(abs_dir, exist_ok=True)
    fd, tmp_yaml = tempfile.mkstemp(prefix=".curobo_seed_", suffix=".yml", dir=abs_dir)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as yaml_file:
            yaml.dump(data, yaml_file, default_flow_style=False, sort_keys=False)
        os.replace(tmp_yaml, cache_path)
    except Exception:
        if os.path.exists(tmp_yaml):
            os.unlink(tmp_yaml)
        raise
    return True
