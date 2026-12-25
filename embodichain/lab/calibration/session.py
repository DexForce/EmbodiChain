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

"""Bind calibration parameters to a prepared scene, one transform per physical root."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import torch

from embodichain.compute.calibration import pose_delta
from embodichain.utils.math import trans_matrix_to_xyz_quat

from .profile import CalibrationProfile
from ._binding import CalibrationBinding

if TYPE_CHECKING:
    from embodichain.lab.sim import SimulationManager
    from embodichain.lab.sim.objects import Robot

__all__ = ["CalibrationSession"]


def _digest(data: Mapping[str, Any]) -> str:
    encoded = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def _sample_identity(record: Mapping[str, Any]) -> str:
    # The draw key is independent of device rounding in FK and matrix products.
    keys = (
        "profile",
        "binding",
        "seed",
        "worker",
        "env_id",
        "index",
        "gamma",
        "distribution",
    )
    return _digest({key: record.get(key) for key in keys})


def _check(actual: torch.Tensor, expected: torch.Tensor, label: str) -> None:
    if not torch.allclose(actual, expected.to(actual), rtol=0, atol=1e-5):
        raise ValueError(f"Calibration readback mismatch for {label}")


def _limits(q: torch.Tensor, bounds: torch.Tensor, label: str) -> None:
    if not torch.all(torch.isfinite(q) & (q >= bounds[..., 0]) & (q <= bounds[..., 1])):
        raise ValueError(f"{label}: outside physical joint limits")


class CalibrationSession:
    """Per-scene episode state. Native robot handles always use physical angles.

    Bind after scene preparation. Use reset for fresh samples or to replay
    metadata. Commands are packed by arm, in the control part's non-mimic
    joint order. A failed reset blocks commands until those rows recover.
    """

    def __init__(
        self,
        sim: SimulationManager,
        profile: CalibrationProfile,
        *,
        binding: CalibrationBinding | Mapping[str, Any] | None = None,
    ) -> None:
        self.sim = sim
        self.profile = profile
        source = profile.to_dict().get("source")
        if not isinstance(source, dict):
            source = {}
        if source.get("validated") is False:
            raise ValueError("Calibration has failed qualification")
        calibrated = source.get("schema") in {
            "embodichain.piper-import/1",
            "embodichain.fitted/1",
        }
        self.binding = profile.bind(
            binding.to_dict() if isinstance(binding, CalibrationBinding) else binding
        )
        self.robots = {}
        self.cameras = {}
        self._intrinsics = {}
        self.parts = {}
        self._indices = {}
        self._zero_ids = {}
        self._mounts = {}
        self._initial = {}
        self.joint_names = []
        self._counter = [0] * sim.num_envs
        self._revisions = [0] * sim.num_envs
        self._records: dict[int, dict[str, Any]] = {}
        self._invalid = set(range(sim.num_envs))
        initial_bias = {}
        self._flip = torch.diag(
            torch.tensor(
                [1.0, -1.0, -1.0, 1.0], device=profile.device, dtype=torch.float64
            )
        )
        seen = set()
        owners = {}
        for group in profile.installations:
            for key in group.ids:
                uid = self.binding.routes[key][0]
                if uid in owners and (
                    owners[uid] is not group or group.kind not in ("fixed", "anchored")
                ):
                    raise ValueError(f"Independent bases cannot share robot {uid}")
                owners[uid] = group
        for key, arm in profile.arms.items():
            uid, part = self.binding.routes[key]
            robot = sim.get_robot(uid)
            if (
                robot is None
                or not robot.control_parts
                or part not in robot.control_parts
            ):
                raise ValueError(f"{key}: missing robot or control part {uid}/{part}")
            if calibrated:
                from embodichain.lab.sim.cfg.source import _asset_file_path
                from ._kinematics import _check_kinematics

                path = _asset_file_path(robot.cfg)
                if not path or not str(path).lower().endswith(".urdf"):
                    raise ValueError(f"{key}: a matching calibrated URDF is required")
                _check_kinematics(path, source["joints"][key])
                scale = torch.as_tensor(robot.cfg.body_scale, dtype=torch.float64)
                if scale.shape != (3,) or not torch.equal(
                    scale, torch.ones_like(scale)
                ):
                    raise ValueError(f"{key}: calibrated URDF requires unit body scale")
            self.robots[uid] = robot
            q = robot.get_qpos()
            if q.device != profile.to_world.device:
                raise ValueError(f"{key}: load calibration profile on {q.device}")
            zeros = [robot.joint_names.index(j) for j in arm.joints]
            self._zero_ids[key] = zeros
            if uid not in self._initial:
                self._initial[uid] = robot._initial_joint_positions().to(q).clone()
                initial_bias[uid] = torch.zeros_like(q)
            # Rigid installation between the calibration datum and the asset root.
            base = robot.get_link_pose(arm.base_link, to_matrix=True).double()
            offset = torch.linalg.inv(base) @ robot.get_local_pose(True).double()
            _check(offset, offset[:1].expand_as(offset), f"{key} base-to-root")
            self._mounts[key] = offset[0]
            if camera_uid := self.binding.cameras.get(key):
                cam = sim.get_sensor(camera_uid)
                if (
                    cam is None
                    or cam.cfg.extrinsics.parent != f"{uid}/{arm.camera_link}"
                ):
                    raise ValueError(
                        f"{key}: camera {camera_uid} must be mounted on {uid}/{arm.camera_link}"
                    )
                if calibrated:
                    expected = source["cameras"][key]
                    if any(
                        getattr(cam.cfg, name) != expected[name]
                        for name in ("width", "height")
                        if name in expected
                    ) or not torch.allclose(
                        torch.as_tensor(cam.cfg.intrinsics, dtype=torch.float64),
                        torch.as_tensor(expected["intrinsics"], dtype=torch.float64),
                        rtol=0,
                        atol=1e-5,
                    ):
                        raise ValueError(
                            f"{key}: incompatible calibrated camera intrinsics or resolution"
                        )
                    fx, fy, cx, cy = expected["intrinsics"]
                    self._intrinsics[camera_uid] = torch.tensor(
                        [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
                        device=profile.device,
                        dtype=torch.float32,
                    )
                self.cameras[camera_uid] = cam
        for name, (uid, part) in self.binding.routes.items():
            robot = self.robots[uid]
            if part not in robot.control_parts:
                raise ValueError(f"{name}: missing robot or control part {uid}/{part}")
            ids = robot.get_joint_ids(part, remove_mimic=True)
            if not ids or any((uid, j) in seen for j in ids):
                raise ValueError(f"{name}: missing or overlapping control joints")
            if not set(self._zero_ids.get(name, ())).issubset(ids):
                raise ValueError(f"{name}: zero offset outside control part")
            seen.update((uid, j) for j in ids)
            start = len(self.joint_names)
            self.joint_names.extend(f"{name}/{robot.joint_names[j]}" for j in ids)
            self.parts[name] = list(range(start, len(self.joint_names)))
            self._indices[name] = torch.tensor(ids, device=profile.device)
        layout = {
            "packed_joints": self.joint_names,
            "robots": {
                uid: [list(robot.joint_names), self._initial[uid].tolist()]
                for uid, robot in self.robots.items()
            },
            "cameras": {
                uid: [
                    cam.cfg.width,
                    cam.cfg.height,
                    cam.cfg.intrinsics,
                ]
                for uid, cam in self.cameras.items()
            },
        }
        self._binding = _digest({**layout, "routes": self.binding.to_dict()})
        # Original recordings hashed scene defaults into the profile instead.
        # Never accept that pair when rebinding the same geometry elsewhere.
        self._legacy_identity = (
            (profile._legacy_digest, _digest(layout))
            if profile.default_binding is not None
            and self.binding.to_dict() == profile.default_binding.to_dict()
            else None
        )
        self._packed_bias = self.pack(initial_bias)
        self._dispatch = {}
        for uid in self.robots:
            keys = [k for k, (owner, _) in self.binding.routes.items() if owner == uid]
            self._dispatch[uid] = (
                torch.tensor(
                    [i for k in keys for i in self.parts[k]], device=profile.device
                ),
                torch.cat([self._indices[k] for k in keys]),
            )
        # Off reuses the prepared asset's own pose and camera installation.
        self._native_roots = {
            uid: r.get_local_pose(True).clone() for uid, r in self.robots.items()
        }
        self._native_cameras = {
            uid: c.get_local_pose(True).clone() for uid, c in self.cameras.items()
        }
        # Check shared fixed mounts even before the first episode.
        self._plan(profile.sample([(0, 0)], seed=0, distribution="nominal"))

    @property
    def limits(self) -> torch.Tensor:
        """Gather current physical limits, including changes to individual worlds."""
        return self.pack(
            {uid: r.body_data.qpos_limits for uid, r in self.robots.items()}
        )

    @property
    def encoder_limits(self) -> torch.Tensor:
        """Translate the physical interval by the same zero used to encode targets."""
        return self.limits - self._packed_bias.unsqueeze(-1)

    def invalidate(self, env_ids: torch.Tensor) -> None:
        """Block commands when the host aborts a reset after application."""
        self._invalid.update(env_ids.tolist())

    def reseed(self) -> None:
        """Restart per-row counters on an explicit seed revision."""
        self._counter = [0] * self.sim.num_envs

    def metadata(self, env_id: int) -> dict[str, Any]:
        """Return a detached, JSON-safe snapshot for a recorder or replay."""
        if env_id in self._invalid:
            raise RuntimeError("Uninitialized calibration row")
        return copy.deepcopy(self._records[env_id])

    def revision(self, env_id: int) -> int:
        """Identify the current local reset, including repeated replay draws.

        Args:
            env_id: Physical environment row.

        Returns:
            A monotonically increasing revision local to this session and row.
        """
        if env_id in self._invalid:
            raise RuntimeError("Uninitialized calibration row")
        return self._revisions[env_id]

    def sample_id(self, env_id: int) -> str:
        """Identify the draw key, scene binding and source row for this episode."""
        if env_id in self._invalid:
            raise RuntimeError("Uninitialized calibration row")
        return self._records[env_id]["sample_id"]

    def validate_record(self, record: Mapping[str, Any]) -> None:
        """Reject incompatible or modified recorder snapshots before application."""
        if (
            not isinstance(record, Mapping)
            or (record.get("profile"), record.get("binding"))
            not in ((self.profile.digest, self._binding), self._legacy_identity)
            or record.get("joint_names") != self.joint_names
            or record.get("command_space") != "encoder_absolute"
            or record.get("distribution")
            not in ("off", "nominal", "calibrated", "joint_gaussian", "joint_uniform")
            or record.get("sample_id") != _sample_identity(record)
            or record.get("record_digest")
            != _digest({k: v for k, v in record.items() if k != "record_digest"})
        ):
            raise ValueError("Replay calibration profile, binding or sample mismatch")

    def _plan(self, draws: torch.Tensor) -> tuple[dict, dict, dict, dict]:
        bases = self.profile.bases(draws)
        roots = {}
        zeros = {}
        cameras = {}
        for key, a in self.profile.arms.items():
            uid = self.binding.routes[key][0]
            root = bases[key] @ self._mounts[key]
            if uid in roots:
                _check(root, roots[uid], f"incompatible fixed assembly {uid}")
            else:
                roots[uid] = root
                zeros[uid] = self._initial[uid].new_zeros(
                    (len(draws), self._initial[uid].shape[0])
                )
            zeros[uid][:, self._zero_ids[key]] = (
                a.nominal_zero + draws[:, a.zero]
            ).float()
            if camera_uid := self.binding.cameras.get(key):
                cameras[camera_uid] = (
                    a.mount_cv
                    @ pose_delta(draws[:, a.wrist])
                    @ pose_delta(draws[:, a.residual])
                    @ self._flip
                ).float()
        return roots, zeros, cameras, bases

    def _episode_plan(
        self, ids: list[int], records: list[dict[str, Any]], draws: torch.Tensor
    ) -> tuple[dict, dict, dict, dict]:
        roots, zeros, mounts, bases = self._plan(draws)
        off = [i for i, r in enumerate(records) if r["distribution"] == "off"]
        if off:
            rows = [ids[i] for i in off]
            for uid, root in roots.items():
                root[off] = self._native_roots[uid][rows].to(root)
                zeros[uid][off] = 0
            for key, arm in self.profile.arms.items():
                bases[key][off] = roots[self.binding.routes[key][0]][
                    off
                ] @ torch.linalg.inv(self._mounts[key])
            for uid, mount in mounts.items():
                mount[off] = self._native_cameras[uid][rows]
        return roots, zeros, mounts, bases

    def _snapshot(self, ids: list[int]) -> tuple[dict, dict]:
        states = {}
        for uid, r in self.robots.items():
            states[uid] = dict(
                root_pose=r.get_local_pose()[ids],
                qpos=r.get_qpos()[ids],
                target_qpos=r.get_qpos(target=True)[ids],
                qvel=r.get_qvel()[ids],
                target_qvel=r.get_qvel(target=True)[ids],
                qf=r.get_qf()[ids],
                root_velocity=r.body_data.root_vel[ids],
            )
        return states, {
            uid: c.get_local_pose(True)[ids] for uid, c in self.cameras.items()
        }

    def _write_states(
        self,
        ids: list[int],
        states: dict[str, dict[str, torch.Tensor]],
        *,
        restoring: bool = False,
    ) -> None:
        newton = self.sim.physics.name == "newton"
        if newton:
            from embodichain.lab.sim.objects.backends.newton import (
                _requires_mujoco_reset,
            )

            if _requires_mujoco_reset(self.sim.spawn_result):
                from embodichain.lab.sim.objects.backends.scene import (
                    _write_mujoco_articulations,
                )

                # The packed prefix is calibrated. Carry other world members
                # through the same solver write, including during rollback.
                names = list(self.robots)
                names.extend(
                    uid
                    for uid in self.sim.get_robot_uid_list()
                    if uid not in self.robots
                )
                names.extend(self.sim.get_articulation_uid_list())
                batch = self.sim._newton_articulation_reset_batch(names, ids)
                robots = list(self.robots.values())
                _write_mujoco_articulations(
                    batch,
                    robots,
                    robots[0]._resolve_env_ids(ids),
                    [states[uid] for uid in self.robots],
                )
                return
        for uid, values in states.items():
            self.robots[uid].set_state(
                env_ids=ids,
                **values,
                clear_dynamics=not newton and not restoring,
                clamp_qpos=not restoring,
                clamp_target_qpos=not restoring,
            )
        if newton and not restoring:
            self.sim.clear_articulation_dynamics(env_ids=ids)

    def _restore(self, ids: list[int], snapshot: tuple[dict, dict]) -> None:
        states, cameras = snapshot
        self._write_states(ids, states, restoring=True)
        for uid, pose in cameras.items():
            self.cameras[uid].set_local_pose(pose, env_ids=ids)
        if cameras:
            self.sim.sync_render_state()
        restored, mounts = self._snapshot(ids)
        for uid, row in states.items():
            for name, expected in row.items():
                _check(restored[uid][name], expected, f"restore {uid}/{name}")
        for uid, pose in cameras.items():
            _check(mounts[uid], pose, f"restore {uid}")

    def _verify(self, ids: list[int], plan: tuple[dict, dict, dict, dict]) -> None:
        roots, zeros, cameras, bases = plan
        if cameras:
            self.sim.sync_render_state()
        for uid, root in roots.items():
            r = self.robots[uid]
            _check(r.get_local_pose(True)[ids], root, uid)
            q = r._project_reset_positions(self._initial[uid] + zeros[uid])
            _check(r.get_qpos()[ids], q, uid + "/qpos")
            _check(r.get_qpos(target=True)[ids], q, uid + "/target")
        for k, a in self.profile.arms.items():
            r = self.robots[self.binding.routes[k][0]]
            _check(
                r.get_link_pose(a.base_link, to_matrix=True)[ids], bases[k], k + "/base"
            )
            if camera_uid := self.binding.cameras.get(k):
                cam = self.cameras[camera_uid]
                if camera_uid in self._intrinsics:
                    _check(
                        cam.get_intrinsics()[ids],
                        self._intrinsics[camera_uid],
                        k + "/intrinsics",
                    )
                mount = cameras[camera_uid]
                _check(cam.get_local_pose(True)[ids], mount, k + "/mount")
                parent = r.get_link_pose(a.camera_link, to_matrix=True)[ids]
                _check(cam.get_arena_pose(True)[ids], parent @ mount, k + "/camera")

    def reset(
        self,
        env_ids: Sequence[int] | torch.Tensor | None = None,
        *,
        seed: int = 0,
        worker: int = 0,
        distribution: str = "joint_gaussian",
        gamma: float = 1.0,
        replay: Mapping[int, dict[str, Any]] | None = None,
    ) -> None:
        """Apply one joint draw per selected row without stepping physics.

        Replaying recorded values does not consume random draws. Unselected
        rows and their counters are preserved. On failure restore the state
        at entry to this method, including all previously written instances.
        """
        ids = (
            list(range(self.sim.num_envs))
            if env_ids is None
            else (
                env_ids.tolist() if isinstance(env_ids, torch.Tensor) else list(env_ids)
            )
        )
        if not ids:
            return
        if any(
            type(i) is not int or not 0 <= i < self.sim.num_envs for i in ids
        ) or len(ids) != len(set(ids)):
            raise ValueError("Expected unique, in-range environment IDs")
        self._invalid.update(ids)
        if replay is None:
            keys = [(i, self._counter[i]) for i in ids]
            draws = self.profile.sample(
                keys, seed=seed, worker=worker, distribution=distribution, gamma=gamma
            )
            records = [
                dict(
                    profile=self.profile.digest,
                    binding=self._binding,
                    seed=seed,
                    worker=worker,
                    env_id=i,
                    index=index,
                    gamma=gamma,
                    distribution=distribution,
                    draw=d,
                    joint_names=self.joint_names.copy(),
                    command_space="encoder_absolute",
                )
                for (i, index), d in zip(keys, draws.tolist(), strict=True)
            ]
        else:
            if set(replay) != set(ids):
                raise ValueError("Replay keys must match reset IDs")
            records = [copy.deepcopy(replay[i]) for i in ids]
            for record in records:
                self.validate_record(record)
            draws = torch.tensor(
                [r["draw"] for r in records],
                device=self.profile.device,
                dtype=torch.float64,
            )
        if (
            draws.shape != (len(ids), self.profile.sample_width)
            or not torch.isfinite(draws).all()
        ):
            raise ValueError("Invalid calibration sample")
        plan = self._episode_plan(ids, records, draws)
        roots, zeros, cameras, _ = plan
        # Preserve arena-relative targets, never global arena grid offsets.
        # The same draw must resolve to the same mount under a replay binding.
        for field, matrices in (("roots", roots), ("mounts", cameras)):
            if replay is None:
                for record in records:
                    record[field] = {}
            for uid, pose in matrices.items():
                if replay is None:
                    for record, matrix in zip(records, pose.tolist(), strict=True):
                        record[field][uid] = matrix
                else:
                    expected = torch.tensor(
                        [r[field][uid] for r in records],
                        dtype=pose.dtype,
                        device=pose.device,
                    )
                    if expected.shape != pose.shape:
                        raise ValueError(f"Invalid recorded {field} for {uid}")
                    _check(pose, expected, uid + "/replay")
        if replay is None:
            for record in records:
                record["sample_id"] = _sample_identity(record)
                record["record_digest"] = _digest(record)
        targets = {}
        for uid, r in self.robots.items():
            q = r._project_reset_positions(self._initial[uid] + zeros[uid])
            _limits(q, r.body_data.qpos_limits[ids], uid)
            targets[uid] = dict(
                root_pose=trans_matrix_to_xyz_quat(roots[uid]).float(),
                qpos=q,
                target_qpos=q,
            )
        snapshot = self._snapshot(ids)
        try:
            self._write_states(ids, targets)
            for uid, c in self.cameras.items():
                c.set_local_pose(cameras[uid], env_ids=ids)
            self._verify(ids, plan)
        except BaseException:
            try:
                self._restore(ids, snapshot)
            except Exception as error:
                raise RuntimeError(
                    "Calibration rollback failed; rebuild the simulation"
                ) from error
            raise
        self._packed_bias[ids] = self.pack(zeros)
        for i, record in zip(ids, records, strict=True):
            self._records[i] = record
            self._revisions[i] += 1
            if replay is None:
                self._counter[i] += 1
        self._invalid.difference_update(ids)

    def verify(self, env_ids: torch.Tensor) -> None:
        """Check that other reset callbacks left the calibrated scene intact."""
        ids = env_ids.tolist()
        if ids:
            records = [self._records[i] for i in ids]
            draws = torch.tensor(
                [record["draw"] for record in records],
                device=self.profile.device,
                dtype=torch.float64,
            )
            try:
                self._verify(ids, self._episode_plan(ids, records, draws))
            except Exception:
                self._invalid.update(ids)
                raise

    def native_part(self, name: str) -> tuple[Robot, str]:
        """Resolve a logical arm or gripper to the native evaluation layout."""
        uid, part = self.binding.routes[name]
        return self.robots[uid], part

    def select_part(self, name: str, values: torch.Tensor) -> torch.Tensor:
        """Gather one arm or end effector in profile order.

        Args:
            name: Logical control part ID in the calibration profile.
            values: Native robot array with shape [env, joint, ...].

        Returns:
            Selected non-mimic joint columns in native control-part order.
        """
        return values.index_select(1, self._indices[name])

    def pack(self, values: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """Gather physical per-robot arrays into the declared logical arm order."""
        return torch.cat(
            [
                self.select_part(k, values[uid])
                for k, (uid, _) in self.binding.routes.items()
            ],
            dim=1,
        )

    def to_encoder(
        self, physical: torch.Tensor, *, env_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Subtract zeros in the row order of a physical batch or trajectory.

        Args:
            physical: Positions with shape [env, (time,) joint].
            env_ids: Source rows in batch order. Omit for the full native batch.

        Returns:
            Absolute encoder positions with the same layout as the input.
        """
        bias = (
            self._packed_bias
            if env_ids is None
            else self._packed_bias.index_select(0, env_ids)
        )
        if (
            physical.ndim not in (2, 3)
            or (physical.shape[0], physical.shape[-1]) != bias.shape
        ):
            raise ValueError("Expected physical positions shaped [env, (time,) joint]")
        return physical - (bias if physical.ndim == 2 else bias[:, None, :])

    def encoder_trajectory(
        self,
        positions: Mapping[str, torch.Tensor],
        *,
        layout: Literal["robot", "arm"],
    ) -> torch.Tensor:
        """Convert simultaneous physical plans into packed absolute encoder targets.

        Args:
            positions: Physical joint positions shaped [env, time, joint] on
                a common control clock. All arms must be present.
            layout: "robot" takes full native vectors keyed by robot UID,
                including passive columns. "arm" takes non-mimic control
                part columns keyed by logical arm and end-effector IDs.

        Returns:
            Encoder targets shaped [env, time, packed_joint].
        """
        if self._invalid:
            raise RuntimeError("Reset invalid calibration rows before planning")
        if layout == "robot":
            widths = {uid: len(robot.joint_names) for uid, robot in self.robots.items()}
        elif layout == "arm":
            widths = {k: len(indices) for k, indices in self.parts.items()}
        else:
            raise ValueError("Expected robot or arm layout")
        if set(positions) != set(widths):
            raise ValueError(f"Expected all {layout} keys {list(widths)}")
        steps = None
        for name, width in widths.items():
            value = positions[name]
            if not isinstance(value, torch.Tensor) or not value.is_floating_point():
                raise TypeError(f"{name}: expected floating positions")
            if (
                value.ndim != 3
                or value.shape[0] != self.sim.num_envs
                or value.shape[1] == 0
                or value.shape[2] != width
                or (steps is not None and value.shape[1] != steps)
                or value.device != self._packed_bias.device
            ):
                raise ValueError(
                    f"{name}: expected matching [env, time, {width}] positions on {self._packed_bias.device}"
                )
            steps = value.shape[1]
        physical = torch.cat(
            [
                (
                    positions[uid].index_select(-1, self._indices[k])
                    if layout == "robot"
                    else positions[k]
                )
                for k, (uid, _) in self.binding.routes.items()
            ],
            dim=-1,
        ).to(self._packed_bias)
        if not torch.isfinite(physical).all():
            raise ValueError("Expected finite physical targets")
        return self.to_encoder(physical)

    def _physical_target(
        self, encoder: torch.Tensor, rows: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Decode one absolute command for dispatch or revalidation of a buffered hold."""
        return encoder + (
            self._packed_bias
            if rows is None
            else self._packed_bias.index_select(0, rows)
        )

    def command(self, encoder: torch.Tensor) -> None:
        """Validate and dispatch packed absolute encoder commands to every robot."""
        if self._invalid:
            raise RuntimeError(
                f"Reset invalid calibration rows before stepping: {sorted(self._invalid)}"
            )
        if encoder.shape != (self.sim.num_envs, len(self.joint_names)):
            raise ValueError("Invalid packed encoder command shape")
        # Validate the inverse image of the physical interval. A second comparison
        # of encoded positions against the physical bounds rejects legal commands.
        low, high = self.limits.unbind(-1)
        if not (
            (encoder >= low - self._packed_bias)
            & (encoder <= high - self._packed_bias)
            & torch.isfinite(encoder)
        ).all():
            raise ValueError("Command outside encoder or physical limits")
        # Counter roundoff at an exactly encoded physical endpoint.
        physical = self._physical_target(encoder).clamp(low, high)
        for uid, (cols, indices) in self._dispatch.items():
            self.robots[uid].set_qpos(
                qpos=physical.index_select(1, cols), joint_ids=indices
            )
