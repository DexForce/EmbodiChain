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

"""Build hand geometry from explicit descriptions and prepared collision shapes."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch
    from embodichain.lab.sim.cfg.gripper import ParallelJawGripperCfg
    from embodichain.lab.sim.objects import Robot
    from embodichain.toolkits.graspkit.pg_grasp.contact_fit import SampledHandGeometry
    from embodichain.toolkits.graspkit.pg_grasp.fixed_geometry import (
        FixedGripperCollisionGeometry,
    )

__all__ = [
    "GripperOpeningCalibration",
    "calibrate_gripper_opening",
    "build_gripper_collision_geometry",
    "build_gripper_closing_geometry",
    "grasp_generator_parameters",
]


def _pad_mesh(hand: Robot, link: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Combine cooked shape surfaces in the pad frame without refitting a hull."""
    import torch

    vertices, faces = [], []
    offset = 0
    for shape in hand.get_link_collision_shapes(link, env_id=0):
        points, triangles = shape.vertices, shape.triangles
        if points is None or triangles is None:
            import trimesh

            if shape.half_extents is not None:
                mesh = trimesh.creation.box(
                    extents=2 * shape.half_extents.cpu().numpy()
                )
            elif shape.radius is not None:
                mesh = (
                    trimesh.creation.icosphere(subdivisions=4, radius=shape.radius)
                    if shape.half_height is None
                    else trimesh.creation.capsule(
                        radius=shape.radius, height=2 * shape.half_height
                    )
                )
            else:
                raise ValueError(
                    f"Unsupported pad collision on {link!r}: {shape.shape_type}."
                )
            points = torch.as_tensor(mesh.vertices, dtype=torch.float32)
            triangles = torch.as_tensor(mesh.faces, dtype=torch.int32)
        pose = shape.local_pose.to(dtype=torch.float32)
        vertices.append(points.to(pose) @ pose[:3, :3].T + pose[:3, 3])
        faces.append(triangles.to(dtype=torch.int32) + offset)
        offset += len(points)
    if not vertices:
        raise ValueError(f"Pad {link!r} has no physical collision shapes.")
    return torch.cat(vertices).to(hand.device), torch.cat(faces).to(hand.device)


def _mechanical_stroke(
    hand: Robot, cfg: ParallelJawGripperCfg, names: tuple[str, ...]
) -> tuple[torch.Tensor, list[tuple[str, str, float, float]]]:
    """Use the declared synchronized direction up to its first joint limit."""
    import torch

    ids = [hand.joint_names.index(name) for name in names]
    commands = torch.tensor(
        [
            [cfg.joint_commands[key][name] for name in names]
            for key in ("open", "grasp")
        ],
        dtype=torch.float64,
    )
    # Some bindings (e.g. the PGC stick fixture) only expose the master.
    # Its uncommanded followers still move and constrain the legal stroke.
    followers = []
    for child, parent, scale, offset in zip(
        hand.mimic_ids,
        hand.mimic_parents,
        hand.mimic_multipliers,
        hand.mimic_offsets,
        strict=True,
    ):
        if child not in ids and parent not in ids:
            continue
        if parent not in ids:
            raise ValueError(f"Missing mimic master {hand.joint_names[parent]!r}.")
        expected = scale * commands[:, ids.index(parent)] + offset
        if child not in ids:
            # Joint indices can change across imports of the same hand.
            followers.append(
                (
                    hand.joint_names[child],
                    hand.joint_names[parent],
                    float(scale),
                    float(offset),
                )
            )
            commands = torch.cat((commands, expected[:, None]), dim=1)
            ids.append(child)
        elif not torch.allclose(
            commands[:, ids.index(child)], expected, atol=1e-7, rtol=0
        ):
            raise ValueError(
                f"Inconsistent mimic command for {hand.joint_names[child]!r}."
            )
    bounds = hand.get_qpos_limits(env_ids=[0])[0, ids].cpu().double()
    if not torch.isfinite(commands).all() or not torch.isfinite(bounds).all():
        raise ValueError(
            "Gripper calibration requires finite named commands and limits."
        )
    lower, upper = bounds.unbind(-1)
    if ((commands < lower - 1e-7) | (commands > upper + 1e-7)).any():
        raise ValueError(f"Gripper commands exceed the effective travel of {names}.")
    opened, grasp = commands.clamp(lower, upper)
    direction = grasp - opened
    end = torch.where(direction > 0, upper, lower)
    moving = direction != 0
    if not moving.any():
        raise ValueError(f"No closing direction configured for {names}.")
    # Grasp may be an old object-specific preload. Only its direction and the
    # relative travel of synchronized joints matter for mechanical calibration.
    scale = ((end - opened)[moving] / direction[moving]).amin()
    stroke = torch.stack((opened, opened + scale * direction))[:, : len(names)]
    return stroke.float(), followers


class GripperOpeningCalibration:
    """Nominal inverse gap table and collision measurements for a prepared hand.

    Args:
        hand: Prepared standalone gripper or GraspValidator hand. The three
            translation axes of the validator are excluded from the table.
        cfg: Native hand description with resolved contact frame, pad links,
            synchronized open/grasp commands and full joint order.

    Attributes:
        joint_names: Native command order including any declared mimic followers.
        contact_from_tcp: Runtime tool transform expressed in the nominal contact frame.
        gaps: Descending measured gaps in metres (S,).
        qpos: Corresponding commanded positions (S, D).
        pad_meshes: Two link-local vertex and face tensor pairs in pad order.
        fingerprint: Digest of the physical geometry, stroke and backend.
    """

    def _bind(self, cfg: ParallelJawGripperCfg, device: torch.device | str) -> None:
        import torch

        if (
            not cfg.root_link
            or not cfg.pad_links
            or len(cfg.pad_links) != 2
            or len(set(cfg.pad_links)) != 2
        ):
            raise ValueError(
                "Opening calibration requires an explicit root and two distinct pad links."
            )
        self.joint_names = tuple(cfg.control_parts["eef"])
        self._links = [cfg.root_link, *cfg.pad_links]
        self._root_from_contact = torch.tensor(
            cfg.root_from_contact_frame, device=device, dtype=torch.float32
        )

        tcp = getattr(cfg, "default_root_from_tcp", None)
        self.contact_from_tcp = torch.linalg.inv(
            self._root_from_contact
        ) @ torch.as_tensor(
            cfg.root_from_contact_frame if tcp is None else tcp,
            device=device,
            dtype=torch.float32,
        )

    def _bisect(self, poses: torch.Tensor, qpos: torch.Tensor) -> torch.Tensor:
        """Rotate the two pads into the opening bisector about the contact origin."""
        from embodichain.utils.math import axis_angle_to_rotation_matrix

        rotation = axis_angle_to_rotation_matrix(-0.5 * self._axis * qpos)
        result = poses.clone()
        result[:, :, :3] = rotation[:, None] @ poses[:, :, :3]
        return result

    def __init__(self, hand: Robot, cfg: ParallelJawGripperCfg) -> None:
        self._bind(cfg, hand.device)
        self._stroke, self._followers = _mechanical_stroke(hand, cfg, self.joint_names)
        self._sample(hand, cfg)

    def _sample(self, hand: Robot, cfg: ParallelJawGripperCfg) -> None:
        """Measure the prepared stroke only on a cache miss."""
        import hashlib
        import numpy as np
        import torch
        from embodichain.compute.geometry.gripper import FingerPadGap

        self.pad_meshes = tuple(_pad_mesh(hand, link) for link in cfg.pad_links)
        stroke = self._stroke.to(hand.device)
        fractions = torch.linspace(0, 1, 129, device=hand.device)[:, None]
        samples = torch.lerp(stroke[0], stroke[1], fractions)
        poses = self.pad_poses(hand, samples)
        self._axis = self._centers = None
        if len(self.joint_names) == 1:
            # Detect one stationary pad and a turning pad from actual FK.
            # A single master may instead translate both pads via mimics.
            from embodichain.utils.math import axis_angle_from_quat, quat_from_matrix

            fixed = (poses - poses[:1]).abs().amax((0, 2, 3)) < 1e-6
            if fixed.sum() == 1:
                moving = poses[:, ~fixed, :3, :3].squeeze(1)
                # Accumulate short rotations to avoid angle wrap and retain the
                # pad's angular gain per unit command, including implicit mimics.
                delta = moving[1:] @ moving[:-1].transpose(-1, -2)
                travel = axis_angle_from_quat(quat_from_matrix(delta)).sum(0)
                axis = travel / (samples[-1] - samples[0])
                if axis.norm() > 1e-4:
                    self._axis = axis
                    poses = self._bisect(poses, samples)
        surfaces = FingerPadGap(
            self.pad_meshes, poses[:1], hinged=self._axis is not None
        )
        contacts = None
        if self._axis is not None:
            # A native angle of zero is neutral. Stay within the actual stroke.
            neutral = poses.index_select(0, samples.abs().argmin().view(1))
            contacts = surfaces._hinge_contacts(neutral)

        # Prefer one pair of material points for the whole stroke. If the pads
        # have no flat overlap or the projection reverses, try surface tracking.
        for pads in (contacts, surfaces):
            if pads is None:
                continue
            gaps, points = pads.measure(poses)
            # Ignore sub-micron noise at exact nominal widths.
            gaps = gaps.round(decimals=7)
            crossed = torch.nonzero(gaps <= 0)
            if len(crossed):
                gaps = gaps[: int(crossed[0, 0]) + 1]
            elif self._axis is not None and not torch.isfinite(gaps[-1]):
                # A pivoting finger can roll beyond the opposing patch. Trim
                # only an unmeasurable suffix, never a hole.
                gaps = gaps[: int(torch.isfinite(gaps).sum())]
            if (
                len(gaps) >= 2
                and torch.isfinite(gaps).all()
                and (gaps[:-1] > gaps[1:]).all()
            ):
                break
        else:
            if len(gaps) and gaps[0] <= 0:
                raise ValueError("The open command has no positive physical gap.")
            raise ValueError(
                "Pad gap must decrease continuously during closure. Check the "
                "contact frame, paired surfaces and native command directions."
            )
        self._pads = pads
        samples = samples[: len(gaps)]
        points = points[: len(gaps)]
        if len(crossed):
            # Interpolate the first zero. Never command fingers through one another.
            weight = gaps[-2] / (gaps[-2] - gaps[-1])
            samples[-1] = torch.lerp(samples[-2], samples[-1], weight)
            points[-1] = torch.lerp(points[-2], points[-1], weight)
            gaps[-1] = 0
        self.gaps, self.qpos = gaps, samples
        digest = hashlib.sha256()
        if self._axis is not None:
            self._centers = points.mean(1)
            # A tapered fixed pad can push the part aside before closure.
            # Reserve the intrusion over half a width toward the palm.
            self._centers[:, 0] -= surfaces._fixed_pad_clearance(
                poses[: len(gaps)], int(fixed.long().argmax()), points
            )
            digest.update(self._centers.cpu().numpy().tobytes())
            if pads is contacts:
                digest.update(bytes(contacts.order))
                digest.update(contacts.anchors.cpu().numpy().tobytes())
        digest.update(
            repr(
                (self.joint_names, self._links, hand.body_data.is_newton_backend)
            ).encode()
        )
        for tensor in (
            self._root_from_contact,
            stroke,
            poses,
            self.gaps,
        ):
            digest.update(tensor.detach().cpu().numpy().tobytes())
        # The simulator can enumerate convex pieces in a different order in
        # every process. Hash the same triangle soup independently of indices,
        # shape order and triangle winding, keeping each pad separate.
        for vertices, faces in self.pad_meshes:
            points, ids = np.unique(
                vertices.detach().cpu().numpy(), axis=0, return_inverse=True
            )
            triangles = np.sort(ids.reshape(-1)[faces.cpu().numpy()], axis=1)
            digest.update(repr((points.shape, triangles.shape)).encode())
            digest.update(points.tobytes())
            digest.update(triangles[np.lexsort(triangles.T)].tobytes())
        self.fingerprint = digest.hexdigest()

    @classmethod
    def from_gripper(
        cls,
        gripper: str | ParallelJawGripperCfg,
        *,
        variant: str | None = None,
        physics: str = "default",
        cache_dir: Path | None = None,
    ) -> GripperOpeningCalibration:
        """Load a CPU calibration without a grasp target or an existing scene.

        On a cache miss, a separate process prepares a headless hand and measures
        its physical pads, leaving the caller's renderer unchanged. Reuse the
        returned object for successive width queries.

        Args:
            gripper: Catalog ID or a standalone parallel-jaw configuration.
            variant: Catalog variant when selecting a hand by ID.
            physics: Physical importer, either ``default`` or ``newton``.
            cache_dir: Optional directory overriding the gripper opening cache.

        Returns:
            A detached calibration with commands in native joint order.
        """
        from ._gripper_setup import _mounted_gripper

        with _mounted_gripper(gripper, variant=variant, physics=physics) as cfg:
            return cls._cached(cfg, physics, cache_dir)

    @classmethod
    def _cached(
        cls,
        cfg: ParallelJawGripperCfg,
        physics: str,
        cache_dir: Path | None,
        *,
        hand: Robot | None = None,
        physics_config: dict | None = None,
    ) -> GripperOpeningCalibration:
        from ._gripper_cache import _opening_data, _standalone_record

        device = hand.device if hand is not None else "cpu"
        result = cls.__new__(cls)
        result._bind(cfg, device)
        result._pads = None
        travel = None
        if hand is not None:
            # Runtime joint limits can change independently of cfg.qpos_limits.
            result._stroke, result._followers = _mechanical_stroke(
                hand, cfg, result.joint_names
            )
            travel = (result._stroke.tolist(), result._followers)

        def build():
            if hand is None:
                return _standalone_record(cfg, physics, physics_config)
            result._sample(hand, cfg)
            return result._record()

        data = _opening_data(cfg, physics, cache_dir, build, travel=travel)
        if result._pads is not None:
            return result
        result._stroke = data["stroke"]
        result._followers = data["followers"]
        result.gaps = data["gaps"].to(device)
        result.qpos = data["qpos"].to(device)
        result.fingerprint = data["fingerprint"]
        result._axis = result._centers = None
        if data["axis"] is not None:
            result._axis = data["axis"].to(device)
            result._centers = data["centers"].to(device)
            if data["contacts"] is not None:
                from embodichain.compute.geometry.gripper import _FixedPadGap

                order, anchors = data["contacts"]
                result._pads = _FixedPadGap(order, anchors.to(device))
        result.pad_meshes = tuple(
            (points.to(device), faces.to(device))
            for points, faces in data["pad_meshes"]
        )
        return result

    def _record(self) -> dict:
        """Detach plain tensors only. Ray meshes belong to the current process."""
        from embodichain.compute.geometry.gripper import _FixedPadGap

        return dict(
            joint_names=self.joint_names,
            stroke=self._stroke,
            axis=None if self._axis is None else self._axis.cpu(),
            centers=None if self._centers is None else self._centers.cpu(),
            contacts=(
                (self._pads.order, self._pads.anchors.cpu())
                if isinstance(self._pads, _FixedPadGap)
                else None
            ),
            gaps=self.gaps.cpu(),
            qpos=self.qpos.cpu(),
            followers=self._followers,
            fingerprint=self.fingerprint,
            pad_meshes=tuple((v.cpu(), f.cpu()) for v, f in self.pad_meshes),
        )

    def solve(
        self, widths: torch.Tensor, preload_ratio: float = 0.1
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Resolve one unloaded position target per candidate, without running FK.

        Args:
            widths: Full contact widths (B,) in metres.
            preload_ratio: Fraction of the measured open gap to subtract, in [0, 1].

        Returns:
            Native joint commands (B, D), target gaps (B,) and validity mask
            (B,) on the widths' device. Invalid rows remain open.
        """
        from embodichain.compute.geometry.gripper import solve_gripper_opening

        return solve_gripper_opening(self.gaps, self.qpos, widths, preload_ratio)

    @property
    def is_hinged(self) -> bool:
        """Whether exactly one finger pivots relative to a stationary finger."""
        return self._axis is not None

    def contact_offsets(self, widths: torch.Tensor) -> torch.Tensor:
        """Center unloaded pad contact and undo half the moving finger rotation.

        Args:
            widths: Full object widths (B,) in metres, before preload.

        Returns:
            Right-hand offsets (B,4,4) for nominal contact-frame poses.
            Parallel pads and unreachable widths receive identity transforms.
        """
        import torch
        from embodichain.compute.geometry.gripper import solve_gripper_opening
        from embodichain.utils.math import axis_angle_to_rotation_matrix

        offsets = torch.eye(4, device=widths.device, dtype=widths.dtype).repeat(
            len(widths), 1, 1
        )
        if self._axis is not None:
            rows, _, valid = solve_gripper_opening(
                self.gaps, torch.cat((self.qpos, self._centers), dim=1), widths, 0.0
            )
            offsets[:, :3, :3] = axis_angle_to_rotation_matrix(
                -0.5 * rows[:, :1] * self._axis.to(widths)
            )
            offsets[:, :3, 3] = -rows[:, 1:]
            offsets[~valid] = torch.eye(4, device=widths.device, dtype=widths.dtype)
        return offsets

    def tcp_offsets(self, widths: torch.Tensor) -> torch.Tensor:
        """Express the contact correction in the configured tool frame.

        Args:
            widths: Full object widths (B,) in metres, before preload.

        Returns:
            Right multipliers (B,4,4) for the proposed object-from-TCP poses.
        """
        from embodichain.utils.math import pose_inv

        delta = self.contact_offsets(widths)
        if self._axis is None:
            return delta
        contact_from_tcp = self.contact_from_tcp.to(widths)
        return pose_inv(contact_from_tcp) @ delta @ contact_from_tcp

    def _fk_states(self, hand: Robot, qpos: torch.Tensor) -> torch.Tensor:
        """Expand the commanded columns and implicit followers for full-hand FK."""
        if qpos.ndim != 2 or qpos.shape[1] != len(self.joint_names):
            raise ValueError("Expected native hand qpos (B,D).")
        states = self._root_from_contact.new_zeros((len(qpos), len(hand.joint_names)))
        states[:, [hand.joint_names.index(j) for j in self.joint_names]] = qpos.to(
            states
        )
        for child, parent, scale, offset in self._followers:
            states[:, hand.joint_names.index(child)] = (
                states[:, hand.joint_names.index(parent)] * scale + offset
            )
        return states

    def pad_poses(self, hand: Robot, qpos: torch.Tensor | None = None) -> torch.Tensor:
        """Return the calibrated contact-from-link transforms without stepping.

        Args:
            hand: The prepared hand which owns the calibrated shapes.
            qpos: Optional native commands (B, D) for named FK. Omit to read
                measured link poses, including contact-induced deviations.

        Returns:
            Transforms (B, 2, 4, 4) in the configured pad order.
        """
        import torch
        from embodichain.utils.math import pose_inv

        if qpos is None:
            fk = torch.stack(
                [hand.get_link_pose(link, to_matrix=True) for link in self._links],
                dim=1,
            )
        else:
            states = self._fk_states(hand, qpos)
            fk = hand.compute_fk(
                states, link_names=self._links, qpos_joint_names=hand.joint_names
            )
        fk = fk.to(self._root_from_contact)
        return pose_inv(fk[:, 0] @ self._root_from_contact)[:, None] @ fk[:, 1:]

    def measure(
        self, hand: Robot, qpos: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Measure pad separation from actual link poses or independent FK.

        Args:
            hand: Prepared hand owning the calibrated collision shapes.
            qpos: Native commands (B, D), or None for measured poses.

        Returns:
            Signed openings (B,) and endpoints (B, 2, 3) in the contact frame,
            in metres. For a hinged jaw the opening is the projection onto the
            bisector's X axis. Missing ray coverage gives NaN.
        """
        if self._pads is None:
            from embodichain.compute.geometry.gripper import FingerPadGap

            opened = self.pad_poses(hand, self.qpos[:1])
            if self._axis is not None:
                opened = self._bisect(opened, self.qpos[:1])
            self._pads = FingerPadGap(
                self.pad_meshes, opened, hinged=self._axis is not None
            )
        poses = self.pad_poses(hand, qpos)
        if self._axis is None:
            return self._pads.measure(poses)
        from embodichain.utils.math import axis_angle_to_rotation_matrix

        if qpos is None:
            qpos = hand.get_qpos()[:, [hand.joint_names.index(self.joint_names[0])]]
        qpos = qpos.to(poses)
        gaps, points = self._pads.measure(self._bisect(poses, qpos))
        rotation = axis_angle_to_rotation_matrix(-0.5 * self._axis * qpos)
        return gaps, points @ rotation


def calibrate_gripper_opening(
    hand: Robot, cfg: ParallelJawGripperCfg, *, cache_dir: Path | None = None
) -> GripperOpeningCalibration:
    """Reuse a physical hand calibration without writing simulation state.

    Args:
        hand: Standalone or staged gripper after simulation preparation.
        cfg: Native hand description for that gripper.
        cache_dir: Optional directory overriding the gripper opening cache.

    Returns:
        Reusable gap measurements and inverse joint targets for this calibration.
    """
    if not getattr(cfg, "fpath", None):
        # An in-memory model has no stable file identity across processes.
        return GripperOpeningCalibration(hand, cfg)
    physics = "newton" if hand.body_data.is_newton_backend else "default"
    return GripperOpeningCalibration._cached(cfg, physics, cache_dir, hand=hand)


def build_gripper_closing_geometry(
    defaults: Mapping[str, object],
    *,
    sample_count: int,
    point_spacing: float = 0.012,
) -> SampledHandGeometry:
    """Sample model-owned hand commands in their canonical contact frame.

    Args:
        defaults: Explicit calibrated model data, including the two pad links
            and native named open/grasp commands.
        sample_count: Number of uniformly spaced command samples, at least two.
        point_spacing: Collision-surface sampling spacing in metres.

    Returns:
        Owned CPU body/pad surfaces and measured pad gaps. These describe
        nominal kinematic closure, not runtime contact or physical attachment.
        The shared fixed-geometry loader retains URDF mimic and limit checks.
    """
    import numpy as np
    import torch
    from embodichain.toolkits.graspkit.pg_grasp.contact_fit import SampledHandGeometry
    from embodichain.toolkits.graspkit.pg_grasp.fixed_geometry import (
        FixedGripperCollisionGeometry,
    )

    if type(sample_count) is not int or sample_count < 2:
        raise ValueError("sample_count must be an integer of at least two.")
    opened = dict(defaults["joint_commands"]["open"])
    closed = dict(defaults["joint_commands"]["grasp"])
    if opened.keys() != closed.keys():
        raise ValueError("Closing geometry needs matching named hand commands.")
    pad_names = tuple(defaults["pad_links"])
    if len(pad_names) != 2 or len(set(pad_names)) != 2:
        raise ValueError("Closing geometry requires two distinct pad links.")
    initial = build_gripper_collision_geometry(defaults, point_spacing=point_spacing)
    source = initial.provenance
    bodies, pads = [], []
    for index, fraction in enumerate(np.linspace(0, 1, sample_count)):
        geometry = (
            initial
            if index == 0
            else FixedGripperCollisionGeometry.from_urdf(
                source["urdf_path"],
                root_link=source["root_link"],
                tcp_link=source["tcp_link"],
                collision_links=tuple(defaults["collision_links"]),
                joint_positions={
                    name: float(value + fraction * (closed[name] - value))
                    for name, value in opened.items()
                },
                joint_limits=source["joint_limits"],
                grasp_from_tcp=np.asarray(source["grasp_from_tcp"]),
                point_spacing=point_spacing,
                link_from_tcp=np.asarray(source["link_from_tcp"]),
                mesh_paths=source["mesh_paths"],
            )
        )
        per_link = {}
        offset = 0
        for part in geometry.provenance["parts"]:
            count = part["surface_point_count"]
            per_link.setdefault(part["link"], []).append(
                geometry.points[offset : offset + count]
            )
            offset += count
        per_link = {name: torch.cat(parts) for name, parts in per_link.items()}
        if index == 0:
            pad_names = tuple(
                sorted(pad_names, key=lambda name: float(per_link[name][:, 0].mean()))
            )
        pad_points = [per_link[name] for name in pad_names]
        maximum = max(map(len, pad_points))
        # Repeated vertices preserve minima and pad geometry for unequal meshes.
        pad_points = [
            torch.cat((points, points[-1:].expand(maximum - len(points), -1)))
            for points in pad_points
        ]
        pads.append(torch.stack(pad_points))
        bodies.append(
            torch.cat(
                [points for name, points in per_link.items() if name not in pad_names]
            )
        )
    pad_tensor = torch.stack(pads)
    gaps = pad_tensor[:, 1, :, 0].amin(-1) - pad_tensor[:, 0, :, 0].amax(-1)
    return SampledHandGeometry(torch.stack(bodies), pad_tensor, gaps)


def _native_joint_limits(limits, joint_names):
    """Resolve model limits by native hand joint, before mounting the hand."""
    if isinstance(limits, Mapping):
        from embodichain.utils.string import resolve_matching_names_values

        _, names, bounds = resolve_matching_names_values(
            dict(limits), list(joint_names)
        )
        return dict(zip(names, bounds))
    if limits is None:
        return {}
    import numpy as np

    if hasattr(limits, "detach"):
        limits = limits.detach().cpu().numpy()
    bounds = np.asarray(limits, dtype=float)
    if bounds.shape != (len(joint_names), 2):
        raise ValueError("qpos_limits must have native hand shape (num_dofs, 2).")
    return dict(zip(joint_names, bounds.tolist()))


def build_gripper_collision_geometry(
    defaults: Mapping[str, object],
    *,
    point_spacing: float = 0.012,
    root_from_tcp: object | None = None,
    root_from_contact_frame: object | None = None,
) -> FixedGripperCollisionGeometry:
    """Build owned open-hand surfaces using caller-selected native model data.

    Args:
        defaults: Complete primitive gripper description, including source asset,
            native commands and default_root_from_tcp. Optional qpos_limits use
            native joint names/regexes, or rows in the native eef joint order.
        point_spacing: Maximum triangle sampling edge in metres.
        root_from_tcp: Explicit runtime TCP relative to the native hand root.
        root_from_contact_frame: Explicit contact-frame calibration, if selected.

    Returns:
        Independent collision geometry converting canonical candidates to TCP.
    """
    from embodichain.data import get_data_path
    from embodichain.toolkits.graspkit.pg_grasp.fixed_geometry import (
        FixedGripperCollisionGeometry,
        _rigid_transform,
    )
    import numpy as np

    if not defaults["root_link"] or not tuple(defaults["collision_links"]):
        raise ValueError("Explicit root_link and collision_links are required.")
    canonical = _rigid_transform(
        (
            defaults["root_from_contact_frame"]
            if root_from_contact_frame is None
            else root_from_contact_frame
        ),
        error_message="root_from_contact_frame must be a proper rigid transform.",
    )
    tcp = _rigid_transform(
        defaults["default_root_from_tcp"] if root_from_tcp is None else root_from_tcp,
        error_message="root_from_tcp must be a proper rigid transform.",
    )
    from pathlib import Path
    import hashlib

    source_path = get_data_path(defaults["fpath"])
    if (
        defaults.get("source_sha256") is not None
        and hashlib.sha256(Path(source_path).read_bytes()).hexdigest()
        != defaults["source_sha256"]
    ):
        raise ValueError("Gripper source asset differs from its pinned description.")
    limits = defaults.get("qpos_limits")
    if isinstance(limits, Mapping) and limits:
        import xml.etree.ElementTree as ET
        from embodichain.data.urdf import _subtree

        # Mounted limits include implicit mimic followers even when the eef
        # commands only their leader. Exclude joints outside this hand.
        _, joints = _subtree(ET.parse(source_path).getroot(), defaults["root_link"])
        names = [j.attrib["name"] for j in joints if j.get("type") != "fixed"]
    else:
        names = defaults.get("control_parts", {}).get(
            "eef", defaults["joint_commands"]["open"]
        )
    joint_limits = _native_joint_limits(limits, names)
    geometry = FixedGripperCollisionGeometry.from_urdf(
        source_path,
        root_link=defaults["root_link"],
        tcp_link=defaults["root_link"],
        link_from_tcp=tcp,
        collision_links=tuple(defaults["collision_links"]),
        joint_positions=dict(defaults["joint_commands"]["open"]),
        joint_limits=joint_limits,
        grasp_from_tcp=np.linalg.inv(canonical) @ tcp,
        point_spacing=point_spacing,
        mesh_paths={
            k: get_data_path(v) for k, v in defaults.get("mesh_paths", {}).items()
        }
        or None,
    )
    return FixedGripperCollisionGeometry(
        geometry.points,
        {
            **geometry.provenance,
            "model_id": defaults["model_id"],
            "root_from_contact_frame": canonical.tolist(),
            "default_root_from_tcp": defaults["default_root_from_tcp"],
            "runtime_tcp_overridden": root_from_tcp is not None,
        },
    )


def grasp_generator_parameters(data: Mapping[str, object]) -> dict[str, object]:
    """Project an owned numeric algorithm input from a resolved physical hand.

    Args:
        data: Caller-selected primitive hand data with calibrated opening bounds.

    Returns:
        Scalar generator inputs; assets, topology and runtime objects are excluded.
    """
    return {
        key: data[key] for key in ("model_id", "min_opening_width", "max_opening_width")
    }
