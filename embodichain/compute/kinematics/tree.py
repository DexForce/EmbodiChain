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

"""Floating-base tree kinematics with differentiable link-origin velocities."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.util import find_spec
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

import torch

from embodichain.utils.math import matrix_from_euler
from .matrix import matrix_product, matrix_vector_product

if TYPE_CHECKING:
    from ._warp.tree import WarpTree

__all__ = ["TreeKinematics", "LinkKinematics"]

_MIN_FUSED_BATCH = 1024


@dataclass(frozen=True)
class LinkKinematics:
    """World-frame link origins, rotations and velocities with leading batch axes."""

    position: torch.Tensor
    rotation: torch.Tensor
    linear_velocity: torch.Tensor
    angular_velocity: torch.Tensor


class TreeKinematics:
    """Evaluate a URDF tree independently of a simulator.

    Fixed, revolute, continuous and prismatic joints are supported. Joint input
    order is explicit; output links follow a parent-before-child traversal.
    Construction parses geometry once. Evaluation batches links by tree depth
    and preserves derivatives through root state, joint position and velocity.
    When enabled, eligible CUDA float32 batches use fused Warp propagation.
    Other shapes, autocast, compiled graphs and higher derivatives use Torch.

    Args:
        urdf: URDF XML text.
        joint_names: Ordered names of all independent movable joints.
        device: Device for immutable geometry tensors.
        dtype: Floating point precision shared with evaluation inputs.
        use_warp: Allow fused propagation for batched CUDA rollouts. The default
            uses Torch on all devices. Both paths retain the input precision.
    """

    def __init__(
        self,
        urdf: str,
        joint_names: Sequence[str],
        *,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        use_warp: bool = False,
    ) -> None:
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Tree kinematics supports float32 or float64")
        model = ET.fromstring(urdf)
        self.urdf = urdf
        self.joint_names = tuple(joint_names)
        if not self.joint_names or len(set(self.joint_names)) != len(self.joint_names):
            raise ValueError("Joint names must be unique")
        self.device = torch.empty(0, device=device).device
        self.dtype = dtype
        joints = model.findall("joint")
        links = [link.attrib["name"] for link in model.findall("link")]
        children = {joint.find("child").attrib["link"] for joint in joints}
        roots = set(links) - children
        if len(roots) != 1:
            raise ValueError("URDF must contain one rooted tree")
        movable = [j.attrib["name"] for j in joints if j.attrib["type"] != "fixed"]
        if len(movable) != len(self.joint_names) or set(movable) != set(
            self.joint_names
        ):
            raise ValueError(
                "Joint order must name every movable URDF joint exactly once"
            )
        by_parent: dict[str, list[ET.Element]] = {}
        for joint in joints:
            if (
                joint.attrib["type"]
                not in ("fixed", "revolute", "continuous", "prismatic")
                or joint.find("mimic") is not None
            ):
                raise ValueError("Tree kinematics requires independent scalar joints")
            by_parent.setdefault(joint.find("parent").attrib["link"], []).append(joint)
        names = [next(iter(roots))]
        parent, depth, joint_ids = [0], [0], [len(self.joint_names)]
        positions, angles, axes, slides = [[0.0] * 3], [[0.0] * 3], [[0.0] * 3], [0.0]
        limits: dict[str, tuple[float, float]] = {}

        def vector(node: ET.Element | None, key: str) -> list[float]:
            return [
                float(x)
                for x in (
                    node.get(key, "0 0 0") if node is not None else "0 0 0"
                ).split()
            ]

        def visit(name: str, index: int) -> None:
            for joint in by_parent.get(name, ()):
                child = joint.find("child").attrib["link"]
                if child in names:
                    raise ValueError("URDF has a cycle or repeated child link")
                names.append(child)
                child_id = len(names) - 1
                kind = joint.attrib["type"]
                parent.append(index)
                depth.append(depth[index] + 1)
                joint_ids.append(
                    len(self.joint_names)
                    if kind == "fixed"
                    else self.joint_names.index(joint.attrib["name"])
                )
                origin = joint.find("origin")
                positions.append(vector(origin, "xyz"))
                angles.append(vector(origin, "rpy"))
                axis = (
                    vector(joint.find("axis"), "xyz")
                    if joint.find("axis") is not None
                    else [1.0, 0.0, 0.0]
                )
                if kind == "fixed":
                    axis = [0.0] * 3
                axes.append(axis)
                slides.append(float(kind == "prismatic"))
                if kind != "fixed":
                    limit = joint.find("limit")
                    limits[joint.attrib["name"]] = (
                        (float("-inf"), float("inf"))
                        if kind == "continuous"
                        else (
                            float(limit.attrib["lower"]),
                            float(limit.attrib["upper"]),
                        )
                    )
                visit(child, child_id)

        visit(names[0], 0)
        if set(names) != set(links):
            raise ValueError("URDF contains disconnected links")
        self.link_names = tuple(names)
        self._link_depths = tuple(depth)
        # The policy joint order need not match movable child-link traversal.
        self.moving_joint_indices = tuple(
            j for j in joint_ids if j < len(self.joint_names)
        )
        self.moving_link_names = tuple(
            [names[0]]
            + [
                names[i]
                for i, j in enumerate(joint_ids[1:], 1)
                if j < len(self.joint_names)
            ]
        )
        self.position_limits = torch.tensor(
            [limits[n] for n in self.joint_names], device=self.device, dtype=dtype
        )
        offsets = torch.tensor(positions, device=self.device, dtype=dtype)
        # URDF fixed-axis roll/pitch/yaw equals intrinsic ZYX with reversed angles.
        self._rotations = matrix_from_euler(
            torch.tensor(angles, device=self.device, dtype=dtype).flip(-1), "ZYX"
        )
        axes_tensor = torch.tensor(axes, device=self.device, dtype=dtype)
        norms = axes_tensor.norm(dim=-1, keepdim=True)
        if any(
            j < len(self.joint_names) and float(norms[i]) == 0
            for i, j in enumerate(joint_ids)
        ):
            raise ValueError("Movable joint axes must be nonzero")
        self._axes = axes_tensor / norms.clamp_min(1e-12)
        slide = torch.tensor(slides, device=self.device, dtype=dtype)
        self._revolute = 1 - slide
        self._joint_ids = torch.tensor(joint_ids, device=self.device, dtype=torch.long)
        parent_axes = (self._rotations @ self._axes.unsqueeze(-1)).squeeze(-1)
        x, y, z = self._axes.unbind(-1)
        zero = torch.zeros_like(x)
        self._axis_skew = torch.stack(
            (zero, -z, y, z, zero, -x, -y, x, zero), -1
        ).reshape(-1, 3, 3)
        self._axis_skew_squared = self._axis_skew @ self._axis_skew
        self._identity = torch.eye(3, device=self.device, dtype=dtype)
        self._levels = []
        self._has_prismatic = any(slides)
        self._level_rotations = []
        previous_level = [0]
        level_order = [0]
        deepest = max(depth)
        for level in range(1, deepest + 1):
            selected = [i for i, d in enumerate(depth) if d == level]
            children = torch.tensor(selected, device=self.device)
            parents = torch.tensor(
                [previous_level.index(parent[i]) for i in selected], device=self.device
            )
            # Geometry and permutations are constant across all FK calls.
            self._levels.append(
                (
                    children,
                    parents,
                    self._joint_ids[children],
                    offsets[children],
                    parent_axes[children],
                    slide[children],
                    self._revolute[children],
                )
            )
            # Position-only supervision needs rotations down to the parents of
            # the deepest links. Select constant geometry once, before capture.
            if level < deepest:
                self._level_rotations.append(
                    (
                        self._rotations[children],
                        self._axis_skew[children],
                        self._axis_skew_squared[children],
                    )
                )
            level_order.extend(selected)
            previous_level = selected
        self._link_order = torch.tensor(
            [level_order.index(i) for i in range(len(names))], device=self.device
        )

        self._moving_order = self._link_order[
            self.link_indices(self.moving_link_names[1:])
        ]
        # Revolute joints affect only descendant origins. Group the nonterminal
        # levels before capture so their backward pass needs a single scatter.
        self._origin_widths = (
            ()
            if self._has_prismatic
            else tuple(len(level[0]) for level in self._levels[:-1])
        )
        if self._origin_widths:
            packed = torch.cat([level[0] for level in self._levels[:-1]])
            self._origin_joints = self._joint_ids[packed]
            self._origin_rotations = (
                self._rotations[packed],
                self._axis_skew[packed],
                self._axis_skew_squared[packed],
            )

        self._use_warp = use_warp
        self._plans: dict[bool, WarpTree] = {}

    def _plan(self, qpos: torch.Tensor, *, world: bool) -> WarpTree | None:
        # Keep the original path for small resets, transforms and unsupported
        # tree types. The fused plan also checks per-level GEMM batch sizes.
        if (
            not self._use_warp
            or self.device.type != "cuda"
            or not self._origin_widths
            or self.dtype != torch.float32
            or torch.compiler.is_compiling()
            or qpos.numel() < _MIN_FUSED_BATCH * len(self.joint_names)
            or torch.is_autocast_enabled("cuda")
            or torch.are_deterministic_algorithms_enabled()
            or torch._C._are_functorch_transforms_active()
            or torch.autograd.forward_ad._current_level >= 0
        ):
            return None
        if world not in self._plans:
            # Preparing the immutable traversal reads indices on the host.
            # A first call inside capture must remain entirely in Torch.
            if torch.cuda.is_current_stream_capturing() or find_spec("warp") is None:
                return None
            from ._warp.tree import WarpTree

            self._plans[world] = WarpTree(self, world=world)
        plan = self._plans[world]
        return plan if plan.supports(qpos.numel() // len(self.joint_names)) else None

    def link_indices(self, names: Sequence[str]) -> torch.Tensor:
        """Return device indices in the requested link order."""
        return torch.tensor(
            [self.link_names.index(n) for n in names],
            device=self.device,
            dtype=torch.long,
        )

    def evaluate(
        self,
        position: torch.Tensor,
        rotation: torch.Tensor,
        qpos: torch.Tensor,
        linear_velocity: torch.Tensor,
        angular_velocity: torch.Tensor,
        qvel: torch.Tensor,
    ) -> LinkKinematics:
        """Return world link states for ``(..., dof)`` joint and root inputs.

        Linear velocities refer to link origins, including the floating root.
        Returned tensors own their storage and retain the input computation graph.
        """
        velocities = (linear_velocity, angular_velocity, qvel)
        self._validate(
            qpos,
            (position, linear_velocity, angular_velocity),
            rotation=rotation,
            qvel=qvel,
        )
        plan = self._plan(qpos, world=True)
        if plan is not None:
            return plan.evaluate(position, rotation, qpos, *velocities)
        p, r, v, w = self._propagate(position, rotation, qpos, velocities)
        return LinkKinematics(
            torch.cat(p, -2).index_select(-2, self._link_order),
            torch.cat(r, -3).index_select(-3, self._link_order),
            torch.cat(v, -2).index_select(-2, self._link_order),
            torch.cat(w, -2).index_select(-2, self._link_order),
        )

    def moving_origins(
        self, qpos: torch.Tensor, qvel: torch.Tensor, gyro: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return moving-link positions and velocities relative to the root origin.

        Args:
            qpos: Joint positions in model order, shaped ``(..., dof)``.
            qvel: Joint velocities with the same shape as qpos.
            gyro: Root angular velocity in local axes, shaped ``(..., 3)``.

        Returns:
            Two tensors of shape ``(..., dof, 3)`` in root axes and in
            ``moving_link_names[1:]`` order. Velocities include rotation of
            the base but exclude base translation.
        """
        self._validate(qpos, (gyro,), qvel=qvel)
        plan = self._plan(qpos, world=False)
        if plan is not None:
            return plan.moving_origins(qpos, qvel, gyro)
        zero = torch.zeros_like(gyro)
        rotation = self._identity.expand(*qpos.shape[:-1], 3, 3)
        # A prismatic joint moves its own origin. Single-level trees also
        # retain full propagation to preserve explicit zero joint gradients.
        p, _, v, _ = self._propagate(
            zero, rotation, qpos, (zero, gyro, qvel), packed=bool(self._origin_widths)
        )
        return (
            torch.cat(p, -2).index_select(-2, self._moving_order),
            torch.cat(v, -2).index_select(-2, self._moving_order),
        )

    def positions(
        self,
        position: torch.Tensor,
        rotation: torch.Tensor,
        qpos: torch.Tensor,
        *,
        link_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return differentiable world link origins without propagating velocities.

        Args:
            position: World root origins shaped ``(..., 3)``.
            rotation: Root-to-world matrices shaped ``(..., 3, 3)``.
            qpos: Joint coordinates in the same order as :meth:`evaluate`.
            link_indices: Optional device indices from :meth:`link_indices`.

        Returns:
            Positions shaped ``(..., links, 3)`` in the requested order, or
            all links in tree order when no indices are supplied.
        """
        self._validate(qpos, (position,), rotation=rotation)
        p, _, _, _ = self._propagate(position, rotation, qpos, None)
        order = self._link_order
        if link_indices is not None:
            order = order.index_select(0, link_indices)
        return torch.cat(p, -2).index_select(-2, order)

    def _position_reader(
        self, links: Sequence[str], selection: Sequence[int]
    ) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
        """Bind a repeated origin query before capture, retaining whole tree levels.

        Removing siblings changes the matrix batch widths and can perturb
        finite differences. Only skip depths beyond the last requested origin.
        """
        indices = [self.link_names.index(name) for name in links]
        rows = [indices[i] for i in selection]
        order = self._link_order.index_select(0, torch.tensor(rows, device=self.device))
        last = max(self._link_depths[i] for i in rows)

        def read(
            position: torch.Tensor, rotation: torch.Tensor, qpos: torch.Tensor
        ) -> torch.Tensor:
            self._validate(qpos, (position,), rotation=rotation)
            p, _, _, _ = self._propagate(
                position, rotation, qpos, None, last_depth=last
            )
            return torch.cat(p, -2).index_select(-2, order)

        return read

    def _relative_rotation(
        self,
        angles: torch.Tensor,
        fixed: torch.Tensor,
        skew: torch.Tensor,
        skew_squared: torch.Tensor,
    ) -> torch.Tensor:
        local = (
            self._identity
            + angles.sin()[..., None, None] * skew
            + (2 * (angles * 0.5).sin().square())[..., None, None] * skew_squared
        )
        return matrix_product(fixed, local)

    def _validate(
        self,
        qpos: torch.Tensor,
        vectors: tuple[torch.Tensor, ...],
        *,
        rotation: torch.Tensor | None = None,
        qvel: torch.Tensor | None = None,
    ) -> None:
        batch = qpos.shape[:-1]
        if (
            qpos.shape[-1] != len(self.joint_names)
            or any(x.shape != (*batch, 3) for x in vectors)
            or (rotation is not None and rotation.shape != (*batch, 3, 3))
            or (qvel is not None and qvel.shape != qpos.shape)
        ):
            raise ValueError("Inconsistent root/joint batch shapes")
        if any(
            x.device != self.device or x.dtype != self.dtype
            for x in (qpos, *vectors, rotation, qvel)
            if x is not None
        ):
            raise ValueError("Kinematics inputs must share model device and dtype")

    def _propagate(
        self,
        position: torch.Tensor,
        rotation: torch.Tensor,
        qpos: torch.Tensor,
        velocities: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        *,
        packed: bool = False,
        last_depth: int | None = None,
    ) -> tuple[list[torch.Tensor], ...]:
        # The final column supplies zero motion to fixed joints.
        q = torch.cat((qpos, torch.zeros_like(qpos[..., :1])), -1)
        p, r = [position.unsqueeze(-2)], [rotation.unsqueeze(-3)]
        v, w = [], []
        if velocities is not None:
            linear, angular, qvel = velocities
            v.append(linear.unsqueeze(-2))
            w.append(angular.unsqueeze(-2))
            dq = torch.cat((qvel, torch.zeros_like(qvel[..., :1])), -1)
            if packed:
                rotations = self._relative_rotation(
                    q.index_select(-1, self._origin_joints), *self._origin_rotations
                ).split(self._origin_widths, -3)
                speeds = dq.index_select(-1, self._origin_joints).split(
                    self._origin_widths, -1
                )
            else:
                relative_rotation = self._relative_rotation(
                    q.index_select(-1, self._joint_ids) * self._revolute,
                    self._rotations,
                    self._axis_skew,
                    self._axis_skew_squared,
                )
        for depth, level in enumerate(self._levels):
            children, parents, joints, offsets, axes, slide, revolute = level
            parent_r = r[-1].index_select(-3, parents)
            translation = matrix_vector_product(parent_r, offsets)
            # A single-level revolute tree has constant link origins. Retain
            # its zero derivative with respect to joint positions.
            last_origin = packed and depth == len(self._origin_widths)
            if not last_origin and (
                velocities is not None or self._has_prismatic or len(self._levels) == 1
            ):
                axis_world = matrix_vector_product(parent_r, axes)
                if not packed:
                    translation = translation + axis_world * (
                        q.index_select(-1, joints) * slide
                    ).unsqueeze(-1)
            p.append(p[-1].index_select(-2, parents) + translation)
            if velocities is None:
                if depth == len(self._level_rotations) or depth + 1 == last_depth:
                    break
                # Gathering from a full batched rotation tensor at every
                # depth would scatter a full-tree gradient for each gather.
                angles = q.index_select(-1, joints)
                if self._has_prismatic:
                    angles = angles * revolute
                local = self._relative_rotation(angles, *self._level_rotations[depth])
                r.append(matrix_product(parent_r, local))
                continue
            if not last_origin:
                local = (
                    rotations[depth]
                    if packed
                    else relative_rotation.index_select(-3, children)
                )
                r.append(matrix_product(parent_r, local))
                velocity = speeds[depth] if packed else dq.index_select(-1, joints)
            parent_w = w[-1].index_select(-2, parents)
            linear = v[-1].index_select(-2, parents) + torch.cross(
                parent_w, translation, dim=-1
            )
            if not packed:
                linear = linear + axis_world * (velocity * slide).unsqueeze(-1)
                velocity = velocity * revolute
            v.append(linear)
            if not last_origin:
                w.append(parent_w + axis_world * velocity.unsqueeze(-1))
        return p, r, v, w
