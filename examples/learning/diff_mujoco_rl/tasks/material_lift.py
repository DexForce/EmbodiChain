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

"""Panda lift with a thin plate or a small elastic network of contacting particles."""

from __future__ import annotations

from itertools import product
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import torch
from ..core.fk import quat_wxyz_to_mat
from .cable_control import CableServo
from .gradient_study import StudyLift, _lift_objective
from .lift_models import build
from .table_lift import _pad_loads

__all__ = [
    "MATERIALS",
    "LIFT_VARIANTS",
    "MaterialLift",
    "lattice",
    "internal_wrench",
    "volume_force",
]

# Lattice shape, particle radius in m. Limit each tree to one free body,
# and the system to 57 velocities for the dense ordered-contact solver.
MATERIALS = {
    "sheet": ((1, 1, 1), 0.003),
    "soft": ((2, 2, 2), 0.011),
    "cloth": ((4, 2, 1), 0.008),
    "cable": ((7, 1, 1), 0.009),
}
_PLATE = (0.034, 0.021, 0.003)
LIFT_VARIANTS = (
    *MATERIALS,
    "soft_camera",
    "cloth_camera",
    "cable_camera",
    "soft_volume",
)


def volume_force(
    xyz: torch.Tensor, elements: torch.Tensor, reference: torch.Tensor
) -> torch.Tensor:
    """Differentiate a quadratic rest-volume energy for the six tetrahedra of a cell."""
    vertices = (elements @ xyz).view(len(xyz), 6, 4, 3)
    a, b, c = (vertices[:, :, 1:] - vertices[:, :, :1]).unbind(2)
    grad = (
        torch.stack(
            (
                torch.linalg.cross(b, c),
                torch.linalg.cross(c, a),
                torch.linalg.cross(a, b),
            ),
            2,
        )
        / 6
    )
    volume = (grad[:, :, 0] * a).sum(-1)
    gradient = torch.cat((-grad.sum(2, keepdim=True), grad), 2)
    pressure = -4500 * (volume - reference) / reference.abs()
    return elements.T @ (pressure[..., None, None] * gradient).flatten(1, 2)


def lattice(kind: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return rest centers, signed edge incidence and axial stiffness in N/m."""
    shape, r = MATERIALS[kind]
    grid = np.array(list(product(*(range(n) for n in shape))), dtype=float)
    xyz = (grid - grid.mean(0)) * 2 * r
    n = len(grid)
    i, j = np.triu_indices(n, 1)
    length = np.linalg.norm(grid[i] - grid[j], axis=1)
    # Face/volume diagonals resist shear. Collinear second neighbors resist folding.
    use = length <= 2
    edges = (np.eye(n)[i] - np.eye(n)[j])[use]
    k = np.where(length < 1.1, 275.0, np.where(length < 1.9, 125.0, 42.0))[use]
    return xyz, edges, k


def internal_wrench(
    pos: torch.Tensor,
    vel: torch.Tensor,
    omega: torch.Tensor,
    incidence: torch.Tensor,
    rest: torch.Tensor,
    stiffness: torch.Tensor,
    rotation: torch.Tensor,
    reference: torch.Tensor,
) -> torch.Tensor:
    """Apply equal and opposite forces at each edge midpoint in world coordinates."""
    delta = incidence @ pos
    arm = -0.5 * delta
    # Velocity difference at the shared midpoint vanishes for rigid rotation.
    slip = incidence @ vel + torch.linalg.cross(incidence.abs() @ omega, arm)
    length = delta.norm(dim=2, keepdim=True).clamp_min(1.0e-7)
    direction = delta / length
    axial = (slip * direction).sum(-1, keepdim=True)
    # Bound the explicit rotational damping for long diagonals and stretched edges.
    shear = 0.10 * (0.016 / length.clamp_min(0.016)).square()
    force = (stiffness * (rest - length) - 0.42 * axial) * direction - shear * slip
    torque = torch.linalg.cross(arm, force)

    # Elastic bonds resist rolling. Each endpoint rotates its own rest
    # vector. Its reaction moment balances the couple on the two centers.
    def rotated(end: torch.Tensor) -> torch.Tensor:
        return (
            (end @ rotation.flatten(2)).view(*delta.shape, 3) @ reference[..., None]
        ).squeeze(-1)

    left, right = incidence.relu(), (-incidence).relu()
    lref, rref = rotated(left), rotated(right)
    bend = 0.0028 / rest.square()
    force = force + bend * (lref + rref - 2 * delta)
    moment = (
        incidence.abs().T @ torque
        + left.T @ torch.linalg.cross(lref, bend * delta)
        + right.T @ torch.linalg.cross(rref, bend * delta)
    )
    return torch.cat((incidence.T @ force, moment), 2)


def _rgb_features(image, pixels, width):
    """Fixed-size RGB block means and red/blue contrast moments from visible pixels."""
    side = width // 4
    blocks = image.view(len(image), 4, side, 4, side, 3).mean((2, 4))
    contrast = image[..., 0] - image[..., 2]
    weights = torch.stack((contrast.relu(), (-contrast).relu()), 1)
    total = weights.sum(2, keepdim=True)
    coords = pixels * 10
    moments = (weights @ torch.cat((coords, coords.square()), 2)) / (total + 1e-4)
    return torch.cat(
        (blocks.flatten(1), moments.flatten(1), total.squeeze(2) / width**2), 1
    )


def _transport(heights, radius, relative_speed, loads, error, advance):
    """Score sustained lift of the lowest particle, gated by opposing loads."""
    # Soft minimum with a 2 mm temperature. The exact minimum still governs success.
    gap = -0.002 * torch.logsumexp((radius - heights) / 0.002, dim=1)
    rise = torch.tanh(gap / 0.05)
    clear = torch.sigmoid((gap - 0.03) / 0.007)
    stable = torch.exp(-relative_speed.square().sum(1) / 0.12**2)
    placed = torch.exp(-(error / 0.043).square())
    grip = (2 * loads / (loads + 1)).prod(1)
    return grip * (
        0.5
        + 6 * rise
        + 4 * clear
        + 2 * torch.tanh(advance * 55)
        + clear * (2 * torch.exp(-10 * error) + placed * (5 + 4 * stable))
        - 0.45 * (1 - stable)
    )


class MaterialLift(StudyLift):
    """Use solver contact for pad, table and interparticle interactions."""

    dense_contacts = True
    transport_state = False
    wrench_grad = True
    feature_count = 58

    def __init__(
        self,
        kind: str,
        num_envs: int,
        *,
        seed: int = 0,
        curriculum_steps: int = 0,
        variant: str = "original",
    ) -> None:
        self.camera = kind.endswith("_camera")
        self.transport_state = variant == "r13"
        if self.transport_state and kind != "cable":
            raise ValueError("R13 state transport requires a cable")
        self.r10_control = variant in ("r10", "r10_control", "r13")
        self.r10_reward = variant in ("r10", "r13")
        self.r9 = variant == "r9" or self.r10_control
        self._collecting_bank = False
        self.bank = None
        self.revised = variant != "original"
        if self.r9 and self.camera:
            self.feature_count += 8
        self.temporal = self.camera and variant in (
            "history",
            "revised",
            "r9",
            "r10",
            "r10_control",
        )
        self.width = 32 if variant in ("revised", "r9", "r10", "r10_control") else 20
        self.volumetric = kind == "soft_volume"
        kind = kind.split("_")[0]
        self.kind = kind
        self.radius = MATERIALS[kind][1]
        xyz, edges, k = lattice(kind)
        self.nodes = len(xyz)
        self.bottom = max(0.0165, self.radius - xyz[:, 2].min())
        self.start_z = self.radius - xyz[:, 2].min()
        self.panda_substeps = 12 if self.nodes > 1 else 8
        self.contacts = 64 if self.nodes > 1 else 32
        self.obs_dim = StudyLift.obs_dim + 13 * (self.nodes - 1)
        if self.transport_state:
            # Arm state, shape, center velocity, relative pad positions,
            # measured goal residual, previous action and clock.
            self.obs_dim = 18 + 3 * self.nodes + 12 + 9
        if self.camera:
            self.obs_dim = 18 + 3 + 9 + 20 * 20 * 3
            if self.revised:
                self.obs_dim = 30 + self.feature_count * (1 + int(self.temporal))
        super().__init__(
            "panda", num_envs, seed=seed, curriculum_steps=curriculum_steps
        )
        if self.r10_control:
            if kind != "cable":
                raise ValueError("Incremental table control requires the cable scene")
            self.servo = CableServo(self.mj_model, self.center, self.scale)
            if self.r10_reward:
                if not hasattr(self.adjoint, "record_contact_geoms"):
                    raise RuntimeError("R10 needs packed contact geometry IDs")
                self.adjoint.record_contact_geoms = True
                names = [self.mj_model.geom(i).name for i in range(self.mj_model.ngeom)]
                if (
                    names[2:4] != self.pads
                    or "table" not in names[0]
                    or "palm" not in names[1]
                    or len(names) != 4 + self.nodes
                ):
                    raise ValueError("Unexpected pad or cable collision ordering")
        self.max_episode_steps = 150
        self.init[11] = float(self.start_z)
        self.spread = 0.009
        self.offsets = self.init.new_tensor(xyz)
        self.edges = self.init.new_tensor(edges)
        self.reference = self.init.new_tensor(edges @ xyz)
        if self.volumetric:
            ids = np.array(
                [
                    [0, 1, 3, 7],
                    [0, 3, 2, 7],
                    [0, 2, 6, 7],
                    [0, 6, 4, 7],
                    [0, 4, 5, 7],
                    [0, 5, 1, 7],
                ]
            )
            tet = xyz[ids]
            self.rest_volume = self.init.new_tensor(
                np.linalg.det(tet[:, 1:] - tet[:, :1]) / 6
            )
            self.elements = self.init.new_tensor(np.eye(8)[ids.reshape(-1)])
        if self.camera:
            self.view = self.init.new_tensor(
                [[1.0, 0.0, 0.0], [0.0, 0.6, 0.8], [0.0, 0.8, -0.6]]
            )
            uv = torch.linspace(-0.105, 0.105, self.width, device=self.device)
            if self.temporal:
                self._frame = self._lag = self.init.new_zeros(
                    (num_envs, self.feature_count)
                )
            self.pixels = torch.stack(
                torch.meshgrid(uv, uv, indexing="xy"), -1
            ).reshape(1, -1, 2)
            self.origin = self.init.new_tensor([0.47, 0, 0.09])
            self.radii = self.init.new_tensor([self.radius] * self.nodes + [0.009] * 6)
            self.colors = self.init.new_tensor(
                [[0.87, 0.35, 0.06]] * self.nodes + [[0.25, 0.48, 0.74]] * 6
            )
            self.samples = self.init.new_tensor(
                [[0, 0, -0.009], [0, 0, 0], [0, 0, 0.009]]
            )
        self.length = self.init.new_tensor(np.linalg.norm(edges @ xyz, axis=1)[:, None])
        self.k = self.init.new_tensor(k[:, None])
        self.plate = self.init.new_tensor(_PLATE)
        self.lead = self.init.new_zeros((num_envs, self.nb_mov - self.nodes, 6))
        if self.nodes > 1:
            assert all(
                "cube" in self.mj_model.joint(j).name for j in range(9, 9 + self.nodes)
            )

    def _scene(self, robot: str) -> str:
        root = ET.fromstring(build(robot))
        world = root.find("worldbody")
        cube = world.find("body[@name='cube']")
        if self.kind == "sheet":
            cube.set("pos", ".47 0 .003")
            cube.find("geom").attrib.update(
                size=" ".join(map(str, _PLATE)), mass=".052"
            )
        else:
            world.remove(cube)
            for i, p in enumerate(lattice(self.kind)[0]):
                loc = p + [0.47, 0, self.start_z]
                b = ET.SubElement(
                    world, "body", name=f"cube{i}", pos=" ".join(map(str, loc))
                )
                ET.SubElement(b, "freejoint", name=f"cube_joint{i}")
                ET.SubElement(
                    b,
                    "geom",
                    type="sphere",
                    name=f"node{i}",
                    size=str(self.radius),
                    mass=".012",
                    contype="2",
                    conaffinity="7",
                    solref=".0056 1",
                    solimp=".997 .999 .001",
                    priority="1",
                    friction="1.35 .005 .0001",
                )
        return ET.tostring(root, encoding="unicode")

    @torch.no_grad()
    def _load_curriculum(self, directory: Path, seed: int) -> None:
        """Use identical simulated reset states for all algorithms and modalities."""
        path = directory / f"{self.kind}_{self.num_envs}_{seed}.npz"
        count = self.num_envs
        with np.load(path, allow_pickle=False) as bundle:
            pools = [
                torch.from_numpy(bundle[f"pool{i}"]).to(self.device) for i in range(3)
            ]
            if (
                str(bundle["kind"]) != self.kind
                or int(bundle["seed"]) != seed
                or int(bundle["count"]) != count
            ):
                raise ValueError("Mismatched initial-state bank")
        if any(
            p.ndim != 2
            or p.shape[1] != self.nq + self.nv
            or p.dtype != torch.float32
            or not 0 < len(p) <= count
            or not torch.isfinite(p).all()
            for p in pools
        ):
            raise ValueError("Invalid initial-state bank")
        self.bank = pools
        self.curriculum_info = dict(
            stable=len(self.bank[0]),
            first=len(self.bank[1]),
            open=len(self.bank[2]),
            preparation_steps=0,
            shared_preparation_steps=39 * count,
            bank=path.name,
            sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        self.reset(seed=seed)

    @torch.no_grad()
    def prepare_curriculum(self, seed: int) -> None:
        """Collect physical reset states only. No expert actions enter the rollout."""
        self._collecting_bank = True
        try:
            self._collect_initial_states(seed)
        finally:
            self._collecting_bank = False

    def _collect_initial_states(self, seed: int) -> None:
        budget = self.curriculum_steps
        self.curriculum_steps = 0
        self.reset(seed=seed)
        masks = []
        states = []
        for k in range(39):
            u = self.scripted()
            closed = {"soft": 0.013, "cloth": 0.003, "cable": 0.005}[self.kind]
            f = 0.038 + (closed - 0.038) * min(1, max(0, (k / self.hz - 0.85) / 0.25))
            u[:, 7] = (f - 0.022) / 0.019
            _, _, _, _, info = self.step(u)
            states.append(self._phys_state.detach().clone())
            masks.append(info["opposed"])
        v = torch.stack(masks)
        stable = v[-4:].all(0)
        first = v.long().argmax(0)
        ids = torch.arange(self.num_envs, device=self.device)
        starts = torch.stack(states)
        self.bank = [starts[-1, stable], starts[first, ids][v.any(0)], starts[24]]
        if not all(len(z) > 0 and torch.isfinite(z).all() for z in self.bank):
            raise RuntimeError("Unable to sample valid grasp resets")
        self.curriculum_info = dict(
            stable=len(self.bank[0]),
            first=len(self.bank[1]),
            open=len(self.bank[2]),
            preparation_steps=39 * self.num_envs,
        )
        self.curriculum_steps = budget
        self.reset(seed=seed)

    def _sample_initial_state(self, count, generator=None):
        x = super()._sample_initial_state(count, generator)
        if self.nodes == 1:
            return x
        pos = x[:, None, 9:12] + self.offsets
        q = x[:, None, 12:16].expand(-1, self.nodes, -1)
        base = torch.cat(
            (x[:, :9], torch.cat((pos, q), 2).flatten(1), x.new_zeros(count, self.nv)),
            1,
        )
        if self.bank is None or not self.curriculum_steps:
            return base
        stage = min(3, 5 * self.interactions // self.curriculum_steps)
        if stage == 3:
            return base
        rng = generator or self._reset_rng
        weights = ((0.50, 0.18, 0.12), (0.20, 0.34, 0.16), (0.08, 0.12, 0.22))[stage]
        u = torch.rand(count, device=self.device, generator=rng)
        start = 0.0
        for pool, weight in zip(self.bank, weights):
            idx = torch.randint(len(pool), (count,), device=self.device, generator=rng)
            base = torch.where(
                ((u >= start) & (u < start + weight))[:, None], pool[idx], base
            )
            start += weight
        return base

    def _action_to_ctrl(self, action: torch.Tensor) -> torch.Tensor:
        if not self.r10_control or self._collecting_bank:
            return super()._action_to_ctrl(action)
        state = self._phys_state
        pos, rot = self.fk.forward(state[:, : self.nq])
        a, b, _ = self._parts(state, pos, rot)
        arm = self.servo.targets(action, state, pos, rot, 0.5 * (a + b))
        finger = 0.022 + 0.019 * action[:, 7:8]
        return torch.cat((arm, finger, finger), 1).clamp(
            self.ranges[:, 0], self.ranges[:, 1]
        )

    def _positions(self, x):
        return x[:, 9 : self.nq].reshape(-1, self.nodes, 7)[..., :3]

    def _reset_task_buffers(self, reset_mask):
        super()._reset_task_buffers(reset_mask)
        if self.temporal:
            self._lag = (
                torch.zeros_like(self._lag)
                if reset_mask is None
                else torch.where(reset_mask[:, None], 0.0, self._lag)
            )

    def reset(self, **kwargs: object) -> tuple[torch.Tensor, dict]:
        """Clear image history before the first observation of a new episode."""
        obs, info = super().reset(**kwargs)
        if self.temporal:
            self._frame = obs[:, 21 : 21 + self.feature_count]
        return obs, info

    def step(self, action: torch.Tensor) -> tuple:
        """Advance image history once, independently of observation recomputation."""
        if self.temporal:
            self._lag = self._frame
        result = super().step(action)
        if self.temporal:
            self._frame = result[0][:, 21 : 21 + self.feature_count]
        return result

    def detach_state(self) -> torch.Tensor:
        """Cut the temporal observation graph at the same boundary as dynamics."""
        if self.temporal:
            self._frame, self._lag = self._frame.detach(), self._lag.detach()
        return super().detach_state()

    def _extra_checkpoint_tensors(self):
        extra = super()._extra_checkpoint_tensors()
        return (*extra, self._frame, self._lag) if self.temporal else extra

    def _restore_extra_checkpoint_tensors(self, extra):
        if self.temporal:
            extra, self._frame, self._lag = extra[:-2], extra[-2], extra[-1]
        super()._restore_extra_checkpoint_tensors(extra)

    def _clear_table(self, state):
        return self._positions(state)[..., 2].amin(1) > self.radius + 0.030

    def _step_wrench(self, phys_state):
        if self.nodes == 1:
            return None
        x = phys_state
        q = x[:, 9 : self.nq].reshape(-1, self.nodes, 7)
        vel = x[:, self.nq + 9 :].reshape(-1, self.nodes, 6)
        rot = quat_wxyz_to_mat(q[..., 3:].reshape(-1, 4)).view(-1, self.nodes, 3, 3)
        omega = (rot @ vel[..., 3:, None]).squeeze(-1)
        f = internal_wrench(
            q[..., :3],
            vel[..., :3],
            omega,
            self.edges,
            self.length,
            self.k,
            rot,
            self.reference,
        )
        if self.volumetric:
            pressure = volume_force(q[..., :3], self.elements, self.rest_volume)
            f = torch.cat((f[..., :3] + pressure, f[..., 3:]), 2)
        return torch.cat((self.lead, f if self.wrench_grad else f.detach()), 1)

    def _observe(self, st, parts, history, tick):
        if self.transport_state:
            a, b, center = parts
            # Do not expose quaternion sign flips or independently spinning
            # nodes to the policy. Physics still evolves the full state.
            velocity = st[:, self.nq + 9 :].reshape(len(st), self.nodes, 6)[..., :3]
            return torch.cat(
                (
                    st[:, :9],
                    st[:, self.nq : self.nq + 9],
                    ((self._positions(st) - center[:, None]) * 25).flatten(1),
                    velocity.mean(1).tanh(),
                    (a - center) * 25,
                    (b - center) * 25,
                    (self.goal - center) * 10,
                    history,
                    tick[:, None] / self.max_episode_steps,
                ),
                1,
            )
        if not self.camera:
            return super()._observe(st, parts, history, tick)
        # Orthographic RGB crop. Ray hits on the finger proxies occlude the
        # object. Neither object coordinates nor a segmentation mask reach the policy.
        a, b, _ = parts
        centers = torch.cat(
            (
                self._positions(st),
                a[:, None, :] + self.samples,
                b[:, None, :] + self.samples,
            ),
            1,
        )
        xyz = (centers - self.origin) @ self.view.T
        xy = xyz[:, :, :2]
        dist = (
            xy.square().sum(2)[:, None, :]
            + self.pixels.square().sum(2, keepdim=True)
            - 2 * self.pixels @ xy.transpose(1, 2)
        )
        height = self.radii.square() - dist
        z = height.clamp_min(1e-9).sqrt()
        depth = torch.where(height > 0, xyz[:, None, :, 2] - z, 1.0)
        first, idx = depth.min(2)
        shade = 0.35 + 0.65 * z.gather(2, idx[:, :, None]).squeeze(2) / self.radii[idx]
        image = torch.where(
            (first < 1)[..., None], self.colors[idx] * shade[..., None], 0.12
        )
        if self.revised:
            feat = _rgb_features(image, self.pixels, self.width)
            if self.r9:
                # Fine vertical profile from visible red/blue contrast. No object pose.
                contrast = (image[..., 0] - image[..., 2]).reshape(
                    len(st), self.width, 8, -1
                )
                feat = torch.cat((feat, contrast.mean((1, 3))), 1)
            image = feat
            if self.temporal:
                image = torch.cat((image, self._lag), 1)
        return torch.cat(
            (
                st[:, :9],
                st[:, self.nq : self.nq + 9],
                self.goal.expand(len(st), 3),
                image.flatten(1),
                history,
                tick[:, None] / self.max_episode_steps,
            ),
            1,
        )

    def _parts(self, st, xpos, xmat):
        a, b, _ = super()._parts(st, xpos, xmat)
        return a, b, self._positions(st).mean(1)

    def _reward_loads(self, parts, st, con, default):
        if self.r10_reward:
            return self._cable_contacts(con)
        if not self.r9:
            return default
        a, b, c = parts
        # Use the nearest local particle surface for the reward only. Keep
        # the original, independent strict success test exactly comparable.
        with torch.no_grad():
            axis = torch.nn.functional.normalize(a - b, dim=1)
            pos = con[..., 1:4]
            normal = (con[..., 4:7] * axis[:, None, :]).sum(2).abs()
            nodes = self._positions(st)
            delta = pos[:, :, None, :] - nodes[:, None, :, :]
            dist2 = delta.square().sum(-1)
            nearest = dist2.argmin(2)
            local = nodes.gather(1, nearest[..., None].expand(-1, -1, 3))
            side = ((pos - local) * axis[:, None, :]).sum(2)
            near = (
                (dist2.amin(2) < (self.radius + 0.002) ** 2)
                & (pos[:, :, 2] > 0.002)
                & (normal > 0.5)
            )
            left = near & (side > 0) & ((pos - a[:, None]).norm(dim=2) < 0.022)
            right = near & (side < 0) & ((pos - b[:, None]).norm(dim=2) < 0.022)
            masks = torch.stack((left, right), 2)
        return _pad_loads(a, b, c, con, (left, right), masks=masks, ordered=True)

    def _cable_contacts(self, con: torch.Tensor) -> torch.Tensor:
        """Separate table reaction and finger load by the solver's packed geometry IDs."""
        geoms = self.adjoint.last_contact_geoms
        low, high = geoms.amin(2), geoms.amax(2)
        cable = high >= 4
        masks = torch.stack(
            (
                (low == 2) & cable,
                (low == 3) & cable,
                (low == 0) & ((high == 2) | (high == 3)),
                (low == 0) & cable,
            ),
            2,
        )
        normal = con[..., 16:17].clamp_min(0.0)
        # Padding is masked by zero force. Sort before summing to avoid slot-order drift.
        return torch.where(masks, normal, 0.0).sort(1).values.sum(1)

    def _cable_reward(
        self,
        prev: torch.Tensor,
        st: torch.Tensor,
        parts: tuple,
        act: torch.Tensor,
        pa: torch.Tensor,
        loads: torch.Tensor,
    ) -> torch.Tensor:
        """Credit motion of the captured span before the last free node clears."""
        a, b, center = parts
        pos, rot = self.fk.forward(prev[:, : self.nq])
        old_a, old_b, old_center = self._parts(prev, pos, rot)
        pads, old_pads = (a + b) * 0.5, (old_a + old_b) * 0.5
        xyz, old = self._positions(st), self._positions(prev)
        # Use the same material points on both sides of the finite time interval.
        weights = torch.softmax(-((old - old_pads[:, None]) / 0.018).square().sum(2), 1)
        transport = ((xyz - old) * weights[..., None]).sum(1)
        slip = ((pads - old_pads) - transport) * self.hz
        stable = torch.exp(-slip.square().sum(1) / 0.12**2)
        force = loads if self.force_grad else loads.detach()
        grip = (force[:, :2] / (force[:, :2] + 0.8)).prod(1)
        table = force[:, 2] / (force[:, 2] + 10.0)
        supported = force[:, 3] / (force[:, 3] + 0.25)
        height = xyz[:, :, 2] - self.radius
        old_height = old[:, :, 2] - self.radius
        # A smooth, bounded measure of how much of the cable has left the table.
        fraction = torch.tanh(height.clamp_min(0.0) / 0.012).mean(1)
        before = torch.tanh(old_height.clamp_min(0.0) / 0.012).mean(1)
        bottom = -0.002 * torch.logsumexp(-height / 0.002, 1)
        clear = torch.sigmoid((bottom - 0.030) / 0.006)
        error = (self.goal - center).norm(dim=1)
        advance = (self.goal - old_center).norm(dim=1) - error
        local = torch.tanh(100 * transport[:, 2])
        rise = torch.tanh(70 * (center[:, 2] - old_center[:, 2]))

        def reach(hand, obj):
            offset = hand - obj
            dist = (
                offset[:, :2].square().sum(1)
                + (offset[:, 2] - (self.bottom - self.start_z)).square()
                + 1e-7
            ).sqrt()
            return torch.exp(-22.0 * dist)

        near = reach(pads, center)
        approach = 1.8 * (near - reach(old_pads, old_center)) + 0.06 * near
        pickup = (
            3.0 * local
            + 2.0 * rise
            + 5.0 * (fraction - before)
            + 0.8 * fraction * (1.0 - supported)
        )
        carry = 2.0 * torch.tanh(50 * advance) + 2.5 * torch.tanh(
            (center[:, 2] - self.start_z) / 0.060
        )
        hold = clear * (
            3.0
            + 6.0 * torch.exp(-12 * error)
            + 10.0 * stable * torch.exp(-(error / 0.043).square())
        )
        if self.transport_state:
            # Distinguish coherent travel from sliding past the goal. Use
            # absolute object motion, not just relative gripper slip.
            speed = (center - old_center) * self.hz
            local_error = (center - self.goal) / 0.05
            predicted = local_error + speed * (0.10 / 0.05)
            settle = torch.exp(-speed.square().sum(1) / 0.10**2)
            inside = torch.sigmoid((0.05 - error) / 0.006)
            horizontal = torch.exp(-0.5 * local_error[:, :2].square().sum(1))
            hold = clear * (
                1
                + 3 * horizontal
                + 4 * torch.exp(-0.5 * predicted.square().sum(1))
                + inside * (5 + 5 * stable + 4 * settle)
            )
            carry = 3 * torch.tanh(advance * 60) + 2 * torch.tanh(
                (center[:, 2] - self.start_z) / 0.06
            )
        return (
            approach
            - 0.9 * table
            + 0.16 * grip * stable
            + grip * (pickup + carry + hold)
            - 0.025 * (act - pa).square().sum(1)
            - 0.0003 * st[:, self.nq : self.nq + 7].square().sum(1)
        )

    def _carry_reward(self, prev, st, parts, act, pa, loads):
        # A geometric potential provides a gradient before contact. Assess
        # grasp quality through measured load, slip and object displacement.
        a, b, c = parts
        xp, xm = self.fk.forward(prev[:, : self.nq])
        oa, ob, oc = self._parts(prev, xp, xm)
        shift = self.bottom - self.start_z

        def potential(l, r, center, state):
            axis = torch.nn.functional.normalize(l - r, dim=1)
            surface = ((self._positions(state) - center[:, None]) * axis[:, None]).sum(
                2
            ).abs().amax(1) + self.radius
            offset = (l + r) * 0.5 - center
            gap = ((l - r).norm(dim=1) * 0.5 - 0.004 - surface).relu()
            dz = offset[:, 2] - shift
            d = (
                offset[:, :2].square().sum(1) + dz.square() + gap.square() + 1e-7
            ).sqrt()
            return 2 * torch.exp(-15 * d) + torch.exp(-70 * d), offset

        new, offset = potential(a, b, c, st)
        old, last = potential(oa, ob, oc, prev)
        slip = (offset - last) * self.hz
        stable = torch.exp(-slip.square().sum(1) / 0.10**2)
        force = loads if self.force_grad else loads.detach()
        grip = (2 * force / (1 + force)).prod(1)
        gap = -0.002 * torch.logsumexp(
            (self.radius - self._positions(st)[..., 2]) / 0.002, dim=1
        )
        clear = torch.sigmoid((gap - 0.030) / 0.007)
        error = (self.goal - c).norm(dim=1)
        advance = (self.goal - oc).norm(dim=1) - error
        up = c[:, 2] - oc[:, 2]
        height = torch.tanh((c[:, 2] - self.start_z) / 0.060)
        lift = 1.9 * torch.tanh(90 * up) + 3 * height + 1.4 * torch.tanh(55 * advance)
        approach = 2.5 * (new - old) + 0.12 * new
        # A dropped or launched object cannot collect the sustained hold bonus.
        return (
            approach
            + 0.25 * force.sum(1)
            + grip * (1.6 + 1.2 * stable)
            + (0.22 + 0.78 * grip) * lift
            + grip
            * clear
            * (
                5
                + 4 * torch.exp(-9 * error)
                + 8 * stable * torch.exp(-(error / 0.045).square())
            )
            - 0.04 * (act - pa).square().sum(1)
            - 0.0003 * st[:, self.nq : self.nq + 7].square().sum(1)
        )

    def _reward(self, prev, st, parts, act, pa, loads):
        if self.r10_reward:
            return self._cable_reward(prev, st, parts, act, pa, loads)
        if self.r9:
            return self._carry_reward(prev, st, parts, act, pa, loads)
        a, b, c = parts
        axis = torch.nn.functional.normalize(a - b, dim=1)
        if self.nodes == 1:
            rot = quat_wxyz_to_mat(st[:, 12:16])
            support = ((axis[:, None, :] @ rot).squeeze(1).abs() * self.plate).sum(1)
        else:
            support = ((self._positions(st) - c[:, None, :]) * axis[:, None, :]).sum(
                -1
            ).abs().amax(1) + self.radius
        # Score the pad patch that can actually reach the object above the table.
        shift = st.new_tensor([0.0, 0.0, self.bottom - self.start_z])

        def center_state(x):
            if self.nodes == 1:
                return x
            v = x[:, self.nq + 9 :].view(-1, self.nodes, 6).mean(1)
            return torch.cat(
                (
                    x[:, :9],
                    self._positions(x).mean(1),
                    x[:, 12:16],
                    x[:, self.nq : self.nq + 9],
                    v,
                ),
                1,
            )

        if self.revised:
            # Approach credit decays as both pads start carrying the load.
            # Relative slip uses physical motion of the two pads, not actions.
            xprev, mprev = self.fk.forward(prev[:, : self.nq])
            old_a, old_b, old_c = self._parts(prev, xprev, mprev)
            offset = (a + b) * 0.5 - c
            slip = (offset - ((old_a + old_b) * 0.5 - old_c)) * self.hz
            err = (self.goal - c).norm(dim=1)
            advance = (self.goal - old_c).norm(dim=1) - err
            width = (a - b).norm(dim=1) * 0.5
            gap = width - support - 0.004
            dist = ((offset - shift).square().sum(1) + gap.square() + 1e-8).sqrt()
            approach = 2 * torch.exp(-18 * dist) + 1.5 * torch.exp(-65 * dist)
            approach = approach - 1.5 * torch.sigmoid(
                (offset[:, 2] - shift[2] - 0.018) / 0.006
            ) * torch.tanh((-gap).relu() / 0.012)
            force = loads if self.force_grad else loads.detach()
            carried = _transport(
                self._positions(st)[..., 2], self.radius, slip, force, err, advance
            )
            return (
                (1 - 0.25 * force.prod(1)) * approach
                + carried
                - 0.04 * (act - pa).square().sum(1)
                - 0.0003 * st[:, self.nq : self.nq + 7].square().sum(1)
            )

        return _lift_objective(
            center_state(prev),
            center_state(st),
            (a - shift, b - shift, c),
            act,
            pa,
            loads if self.force_grad else loads.detach(),
            self.goal,
            0.004,
            support=support,
            start_z=self.start_z,
        )
