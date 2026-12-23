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
"""Factory PegInsert scoring on the free-pin MuJoCo precision fixture."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from functools import lru_cache
from typing import Any

import mujoco
import numpy as np
import torch

from ..core.base_env import DiffMuJoCoBaseEnv
from .gradient_study import StudyPin, _pin_tip_mm
from .pin_model import pin_reference, pin_scene

__all__ = ["P0Pin"]


# Small enough to respect the socket's 1 ms impedance time constant while
# preserving a constant number of equal simulator steps per action.
_PIN_SUBSTEPS = 134
_PIN_DT = 1 / (15 * _PIN_SUBSTEPS)


def _factory_xml(xml: str, *, timed: bool = False) -> str:
    """Match Factory's materials and closed finger drives on the existing MJCF."""
    root = ET.fromstring(xml)
    if timed:
        root.find("option").set("timestep", str(_PIN_DT))
        # Preserve the three chamfered shaft rings through the convex-hull
        # import. A half-facet rotation presents a flat face to each pad at
        # reset, avoiding asymmetric impulses from balancing on two vertices.
        rod = root.find('asset/mesh[@name="rod"]')
        vertices = np.fromstring(rod.attrib["vertex"], sep=" ").reshape(3, 96, 3)
        angle = np.pi / vertices.shape[1]
        c, s = np.cos(angle), np.sin(angle)
        vertices[:, :, :2] = vertices[:, :, :2] @ np.array([[c, s], [-s, c]])
        rod.set("vertex", " ".join(map(str, vertices.ravel())))
        rod.set("maxhullvert", str(vertices.size // 3))
    # PegInsert disables gravity on both moving assets. The socket is static.
    root.find("option").set("gravity", "0 0 0")
    for geom in root.findall(".//geom"):
        geom.set("friction", ".75 .005 .0001")
    for motor in root.findall("actuator/position"):
        if motor.get("joint").startswith("finger"):
            motor.attrib.update(kp="7500", kv="173", forcerange="-40 40")
        else:
            # Match the nominal decay time across the seven position drives.
            # Include the existing joint damping (1 N m s/rad) exactly once.
            kp = 2 * float(motor.get("kp"))
            motor.attrib.update(kp=str(kp), kv=str(0.04 * kp - 1))
    return ET.tostring(root, encoding="unicode")


@lru_cache(maxsize=2)
def _upright_knots(intervals: int = 266) -> np.ndarray:
    """Tabulate upright IK at 0.1 mm spacing without gravity feedforward."""
    model = mujoco.MjModel.from_xml_string(pin_scene())
    data = mujoco.MjData(model)
    jac = np.zeros((6, model.nv))
    site = model.site("tcp").id

    def increment(q: np.ndarray) -> np.ndarray:
        data.qpos[:7] = q
        mujoco.mj_fwdPosition(model, data)
        mujoco.mj_jacSite(model, data, jac[:3], jac[3:], site)
        return -0.0001 * np.linalg.pinv(jac[:, :7])[:, 2]

    initial, _ = pin_reference()
    data.qpos[:] = initial[:16]
    knots = [initial[:7]]
    for _ in range(intervals):
        q = knots[-1]
        knots.append(q + increment(q + 0.5 * increment(q)))
    return np.array(knots)


def _factory_score(
    state: torch.Tensor, target: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return instantaneous Factory validity and the four-keypoint reward."""
    w, x, y, z = state[:, 12:16].unbind(1)
    # n - e_z for the pin axis n. The MJCF frame and target are both
    # expressed at shaft mid-height. Factory uses the bottom of the shaft.
    delta = 2 * torch.stack((x * z + w * y, y * z - w * x, -x * x - y * y), 1)
    base = state[:, 9:12] - target - 0.025 * delta
    centered = base[:, :2].norm(dim=1) < 0.0025
    valid = centered & (base[:, 2] < 0.001)
    engaged = centered & (base[:, 2] < 0.0225)
    offsets = torch.stack(
        (-0.075 * delta, -0.025 * delta, 0.025 * delta, 0.075 * delta), 1
    )
    dist = (base[:, None] + offsets).norm(dim=2).mean(1)

    # Equivalent to 1 / (2 cosh(a*d) + b), including for distant failures.
    def score(a: float, b: float) -> torch.Tensor:
        t = torch.exp(-a * dist)
        return t / (1 + b * t + t.square())

    return valid, score(5, 4) + score(50, 2) + score(100, 0) + engaged + valid


def _grip_cost(
    slip_mm: torch.Tensor,
    gap_mm: torch.Tensor,
    depth_mm: torch.Tensor,
    slew_mm: torch.Tensor,
    pad_wall: torch.Tensor,
    pad_force_n: torch.Tensor,
) -> torch.Tensor:
    """Price measured slip and rim approach before a real pad collision.

    Bound the slip terms to keep a stalled shaft worth recovering. The
    clearance proxy measures distance above the mouth plane, while the
    independent collision flag uses every solver substep and actual wall IDs.
    """
    lateral = slip_mm[:, :2].square().sum(1)
    axial = slip_mm[:, 2].square()
    slew = slew_mm.square().sum(1)
    # During free approach the pads are still settling around the shaft.
    # Ramp in grip feedback over the mouth, keeping the collision cost active.
    engagement = torch.sigmoid(depth_mm / 0.27)
    inserted = torch.sigmoid((depth_mm - 1) / 0.3)
    clearance = torch.sigmoid((0.12 - gap_mm.amin(1)) / 0.03)
    collision = pad_wall * (1.0 + 0.25 * torch.tanh(pad_force_n / 2))
    return (
        engagement
        * (0.20 * axial / (0.35**2 + axial) + 0.15 * lateral / (0.20**2 + lateral))
        + 0.05 * inserted * slew / (0.04**2 + slew)
        + 0.55 * clearance
        + collision
    )


def _lateral_mm(filtered: torch.Tensor) -> torch.Tensor:
    """Limit overtravel while preserving the full reset correction in each axis."""

    def limit(value: torch.Tensor, free: float) -> torch.Tensor:
        # Identity through the edge of the reset range. Outside it, the
        # remaining travel approaches 0.1 mm with strictly positive slope.
        excess = (value.abs() - free).relu()
        return value - value.sign() * excess.square() / (0.10 + excess)

    x, y = (0.6 * filtered[:, :2]).unbind(1)
    return torch.stack((limit(x, 0.30), limit(y, 0.20)), 1)


def _coordination_cost(
    slip_mm: torch.Tensor,
    center_mm: torch.Tensor,
    tip_mm: torch.Tensor,
    depth_mm: torch.Tensor,
) -> torch.Tensor:
    """Penalize lateral loading via displacement, with linear tails in mm.

    The peg can start off-center within the pads. Charge the *change* in
    its grip coordinates. Measure shaft and tip offsets separately so a tilted
    peg cannot cancel a lateral error at the mouth. Keep the original
    free-approach gradient until the tip is within 0.5 mm of the opening.
    """

    def distance(v: torch.Tensor, width: float) -> torch.Tensor:
        return (v.square().sum(1) + width**2).sqrt() - width

    t = ((depth_mm + 0.5) / 2).clamp(0, 1)
    return (
        t.square()
        * (3 - 2 * t)
        * (
            0.55 * distance(slip_mm[:, :2], 0.08)
            + 0.10 * distance(slip_mm[:, 2:], 0.25)
            + 0.45 * (distance(center_mm, 0.10) + distance(tip_mm, 0.057))
        )
    )


def _pin_feed_reward(
    depth_mm: torch.Tensor,
    slip_z_mm: torch.Tensor,
    previous_slip_z_mm: torch.Tensor,
    tilt_mm: torch.Tensor,
) -> torch.Tensor:
    """Value actual peg travel while retaining the physical grip.

    At most 0.6 mm of the 26.6 mm stroke is available for losses after the
    2 mm approach and 24 mm insertion. Use half that budget as a soft
    scale. Penalize increasing slip towards the palm, allowing recovery.
    The tilt lever is the transverse displacement from center to tip.
    """
    approach = torch.sigmoid((depth_mm + 1.2) / 0.6)
    # Keep a slope through mid-stroke without encouraging extra bottom pressure.
    deficit = 0.2 * torch.nn.functional.softplus((24.1 - depth_mm) / 0.2)
    stroke = 1 - deficit / 26.1
    slip = slip_z_mm.square()
    lost = (slip_z_mm - previous_slip_z_mm).relu().square()
    tilt = tilt_mm.square().sum(1)
    return (
        0.65 * approach
        + 0.90 * stroke
        - 0.20 * slip / (0.30**2 + slip)
        - 0.15 * lost / (0.03**2 + lost)
        - 0.12 * tilt / (0.08**2 + tilt)
    )


def _pin_wall_load(force: torch.Tensor, geom_ids: torch.Tensor) -> torch.Tensor:
    """Sum shaft-to-socket normal loads, excluding fingers, palm and table."""
    a, b = geom_ids.unbind(-1)
    wall = torch.minimum(a, b)
    match = (wall >= 1) & (wall <= 32) & (torch.maximum(a, b) == 36)
    return torch.where(match, force.clamp_min(0), 0.0).sum(-1)


class _FactoryScene(DiffMuJoCoBaseEnv):
    """Adapt the scene before solver construction and friction replication."""

    def __init__(self, *, xml: str, **kwargs: Any) -> None:
        self.obs_dim += 6
        if self.timed:
            self.obs_dim += 5
            kwargs.update(dt=_PIN_DT, control_substeps=_PIN_SUBSTEPS)
        super().__init__(
            xml=_factory_xml(xml, timed=self.timed), gravity=(0.0, 0.0, 0.0), **kwargs
        )


class P0Pin(StudyPin, _FactoryScene):
    """Drive a free peg with two closed physical fingers and four policy inputs.

    At the existing 14 ms control cadence the filtered actions request lateral
    displacement from the initial hand position, signed axial advance (positive
    down) and wrist yaw. Zero commands never center or advance the initial grip.
    The controller does not inspect shaft depth, pose, contacts or episode time.
    The compact precision reset and joint PD backend of StudyPin are retained.

    With refinement=True the hand has 26.9 mm of travel, leaving 0.1 mm
    before the nominal end of the 2 mm approach and 25 mm insertion.
    Only the travel limit changes. The signed command, rewards and original
    26.6 mm observation scale are preserved.

    With clearance=True the stroke is 26.6 mm even with refinement enabled.
    A positive curriculum_steps counts training transitions across all worlds.
    It changes only reset poses and the matching command, never the controller.
    Use zero for evaluation. Contact diagnostics use the original collisions.

    With timed=True each of 150 actions spans 1/15 second. The last five
    observations are the pin center's displacement in the moving grip frame
    since reset (positive Z towards the palm) and the two pad clearances
    above the socket rim, all in mm. No pose or force feedback is injected
    into the control targets.

    With coordinated=True the timed variant reduces lateral command bandwidth
    with commanded travel and softens large excursions beyond the initial
    spread. The reset pose is never used to direct or bias the policy action.
    The additional slip and alignment costs retain gradients at large errors.

    Set study_control="c0" to fix the lateral filter at 0.2 and use linear
    0.6 mm travel, or "c1" to keep the coordinated control. Both keep the
    same signed stroke, physical drives and feed reward. For training only,
    stratified=True balances XY cells within each friction group and adds
    symmetric corner samples. Leave it off for the ordinary evaluation reset.

    The isaac_valid info entry is the instantaneous Isaac Lab v3.0.0 PegInsert
    criterion. The isaac_success entry scores it at timeout and success keeps the
    original eight-tick strict criterion. The isaac_reward entry excludes the
    optional tip alignment term. Friction factors cycle by world index.
    """

    study_control: str | None = None
    stratified = False
    coordinated = False
    timed = False
    clearance = False
    curriculum_steps = 0

    def __init__(
        self,
        num_envs: int,
        seed: int = 11,
        device: str = "cuda:0",
        friction_scales: tuple[float, ...] = (1.0,),
        *,
        precision_mode: str = "fp32_refined",
        align_tip: bool = True,
        refinement: bool = False,
        clearance: bool = False,
        curriculum_steps: int = 0,
        timed: bool = False,
        coordinated: bool = False,
        study_control: str | None = None,
        stratified: bool = False,
    ) -> None:
        if study_control is not None and (
            study_control not in ("c0", "c1") or not coordinated
        ):
            raise ValueError("Pin control study requires c0 or c1 and coordinated=True")
        if stratified and study_control is None:
            raise ValueError("Stratified pin resets require the control study")
        self.study_control = study_control
        self.stratified = stratified
        if coordinated and not timed:
            raise ValueError("Coordinated insertion requires timed=True")
        self.coordinated = coordinated
        if timed and not (clearance and refinement and align_tip):
            raise ValueError(
                "Timed insertion requires refinement, clearance and tip alignment"
            )
        self.timed = timed
        if curriculum_steps < 0 or (curriculum_steps and not clearance):
            raise ValueError(
                "Pin curriculum requires clearance and a nonnegative budget"
            )
        super().__init__(
            num_envs,
            seed=seed,
            device=device,
            precision_mode=precision_mode,
            variant="r13",
            friction_scales=friction_scales,
        )
        self.align_tip = align_tip
        self.refinement = refinement
        self.clearance = self.record_pin_geoms = clearance
        self.curriculum_steps = curriculum_steps
        if clearance:
            if not hasattr(self.adjoint, "record_contact_geoms"):
                raise RuntimeError("Pin clearance requires packed contact geometry IDs")
            self.adjoint.record_contact_geoms = True
            # Newton may add a path prefix and numeric suffix to each name.
            names = [
                self.mj_model.geom(i).name.split("/")[-1]
                for i in range(self.mj_model.ngeom)
            ]
            expected = [
                "table",
                *(f"wall{i}" for i in range(32)),
                "palm",
                "left_finger_pad",
                "right_finger_pad",
                "pin",
            ]
            if len(names) != len(expected) or not all(
                n == e or n.startswith(e + "_") for n, e in zip(names, expected)
            ):
                raise ValueError("Unexpected pin collision geometry ordering")
        intervals = 269 if refinement and not clearance else 266
        self.knots = self.initial.new_tensor(_upright_knots(intervals))
        self.filtered = torch.zeros_like(self._prev_action)
        self.origin = self.filtered[:, :2].clone()
        if timed:
            self._pad_half = self.initial.new_tensor(self.mj_model.geom_size[34:36])
            self._grip_origin = self._prev_action[:, :3].clone()

    def _grip_geometry(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return pin in the moving grip frame and lowest pad heights in mm."""
        pos, rot = self.fk.forward(state[:, : self.nq])
        left, right = self.fk.geom_bodyid[34:36]
        body_pos = torch.stack((pos[:, left], pos[:, right]), dim=1)
        body_rot = torch.stack((rot[:, left], rot[:, right]), dim=1)
        centers = body_pos + (body_rot @ self.fk.geom_pos[34:36, :, None]).squeeze(-1)
        box_rot = body_rot @ self.fk.geom_mat[34:36]
        extent = (box_rot[:, :, 2].abs() * self._pad_half).sum(-1)
        gap = centers[:, :, 2] - extent - self.target[2]
        # Local pad Z points down. Report the shaft relative to the midpoint
        # in a frame whose axes coincide with world XYZ at nominal reset.
        rel = state[:, 9:12] - centers.mean(1)
        local = (rel[:, None, :] @ box_rot[:, 0]).squeeze(1)
        return 1000 * torch.cat((local[:, :1], -local[:, 1:]), 1), 1000 * gap

    def _start_feed_mm(self) -> float:
        # The bottom starts 2 mm above the mouth. Start 40 um into the
        # 200 um chamfer so initial grip settling clears the straight walls.
        if self.interactions >= self.curriculum_steps:
            return 0.0
        return 2.04 * (1 - self.interactions / self.curriculum_steps)

    def _sample_initial_state(self, count, generator=None):
        if self.stratified:
            # In a 512-world batch the 4 interleaved friction groups each
            # cover one 8x8 jittered grid and four 4x4 outer quadrants.
            # Shift the grid on reset so worlds do not own a permanent cell.
            rng = generator or self._reset_rng
            shift = torch.randint(128, (1,), device=self.device, generator=rng)
            row = torch.arange(count, device=self.device) // len(self.friction_scales)
            cell = (37 * row + shift) % 128
            xy = torch.stack((cell % 8, (cell // 8) % 8), 1)
            jitter = torch.rand(count, 2, device=self.device, generator=rng)
            unit = (xy + jitter) * 0.25 - 1
            corner = 0.5 * (unit + torch.where(xy < 4, -1.0, 1.0))
            offset = torch.where((cell < 64)[:, None], unit, corner)
            state = self.initial.repeat(count, 1)
            state[:, 9] += offset[:, 0] * 0.0003
            y = offset[:, 1] * 0.0002
            state[:, 10] += y
            state[:, :7] += y[:, None] * self.lateral[1]
        else:
            state = super()._sample_initial_state(count, generator)
        feed = self._start_feed_mm()
        if not feed:
            return state
        # Reuse both random draws. Keep radial spread below 28 um inside the
        # 57 um clearance and widen only after the bottom exits the mouth.
        spread = 0.075 + 0.925 * max(0.0, 1 - feed / 2)
        state[:, 9:11] = torch.lerp(self.target[:2], state[:, 9:11], spread)
        state[:, 11] -= 0.001 * feed
        u = 10 * feed
        k = int(u)
        ref = torch.lerp(self.knots[k], self.knots[k + 1], u - k)
        state[:, :7] = ref + state[:, 10:11] * self.lateral[1]
        return state

    def _reset_task_buffers(self, reset_mask):
        super()._reset_task_buffers(reset_mask)
        feed = self._start_feed_mm()
        if feed:
            if reset_mask is None:
                self.feed = torch.full_like(self.feed, feed)
            else:
                self.feed = torch.where(reset_mask, feed, self.feed)
        if self.timed:
            baseline, _ = self._grip_geometry(self._phys_state.detach())
            self._grip_origin = (
                baseline
                if reset_mask is None
                else torch.where(reset_mask[:, None], baseline, self._grip_origin)
            )
        # In the paired precision reset the hand follows only the Y offset.
        y = self._phys_state[:, 10].detach()
        origin = torch.stack((torch.zeros_like(y), y), dim=1)
        if reset_mask is None:
            self.origin = origin
            self.filtered = torch.zeros_like(self.filtered)
        else:
            self.origin = torch.where(reset_mask[:, None], origin, self.origin)
            self.filtered = torch.where(reset_mask[:, None], 0.0, self.filtered)

    def _extra_checkpoint_tensors(self):
        extra = (*super()._extra_checkpoint_tensors(), self.origin, self.filtered)
        return (*extra, self._grip_origin) if self.timed else extra

    def _restore_extra_checkpoint_tensors(self, extra):
        if self.timed:
            self._grip_origin = extra[-1].detach()
            extra = extra[:-1]
        super()._restore_extra_checkpoint_tensors(extra[:-2])
        self.origin, self.filtered = extra[-2:]

    def detach_state(self) -> torch.Tensor:
        """Detach the action filter as well as the axial command accumulator."""
        self.filtered = self.filtered.detach()
        return super().detach_state()

    def _cmd(self, a):
        travel_mm = (self.knots.shape[0] - 1) / 10
        return (self.feed + 0.25 * self.filtered[:, 2]).clamp(0, travel_mm)

    def _action_to_ctrl(self, action):
        filtered = torch.lerp(self.filtered, action.clamp(-1, 1), 0.2)
        if self.coordinated and self.study_control != "c0":
            # Preserve entry response. At 5 mm of commanded feed the
            # lateral filter gain is 0.04, with yaw and feed unchanged.
            t = ((self.feed - 1.5) / 3.5).clamp(0, 1)
            blend = 0.8 * t.square() * (3 - 2 * t)
            xy = torch.lerp(filtered[:, :2], self.filtered[:, :2], blend[:, None])
            filtered = torch.cat((xy, filtered[:, 2:]), 1)
            lateral = 0.001 * _lateral_mm(filtered)
        else:
            lateral = 0.0006 * filtered[:, :2]
        self.filtered = filtered
        u = self._cmd(action) * 10
        k = u.long().clamp(0, self.knots.shape[0] - 2)
        ref = torch.lerp(self.knots[k], self.knots[k + 1], (u - k)[:, None])
        q = ref + (self.origin + lateral) @ self.lateral
        wrist = q[:, 6:7] - 0.097 * self.filtered[:, 3:4]
        # Closed position targets only. Contact transmits the entire motion.
        ctrl = torch.cat((q[:, :6], wrist, torch.zeros_like(self.origin)), 1)
        return ctrl.clamp(self.ranges[:, 0], self.ranges[:, 1])

    def _obs(self, x, feed, t, prev):
        fields = (super()._obs(x, feed, t, prev), self.filtered, self.origin * 1000)
        if self.timed:
            relative, gap = self._grip_geometry(x)
            fields += (relative - self._grip_origin, gap)
        return torch.cat(fields, 1)

    def _load_metrics(self, samples: torch.Tensor) -> dict[str, torch.Tensor]:
        if not self.clearance:
            return {}
        dist, _, force, a, b = samples.unbind(-1)
        low, high = torch.minimum(a, b), torch.maximum(a, b)
        wall = (low >= 1) & (low <= 32)
        pad = wall & ((high == 34) | (high == 35))
        overlap = pad & (dist < 0)
        # The last substep must have both pad-to-pin reactions at once.
        grip = torch.stack(
            [
                torch.where((low[-1] == i) & (high[-1] == 36), force[-1], 0.0).sum(-1)
                for i in (34, 35)
            ],
            1,
        )
        hits = overlap.any(-1).T
        metrics = dict(
            pad_wall=hits.any(1),
            pad_wall_substeps=hits,
            pad_wall_loaded=(overlap & (force > 0.01)).any((0, 2)),
            pad_wall_um=torch.where(overlap, -dist, 0.0).amax((0, 2)) * 1e6,
            pad_wall_n=torch.where(pad, force, 0.0).sum(-1).amax(0),
            pin_wall_um=torch.where(wall & (high == 36), -dist, 0.0)
            .clamp_min(0)
            .amax((0, 2))
            * 1e6,
            pad_grip=(grip > 0.01).all(1),
            pad_grip_n=grip,
        )

        if self.study_control is not None:
            metrics["pin_wall_n"] = _pin_wall_load(force, samples[..., 3:5]).amax(0)
        return metrics

    def _control_reward(self, x, st, a, prev, contacts):
        valid, reward = _factory_score(st, self.target)
        self._isaac_valid = valid
        self._isaac_reward = reward.detach()
        if self.study_control is not None:
            # Read forces before the terminal state and contacts are reset.
            # The peak over all substeps is a separate diagnostic.
            wall = _pin_wall_load(contacts[:, :, 16], self.adjoint.last_contact_geoms)
            reward = reward - 0.06 * wall / (4.0 + wall)
        if self.align_tip:
            # Resolve the 57 um clearance plus the 200 um lead-in. Factory's
            # keypoint distance alone is dominated by Z before the peg enters.
            radial = _pin_tip_mm(st, self.target).square().sum(1)
            reward = reward + 0.03 / (1 + radial / 0.257**2)
            if self.clearance:
                # Measured bottom relative to the mouth, including shaft tilt.
                # Reward actual insertion through the lead-in, not command travel
                # or force against the fixture. Saturate once engaged.
                depth = (0.05 - st[:, 11]) * 1000 - 50 * st[:, 13:15].square().sum(1)
                center = ((st[:, 9:11] - self.target[:2]) * 1000).square().sum(1)
                alignment = 1 / (1 + radial / 0.257**2 + center / 0.6**2)
                reward = reward + 0.55 * torch.sigmoid((depth + 0.5) / 1.5) * alignment
                if self.timed:
                    # Separate a wide pre-contact approach signal from the
                    # smooth margin for the original strict 24 mm threshold.
                    reward = reward + 0.35 * torch.sigmoid((depth + 1.5) / 0.6)
                    reward = reward + 0.45 * torch.sigmoid((depth - 24.08) / 0.12)
        return reward

    def step(self, action: torch.Tensor) -> tuple:
        """Report both pre-reset verdicts and the unshaped Factory score."""
        previous = self.filtered
        if self.study_control is not None:
            before, _ = self._grip_geometry(self._phys_state)
            previous_z = before[:, 2] - self._grip_origin[:, 2]
        obs, reward, term, tr, info = super().step(action)
        if self.timed:
            # Use pre-reset fields even on a timeout. Packed contact diagnostics
            # are detached; the FK margin and slip keep their physical gradients.
            final = info["terminal_observation"]
            slip, gap = final[:, -5:-2], final[:, -2:]
            if self.coordinated and self.study_control != "c0":
                slew = _lateral_mm(final[:, 46:48]) - _lateral_mm(previous)
            else:
                slew = 0.6 * (final[:, 46:48] - previous[:, :2])
            cost = _grip_cost(
                slip,
                gap,
                info["height"] * 1000,
                slew,
                info["pad_wall"],
                info["pad_wall_n"],
            )
            if self.coordinated:
                # Use the pre-reset state, including at the timeout boundary.
                tip = _pin_tip_mm(final, self.target)
                center = (final[:, 9:11] - self.target[:2]) * 1000
                depth = info["height"] * 1000 - 50 * final[:, 13:15].square().sum(1)
                extra = _coordination_cost(slip, center, tip, depth)
                info["coordination_cost"] = extra.detach()
                cost = cost + extra
                if self.study_control is not None:
                    advance = _pin_feed_reward(
                        depth, slip[:, 2], previous_z, center - tip
                    )
                    info["feed_reward"] = advance.detach()
                    reward = reward + advance
            reward = reward - cost
            info.update(
                grip_slip_mm=slip.detach(),
                pad_clearance_mm=gap.detach(),
                grip_cost=cost.detach(),
            )
        info.update(
            isaac_valid=self._isaac_valid,
            isaac_success=self._isaac_valid & tr,
            isaac_reward=self._isaac_reward,
        )
        return obs, reward, term, tr, info
