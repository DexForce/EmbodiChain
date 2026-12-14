# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------
"""Execute RP1 pickup, walking, and receptacle release through real jaw contact."""

from __future__ import annotations


import numpy as np
from scipy.spatial.transform import Rotation

from ._task import JawTask
from ._scene_inputs import CONTROL_DT, smooth
from ._gait import segment, yaw_of
from embodichain.extensions.models.policy.partymimic import sparse5_window


class Carry:
    def __init__(self, task: JawTask):
        self.task = t = task
        d = t.data
        pos, R = t.last_pose
        link = t.ids[1]
        torso = Rotation.from_matrix(d.xmat[link].reshape(3, 3))
        anchor = d.xpos[link]
        self.local = torso.inv().apply(pos - anchor)
        self.local_R = torso.inv().as_matrix() @ R
        self.offset = torso.inv().apply(d.xpos[t.object] - d.xpos[t.mount])
        self.slip = np.zeros(3)
        self.failed = None
        self.empty = 0
        self.lost_count = 0
        self.double_contacts = 0
        self.carried_steps = 0
        self.release_count = 0
        self.ended_inside = False

    def keypoints(self):
        d = self.task.data
        idx = self.task.ids
        return np.c_[d.xpos[idx], d.xquat[idx][:, [1, 2, 3, 0]]]

    def result(self, label, step0):
        t = self.task
        d = t.data
        items = t.stats[step0:]
        t.log.append(
            dict(
                phase=label,
                steps=len(items),
                body_xyz=d.qpos[:3].tolist(),
                heading_deg=yaw_of(d.xmat[t.ids[0]]) * 180 / np.pi,
                payload_xyz=d.xpos[t.object].tolist(),
                mean_pad_forces_n=(
                    np.mean([x[2] for x in items], axis=0).tolist() if items else None
                ),
            )
        )

    def walk(self, label, refer, offset=None):
        t = self.task
        d = t.data
        start = len(t.trace)
        t.phases.append([start, label])
        if offset is not None:
            for i, sample in enumerate(refer):
                torso = Rotation.from_quat(sample[1, 3:])
                point = sample[1, :3] + torso.apply(self.local + offset[i])
                t.reference_wrist(sample, point, torso.as_matrix() @ self.local_R)
        if label == "retreat":
            t.policy.reset(t.actor_state(), sparse5_window(refer, 0))
        for i in range(len(refer)):
            torso = Rotation.from_matrix(d.xmat[t.ids[1]].reshape(3, 3))
            slip = torso.inv().apply(d.xpos[t.object] - d.xpos[t.mount]) - self.offset
            self.slip = 0.91 * self.slip + 0.09 * np.clip(slip, -0.023, 0.023)
            shift = offset[i] if offset is not None else 0.0
            point = (
                d.xpos[t.ids[1]]
                + torso.apply(self.local + shift + 0.65 * self.slip)
                + 0.014 * np.clip(d.qvel[:3], -0.55, 0.55)
            )
            upright, _ = t.tick(
                refer, i, point, torso.as_matrix() @ self.local_R, 0.0, label
            )
            _, _, force, support, *_ = t.stats[-1]
            self.double_contacts += int(min(force) > 0.18)
            self.carried_steps += 1
            self.empty = self.empty + 1 if max(force) < 0.15 or support else 0
            if not upright:
                self.failed = f"{label}: base lost upright support"
                break
            if self.empty > 9:
                self.failed = f"{label}: contact grasp lost"
                break
        self.result(label, start)

    def step_to(self, label, xy, yaw, spacing, period):
        if self.failed:
            return
        initial = self.keypoints()
        if getattr(self, "balanced_gait", False):
            refs = self.foot_plan(initial, np.asarray(xy), yaw, spacing, period)
        else:
            refs = segment(initial, np.asarray(xy), yaw, stride=spacing, period=period)
        self.walk(label, refs)

    def foot_plan(self, initial, target, angle, stride, period):
        """Replant each foot in a neutral stance instead of accumulating its local drift."""
        t = self.task
        start = initial[0, :3].astype(float)
        yaw = yaw_of(Rotation.from_quat(initial[0, 3:]).as_matrix())
        turn = float(np.arctan2(np.sin(angle - yaw), np.cos(angle - yaw)))
        move = target - start[:2]
        frames = max(
            1, int(np.ceil(max(np.linalg.norm(move) / stride, abs(turn) / 0.19)))
        )
        count = frames + 2
        ts = (
            np.arange(int(np.ceil((0.68 + count * period) / CONTROL_DT)) + 1)
            * CONTROL_DT
        )
        active = np.clip((ts - 0.33) / period, 0, count)
        progress = np.clip((active - 0.50) / frames, 0.0, 1.0)
        shots = Rotation.from_euler("z", (yaw + turn * progress)[:, None])
        pivot = Rotation.from_euler("z", yaw)
        before = pivot.inv().apply(initial[:, :3] - start)
        before_rot = pivot.inv() * Rotation.from_quat(initial[:, 3:])
        stock = t.ref.poses[0]
        stock_heading = Rotation.from_euler(
            "z", yaw_of(Rotation.from_quat(stock[0, 3:]).as_matrix())
        )
        neutral = stock_heading.inv().apply(stock[4:6, :3] - stock[0, :3])
        neutral_R = stock_heading.inv() * Rotation.from_quat(stock[4:6, 3:])
        envelope = smooth(np.clip(ts / 0.33, 0.0, 1.0)) * (
            1 - smooth(np.clip(active - count + 1, 0.0, 1.0))
        )
        entry = 0 if pivot.inv().apply(np.r_[move, 0.0])[1] >= -0.035 else 1
        sway = (
            (-1 if entry == 0 else 1)
            * 0.043
            * np.sin(np.pi * (active + 0.15))
            * envelope
        )
        root = start + np.c_[progress[:, None] * move, np.zeros(len(ts))]
        root += shots.apply(np.c_[np.zeros(len(ts)), sway, -0.023 * envelope])
        traj = np.repeat(initial[None], len(ts), axis=0)
        for i in range(4):
            traj[:, i, :3] = root + shots.apply(
                np.repeat(before[i : i + 1], len(ts), axis=0)
            )
            traj[:, i, 3:] = (shots * before_rot[i]).as_quat()
        foot_last = initial[4:6, :3].copy()
        foot_rotation = Rotation.from_quat(initial[4:6, 3:])
        foot_rotation = [foot_rotation[0], foot_rotation[1]]
        rotations = [
            np.repeat(r.as_quat()[None], len(ts), axis=0) for r in foot_rotation
        ]
        for step in range(count):
            side = (entry + step) % 2
            arrive = min((step + 0.78) / frames, 1.0)
            heading = Rotation.from_euler("z", yaw + turn * arrive)
            plant = start + np.r_[arrive * move, 0.0] + heading.apply(neutral[side])
            plant[2] = 0.0448
            a = np.clip((ts - 0.33 - step * period) / (period - 0.075), 0.0, 1.0)
            s = smooth(a)
            traj[:, 4 + side, :3] += s[:, None] * (plant - foot_last[side])
            traj[:, 4 + side, 2] += 0.065 * np.sin(np.pi * a) ** 2
            foot_last[side] = plant
            next_R = heading * neutral_R[side]
            delta = (next_R * foot_rotation[side].inv()).as_rotvec()
            rot = (
                Rotation.from_rotvec(s[:, None] * delta) * foot_rotation[side]
            ).as_quat()
            moving = a > 0
            rotations[side][moving] = rot[moving]
            foot_rotation[side] = next_R
        traj[:, 4, 3:] = rotations[0]
        traj[:, 5, 3:] = rotations[1]
        return traj.astype(np.float32)

    def tuck(self, distance):
        n = 113
        seq = np.repeat(self.keypoints()[None], n, axis=0).astype(np.float32)
        amount = smooth(np.minimum(1.0, np.arange(1, n + 1) / 84.0))
        offset = amount[:, None] * np.array([-distance, 0.0, -0.015])
        self.walk("tuck", seq, offset)
        self.local += offset[-1]

    def crouch(self, depth, lean, torso_turn):
        n = 112
        keys = self.keypoints()
        ref = np.repeat(keys[None], n, axis=0)
        angle = yaw_of(self.task.data.xmat[self.task.ids[0]])
        body_side = Rotation.from_euler("z", angle).apply([0.0, 1.0, 0.0])
        progress = smooth(np.minimum(1.0, np.arange(1, n + 1) / 88.0))
        if lean or torso_turn:
            pelvis = Rotation.from_rotvec((lean * progress)[:, None] * body_side)
            trunk = Rotation.from_euler("z", (torso_turn * progress)[:, None]) * pelvis
            root = keys[0, :3]
            for i in range(4):
                rot = pelvis if i == 0 else trunk
                ref[:, i, :3] = root + rot.apply(
                    np.repeat((keys[i, :3] - root)[None], n, axis=0)
                )
                ref[:, i, 3:] = (rot * Rotation.from_quat(keys[i, 3:])).as_quat()
        ref[:, :4, 2] -= depth * progress[:, None]
        self.walk("crouch", ref.astype(np.float32))

    def dock(self, stride, period, dock_x, lateral, style):
        t, d = self.task, self.task.data
        destination = d.xpos[t.bin, :2].copy()
        if style == "arc":
            self.step_to("carry", (0.63, 0.46), -np.pi / 2, stride, period)
            self.step_to("approach", (-0.03, -0.40), -np.pi / 2, stride, period)
            self.step_to(
                "face_table", (dock_x, destination[1] + 0.26), np.pi, 0.149, 0.60
            )
        elif style == "diagonal":
            self.step_to("carry", (0.62, 0.52), -np.pi / 2, stride, period)
            self.step_to("approach", (0.29, -0.09), -2.03, 0.23, 0.54)
            self.step_to("face_table", (0.25, destination[1] + 0.15), -2.82, 0.18, 0.54)
        else:
            self.dock_lane(stride, period, destination)
        if self.failed:
            return
        for _ in range(5):
            if self.failed:
                return
            start = d.qpos[:2].copy()
            hand_y = d.xpos[t.object, 1] - start[1]
            desired = np.array([dock_x, destination[1] + lateral - hand_y])
            delta = desired - start
            if abs(delta[0]) < 0.055 and abs(delta[1]) < 0.12:
                break
            xy = start + np.clip(1.45 * delta, -0.56, 0.38)
            xy[0] = max(0.155, xy[0])
            angle = np.pi
            if style == "diagonal" and delta[0] < -0.14:
                angle = np.arctan2(delta[1], delta[0])
            self.step_to("dock", xy, angle, 0.212, 0.55)
        if not self.failed:
            self.walk(
                "settle",
                np.repeat(self.keypoints()[None], 38, axis=0).astype(np.float32),
            )

    def dock_lane(self, stride, period, destination):
        d = self.task.data
        # Keep the feet in the open lane and turn before entering the table's reach.
        for _ in range(3):
            if self.failed:
                return
            x, y = d.qpos[:2]
            delta = destination[1] - y
            if abs(delta) < 0.14:
                break
            xy = (np.clip(x, 0.53, 0.79), np.clip(y + 1.45 * delta, -1.05, 0.75))
            self.step_to("carry", xy, -np.pi / 2, stride, period)
        self.step_to("face_table", d.qpos[:2].copy(), np.pi, 0.152, 0.64)

    def place(self, clearance: float, carton_insert: bool):
        t = self.task
        d = t.data
        o0 = d.xpos[t.object].copy()
        ro0 = d.xmat[t.object].reshape(3, 3).copy()
        p0 = d.xpos[t.mount].copy()
        r0 = d.xmat[t.mount].reshape(3, 3).copy()
        centered_drop = t.case in ("mug-wire-basket", "peaches-wood-tray")
        if centered_drop:
            p0, r0 = (x.copy() for x in t.last_pose)
        rb = d.xmat[t.bin].reshape(3, 3)
        destination = d.xpos[t.bin].copy()
        rim = (t.parts[t.bin] @ rb.T + destination)[:, 2].max()
        cavity = np.asarray(t.layout["custom_objects"]["container"]["inner_half_xy_m"])
        outward = rb[:2, :2].T @ (d.qpos[:2] - destination[:2])
        outward /= max(np.linalg.norm(outward), 1.0e-6)
        hands = []
        yaw0 = yaw_of(ro0)
        upright = Rotation.from_euler("z", yaw0).as_matrix()
        # Try level release first, with an orientation-preserving option for the round apple.
        candidates = [(0.0, upright)]
        if t.case == "apple-bowl":
            candidates.insert(0, (0.0, ro0))
        if carton_insert:
            candidates = [
                (
                    abs(a) * 0.08,
                    Rotation.from_euler("z", yaw0 + np.deg2rad(a)).as_matrix(),
                )
                for a in (
                    0.0,
                    -35.0,
                    35.0,
                    -60.0,
                    60.0,
                    -90.0,
                    90.0,
                    -135.0,
                    135.0,
                    180.0,
                )
            ]
        else:
            candidates.extend(
                (
                    abs(a),
                    Rotation.from_rotvec(r0[:, 1] * np.deg2rad(a)).as_matrix()
                    @ upright,
                )
                for a in (14.0, -14.0, 30.0, -30.0)
            )
            if t.case == "apple-bowl":
                candidates.extend(
                    (
                        abs(a) * 0.18,
                        Rotation.from_euler("z", np.deg2rad(a)).as_matrix() @ ro0,
                    )
                    for a in (-45.0, 45.0, -90.0, 90.0)
                )
        q0 = d.qpos.copy()
        for angle, ro in candidates:
            shift = ro @ ro0.T
            points = t.parts[t.object] @ ro.T
            bottom = -points[:, 2].min()
            footprint = (points @ rb)[:, :2]
            margin = np.maximum(0.0, cavity - np.abs(footprint).max(axis=0) - 0.012)
            near = np.clip(0.075 * outward, -margin, margin)
            for bias_xy in ((np.zeros(2),) if centered_drop else (np.zeros(2), near)):
                for raise_by in (
                    (0.0, 0.026, 0.050) if carton_insert else (0.0, 0.026, 0.054, 0.086)
                ):
                    goal = destination.copy()
                    goal[:2] += rb[:2, :2] @ bias_xy
                    level = (
                        destination[2]
                        + t.layout["custom_objects"]["container"]["release_floor_m"]
                        if carton_insert
                        else rim
                    )
                    goal[2] = level + bottom + clearance + raise_by
                    nominal = goal + shift @ (p0 - o0)
                    rot = shift @ r0
                    q, error, angular = t.ik(
                        q0, nominal, rot, budget=95 if centered_drop else 79
                    )
                    score = (
                        error
                        + 0.08 * angular
                        + 0.00015 * angle
                        + 0.045 * raise_by
                        + 0.095 * np.linalg.norm(bias_xy)
                    )
                    hands.append(
                        (score, error, angular, q, nominal, rot, goal, raise_by)
                    )
                    if error < 0.007 and angular < 0.075:
                        break
        _, residual, angular, q1, p1, r1, goal, extra = min(
            hands, key=lambda item: item[0]
        )
        if residual > 0.065:
            self.failed = f"place: wrist goal outside measured reach ({residual:.3f} m)"
            self.result("place_unreachable", len(t.trace))
            return
        start = len(t.trace)
        t.phases.append([start, "lower"])
        lower_n = 80
        hold_n = 42 if centered_drop else 57
        open_n = 24
        retract_n = 43
        wait_n = 65 if centered_drop else 89
        n = lower_n + hold_n + open_n + retract_n + wait_n
        right = Rotation.from_matrix(r1 @ r0.T).as_rotvec()
        base = self.keypoints()
        seq = np.repeat(base[None], n, axis=0).astype(np.float32)
        wrist_positions = []
        wrist_rotations = []
        for i in range(n):
            s = smooth(min(1.0, (i + 1) / lower_n))
            r = Rotation.from_rotvec(s * right).as_matrix() @ r0
            p = (1.0 - s) * p0 + s * p1
            retract = smooth(
                np.clip((i - lower_n - hold_n - open_n) / retract_n, 0.0, 1.0)
            )
            p += retract * (-r1[:, 0] * 0.10 + [0.0, 0.0, 0.056])
            wrist_positions.append(p)
            wrist_rotations.append(r)
            t.reference_wrist(seq[i], p, r)
        bias = np.zeros(3)
        orientation_bias = Rotation.identity()
        active = 0
        for i, (p, R) in enumerate(zip(wrist_positions, wrist_rotations, strict=True)):
            p = p.copy()
            if i == lower_n:
                t.phases.append([len(t.trace), "align"])
            if lower_n <= i < lower_n + hold_n:
                error = goal - d.xpos[t.object]
                if not carton_insert:
                    error[2] = 0.0
                bias = np.clip(
                    bias + 0.049 * np.clip(error, -0.055, 0.055), -0.046, 0.046
                )
                if carton_insert:
                    measured = d.xmat[t.object].reshape(3, 3)
                    # The carton only needs to be vertical. Its yaw is free in the basket.
                    level = np.cross(measured[:, 2], [0.0, 0.0, 1.0])
                    correction = (
                        Rotation.from_rotvec(0.095 * level) * orientation_bias
                    ).as_rotvec()
                    orientation_bias = Rotation.from_rotvec(
                        np.clip(correction, -0.18, 0.18)
                    )
            p += bias
            opening = smooth(np.clip((i - lower_n - hold_n + 1) / open_n, 0.0, 1.0))
            if i == lower_n + hold_n:
                current = d.xpos[t.object]
                vertical = d.xmat[t.object].reshape(3, 3)[2, 2]
                if (
                    np.linalg.norm(current[:2] - goal[:2]) > 0.070
                    or (not carton_insert and current[2] < rim)
                    or (
                        carton_insert
                        and (vertical < 0.952 or current[2] > goal[2] + 0.060)
                    )
                ):
                    self.failed = f"place: payload outside release window ({np.round(current,3).tolist()})"
                    break
                t.phases.append([len(t.trace), "release"])
            label = "lower" if i < lower_n else "align" if opening == 0 else "release"
            live, _ = t.tick(
                seq, i, p, orientation_bias.as_matrix() @ R, opening * 0.0605, label
            )
            _, _, forces, _, in_bin, box_supported = t.stats[-1]
            settled = in_bin and box_supported and max(forces) < 0.13
            active = active + 1 if settled else 0
            if not live:
                self.failed = "place: base left upright envelope"
                break
        points = t.parts[t.object] @ d.xmat[t.object].reshape(3, 3).T + d.xpos[t.object]
        local = (points - d.xpos[t.bin]) @ d.xmat[t.bin].reshape(3, 3)
        cfg = t.layout["custom_objects"]["container"]
        self.ended_inside = bool(
            np.all(np.abs(local[:, :2]) <= np.asarray(cfg["inner_half_xy_m"]) + 0.004)
            and local[:, 2].min() < cfg["rim_height_m"] - 0.003
        )
        self.release_count = active
        self.result("place", start)
        obj_R = d.xmat[t.object].reshape(3, 3)
        t.log[-1].update(
            stable_into_receptacle_s=active * CONTROL_DT,
            inside=self.ended_inside,
            endpoint_ik_residual_m=residual,
            endpoint_angular_residual_rad=angular,
            extra_drop_m=extra,
            asset_tilt_deg=float(
                np.degrees(np.arccos(np.clip(obj_R[2, 2], -1.0, 1.0)))
            ),
        )
        if not self.failed and not self.success:
            self.failed = "place: terminal object support not verified"

    @property
    def success(self):
        return self.ended_inside and self.release_count >= 45 and not self.failed


def run(task, options):
    result = task.pick()
    if not result["pick_success"]:
        task.save(
            options.out,
            dict(
                pick=result,
                success=False,
                complete_task=False,
                failure="pick did not qualify",
            ),
        )
        return False
    carry = Carry(task)
    task.set_carry_solver()
    if options.tuck:
        carry.tuck(options.tuck)
    coords = [("retreat", (0.68, 1.68), np.pi / 2), ("turn", (0.83, 1.19), -np.pi / 2)]
    for label, xy, yaw in coords:
        carry.step_to(label, xy, yaw, options.stride, options.period)
    carry.balanced_gait = options.balanced_gait
    if not carry.failed:
        carry.dock(
            options.stride,
            options.period,
            options.dock_x,
            options.dock_y,
            options.style,
        )
    if not carry.failed and options.crouch > 0.0:
        carry.crouch(options.crouch, options.lean, options.torso_turn)
    if not carry.failed:
        carry.place(options.clearance, options.carton_insert)
    task.save(
        options.out,
        dict(
            pick=result,
            success=carry.success,
            complete_task=carry.success,
            failure=carry.failed,
            carry_steps=carry.carried_steps,
            both_pad_fraction=carry.double_contacts / max(carry.carried_steps, 1),
            final_support_s=carry.release_count * CONTROL_DT,
            stages=task.log,
            trajectory_cfg=dict(
                stride=options.stride,
                period=options.period,
                dock_x=options.dock_x,
                dock_y=options.dock_y,
                crouch=options.crouch,
                clearance=options.clearance,
                style=options.style,
                tuck=options.tuck,
                balanced_gait=options.balanced_gait,
                lean=options.lean,
                torso_turn=options.torso_turn,
                carton_insert=options.carton_insert,
            ),
        ),
    )
    return carry.success
