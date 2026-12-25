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

"""Isaac Lab v3.0.0 Franka rigid side of the cable proxy coupler."""

from __future__ import annotations

import torch

__all__ = [
    "JOINT_LOWER",
    "JOINT_UPPER",
    "NativeCableArm",
    "NativeCableArmFK",
    "native_cable_arm_xml",
]

JOINT_LOWER = (-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973, 0.0, 0.0)
JOINT_UPPER = (2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973, 0.04, 0.04)

# Isaac Lab v3.0.0, franka_soft_env_cfg.FrankaSoftBaseSceneCfg.__post_init__.
# Position force is limited before damping. The joint limits the sum.
_POSITION_FORCE = (100, 100, 100, 100, 12, 12, 12, 200)
_ARMATURE = (0.6057, 0.6057, 0.4625, 0.4625, 0.2055, 0.2055, 0.2055, 0.1, 0.1)
_EFFORT = (87, 87, 87, 87, 12, 12, 12, 500, 1)
# Reference MJWarp limit impedance after importing the Franka USD.
_LIMIT_SOLREF = (
    (0.00049462804, 1.00541568),
    (0.00151432247, 0.57461351),
    (0.00037049552, 1.16169882),
    (0.00048047258, 1.02011871),
    (0.00016778786, 1.72625422),
    (0.00017939163, 1.66949034),
    (0.00014792460, 1.83850491),
    (0.00459901895, 0.32972538),
    (0.00459901942, 0.32972538),
)
_KP = (600, 600, 600, 600, 250, 150, 50, 1000)
_KD = (50, 50, 50, 50, 30, 25, 15, 100)


def native_cable_arm_xml(dt: float = 1.0 / 480) -> str:
    """Return the rigid subscene of Isaac-Lift-Cable-Franka.

    Physics numbers from Isaac/6.2/Isaac/IsaacLab/Robots/FrankaEmika/
    franka_panda.usda, variants Physics=mujoco, Colliders=primitives.
    Body transforms use the authored local joint frames. Box dimensions
    are half extents. Capsule half lengths exclude the end hemispheres.

    The rigid scene has no self collision. Only the hand capsule and the two
    active pad boxes are exposed to the cable solver, which returns wrenches.
    """
    joints, drives = [], []
    for i, inertia in enumerate(_ARMATURE):
        name = f"panda_joint{i+1}" if i < 7 else f"panda_finger_joint{i-6}"
        joint = 'type="hinge" axis="0 0 1"' if i < 7 else 'type="slide" axis="0 1 0"'
        joints.append(
            f'<joint name="{name}" {joint} armature="{inertia}" '
            f'limited="true" range="{JOINT_LOWER[i]} {JOINT_UPPER[i]}" '
            f'solreflimit="{_LIMIT_SOLREF[i][0]} {_LIMIT_SOLREF[i][1]}" '
            f'actuatorfrcrange="{-_EFFORT[i]} {_EFFORT[i]}"/>'
        )
        if i < len(_KP):
            drives.append(
                f'<position joint="{name}" kp="{_KP[i]}" kv="{_KD[i]}" ctrllimited="true" ctrlrange="{JOINT_LOWER[i]} {JOINT_UPPER[i]}"/>'
            )
    return f"""<mujoco model="franka_panda">
  <compiler angle="radian" inertiafromgeom="false" fusestatic="false"/>
  <option gravity="0 0 -9.81" timestep="{dt}" integrator="implicitfast" solver="Newton"
          cone="elliptic" iterations="100" ls_iterations="50" tolerance="1e-6"/>
  <default>
    <geom contype="1" conaffinity="0" friction="1 .005 .0001"/>
  </default>
  <worldbody>
    <body name="panda_link0" pos="0 0 0" quat="1 0 0 0">
      <inertial pos="-0.041018002 -0.00014 0.049973998" mass="0.62976903"
                quat="0.0063047423 0.75124454 0.0074177445 0.65995216" diaginertia="0.0043046502 0.0038798391 0.0031305107"/>
      <geom name="link0_capsule" type="capsule" pos="-0.075 0 0.06"
            quat="0.70710678 0 0.70710678 0" size="0.06 0.015"/>
    <body name="panda_link1" pos="0 0 0.333" quat="1 0 0 0">
      <inertial pos="0.0038749999 0.002081 -0.047619998" mass="4.9706841"
                quat="0.71154916 0.0063437712 -0.01311239 0.70248532" diaginertia="0.70713699 0.70343542 0.0085245566"/>
      {joints[0]}
      <geom name="link1_box" type="box" pos="-1.3522e-05 -0.034684752 -0.075519015"
            quat="0.98889041 0.14864372 -0.00060427497 0.00065054599" size="0.0550473 0.071046844 0.13775574"/>
    <body name="panda_link2" pos="0 0 0" quat="-0.70710677 0.70710677 0 0">
      <inertial pos="-0.0031409999 -0.028720001 0.0034950001" mass="0.64692599"
                quat="-0.1681748 0.82836586 -0.12287755 0.52002722" diaginertia="0.031032642 0.028300107 0.0027342504"/>
      {joints[1]}
      <geom name="link2_capsule" type="capsule" pos="0 0 0"
            quat="1 0 0 0" size="0.06 0.06"/>
    <body name="panda_link3" pos="0 -0.31600001 0" quat="-0.70710677 -0.70710677 0 0">
      <inertial pos="0.027518 0.039252002 -0.066501997" mass="3.2286041"
                quat="0.66276878 -0.0067833145 0.25205317 0.70509624" diaginertia="0.041501388 0.041479256 0.0012463544"/>
      {joints[2]}
      <geom name="link3_capsule" type="capsule" pos="0 0 -0.145"
            quat="1 0 0 0" size="0.06 0.075"/>
    <body name="panda_link4" pos="0.082500003 0 0" quat="0.70710677 0.70710677 0 0">
      <inertial pos="-0.053169999 0.104419 0.027454" mass="3.5878949"
                quat="0.65058041 0.52982163 -0.096203424 0.53551757" diaginertia="0.03495964 0.028148277 0.010620084"/>
      {joints[3]}
      <geom name="link4_capsule" type="capsule" pos="0 0 0"
            quat="1 0 0 0" size="0.06 0.06"/>
    <body name="panda_link5" pos="-0.082500003 0.384 0" quat="0.70710677 -0.70710677 0 0">
      <inertial pos="-0.011953 0.041065 -0.038437001" mass="1.2259459"
                quat="0.98731327 -0.012195352 0.071918666 -0.14103724" diaginertia="0.036762539 0.02885309 0.0080343708"/>
      {joints[4]}
      <geom name="link5_capsule_0" type="capsule" pos="0 0 -0.26"
            quat="1 0 0 0" size="0.06 0.05"/>
      <geom name="link5_capsule_1" type="capsule" pos="0 0.08 -0.13"
            quat="1 0 0 0" size="0.025 0.07"/>
    <body name="panda_link6" pos="0 0 0" quat="0.70710677 0.70710677 0 0">
      <inertial pos="0.060148999 -0.014117 -0.010517" mass="1.666555"
                quat="0.10107538 0.59331989 0.028722698 0.79807913" diaginertia="0.0058427611 0.0043103737 0.001597865"/>
      {joints[5]}
      <geom name="link6_capsule" type="capsule" pos="0 0 -0.03"
            quat="1 0 0 0" size="0.05 0.04"/>
    <body name="panda_link7" pos="0.088 0 0" quat="0.70710677 0.70710677 0 0">
      <inertial pos="0.010517 -0.0042519998 0.061597001" mass="0.73552197"
                quat="0.99293852 -0.076204121 0.073359519 -0.053706653" diaginertia="0.012734493 0.010105477 0.0045180302"/>
      {joints[6]}
      <geom name="link7_capsule_0" type="capsule" pos="0 0 0.01"
            quat="1 0 0 0" size="0.04 0.07"/>
      <geom name="link7_capsule_1" type="capsule" pos="0.042426407 0.042426407 0.082"
            quat="0.65328148 -0.27059806 0.65328148 0.27059806" size="0.03 0.005"/>
    <body name="panda_hand" pos="0 0 0.107" quat="0.92387956 0 0 -0.38268337">
      <inertial pos="-0.0099999998 0 0.029999999" mass="0.73000002"
                quat="1 0 0 0" diaginertia="0.001 0.0024999999 0.0017"/>
      <geom name="hand_capsule" type="capsule" pos="0 0 0.03"
            quat="0.70710677 0.70710677 0 0" size="0.04 0.06"/>
    <body name="panda_leftfinger" pos="0 0 0.058400001" quat="1 0 0 0">
      <inertial pos="0 0 0" mass="0.015"
                quat="1 0 0 0" diaginertia="2.3749999e-06 2.3749999e-06 7.5000003e-07"/>
      {joints[7]}
      <geom name="left_finger_pad" type="box" pos="0 0.00758 0.04525"
            quat="1 0 0 0" size="0.00875 0.0076000001 0.00825" solimp=".99 .995 .01 .5 2" solref=".01 1"/>
    </body>
    <body name="panda_rightfinger" pos="0 0 0.058400001" quat="0 0 0 -1">
      <inertial pos="0 0 0" mass="0.015"
                quat="1 0 0 0" diaginertia="2.3749999e-06 2.3749999e-06 7.5000003e-07"/>
      {joints[8]}
      <geom name="right_finger_pad" type="box" pos="0 0.00758 0.04525"
            quat="1 0 0 0" size="0.00875 0.0076000001 0.00825" solimp=".99 .995 .01 .5 2" solref=".01 1"/>
    </body>    </body>    </body>    </body>    </body>    </body>    </body>    </body>    </body>    </body>
  </worldbody>
  <equality>
    <joint name="finger_mimic" joint1="panda_finger_joint1" joint2="panda_finger_joint2"
           polycoef="0 1 0 0 0" solref=".005 1" solimp=".95 .99 .001 .5 2"/>
  </equality>
  <actuator>
    {" ".join(drives)}
  </actuator>
</mujoco>"""


def _mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Quaternion composition in the cable solver's XYZW convention."""
    u, s = a[..., :3], a[..., 3:]
    v, t = b[..., :3], b[..., 3:]
    return torch.cat(
        (
            t * u + s * v + torch.linalg.cross(u, v),
            s * t - (u * v).sum(-1, keepdim=True),
        ),
        -1,
    )


def _rotate(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    u = q[..., :3]
    return v + 2 * torch.linalg.cross(u, torch.linalg.cross(u, v) + q[..., 3:] * v)


class NativeCableArmFK:
    """Differentiable hand and finger frames in the order hand, left, right.

    The state contains 9 positions followed by 9 velocities. The last two
    coordinates are physical slides, including deviation from the soft
    mimic constraint. The finger frames face opposite directions.
    """

    def __init__(
        self, device: str | torch.device = "cpu", *, dtype: torch.dtype = torch.float32
    ) -> None:
        import mujoco

        self.device = torch.device(device)
        self.mj_model = m = mujoco.MjModel.from_xml_string(native_cable_arm_xml())
        # Exclude world and the fixed base link. Seven hinges precede
        # the fixed hand and two individual finger slides.
        self._offset = torch.tensor(m.body_pos[2:], device=device, dtype=dtype)
        self._quat = torch.tensor(
            m.body_quat[2:, [1, 2, 3, 0]], device=device, dtype=dtype
        )
        self._axis = torch.tensor(m.jnt_axis, device=device, dtype=dtype)
        self.com = torch.tensor(m.body_ipos[-3:], device=device, dtype=dtype)

    def _chain(
        self, state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Parallel prefix product computes the seven hinge rotations in
        # three tensor stages. Link origins then follow from one prefix sum.
        half = 0.5 * state[:, :7, None]
        rot = _mul(
            self._quat[None, :7],
            torch.cat((self._axis[None, :7] * half.sin(), half.cos()), -1),
        )
        for stride in (1, 2, 4):
            rot = torch.cat(
                (rot[:, :stride], _mul(rot[:, :-stride], rot[:, stride:])), 1
            )
        rot = torch.nn.functional.normalize(rot, dim=-1)
        origins = torch.cat(
            (
                self._offset[None, :1].expand(state.shape[0], -1, -1),
                _rotate(rot, self._offset[None, 1:8]),
            ),
            1,
        ).cumsum(1)
        hand = _mul(rot[:, -1:], self._quat[None, 7:8])
        quat = torch.cat((hand, _mul(hand, self._quat[None, 8:])), 1)
        slide = _rotate(quat[:, 1:], self._axis[None, 7:])
        fingers = (
            origins[:, -1:]
            + _rotate(hand, self._offset[None, 8:])
            + slide * state[:, 7:9, None]
        )
        pos = torch.cat((origins[:, -1:], fingers), 1)
        return (
            torch.cat((pos, quat), -1),
            origins[:, :7],
            torch.cat((_rotate(rot, self._axis[None, :7]), slide), 1),
        )

    def kinematics(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return world poses and origin velocities in one batched FK pass."""
        frame, pivots, axes = self._chain(state)
        spins = axes[:, :7] * state[:, 9:16, None]
        omega = spins.sum(1, keepdim=True)
        hand = frame[:, :1, :3]
        velocity = torch.linalg.cross(spins, hand - pivots).sum(1, keepdim=True)
        relative = (
            torch.linalg.cross(omega, frame[:, 1:, :3] - hand)
            + axes[:, 7:] * state[:, 16:18, None]
        )
        linear = torch.cat((velocity, velocity + relative), 1)
        return frame, torch.cat((linear, omega.expand_as(linear)), -1)

    def transforms(self, state: torch.Tensor) -> torch.Tensor:
        """World origin XYZ and unit XYZW quaternion, shape (B, 3, 7)."""
        return self._chain(state)[0]

    def velocities(self, state: torch.Tensor) -> torch.Tensor:
        """World origin velocity and angular velocity, shape (B, 3, 6)."""
        return self.kinematics(state)[1]

    def poses(self, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """World origins and local-to-world rotation matrices."""
        from ..core.fk import quat_wxyz_to_mat

        frame = self.transforms(state)
        return frame[..., :3], quat_wxyz_to_mat(frame[..., 3:].roll(1, -1))


class NativeCableArm(NativeCableArmFK):
    """Pure MuJoCo rigid step with analytic state, control and wrench VJPs."""

    def __init__(
        self, num_envs: int, device: str | torch.device = "cuda:0", dt: float = 1 / 480
    ) -> None:
        from dexsim.engine.newton_physics._pure_mujoco_forest_gpu import (
            PureMuJoCoForestGPUAdjoint,
        )

        from ..core.base_env import build_pure_mujoco_solver, make_adjoint_config

        super().__init__(device)
        self.dt = dt
        self.num_envs = num_envs
        self.solver = build_pure_mujoco_solver(
            native_cable_arm_xml(dt),
            worlds=num_envs,
            dt=dt,
            device=str(device),
            nconmax=16,
            njmax=300,
            solver_iterations=100,
            gravity=(0.0, 0.0, -9.81),
            jacobian="dense",
            cone="elliptic",
            extra_mujoco_options={
                "ls_iterations": 50,
                "ccd_iterations": 35,
                "tolerance": 1e-6,
            },
        )
        self.mj_model = m = self.solver.mujoco_solver.mj_model
        if (m.nq, m.nv, m.nu, m.neq, m.nbody, m.ngeom) != (
            9,
            9,
            8,
            1,
            12,
            13,
        ) or not all(
            m.body(i).name.endswith(name)
            for i, name in enumerate(
                ("panda_hand", "panda_leftfinger", "panda_rightfinger"), 9
            )
        ):
            raise RuntimeError(
                "Franka import changed the rigid topology or passive finger coupling"
            )
        self._target_min = torch.tensor(JOINT_LOWER[:8], device=device)
        self._target_max = torch.tensor(JOINT_UPPER[:8], device=device)
        self._max_error = torch.tensor(
            [force / kp for force, kp in zip(_POSITION_FORCE, _KP)], device=device
        )
        self.adjoint = PureMuJoCoForestGPUAdjoint(
            self.solver, dt, config=make_adjoint_config()
        )

    def step(
        self,
        state: torch.Tensor,
        target: torch.Tensor,
        wrench: torch.Tensor,
        gravity: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Advance the arm by one physical substep.

        Args:
            state: (B, 18) joint positions and velocities.
            target: (B, 8) seven arm angles and the active finger position.
            wrench: (B, 3, 6) hand and finger forces and moments about their
                respective centers of mass, all expressed in world axes.
            gravity: Per-world acceleration (B, 3) shared with the cable.
                Defaults to full Earth gravity for isolated evaluation.
        """
        # The adjoint accepts one wrench for every body except the world.
        full = torch.nn.functional.pad(wrench, (0, 0, 8, 0))
        # Newton uses separate position and velocity drives. Encode the
        # position-force bound in the target of our combined PD actuator.
        # Re-evaluate every substep and retain the saturated state's VJP.
        q = state[:, :8]
        limited = target.clamp(self._target_min, self._target_max)
        effective = limited.clamp(q - self._max_error, q + self._max_error)
        # In the registered Isaac Lab 3.0 Newton proxy solver the arm has
        # zero gravcomp, even though the spawn config disables gravity.
        # Pass the reset-specific tensor through the functional API so the
        # backward pass sees the same per-world values as the forward pass.
        params = None if gravity is None else {"gravity": gravity}
        updated, _ = self.adjoint.step(state, effective, full, params=params)
        return updated
