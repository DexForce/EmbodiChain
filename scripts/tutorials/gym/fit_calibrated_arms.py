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

"""Build a synthetic multi-UR survey and a Task Program using its fitted version."""

from __future__ import annotations

import argparse
from itertools import combinations
import json
from pathlib import Path
import shutil

import numpy as np
import pinocchio as pin
from scipy.spatial.transform import Rotation
import yaml

from embodichain.data import get_data_path
from embodichain.lab.calibration.fit import fit_calibration, verify_calibration
from embodichain.lab.calibration.versions import save_version


def _trace(rng: np.random.Generator, delay: int) -> dict:
    command = np.repeat(rng.uniform(-0.4, 0.4, 20), 8)
    response = np.zeros_like(command)
    response[0] = command[0]
    for i in range(len(response) - 1):
        response[i + 1] = 0.65 * response[i] + 0.35 * command[max(0, i - delay)]
    return dict(command=command[:, None].tolist(), feedback=response[:, None].tolist())


def _capture(profile: dict, robots: list[dict]) -> dict:
    rng = np.random.default_rng(42)
    profile.pop("posterior")
    frames = [
        dict(id=f"sample-{i}", split=split, arms={}, eligible=True)
        for i, split in enumerate(
            ["fit"] * 48 + ["holdout"] * 12 + ["check"] * 6 + ["candidate"] * 24
        )
    ]
    chains = {}
    drives = {}
    limits = {}
    for index, arm in enumerate(profile["arms"]):
        uid = arm["robot_uid"]
        robot = next(r for r in robots if r["uid"] == uid)
        name = robot["robot_type"].upper()
        urdf = get_data_path(f"UniversalRobots/{name}/{name}.urdf")
        model = pin.buildModelFromUrdf(str(urdf))
        data = model.createData()
        tip = model.getFrameId("ee_link")
        key = arm["arm_id"]
        chains[key] = dict(urdf=str(urdf), tip="ee_link")
        names = list(model.names)[1:]
        # J1 and a freely rotating base would be indistinguishable.
        arm.update(joint_names=[names[1]], zero=[0.0])
        true_base = np.array(arm["base"], dtype=float)
        true_base[:3, 3] += rng.normal(0, 0.002, 3)
        true_base[:3, :3] = (
            Rotation.from_rotvec(rng.normal(0, 0.002, 3)).as_matrix()
            @ true_base[:3, :3]
        )
        for frame in frames:
            q = np.array(robot["init_qpos"]) + rng.uniform(-0.45, 0.45, model.nq)
            row = frame["arms"][key] = dict(
                encoder=dict(zip(names, q.tolist(), strict=True))
            )
            if frame["split"] == "candidate":
                continue
            q[1] += (0.006, -0.008, 0.004)[index]
            pin.framesForwardKinematics(model, data, q)
            tool = true_base @ data.oMf[tip].homogeneous
            tool[:3, 3] += rng.normal(0, 0.0001, 3)
            tool[:3, :3] = (
                tool[:3, :3]
                @ Rotation.from_rotvec(rng.normal(0, 0.0003, 3)).as_matrix()
            )
            row["tool"] = tool.tolist()
        limits[key + "/position_mm"] = 0.6
        limits[key + "/rotation_mrad"] = 1.2
        drives[key] = dict(
            joints=[names[1]],
            dt=0.01,
            max_delay=5,
            fit=_trace(rng, index),
            holdout=_trace(rng, index),
            rmse_limit=0.001,
        )
    for a, b in combinations(chains, 2):
        limits[f"{a}~{b}/position_mm"] = 2.0
    return dict(
        schema="embodichain.calibration-capture/1",
        hardware_id="synthetic-three-ur",
        profile=profile,
        chains=chains,
        frames=frames,
        drives=drives,
        noise=dict(translation_m=0.0001, rotation_rad=0.0003),
        limits=limits,
    )


def main() -> None:
    """Generate a new directory without changing the shipped example."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output.resolve()
    example = (
        Path(__file__).resolve().parents[3]
        / "examples/sim/task_program/calibrated_arms"
    )
    env = yaml.safe_load((example / "env.yaml").read_text())
    params = env["env"]["events"]["calibration"]["params"]
    robots = yaml.safe_load((example / "embodiment.yaml").read_text())["simulation"][
        "robots"
    ]
    raw = _capture(params["profile"], robots)
    output.mkdir(parents=True)
    (output / "capture.json").write_text(json.dumps(raw, indent=2))
    profile, report = fit_calibration(raw)
    version = save_version(output / "versions", profile, report)
    if not report["passed"]:
        raise RuntimeError(report["violations"])
    check = verify_calibration(profile, raw)
    (output / "check.json").write_text(json.dumps(check, indent=2))
    if not check["passed"]:
        raise RuntimeError(check["violations"])
    params["binding"] = profile.bind().to_dict()
    params["profile"] = {"fpath": f"../versions/{profile.digest}/profile.json"}
    shutil.copytree(example, output / "task")
    (output / "task/env.yaml").write_text(yaml.safe_dump(env, sort_keys=False))
    print(version)
    print(output / "task/task.yaml")


if __name__ == "__main__":
    main()
