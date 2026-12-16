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

"""Fresh-process Gym startup, stepping and capture with demand-based auto."""

from __future__ import annotations

from collections.abc import Callable
import faulthandler
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

import pytest

pytestmark = [pytest.mark.subprocess_sim, pytest.mark.gpu]

_SLIDER_URDF = """<robot name="slider">
        <link name="base">
          <inertial><mass value="1"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
          <visual><geometry><box size="0.1 0.1 0.1"/></geometry></visual>
          <collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision>
        </link>
        <link name="child">
          <inertial><mass value="1"/><inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
          <visual><geometry><box size="0.1 0.1 0.1"/></geometry></visual>
          <collision><geometry><box size="0.1 0.1 0.1"/></geometry></collision>
        </link>
        <joint name="slide" type="prismatic">
          <parent link="base"/><child link="child"/><origin xyz="0 0 0.2"/><axis xyz="1 0 0"/>
          <limit lower="-0.2" upper="0.2" effort="10" velocity="1"/>
        </joint></robot>"""


def _case_key(backend: str, with_camera: bool, mounted: bool) -> str:
    return f"{backend}-{int(with_camera)}-{int(mounted)}"


@pytest.fixture(scope="module")
def _auto_renderer_reports(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Callable[[bool], dict[str, dict[str, object]]]:
    """Run all selected cases sharing the same renderer mode in one subprocess."""
    reports: dict[bool, dict[str, dict[str, object]]] = {}
    failures: dict[bool, str] = {}

    def for_camera_mode(with_camera: bool) -> dict[str, dict[str, object]]:
        if with_camera not in reports and with_camera not in failures:
            try:
                cases = [
                    (
                        item.callspec.params["backend"],
                        item.callspec.params["with_camera"],
                        item.callspec.params["mounted"],
                    )
                    for item in request.session.items
                    if getattr(item, "obj", None)
                    is test_auto_renderer_environment_lifecycle
                    and item.callspec.params["with_camera"] is with_camera
                ]
                assert cases, f"No selected cases for with_camera={with_camera}"
                work_dir = tmp_path_factory.mktemp(
                    f"auto-renderer-cam-{int(with_camera)}"
                )
                urdf = work_dir / "slider.urdf"
                urdf.write_text(_SLIDER_URDF, encoding="utf-8")
                report_path = work_dir / "report.json"
                result = subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        json.dumps(cases),
                        str(urdf),
                        str(report_path),
                    ],
                    env=os.environ.copy(),
                    text=True,
                    capture_output=True,
                    timeout=180 * len(cases),
                )
                assert result.returncode == 0, result.stdout + result.stderr
                assert report_path.is_file(), result.stdout + result.stderr
                payload = json.loads(report_path.read_text(encoding="utf-8"))
                assert all(row["cleanup_passed"] is True for row in payload["results"])
                reports[with_camera] = {row["key"]: row for row in payload["results"]}
            except Exception:
                failures[with_camera] = traceback.format_exc()
        assert with_camera not in failures, failures[with_camera]
        return reports[with_camera]

    return for_camera_mode


@pytest.mark.parametrize(
    ("backend", "with_camera", "mounted"),
    [
        ("default", False, False),
        ("newton", False, False),
        ("default", True, False),
        ("default", True, True),
        ("newton", True, True),
    ],
)
def test_auto_renderer_environment_lifecycle(
    backend,
    with_camera,
    mounted,
    _auto_renderer_reports: Callable[[bool], dict[str, dict[str, object]]],
) -> None:
    entry = _auto_renderer_reports(with_camera)[
        _case_key(backend, with_camera, mounted)
    ]
    assert entry["status"] == "passed", entry.get("error", entry)


def _run_environment(
    backend: str, with_camera: bool, urdf_path: str, mounted: bool
) -> dict[str, object]:
    import dexsim
    import torch

    from embodichain.lab.gym.envs import EmbodiedEnv, EmbodiedEnvCfg
    from embodichain.lab.gym.envs.managers.cfg import EventCfg
    from embodichain.lab.gym.envs.managers.randomization.visual import (
        randomize_visual_material,
    )
    from embodichain.lab.sim import (
        SimulationManager,
        SimulationManagerCfg,
        cfg as sim_cfg,
    )
    from embodichain.lab.sim.cfg import (
        DefaultPhysicsCfg,
        LightCfg,
        NewtonPhysicsCfg,
        RigidObjectCfg,
        RobotCfg,
    )
    from embodichain.lab.sim.sensors import CameraCfg
    from embodichain.lab.sim.shapes import CubeCfg

    errors: list[str] = []
    cleanup_passed = True
    env = None
    try:
        sim_cfg.DEFAULT_RENDERER = "auto"
        physics = (
            NewtonPhysicsCfg(
                device="cuda:0",
                num_substeps=1,
                solver_cfg={"solver_type": "mujoco_warp"},
            )
            if backend == "newton"
            else DefaultPhysicsCfg(device="cpu")
        )
        camera_cfg = CameraCfg(
            uid="camera",
            width=32,
            height=32,
            extrinsics=CameraCfg.ExtrinsicsCfg(parent="child" if mounted else None),
        )
        config = EmbodiedEnvCfg(
            sim_cfg=SimulationManagerCfg(
                headless=True, physics_cfg=physics, startup_summary="off"
            ),
            robot=RobotCfg(
                uid="slider",
                fpath=urdf_path,
                init_pos=(0.0, 0.0, 0.5),
                sensors=[camera_cfg] if mounted else [],
            ),
            sensor=[camera_cfg] if with_camera and not mounted else [],
            background=[
                RigidObjectCfg(uid="background", shape=CubeCfg(), body_type="static")
            ],
            ignore_terminations=True,
        )
        if not with_camera:
            config.light.direct = [LightCfg(uid="light")]
            config.light.indirect = {"env_map": "must-not-be-downloaded.hdr"}
            config.events = {"visual": EventCfg(func=randomize_visual_material)}
        env = EmbodiedEnv(config)
        assert env.sim.has_native_renderer is with_camera
        assert env.sim._requested_renderer == "auto"
        assert sim_cfg.DEFAULT_RENDERER == "auto"
        assert not env.sim.is_window_opened
        assert env.sim.get_rigid_object("background") is not None
        assert env.sim._spawn_scene.handles("default_plane")
        if not with_camera:
            assert env.sim.sim_config.render_cfg.renderer == "no-render"
            assert not env.sim._sensors and not env.sim._lights
            assert env.cfg.events["visual"] is None
        obs, _ = env.reset()
        for _ in range(2):
            obs, _, _, _, _ = env.step(torch.zeros((1, 1), device=env.device))
        assert torch.isfinite(obs["robot"]["qpos"]).all()
        if with_camera:
            image = obs["sensor"]["camera"]["color"]
            assert image.shape == (1, 32, 32, 4)
        if mounted:
            assert env.cfg.sensor == []
            assert env.robot.cfg.enable_sensor is True
            assert config.robot.enable_sensor is False
            assert env.sensors["camera"].is_attached
            assert camera_cfg.extrinsics.parent == "child"
        env.reset()
        if backend == "newton":
            # Closing a World must preserve the process renderer for the next one.
            initial_renderer = env.sim.sim_config.render_cfg.renderer
            env.close(exit_process=False)
            env = None
            gc.collect()
            SimulationManager.flush_cleanup_queue()
            assert not SimulationManager._instances
            if with_camera:
                config.robot.sensors = []
                config.sensor = []
                env = EmbodiedEnv(config)
                assert env.sim.has_native_renderer
                assert env.sim.sim_config.render_cfg.renderer == initial_renderer
            else:
                config.sensor = [camera_cfg]
                with pytest.raises(RuntimeError, match="Start a new process"):
                    EmbodiedEnv(config)
                assert not SimulationManager._instances
    except Exception:
        errors.append(traceback.format_exc())
    finally:
        try:
            if env is not None:
                env.close(exit_process=False)
        except Exception:
            cleanup_passed = False
            errors.append(traceback.format_exc())
        env = None
        gc.collect()
        try:
            SimulationManager.flush_cleanup_queue()
            if backend == "newton":
                from dexsim.engine.newton_physics import teardown_newton_physics

                teardown_newton_physics()
            assert not SimulationManager._instances
            assert dexsim.get_world_num() == 0
        except Exception:
            cleanup_passed = False
            errors.append(traceback.format_exc())
    record: dict[str, object] = {
        "key": _case_key(backend, with_camera, mounted),
        "status": "failed" if errors else "passed",
        "cleanup_passed": cleanup_passed,
    }
    if errors:
        record["error"] = "\n".join(errors)
    return record


def _run_batch(cases: list[list[object]], urdf_path: str, report_path: Path) -> int:
    results = []
    for backend, with_camera, mounted in cases:
        faulthandler.dump_traceback_later(120, exit=True)
        try:
            row = _run_environment(
                str(backend), bool(with_camera), urdf_path, bool(mounted)
            )
            results.append(row)
        finally:
            faulthandler.cancel_dump_traceback_later()
        if row["cleanup_passed"] is not True:
            break
    report_path.write_text(json.dumps({"results": results}), encoding="utf-8")
    return (
        0
        if len(results) == len(cases)
        and all(row["cleanup_passed"] is True for row in results)
        else 1
    )


if __name__ == "__main__":
    faulthandler.enable()
    raise SystemExit(
        _run_batch(json.loads(sys.argv[1]), sys.argv[2], Path(sys.argv[3]))
    )
