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

"""Motion Profile policies as DexSim ControlHub controllers."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from embodichain.learning.rl.policy_evaluation import profile as profiles
from embodichain.learning.rl.policy_evaluation import (
    MotionProfile,
    motion_profile_names,
)
from embodichain.lab.sim.dexsim_session import policies

ANYMAL_CACHE = Path.home() / ".cache/embodichain/examples/anymal_c_velocity/upstream"
ANYMAL_CHECKPOINT = ANYMAL_CACHE / "anybotics_anymal_c/rl_policies/mjw_anymal.pt"


@pytest.fixture
def fake_profile(monkeypatch, tmp_path):
    """Register ``test-profile``; its provider records the request it gets."""
    monkeypatch.setattr(profiles, "_PROVIDERS", {})
    requests = []

    def provider(request):
        requests.append(request)
        return MotionProfile(
            profile_id="test-profile",
            policy_spec={"id": "test-profile", "checkpoint": str(request.checkpoint)},
        )

    profiles.register_motion_profile("test-profile", provider)
    checkpoint = tmp_path / "actor.pt"
    checkpoint.write_bytes(b"")
    return SimpleNamespace(requests=requests, checkpoint=checkpoint)


def test_attach_hands_the_profile_spec_to_the_hub(fake_profile, tmp_path):
    hub = Mock()
    hub.attach.return_value = {"controller_id": "ctl_1"}
    info = policies.attach_motion_profile(
        hub,
        "robot_a",
        "test-profile",
        checkpoint=fake_profile.checkpoint,
        resource_root=tmp_path,
        device="cpu",
        config={"action_scale": 0.5},
        apply_drive_control=False,
    )
    assert info == {"controller_id": "ctl_1"}
    (request,) = fake_profile.requests
    assert request.checkpoint == fake_profile.checkpoint.resolve()
    assert request.resource_root == tmp_path.resolve()
    assert request.device == torch.device("cpu")
    hub.attach.assert_called_once_with(
        "robot_a",
        spec={"id": "test-profile", "checkpoint": str(request.checkpoint)},
        config={"action_scale": 0.5},
        apply_drive_control=False,
        gpu_id=0,
    )


def test_run_registers_the_provider_once(fake_profile, monkeypatch, tmp_path):
    from dexsim.kit.motion_policy import session_control

    provider_dir = tmp_path / "providers"
    provider_dir.mkdir()
    (provider_dir / "late_provider.py").write_text(
        "from embodichain.learning.rl.policy_evaluation import (\n"
        "    MotionProfile, register_motion_profile)\n"
        "CALLS = []\n"
        "def register():\n"
        "    CALLS.append(1)\n"
        "    register_motion_profile('late-profile', lambda request: MotionProfile(\n"
        "        profile_id='late-profile', policy_spec={'id': 'late-profile'}))\n"
    )
    hub = Mock()
    monkeypatch.setattr(session_control, "control_hub", lambda context: hub)
    monkeypatch.setattr(sys, "path", list(sys.path))
    context = SimpleNamespace()
    for _ in range(2):
        with pytest.warns(DeprecationWarning, match="entry point"):
            policies.run(
                context,
                robot="robot_a",
                profile="late-profile",
                checkpoint=str(fake_profile.checkpoint),
                provider="late_provider",
                provider_path=str(provider_dir),
            )
    assert "late-profile" in motion_profile_names()
    assert sys.modules["late_provider"].CALLS == [1]
    assert sys.path.count(str(provider_dir)) == 1
    assert hub.attach.call_count == 2
    sys.modules.pop("late_provider")


def test_installed_profiles_are_found_by_name(fake_profile, monkeypatch):
    from importlib.metadata import EntryPoint

    entry = EntryPoint(
        "installed-profile", f"{__name__}:_installed", "embodichain.motion_profiles"
    )
    monkeypatch.setattr(
        "importlib.metadata.entry_points",
        lambda group: [entry] if group == entry.group else [],
    )
    assert motion_profile_names() == ("installed-profile", "test-profile")
    built = profiles.build_motion_profile("installed-profile", Mock())
    assert built.policy_spec == {"id": "installed-profile"}


def _installed(request):
    return MotionProfile(
        profile_id="installed-profile", policy_spec={"id": "installed-profile"}
    )


def test_attach_keeps_the_host_drives_by_default(fake_profile):
    hub = Mock()
    policies.attach_motion_profile(
        hub, "robot_a", "test-profile", checkpoint=fake_profile.checkpoint
    )
    assert hub.attach.call_args.kwargs["apply_drive_control"] is False


_SCENE = """
def run(context, profile_spec):
    import tempfile
    from pathlib import Path
    from dexsim.kit.motion_policy.evaluator import RunOptions, _scene_spec
    from dexsim.kit.motion_policy.resolution import resolve_policy_spec
    from dexsim.kit.motion_policy.resources import ResourceResolver
    from dexsim.kit.motion_policy.scene import (
        add_checkerboard, add_policy_robot, initialize_policy_robot)
    from dexsim.kit.motion_policy.spec import parse_policy_spec

    policy = resolve_policy_spec(parse_policy_spec(profile_spec), ResourceResolver())
    spec = _scene_spec(policy, RunOptions(headless=True))
    add_checkerboard(context.builder, physics=True, config=spec.scene_config.ground)
    path = add_policy_robot(context.builder, Path(tempfile.mkdtemp()), spec)
    scene = context.builder.finalize()
    initialize_policy_robot(scene.get_articulation(path), spec)
    return path
"""

_ROOT_POSE = """
robot = scene.get_articulation({path!r})
robot.get_link_pose(robot.get_root_link_name()).tolist()
"""


@pytest.mark.gpu
@pytest.mark.skipif(
    not ANYMAL_CHECKPOINT.is_file(),
    reason="Run examples/learning/policy_evaluation/prepare_resources.py first.",
)
def test_anymal_profile_walks_in_a_session(monkeypatch):
    """The Evaluator scene, driven by ControlHub inside a Runtime Session.

    With the same Evaluator scene and a 0.5 m/s command, Motion Policy
    Evaluator reports 0.84 m forward and 0.73 degrees tilt after 100 control
    steps on the DexSim backend; the session controller must match it.
    """
    from dexsim.runtime import Session

    from embodichain.extensions.motion_profiles.anymal_c import (
        PROFILE_ID,
        build_profile,
    )

    from embodichain.learning.rl.policy_evaluation import MotionProfileRequest

    spec = build_profile(
        MotionProfileRequest(
            checkpoint=ANYMAL_CHECKPOINT,
            device=torch.device("cpu"),
            resource_root=ANYMAL_CACHE,
        )
    ).policy_spec
    session = Session.create(backend="dexsim", headless=True)
    try:
        path = session.run(
            _SCENE,
            arguments={"profile_spec": json.loads(json.dumps(spec, default=str))},
        )["result"]
        info = session.invoke(
            "embodichain.lab.sim.dexsim_session.policies",
            robot=path,
            profile=PROFILE_ID,
            checkpoint=str(ANYMAL_CHECKPOINT),
            resource_root=str(ANYMAL_CACHE),
        )
        assert info["policy_id"] == PROFILE_ID and info["sim_steps_per_control"] == 4
        start = session.evaluate(_ROOT_POSE.format(path=path))["result"]
        control = "dexsim.kit.motion_policy.session_control"
        session.invoke(
            control, action="command", robot=path, controls={"command": [0.5, 0, 0]}
        )
        stepped = session.invoke(control, action="step", dt=0.005, steps=400)
        end = session.evaluate(_ROOT_POSE.format(path=path))["result"]
    finally:
        session.shutdown()
    assert stepped["events"] == []
    assert stepped["controllers"][0]["control_step"] == 100
    assert end[0][3] - start[0][3] == pytest.approx(0.84, abs=0.1)
    assert end[2][3] > 0.5
    assert math.degrees(math.acos(min(1.0, end[2][2]))) < 5.0
