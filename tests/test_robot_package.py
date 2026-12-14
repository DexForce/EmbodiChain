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

"""Stage optional robot presets alongside the core robot runtime."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys

import pytest
from setuptools import Distribution
from setuptools.command.build_py import build_py
from setuptools.config.pyprojecttoml import apply_configuration

from setup import get_package_data, get_packages


def test_w1_script_resolves_core_and_robots_without_editable_install(
    tmp_path: Path,
) -> None:
    """Standalone startup finds the source package without an editable install."""
    root = Path(__file__).resolve().parents[1]
    script = """
import importlib.abc
from pathlib import Path
import runpy
import sys

root = Path(sys.argv[1])
sys.meta_path = [finder for finder in sys.meta_path if '__editable__' not in str(finder)]
sys.path = [entry for entry in sys.path if entry and not Path(entry).is_relative_to(root)]

class CoreDiscovered(Exception):
    pass

class CoreProbe(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'embodichain.lab.sim':
            assert Path(sys.modules['embodichain'].__file__) == root / 'embodichain/__init__.py'
            robot = sys.modules['embodichain.extensions.robots']
            assert Path(robot.__file__) == root / 'extensions/src/embodichain/extensions/robots/__init__.py'
            raise CoreDiscovered

sys.meta_path.insert(0, CoreProbe())
try:
    runpy.run_path(str(root / 'extensions/src/embodichain/extensions/robots/dexforce/w1/cfg.py'), run_name='__main__')
except CoreDiscovered:
    pass
else:
    raise AssertionError('standalone script never attempted to import the core package')
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(root)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


def test_distributions_stage_robot_packages_without_legacy_modules(tmp_path: Path):
    output = tmp_path / "lib"
    packages = [
        name
        for name in get_packages()
        if name == "embodichain"
        or name.startswith(("embodichain.lab.sim.robots", "embodichain.data"))
    ]
    distribution = Distribution(
        {
            "packages": packages,
            "package_data": get_package_data(),
            "include_package_data": False,
            "script_name": "setup.py",
        }
    )
    command = build_py(distribution)
    command.build_lib = str(output)
    command.ensure_finalized()
    command.run()

    source = tmp_path / "extensions"
    shutil.copytree(
        Path(__file__).resolve().parents[1] / "extensions",
        source,
        ignore=shutil.ignore_patterns("build", "dist", "*.egg-info", "__pycache__"),
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(source)
        extensions = apply_configuration(
            Distribution({"script_name": "setup.py"}), "pyproject.toml"
        )
        command = build_py(extensions)
        command.build_lib = str(output)
        command.ensure_finalized()
        command.run()

    for relative in (
        "embodichain/extensions/robots/__init__.py",
        "embodichain/extensions/robots/_catalog.py",
        "embodichain/extensions/robots/_asset_catalog.py",
        "embodichain/extensions/robots/agibot/g2/cfg.py",
        "embodichain/extensions/robots/agibot/g2/assets.py",
        "embodichain/extensions/robots/agibot/g2/g2.urdf",
        "embodichain/extensions/robots/agibot/g2/source.lock.json",
        "embodichain/extensions/robots/agibot/g2/LICENSE",
        "embodichain/extensions/robots/agibot/g2/preview.png",
        "embodichain/extensions/robots/agibot/g2/preview.render.json",
        "embodichain/extensions/robots/i2rt/yam/cfg.py",
        "embodichain/extensions/robots/i2rt/yam/assets.py",
        "embodichain/extensions/robots/_locomotion.py",
        "embodichain/extensions/robots/locomotion_profiles.py",
        "embodichain/extensions/robots/roboparty/rpo/assets.py",
        "embodichain/extensions/robots/roboparty/rpo/cfg.py",
        "embodichain/extensions/robots/roboparty/rp1/assets.py",
        "embodichain/extensions/robots/roboparty/rp1/cfg.py",
        "embodichain/extensions/robots/roboparty/rp_hand/cfg.py",
        "embodichain/extensions/robots/agibot/g1/assets.py",
        "embodichain/extensions/robots/agibot/g1/cfg.py",
        "embodichain/extensions/robots/agibot/g1/README.md",
        "embodichain/extensions/robots/franka/assets.py",
        "embodichain/extensions/robots/universal_robots/assets.py",
        "embodichain/extensions/robots/dexforce/w1/assets.py",
        "embodichain/extensions/robots/the_robot_studio/so101/assets.py",
        "embodichain/extensions/robots/franka/panda.py",
        "embodichain/extensions/robots/universal_robots/ur_robot.py",
        "embodichain/extensions/robots/flexiv/rizon4s/cfg.py",
        "embodichain/extensions/robots/the_robot_studio/so101/cfg.py",
        "embodichain/extensions/robots/dexforce/w1/cfg.py",
        "embodichain/extensions/robots/dexforce/w1/types.py",
        "embodichain/lab/sim/robots/dual_arm.py",
        "embodichain/robot_registry.py",
    ):
        assert (output / relative).is_file(), relative

    legacy = output / "embodichain/lab/sim/robots"
    assert {path.name for path in legacy.glob("*.py")} == {
        "__init__.py",
        "dual_arm.py",
    }
    assert not (legacy / "dexforce_w1").exists()
    assert not (output / "embodichain/data/assets/eef_assets.py").exists()

    # Provenance accompanies every migrated archive in the installed package.
    from embodichain.extensions.robots._asset_catalog import ROBOT_ASSETS

    for spec in ROBOT_ASSETS.values():
        if spec["category"] != "eef":
            continue
        module = spec["class_path"].partition(":")[0]
        owner = output.joinpath(*module.split(".")[:-1])
        assert (owner / "assets.py").is_file()
        assert (owner / "README.md").is_file()
    assert (output / "embodichain/extensions/robots/sharpa/wave/cfg.py").is_file()
    assert (output / "embodichain/extensions/robots/wuji/hand/cfg.py").is_file()
    for filename in ("cfg.py", "_specs.py"):
        assert (
            output / "embodichain/extensions/robots/brainco/revo1" / filename
        ).is_file()
    for retired in ("franka_panda.py", "ur_robot.py", "so101.py", "dexforce_w1"):
        assert not (output / "embodichain/extensions/robots" / retired).exists()

    for owner, retired in (
        ("unitree/go1", "unitree_go1"),
        ("unitree/go2", "unitree_go2"),
        ("unitree/g1", "unitree_g1"),
        ("unitree/h1_2", "unitree_h1_2"),
        ("anybotics/anymal_c", "anymal_c"),
        ("pollen_robotics/microduck", "microduck"),
    ):
        for filename in ("__init__.py", "cfg.py", "assets.py", "profile.json"):
            assert (
                output / "embodichain/extensions/robots" / owner / filename
            ).is_file()
        assert not (output / "embodichain/extensions/robots" / f"{retired}.py").exists()

    script = """
import sys
sys.path.insert(0, sys.argv[1])
from embodichain.extensions.robots.locomotion_profiles import load_locomotion_robot_profile
for robot, count in (
    ('UnitreeGo1', 12), ('UnitreeGo2', 12), ('UnitreeG1', 29),
    ('UnitreeH1_2', 27), ('ANYmalC', 12), ('MicroDuck', 14),
):
    assert len(load_locomotion_robot_profile(robot)['robot']['joint_names']) == count
profile = load_locomotion_robot_profile('UnitreeGo2')
assert profile['robot']['joint_names'][0] == 'FL_hip_joint'
assert profile['robot']['stiffness'][0] == 20.0
profile['robot']['stiffness'][0] = 999.0
assert load_locomotion_robot_profile('UnitreeGo2')['robot']['stiffness'][0] == 20.0
assert 'torch' not in sys.modules
assert 'embodichain.lab.sim' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(output)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
