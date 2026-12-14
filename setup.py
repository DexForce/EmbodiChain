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

from __future__ import annotations

import logging
import os
import shutil
import sys
from pathlib import Path

from setuptools import Command, find_namespace_packages, setup
from setuptools.command.build_py import build_py

__all__ = [
    "get_example_data_files",
    "get_package_data",
    "get_packages",
    "get_version",
]

logging.basicConfig(stream=sys.stderr, level=logging.INFO)
logger = logging.getLogger()

THIS_DIR = Path(__file__).resolve().parent
PACKAGE_PATTERNS = ["embodichain", "embodichain.*"]
EXAMPLES_DIR = THIS_DIR / "examples"


class BuildPy(build_py):
    """Remove retired packages and modules from reused build staging."""

    def run(self) -> None:
        if not (self.dry_run or getattr(self.distribution, "dry_run", False)):
            for retired_path in (
                "embodichain_benchmarks",
                "embodichain_models",
                "embodichain_robots",
                "embodichain_sensors",
                "embodichain_solvers",
                "embodichain_tasks",
                "embodichain/_json_contract.py",
                "embodichain/_material_catalog.py",
                "embodichain/neural_planning.py",
                "embodichain/planner_registry.py",
                "embodichain/extensions/models/policies",
                "embodichain/extensions/tasks/manipulation/cable",
                "embodichain/lab/_scene_config",
                "embodichain/lab/sim/atomic_actions",
                "embodichain/toolkits/graspkit/scripts",
            ):
                stale_path = Path(self.build_lib) / retired_path
                if stale_path.is_symlink() or stale_path.is_file():
                    stale_path.unlink(missing_ok=True)
                elif stale_path.is_dir():
                    shutil.rmtree(stale_path)
        super().run()


class CleanCommand(Command):
    description = "Delete build, dist, *.egg-info and all __pycache__ directories."
    user_options = []

    def initialize_options(self):
        pass

    def finalize_options(self):
        pass

    def run(self):
        for d in [
            "build",
            "dist",
            "embodichain.egg-info",
        ]:
            rm_path = THIS_DIR / d
            if not rm_path.exists():
                continue
            try:
                shutil.rmtree(rm_path, ignore_errors=True)
                logger.info(f"removed '{rm_path}'")
            except:
                pass

        for pdir, sdirs, filenames in os.walk(THIS_DIR):
            for sdir in sdirs:
                if sdir == "__pycache__":
                    rm_path = Path(pdir) / sdir
                    shutil.rmtree(str(rm_path), ignore_errors=True)
                    logger.info(f"removed '{rm_path}'")
            for filename in filenames:
                if filename.endswith(".so"):
                    rm_path = Path(pdir) / filename
                    rm_path.unlink()
                    logger.info(f"removed '{rm_path}'")


def get_packages() -> list[str]:
    """Return core and bundled extension packages shipped in the main wheel."""
    return sorted(
        find_namespace_packages(where=str(THIS_DIR), include=PACKAGE_PATTERNS)
    )


def get_package_data() -> dict[str, list[str]]:
    """Collect resource patterns for core and bundled extensions.

    Returns:
        Resource patterns keyed by installed package name.
    """
    return {
        "embodichain": ["VERSION"],
        "embodichain.lab.expansion._frontend": ["*.html", "*.css", "*.js"],
        "embodichain.lab.visualization": [
            "web_assets/*.html",
            "web_assets/*.js",
            "web_assets/*.css",
        ],
        "embodichain.data": ["default_materials.json"],
        "embodichain.lab.sim.dexsim_session": [
            "dexpilot_plugin/.claude-plugin/plugin.json",
            "dexpilot_plugin/.mcp.json",
            "dexpilot_plugin/skills/*/SKILL.md",
            "dexpilot_plugin/capabilities/*.yaml",
            "dexpilot_plugin/prepare/*.py",
        ],
        "embodichain.compute.kinematics._warp": [
            "ssik_LICENSE.txt",
            "data/*.npz",
            "data/*.json",
        ],
        "embodichain.gen_sim.asset_engine.configs": ["*.json"],
        "embodichain.gen_sim.services": ["*.md", "*.example.json", "spec/**/*.md"],
        "embodichain.gen_sim.task_engine": [
            "defaults.yaml",
            "_semantic_graph_viewer.html",
            "_graph_react.css",
            "_graph_react.js",
            "_graph_react.LICENSE.txt",
            "_graph_assets/*",
        ],
        "embodichain.extensions": [
            "benchmarks/grasp_pose_generator/candidates.jsonl",
            "tasks/configs/tasks/manipulation/cloth_fold/task_program/trajectory.npz",
            "tasks/configs/**/*.usda",
            "tasks/configs/tasks/manipulation/tableware/pour_water/boundaries/*.obj",
            "**/*.json",
            "**/*.yaml",
            "**/*.yml",
            "**/*.urdf",
            "**/README.md",
            "**/LICENSE",
            "**/LICENSE.*",
            "**/THIRD_PARTY_LICENSES",
            "**/preview.png",
        ],
    }


def get_example_data_files() -> list[tuple[str, list[str]]]:
    """Preserve the ordinary examples tree as installed distribution data.

    Returns:
        Destination directories and source files, without Python package discovery.
    """
    directories: dict[str, list[str]] = {}
    for source in sorted(EXAMPLES_DIR.rglob("*")):
        relative = source.relative_to(EXAMPLES_DIR)
        if (
            not source.is_file()
            or any(
                part.startswith(".") or part == "__pycache__" for part in relative.parts
            )
            or source.suffix in {".pyc", ".pyo"}
        ):
            continue
        destination = Path("share/embodichain/examples") / relative.parent
        directories.setdefault(destination.as_posix(), []).append(
            source.relative_to(THIS_DIR).as_posix()
        )
    return sorted(directories.items())


def get_version() -> str:
    """Read the complete package version from the repository version file."""
    with open(os.path.join(os.path.dirname(__file__), "VERSION")) as f:
        return f.read().strip()


def main() -> None:
    # Extract version
    version = get_version()

    # Make the version available as an explicit runtime package resource.
    src_version = THIS_DIR / "VERSION"
    dst_version = THIS_DIR / "embodichain" / "VERSION"
    if src_version.exists():
        shutil.copyfile(src_version, dst_version)
        logger.info(f"Copied VERSION to {dst_version}")

    setup(
        name="embodichain",
        version=version,
        url="https://github.com/DexForce/EmbodiChain",
        author="EmbodiChain Developers",
        description="Generative Simulation and Model Learning for Physical AI",
        packages=get_packages(),
        package_data=get_package_data(),
        data_files=get_example_data_files(),
        cmdclass={"build_py": BuildPy, "clean": CleanCommand},
        include_package_data=False,
    )


if __name__ == "__main__":
    main()
