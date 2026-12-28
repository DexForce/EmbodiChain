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

"""Locate and preflight a configured DexUni Task Program without stepping physics."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import sys
from typing import Any


def _deployment(target: str) -> Path:
    from embodichain.cli._task_catalog import _discover_catalog
    from embodichain.utils.config_paths import resolve_config_path

    path = resolve_config_path(target)
    if path.is_file():
        return path.resolve()
    if path.suffix in {".yaml", ".yml", ".json"}:
        raise FileNotFoundError(path)
    paths = {
        item.resource.resolve()
        for task in _discover_catalog(include_runtime=False)
        for item in task.deployments
        if item.env_id == target and isinstance(item.resource, Path)
    }
    if len(paths) != 1:
        raise ValueError(
            f"Found {len(paths)} local deployments for {target!r}. "
            "Pass one runnable YAML path."
        )
    return paths.pop()


def _newton_config(path: Path) -> tuple[dict, Path]:
    """Select Newton and preserve the directory owning the environment block."""
    from embodichain.lab.gym.utils._component_composition import (
        _resolve_environment_component,
    )
    from embodichain.utils.utility import load_config

    config = load_config(path)
    if "environment" in config:
        return _resolve_environment_component(
            config, base_dir=path.parent, selected_backend="newton"
        )
    return config, path.parent


def _inspect(target: str) -> dict[str, Any]:
    from embodichain.cli.task_program import _inspect_deployment
    from embodichain.lab.gym.utils.composition import resolve_gym_components
    from embodichain.lab.gym.utils.control_timing import resolve_control_timing
    from embodichain.lab.gym.utils.gym_utils import _physics_cfg_from_dict
    from embodichain.lab.sim.cfg.physics import _effective_newton_solver_type

    path = _deployment(target)
    data, _ = _newton_config(path)
    config = resolve_gym_components(data, base_dir=path.parent).config
    if config.get("physics") != "newton":
        raise ValueError(
            f"DexUni requires Newton. Found physics={config.get('physics')!r}."
        )
    physics = _physics_cfg_from_dict("newton", config.get("physics_config", {}))
    solver = _effective_newton_solver_type(physics.solver_cfg)
    if solver != "dexuni":
        raise ValueError(f"Expected composed DexUni. Found solver={solver!r}.")
    if type(physics.num_substeps) is not int or physics.num_substeps <= 0:
        raise ValueError("Expected a positive integer num_substeps.")
    info = _inspect_deployment(path, explain=True, selected_backend="newton")
    view = info["resolved_configuration"]
    timing = resolve_control_timing(
        physics.physics_dt,
        config["env"].get("sim_steps_per_control", 4),
        target_control_frequency=config["env"].get("target_control_frequency"),
    )
    effort = (config["robot"].get("joint_drive_props") or {}).get("max_effort")
    rules = effort if isinstance(effort, dict) else {"*": effort}
    return {
        "environment_id": info["environment_id"],
        "components": view["components"],
        "program_fingerprint": info["program_fingerprint"],
        "execution": info["execution"],
        "effect_assurance": next(
            item["value"]
            for item in view["parameters"]
            if item["scope"] == "execution_policy"
            and item["path"] == ["effect_assurance"]
        ),
        "semantic_calls": info["semantic_calls"],
        "rigid_bindings": {
            item["entity_id"]: item.get("simulation_uid", item["entity_id"])
            for item in info["scene_binding"].get("rigid_objects", [])
        },
        "physics": info["physics"],
        "solver": solver,
        "physics_config": {
            "physics_dt": physics.physics_dt,
            "num_substeps": physics.num_substeps,
            **config.get("physics_config", {}),
        },
        "control_dt": timing.step_dt,
        "substep_dt": timing.physics_dt / physics.num_substeps,
        "zero_effort_rules": [key for key, value in rules.items() if value == 0],
        "robot": config["robot"],
        "rigid_object": config.get("rigid_object", []),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", help="Exact environment ID or deployment path.")
    args = parser.parse_args()
    try:
        with redirect_stdout(sys.stderr):
            summary = _inspect(args.task)
        print(json.dumps(summary, indent=2, allow_nan=False))
    except Exception as error:
        parser.error(str(error))
