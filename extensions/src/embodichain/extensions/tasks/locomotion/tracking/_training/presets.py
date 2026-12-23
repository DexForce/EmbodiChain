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

"""Compose a robot-independent algorithm with a physical deployment.

All compact presets use physical collection counts and the same learning keys.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from embodichain.utils.config_paths import resolve_config_path
from embodichain.utils.utility import load_config
from .config import MIMIC_NORMALIZATION, normalize_recipe

__all__: list[str] = []

_ROOT = "embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking"


PRESETS = tuple(MIMIC_NORMALIZATION)


def _override(base: dict, values: dict, *, strict: bool = True) -> None:
    """Merge a partial block without dropping siblings or accepting typos."""
    for key, value in values.items():
        if strict and key not in base:
            raise ValueError(f"Unknown motion preset override {key!r}")
        if isinstance(base.get(key), dict):
            if not isinstance(value, dict):
                raise ValueError(f"Expected a mapping for {key}")
            _override(base[key], value, strict=strict)
        else:
            base[key] = value


def compose(recipe: dict[str, Any], directory: Path) -> dict[str, Any]:
    """Resolve one deployment and one preset. Complete recipes need no defaults."""
    selector = recipe.get("workflow", {})
    if "preset" not in selector:
        return normalize_recipe(recipe)
    preset = selector["preset"]
    if preset not in PRESETS:
        raise ValueError("Unknown motion tracking preset")
    presets = load_config(f"{_ROOT}/presets.yaml")
    data = presets["defaults"]
    _override(data, presets[preset], strict=False)
    overrides = deepcopy(recipe)
    trainer = overrides["trainer"]
    path = trainer.pop("gym_config")
    if not path.startswith("embodichain/"):
        resolved = resolve_config_path(path, base_dir=directory).resolve()
        packaged = resolve_config_path(f"{_ROOT}/catalog.yaml").resolve().parent
        path = (
            f"{_ROOT}/{resolved.name}" if resolved.parent == packaged else str(resolved)
        )
    gym = load_config(path)
    options = gym["env"]["extensions"]["motion_tracking"]
    layout = options.get(
        "state_layout", "packed" if gym["id"] == "DexForceH1MotionRL-v1" else "scene"
    )
    flow = data["workflow"]
    custom = overrides["workflow"]
    del custom["preset"]
    # Earlier selectors accepted the physical batch in workflow.
    for key, source, target in (
        ("num_envs", custom, trainer),
        ("seed", trainer, custom),
    ):
        if key in source:
            if key in target:
                raise ValueError(f"Specify {key} only once")
            target[key] = source.pop(key)
    if "mimic" in custom:
        raise ValueError("Choose a preset instead of overriding its mimic block")
    _override(data, overrides)
    if (
        data["policy"]["name"] != "motion_tracking"
        or data["algorithm"]["name"] != "apg_actor_critic"
    ):
        raise ValueError("Tracking preset conflicts with policy or algorithm")
    trainer = data["trainer"]
    if layout == "packed":
        trainer.update(
            gym_config=path,
            save_frequency_updates=round(5000 * flow["updates_per_collect"]),
        )
        flow.update(
            method="rwm",
            external_eval=not flow["eval_every"],
            action_adjoint_max_norm=0.1,
        )
    elif layout == "scene":
        if gym["id"] == "UnitreeG1MotionRL-v1":
            defaults = load_config(f"{_ROOT}/env.g1.newton.yaml")["env"]["extensions"][
                "motion_tracking"
            ]
            options = {**defaults, **options}
        trainer.update(
            learning_env=dict(
                name="MotionTrackingModelRL", cfg=dict(horizon=flow.pop("horizon"))
            ),
            rollout_mode="complete",
            deterministic_actions=True,
        )
        flow.update(
            kind="convergence",
            clips=options.get("clips"),
            warmup_updates=0,
            amp=data["policy"]["cfg"]["amp_bfloat16"],
            tf32=False,
            compile_mode="reduce-overhead",
            episode_context_in_info=False,
            log_every=50,
            task_options={
                k: options[k]
                for k in (
                    "reference_displacement",
                    "reference_orientation_history",
                    "full_reference_residual",
                    "xy_feedback",
                    "randomize_com_once",
                    "adaptive_sampling",
                    "reset_noise",
                    "domain_randomization",
                )
                if k in options
            },
            evaluate_final=False,
            collection_env=path,
            evaluation_env=path,
        )
    else:
        raise ValueError(f"Unknown motion state layout {layout!r}")
    return data
