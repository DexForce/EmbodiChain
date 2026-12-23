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

The public unit is a physical collection. Convert once to the original
checkpoint schemas at the boundary so existing runs remain resumable.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

from embodichain.utils.config_paths import resolve_config_path
from embodichain.utils.utility import load_config

__all__: list[str] = []

_ROOT = "embodichain/extensions/tasks/configs/tasks/locomotion/tracking/motion_tracking"


def compose(recipe: dict[str, Any], directory: Path) -> dict[str, Any]:
    """Expand a deployment selector, preserving already expanded legacy recipes."""
    selector = recipe.get("workflow", {})
    if "preset" not in selector:
        return deepcopy(recipe)
    preset = selector["preset"]
    if preset not in ("blinkmimic", "xmimic_v2"):
        raise ValueError("Unknown motion tracking preset")
    data = load_config(f"{_ROOT}/agents/{preset}.yaml")
    if (
        recipe["policy"]["name"] != data["policy"]["name"]
        or recipe["algorithm"]["name"] != data["algorithm"]["name"]
    ):
        raise ValueError("Tracking preset conflicts with policy or algorithm")
    path = recipe["trainer"]["gym_config"]
    if not path.startswith("embodichain/"):
        resolved = resolve_config_path(path, base_dir=directory).resolve()
        packaged = resolve_config_path(f"{_ROOT}/catalog.yaml").resolve().parent
        # Keep official deployments portable across worktrees and machines.
        path = (
            f"{_ROOT}/{resolved.name}" if resolved.parent == packaged else str(resolved)
        )
    gym = load_config(path)
    options = gym["env"]["extensions"]["motion_tracking"]
    layout = options.get(
        "state_layout", "packed" if gym["id"] == "DexForceH1MotionRL-v1" else "scene"
    )
    flow = data.pop("workflow")
    for name, value in selector.items():
        if name == "preset":
            continue
        if name not in flow or name == "mimic":
            raise ValueError(f"Unknown motion workflow override {name!r}")
        flow[name] = value
    count = flow.pop("collections")
    every = flow.pop("snapshot_every")
    rate = flow["updates_per_collect"]
    if min(count, every) < 1 or not 0 < rate <= 1:
        raise ValueError("Invalid physical collection schedule")
    if layout == "packed":
        # The packed driver can checkpoint only after a committed policy update.
        if any(abs(n * rate - round(n * rate)) > 1e-9 for n in (count, every)):
            raise ValueError(
                "Collection budget and snapshot interval must end on policy boundaries"
            )
        trainer = dict(
            gym_config=path,
            num_envs=flow.pop("num_envs"),
            seed=flow.pop("seed"),
            iterations=round(count * rate),
            save_frequency_updates=round(5000 * rate),
            workflow=flow,
        )
        flow.update(
            method="rwm",
            snapshot_updates=round(every * rate),
            external_eval=not flow["eval_every"],
            action_adjoint_max_norm=0.1,
        )
        return dict(trainer=trainer, **data)
    if layout != "scene":
        raise ValueError(f"Unknown motion state layout {layout!r}")
    # Untagged selector files refer to the historical managed deployment, whose
    # actor options originally lived in each algorithm recipe.
    source = options
    if gym["id"] == "UnitreeG1MotionRL-v1":
        source = load_config(f"{_ROOT}/env.g1.newton.yaml")["env"]["extensions"][
            "motion_tracking"
        ]
    task_options = {
        name: source[name]
        for name in (
            "reference_displacement",
            "reference_orientation_history",
            "full_reference_residual",
            "xy_feedback",
            "randomize_com_once",
            "adaptive_sampling",
            "reset_noise",
            "domain_randomization",
        )
        if name in source
    }
    trainer = dict(
        learning_env=dict(
            name="MotionTrackingModelRL", cfg=dict(horizon=flow.pop("horizon"))
        ),
        num_envs=flow.pop("learning_batch"),
        rollout_mode="complete",
        deterministic_actions=True,
    )
    flow.update(
        kind="convergence",
        clips=None,
        warmup_updates=0,
        iterations=count,
        save_every=every,
        utd=flow.pop("updates_per_collect"),
        lr=flow.pop("wm_learning_rate"),
        lr_final_frac=flow.pop("lr_final_fraction"),
        lr_decay_iters=flow.pop("lr_decay_steps"),
        amp=data["policy"]["cfg"]["amp_bfloat16"],
        tf32=False,
        compile_mode="reduce-overhead",
        episode_context_in_info=False,
        collect_det_frac=flow.pop("deterministic_fraction"),
        log_every=50,
        task_options=task_options,
        evaluate_final=False,
        collection_env=path,
        evaluation_env=path,
    )
    return dict(trainer=trainer, **data, workflow=flow)
