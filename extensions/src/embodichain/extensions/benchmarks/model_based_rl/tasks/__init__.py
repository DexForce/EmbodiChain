# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""Benchmark-owned environments for the Model-Based RL benchmark suite."""

from __future__ import annotations

import importlib

__all__ = ["register_tasks"]

_TASK_MODULES: tuple[str, ...] = (
    # balance_flight
    "embodichain.extensions.benchmarks.model_based_rl.tasks.balance_flight.diff_cartpole",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.balance_flight.diff_cartpole_camera",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.balance_flight.diff_cartpole_showcase",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.balance_flight.diff_double_pendulum",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.balance_flight.diff_fourbar_pole",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.balance_flight.diff_arl_hover",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.balance_flight.diff_arl_nav",
    # locomotion
    "embodichain.extensions.benchmarks.model_based_rl.tasks.locomotion.diff_ant",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.locomotion.diff_humanoid",
    # articulated_manipulation
    "embodichain.extensions.benchmarks.model_based_rl.tasks.articulated_manipulation.diff_openarm_drawer",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.articulated_manipulation.diff_franka_drawer",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.articulated_manipulation.diff_so101_keyboard",
    # free_object_manipulation
    "embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_cube",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_openarm",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_sheet",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_inhand_cube",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_bimanual_flip",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_allegro_reorient",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_shadow_reorient",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_shadow_reorient_camera",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_shadow_handover",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_kuka_allegro_lift",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_kuka_allegro_lift_camera",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_kuka_allegro_reorient",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_kuka_allegro_reorient_camera",
    # assembly
    "embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_nist",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_nut",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_forge_gear",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_forge_nut",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_pin",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_forge_pin",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_disassemble",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_automate",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_rizon4s",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_ur10e_140",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_ur10e_85",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_gear",
    "embodichain.extensions.benchmarks.model_based_rl.tasks.assembly.diff_peg_insert",
)


def register_tasks() -> tuple[str, ...]:
    """Import all benchmark-owned task modules so ``@register_env`` runs.

    Invoked automatically by ``embodichain.init`` hooks (used by
    ``embodichain train-rl`` and ``embodichain eval-policy``) and explicitly by
    the Model-Based RL benchmark CLI without exposing benchmark-only suites in
    the product task catalog (``portfolio.yaml``).

    Returns:
        Imported task module paths in registration order.
    """
    for module_name in _TASK_MODULES:
        importlib.import_module(module_name)
    return _TASK_MODULES
