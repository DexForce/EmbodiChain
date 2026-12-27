# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers.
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

"""DiffShot Stage-1 DexUni basketball simulation scene, environment, and preview."""

from __future__ import annotations

from .arena_assets import (
    ARENA_TEXTURE_CACHE_DIR,
    add_deformable_cable_net,
    add_enriched_arena_lighting,
    add_enriched_arena_visuals,
    build_basketball_material,
    build_offline_rt_render_cfg,
    ensure_arena_textures,
)
from .diff_generalization import (
    LEVEL1_16_SPOTS,
    replay_and_record_physical_rollouts,
    run_level1_16spot_optimization,
)
from .diff_mpc_shoot import (
    DEFAULT_MPC_G1_SPOTS,
    run_g1_shooting_mpc_verification,
)
from .diff_overhead_16spot import (
    OVERHEAD_16_SPOTS,
    build_stable_shot_pocket_qpos,
    replay_and_record_overhead_16spots,
    run_overhead_16spot_optimization,
)
from .diff_traj_opt import (
    DEFAULT_SPOTS,
    DiffShotSpot,
    build_cradle_qpos,
    load_opt_result,
    optimize_shooting_trajectories,
    save_opt_result,
    validate_and_render_shots,
)
from .director_demo import (
    DirectorCamera,
    assemble_final_film,
    render_bullettime_cable_act,
    render_hero_acts,
    render_lookdev_stills,
    render_wall_act,
    simulate_wave_cable_net,
)
from .env import DiffShotBasketballEnv, DiffShotStepTelemetry
from .scene import (
    DiffShotSceneCfg,
    DiffShotSceneHandles,
    build_diffshot_scene,
    build_dexuni_physics_cfg,
)
from .scoring import (
    HoopGeometryCfg,
    SHOT_TYPE_BANK,
    SHOT_TYPE_NONE,
    SHOT_TYPE_RIM_IN,
    SHOT_TYPE_SWISH,
    ShotScoreTracker,
    sample_shooting_spots,
    solve_ballistic_velocity,
    solve_bank_shot_velocity,
    solve_pass_velocity,
)

__all__ = [
    "ARENA_TEXTURE_CACHE_DIR",
    "DiffShotBasketballEnv",
    "DiffShotSceneCfg",
    "DiffShotSceneHandles",
    "DiffShotStepTelemetry",
    "DEFAULT_MPC_G1_SPOTS",
    "DEFAULT_SPOTS",
    "DiffShotSpot",
    "DirectorCamera",
    "HoopGeometryCfg",
    "LEVEL1_16_SPOTS",
    "OVERHEAD_16_SPOTS",
    "SHOT_TYPE_BANK",
    "SHOT_TYPE_NONE",
    "SHOT_TYPE_RIM_IN",
    "SHOT_TYPE_SWISH",
    "ShotScoreTracker",
    "add_deformable_cable_net",
    "add_enriched_arena_lighting",
    "add_enriched_arena_visuals",
    "assemble_final_film",
    "build_diffshot_scene",
    "build_basketball_material",
    "build_cradle_qpos",
    "build_dexuni_physics_cfg",
    "build_offline_rt_render_cfg",
    "build_stable_shot_pocket_qpos",
    "ensure_arena_textures",
    "load_opt_result",
    "optimize_shooting_trajectories",
    "render_bullettime_cable_act",
    "render_hero_acts",
    "render_lookdev_stills",
    "render_wall_act",
    "replay_and_record_overhead_16spots",
    "replay_and_record_physical_rollouts",
    "run_g1_shooting_mpc_verification",
    "run_level1_16spot_optimization",
    "run_overhead_16spot_optimization",
    "sample_shooting_spots",
    "save_opt_result",
    "simulate_wave_cable_net",
    "solve_ballistic_velocity",
    "solve_bank_shot_velocity",
    "solve_pass_velocity",
    "validate_and_render_shots",
]
