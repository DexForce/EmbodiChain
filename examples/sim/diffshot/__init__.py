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

"""DiffShot DexUni differentiable humanoid basketball simulation and showcase."""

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
from .diff_contact_bench import run_contact_adjoint_benchmark
from .diff_hands_studio import (
    DEFAULT_HERO_SPOT,
    INSPIRE_CONTACT_LINK_SUFFIXES,
    INSPIRE_LEFT_GUIDE_QPOS,
    INSPIRE_RIGHT_SHOOT_QPOS,
    add_performance_studio_lighting,
    add_performance_studio_visuals,
    build_hands_comparison_sheet,
    build_max_quality_studio_rt_cfg,
    compose_g1_inspire_shooting_usd,
    optimize_and_validate_hand_variant,
    render_hand_studio_demo,
)
from .diff_mpc_shoot import (
    DEFAULT_MPC_G1_SPOTS,
    run_g1_shooting_mpc_verification,
)
from .diff_overhead_16spot import (
    DiffShotSpot,
    OVERHEAD_16_SPOTS,
    PELVIS_HEIGHT_M,
    UPPER_START_IDX,
    build_stable_shot_pocket_qpos,
    replay_and_record_overhead_16spots,
    run_overhead_16spot_optimization,
)
from .diff_rl_env import (
    DiffShotShootRLCfg,
    DiffShotShootRLEnv,
    build_diffshot_rl_env_cfg,
)
from .diff_rl_train import (
    evaluate_diffshot_rl_policy,
    load_diffshot_rl_bundle,
    train_diffshot_rl_policy,
)
from .director_demo import (
    DirectorCamera,
    assemble_final_film,
    render_bullettime_cable_act,
    render_compare_cut,
    render_hero_acts,
    render_lookdev_stills,
    render_wall_act,
    simulate_wave_cable_net,
)
from .env import DiffShotBasketballEnv, DiffShotStepTelemetry
from .scene import (
    DiffShotSceneCfg,
    DiffShotSceneHandles,
    build_dexuni_physics_cfg,
    build_diffshot_scene,
)
from .scoring import (
    HoopGeometryCfg,
    SHOT_TYPE_BANK,
    SHOT_TYPE_NONE,
    SHOT_TYPE_RIM_IN,
    SHOT_TYPE_SWISH,
    ShotScoreTracker,
    audit_ballistic_shot,
    compute_min_rim_clearance_m,
    sample_shooting_spots,
    solve_ballistic_velocity,
    solve_bank_shot_velocity,
    solve_pass_velocity,
)

__all__ = [
    "ARENA_TEXTURE_CACHE_DIR",
    "DEFAULT_HERO_SPOT",
    "DEFAULT_MPC_G1_SPOTS",
    "DiffShotBasketballEnv",
    "DiffShotSceneCfg",
    "DiffShotSceneHandles",
    "DiffShotShootRLCfg",
    "DiffShotShootRLEnv",
    "DiffShotSpot",
    "DiffShotStepTelemetry",
    "DirectorCamera",
    "HoopGeometryCfg",
    "INSPIRE_CONTACT_LINK_SUFFIXES",
    "INSPIRE_LEFT_GUIDE_QPOS",
    "INSPIRE_RIGHT_SHOOT_QPOS",
    "OVERHEAD_16_SPOTS",
    "PELVIS_HEIGHT_M",
    "SHOT_TYPE_BANK",
    "SHOT_TYPE_NONE",
    "SHOT_TYPE_RIM_IN",
    "SHOT_TYPE_SWISH",
    "ShotScoreTracker",
    "UPPER_START_IDX",
    "add_deformable_cable_net",
    "add_enriched_arena_lighting",
    "add_enriched_arena_visuals",
    "add_performance_studio_lighting",
    "add_performance_studio_visuals",
    "assemble_final_film",
    "audit_ballistic_shot",
    "build_basketball_material",
    "build_dexuni_physics_cfg",
    "build_diffshot_rl_env_cfg",
    "build_diffshot_scene",
    "build_hands_comparison_sheet",
    "build_max_quality_studio_rt_cfg",
    "build_offline_rt_render_cfg",
    "build_stable_shot_pocket_qpos",
    "compose_g1_inspire_shooting_usd",
    "compute_min_rim_clearance_m",
    "ensure_arena_textures",
    "evaluate_diffshot_rl_policy",
    "load_diffshot_rl_bundle",
    "optimize_and_validate_hand_variant",
    "render_bullettime_cable_act",
    "render_compare_cut",
    "render_hand_studio_demo",
    "render_hero_acts",
    "render_lookdev_stills",
    "render_wall_act",
    "replay_and_record_overhead_16spots",
    "run_contact_adjoint_benchmark",
    "run_g1_shooting_mpc_verification",
    "run_overhead_16spot_optimization",
    "sample_shooting_spots",
    "simulate_wave_cable_net",
    "solve_ballistic_velocity",
    "solve_bank_shot_velocity",
    "solve_pass_velocity",
    "train_diffshot_rl_policy",
]
