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

"""Prepare physical grasp labels from the calls selected by a Gym deployment."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from embodichain.lab.sim.atomic_skills._grasp_selection import (
    SAMPLED_GRASP_SKILLS,
    _GraspLabelInput,
    _grasp_label_inputs,
)

if TYPE_CHECKING:
    from embodichain.lab.task_program import CompiledTaskProgram
    from embodichain.lab.task_program.integrations.environment import (
        TaskProgramRuntimeAssembly,
    )

__all__: list[str] = []


def _cohort_program_override(deployment: Path) -> str | None:
    """Select the Task Program that the deployment's cohort host will compile."""
    from embodichain.lab.expansion._job_config import (
        _decode_job,
        _has_job_mode,
        _load_expansion_declaration,
    )
    from embodichain.lab.expansion.configured import ExpansionRunCfg
    from embodichain.utils.utility import load_config

    task = load_config(deployment)
    if "expansion" in task:
        binding, _ = _load_expansion_declaration(
            task["expansion"], base_dir=deployment.parent
        )
        if _has_job_mode(binding):
            job = _decode_job(deployment, binding)
            if isinstance(job, ExpansionRunCfg):
                return job.program
    return None


def prepare_deployment_grasps(
    gym_config_path: str,
    physics: str | None,
    *,
    output_dir: Path | None = None,
) -> Iterator[tuple[str, str, Path]]:
    """Prepare the deployment's sampled grasps and report their hands, targets and paths."""
    with _deployment_program(gym_config_path, physics) as (assembly, program, recorded):
        yield from _prepare_program_grasps(
            assembly, program, output_dir=output_dir, recorded_refinements=recorded
        )


@contextmanager
def _deployment_program(
    gym_config_path: str, physics: str | None
) -> Iterator[tuple[TaskProgramRuntimeAssembly, CompiledTaskProgram, frozenset[int]]]:
    import gymnasium
    from embodichain.lab.gym.envs.managers.record import (
        record_camera_data,
        validation_cameras,
    )
    from embodichain.lab.gym.utils.gym_utils import (
        add_env_launcher_args_to_parser,
        build_env_cfg_from_args,
    )
    from embodichain.lab.gym.utils.registration import (
        discover_task_packages,
        execute_init_hooks,
    )
    from embodichain.lab.sim import SimulationManager
    from embodichain.utils.config_paths import resolve_config_path

    launcher = argparse.ArgumentParser(add_help=False)
    add_env_launcher_args_to_parser(launcher, require_gym_config=True)
    launcher.set_defaults(
        headless=True,
        num_envs=1,
        renderer="no-render",
        filter_dataset_saving=True,
        disable_sensor=True,
        physics=physics,
    )
    launch_args = launcher.parse_args(["--gym-config", gym_config_path])
    discover_task_packages()
    execute_init_hooks()
    launch_args.task_program = _cohort_program_override(
        resolve_config_path(gym_config_path).resolve()
    )
    cfg, gym_config, action_config = build_env_cfg_from_args(launch_args)
    # These event functors create their own cameras during world construction,
    # independently of the deployment's sensor acquisition setting.
    for name, event in vars(cfg.events).items():
        func = getattr(event, "func", None)
        if isinstance(func, type) and issubclass(
            func, (record_camera_data, validation_cameras)
        ):
            setattr(cfg.events, name, None)
    env = gymnasium.make(gym_config["id"], cfg=cfg, **action_config)
    try:
        adapter = env.unwrapped.task_program_adapter
        program = adapter.compile(cfg.task_program)
        assembly = adapter.assemble_runtime(program.integration)
        # Recorded fingers cannot adopt a width-derived command during
        # refinement. Select the same fixed label job as the runtime provider.
        # Configured prototypes are restricted to sequential programs.
        recorded = frozenset(
            source.call_index
            for source in adapter.configured_nominal_sources
            if getattr(source, "refinement", None) is not None
            and getattr(source, "gripper_mode", None) == "recorded"
        )
        yield assembly, program, recorded
    finally:
        env.unwrapped.close(exit_process=False)
        SimulationManager.flush_cleanup_queue()


def _prepare_program_grasps(
    assembly: TaskProgramRuntimeAssembly,
    program: CompiledTaskProgram,
    *,
    output_dir: Path | None = None,
    recorded_refinements: frozenset[int] = frozenset(),
) -> Iterator[tuple[str, str, Path]]:
    reported = set()
    for source in _program_grasp_inputs(
        assembly, program, recorded_refinements=recorded_refinements
    ):
        for path in source.prepare(output_dir):
            item = source.hand, source.target, path
            if item not in reported:
                reported.add(item)
                yield item
    if not reported and output_dir is not None:
        output_dir.expanduser().mkdir(parents=True, exist_ok=True)


def _program_grasp_inputs(
    assembly: TaskProgramRuntimeAssembly,
    program: CompiledTaskProgram,
    *,
    for_visualization: bool = False,
    recorded_refinements: frozenset[int] = frozenset(),
) -> Iterator[_GraspLabelInput]:
    engine = assembly.engine
    context = assembly.observation_provider.observe(assembly.runtime.task_state)
    eligible = torch.ones_like(context.env_ids, dtype=torch.bool)
    for analysis in program.preflight_analyses():
        workflow = assembly.compiler.analyze(
            analysis.calls, workflow_id=analysis.analysis_id, path=analysis.source_path
        )
        for index, call in enumerate(workflow.calls):
            if call.bound.linked.descriptor.skill_id not in SAMPLED_GRASP_SKILLS:
                continue
            invocation, _ = assembly.compiler.lower_invocation(
                call,
                context,
                eligible,
                path=analysis.source_path,
                invocation_id=f"{workflow.workflow_id}:{index}",
            )
            request = engine.resolve(invocation)
            yield from _grasp_label_inputs(
                request,
                engine.grasp_pose_generators,
                context,
                require_all_hands=True,
                recorded_hand=index in recorded_refinements,
                handover_from_held=call.handover_from_held,
                preview_skill=(
                    engine.skill_implementations[request.skill_id]
                    if for_visualization
                    else None
                ),
            )
