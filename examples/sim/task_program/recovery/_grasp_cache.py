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

"""Prepare the native grasp artifacts used by the recovery examples."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from embodichain.lab.gym.envs import EmbodiedEnv

__all__ = ["prepare_initial_grasps"]


def prepare_initial_grasps(env: EmbodiedEnv) -> None:
    """Prepare physical grasp labels for the program's first invocation.

    Args:
        env: Initialized environment with a configured Task Program."""
    import torch

    from embodichain.lab.sim.atomic_skills._grasp_selection import prepare_grasp_request

    adapter = env.task_program_adapter
    program = adapter.compile(env.cfg.task_program)
    assembly = adapter.assemble_runtime(program.integration)
    analysis = program.preflight_analyses()[0]
    workflow = assembly.compiler.analyze(
        analysis.calls, workflow_id=analysis.analysis_id, path=analysis.source_path
    )
    context = assembly.observation_provider.observe(assembly.runtime.task_state)
    invocation, _ = assembly.compiler.lower_invocation(
        workflow.calls[0],
        context,
        torch.ones_like(context.env_ids, dtype=torch.bool),
        path=analysis.source_path,
        invocation_id="recovery_example_prepare_grasps",
    )
    paths = prepare_grasp_request(
        assembly.engine.resolve(invocation),
        assembly.engine.grasp_pose_generators,
        context,
    )
    if not paths:
        raise RuntimeError(
            "The first invocation did not prepare physical grasp labels."
        )
