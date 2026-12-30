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

"""Cross-simulator physical fidelity contract (e.g. DexSim vs Isaac Lab)."""

from __future__ import annotations

from ..contracts import FidelityRecord, TaskSpec

__all__ = ["build_unrun_fidelity_record"]


def build_unrun_fidelity_record(
    task: TaskSpec,
    *,
    reason: str = "External reference simulator (Isaac Lab) is not configured in this run.",
) -> FidelityRecord:
    """Return an explicit ``not_run`` fidelity record without counting as zero."""
    return FidelityRecord(
        status="not_run",
        reference_engine="isaac_lab",
        reference_task_id=task.isaac_reference_id,
        notes=reason,
    )
