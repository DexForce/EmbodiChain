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

"""Adapt the rigid manipulation executor to the benchmark record contract."""

from __future__ import annotations

from collections.abc import Callable
import json
from pathlib import Path
from typing import Any

from .contracts import (
    MethodSpec,
    RunProvenance,
    RunRecord,
    SuiteSpec,
    TaskSpec,
    VALID_RUNTIME_BACKENDS,
    json_safe,
)
from .evaluators.fidelity import build_unrun_fidelity_record

__all__: list[str] = []


def _worker(spec_path: Path) -> None:
    try:
        from examples.learning.diff_mujoco_rl.benchmark_manipulation import run_case
    except ModuleNotFoundError as exc:
        if exc.name == "examples" or (exc.name or "").startswith("examples."):
            raise RuntimeError(
                "Run the manipulation suite from an EmbodiChain checkout with "
                "examples/learning/diff_mujoco_rl/benchmark_manipulation.py."
            ) from exc
        raise

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    spec["work_dir"] = spec_path.parent / "work"
    spec["work_dir"].mkdir()
    if spec["checkpoint"] is not None:
        spec["checkpoint"] = Path(spec["checkpoint"])
    result = run_case(**spec)
    (spec_path.parent / "result.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )


def _run_case(
    task: TaskSpec,
    method: MethodSpec,
    suite: SuiteSpec,
    metadata: dict[str, Any],
    *,
    output_dir: Path,
    seed: int,
    checkpoint: Path | None,
    device: str,
    run_worker: Callable[[str, Path], None],
) -> dict[str, Any]:
    root = output_dir / task.task_id / method.method_id / f"seed_{seed}"
    root.mkdir(parents=True, exist_ok=False)
    spec_path = root / "spec.json"
    request = dict(
        task=task.task_id,
        method=method.method_id,
        seed=seed,
        device=device,
        eval_only=checkpoint is not None,
        checkpoint=str(checkpoint) if checkpoint is not None else None,
        eval_seed=task.eval_seed,
        eval_episodes=suite.eval_episodes,
        iterations=None,
        num_envs=None,
    )
    spec_path.write_text(json.dumps(request, indent=2), encoding="utf-8")
    fields = dict(
        task_id=task.task_id,
        env_id=task.env_id,
        family=task.family,
        track=task.track,
        method_id=method.method_id,
        method_family=method.family,
        seed=seed,
        fidelity=build_unrun_fidelity_record(task),
    )

    def provenance(data: dict[str, Any]) -> RunProvenance:
        return RunProvenance(
            git_sha=metadata.get("git_commit"),
            dexsim_version=metadata.get("dexsim_version"),
            torch_version=metadata.get("torch_version"),
            gpu_name=metadata.get("gpu_name"),
            num_envs=data.get("num_envs"),
            horizon_h=data.get("horizon_h"),
            runtime_backend=data.get("runtime_backend", "eager"),
            model_seed=seed,
            rollout_seed=seed,
            eval_seed=task.eval_seed,
            val_seed=data.get("val_seed"),
            selection_protocol=suite.selection_protocol,
        )

    try:
        run_worker("--_manipulation-worker", spec_path)
        data = json.loads((root / "result.json").read_text(encoding="utf-8"))
        primary = data["primary_success_rate"]
        strict = data.get("strict_success_rate")
        if not 0 <= primary <= 1 or (strict is not None and not 0 <= strict <= 1):
            raise ValueError("Success rates must lie in [0, 1].")
        backend = data.get("runtime_backend", "eager")
        if backend not in VALID_RUNTIME_BACKENDS:
            raise ValueError(f"Unknown runtime backend {backend!r}.")
        record = RunRecord(
            **fields,
            runtime_backend=backend,
            status="passed" if primary >= suite.success_threshold else "completed",
            provenance=provenance(data),
            primary_success_rate=primary,
            strict_success_rate=strict,
            specialist_metrics=data.get("specialist_metrics", {}),
            total_steps=data.get("total_steps", 0),
            wall_time_s=data.get("wall_time_s", 0.0),
            training_sps=data.get("training_sps"),
            peak_vram_mb=data.get("peak_vram_mb"),
            avg_return=data.get("avg_return"),
            avg_episode_length=data.get("avg_episode_length"),
            checkpoint_tag="external" if checkpoint else "latest",
            checkpoint_path=(
                str(checkpoint) if checkpoint else data.get("checkpoint_path")
            ),
        ).to_dict()
    except Exception as exc:
        record = RunRecord(
            **fields,
            provenance=provenance({}),
            runtime_backend="eager",
            status="crashed",
            error=str(exc),
            checkpoint_tag="external" if checkpoint else "latest",
            checkpoint_path=str(checkpoint) if checkpoint else None,
        ).to_dict()
    (root / "run_record.json").write_text(
        json.dumps(json_safe(record), indent=2), encoding="utf-8"
    )
    return record
