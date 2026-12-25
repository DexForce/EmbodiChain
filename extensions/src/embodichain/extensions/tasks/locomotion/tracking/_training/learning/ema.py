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

"""Actor averaging and the single evaluation weight selection rule."""

from __future__ import annotations

import torch

__all__: list[str] = []


def build_ema(
    actor: torch.nn.Module, cfg: dict
) -> torch.optim.swa_utils.AveragedModel | None:
    """Copy the actor only after the initial weight projection."""
    if not cfg["enabled"]:
        return None
    return torch.optim.swa_utils.AveragedModel(
        actor,
        use_buffers=cfg["use_buffers"],
        multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(cfg["decay"]),
    )


def update_ema(
    ema: torch.optim.swa_utils.AveragedModel | None,
    actor: torch.nn.Module,
    *,
    skipped: bool,
) -> None:
    """Average successful projected steps, excluding failed optimizer attempts."""
    if ema is not None and not skipped:
        ema.update_parameters(actor)


def evaluation_weights(
    policy: dict, cfg: dict, ema: dict | None, updates: int, skipped: int
) -> dict:
    """Validate EMA state and select exactly the same actor for exports and full runs."""
    if not 0 <= skipped <= updates or cfg["enabled"] != (ema is not None):
        raise ValueError("Averaged actor state differs from the training recipe")
    if ema is None:
        return policy
    successful = updates - skipped
    expected = {
        "module." + k.removeprefix("actor."): k
        for k in policy
        if k.startswith("actor.")
    }
    if (
        not expected
        or ema.keys() != expected.keys() | {"n_averaged"}
        or ema["n_averaged"].item() != successful
    ):
        raise ValueError(
            "Averaged actor parameters, buffers or successful update count differ"
        )
    weights = policy.copy()
    for key, live in expected.items():
        if ema[key].shape != policy[live].shape or ema[key].dtype != policy[live].dtype:
            raise ValueError(f"Averaged actor tensor mismatch for {live}")
        if successful and cfg["evaluation"] == "ema":
            weights[live] = ema[key]
    return weights
