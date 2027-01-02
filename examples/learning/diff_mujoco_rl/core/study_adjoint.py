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


"""Record per-substep adjoints without changing the backward pass."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import torch

__all__ = []


class _AdjointTrace:
    def __init__(self, folder: Path, horizon: int = 16) -> None:
        self.horizon = horizon
        self.folder = folder
        self.saved = 0
        self._clear()

    def _clear(self):
        self.actions = []
        self.snap = None
        self.flags = []
        self.peaks = []
        self.names = []
        self.indices = []

    def start(self, env: object, action: torch.Tensor) -> None:
        if env.interactions == env.num_envs:
            # Ignore the one-step kernel warmup that precedes collector.reset.
            self._clear()
        if not self.actions:
            ts, meta = env.capture_checkpoint_state()
            self.snap = tuple(t.detach().clone() for t in ts), meta
        self.actions.append(action.detach())

    def watch(self, name: str, value: torch.Tensor | None) -> None:
        if value is None or not value.requires_grad:
            return
        index = len(self.flags)

        def collect(gradient):
            if gradient is None:
                return  # Unused outputs of the native multi-output step.
            # Keep the device scalar until the end of the update.
            self.peaks.append(gradient.detach().abs().amax())
            self.indices.append(index)
            self.names.append(name)

        value.register_hook(collect)

    def observe(
        self,
        engine: object,
        st: torch.Tensor,
        contacts: torch.Tensor,
        wrench: torch.Tensor | None,
    ) -> None:
        self.watch("state", st)
        self.watch("contact", contacts)
        self.watch("wrench", wrench)
        self.flags.append((engine.last_adjoint_valid, engine.last_invalid_reason))

    def finish(self, steps: int, record: dict) -> dict:
        if len(self.actions) != self.horizon or not self.flags or not self.peaks:
            raise RuntimeError("missing physical substeps")
        valid, reason = map(torch.stack, zip(*self.flags))
        bad = (~valid).nonzero().cpu().numpy()
        peaks = torch.stack(self.peaks).cpu().numpy()
        nonfinite = ~np.isfinite(peaks)
        row = dict(invalid_substeps=len(bad), hook_nonfinite=int(nonfinite.sum()))
        if len(bad):
            ids, counts = np.unique(reason[~valid].cpu().numpy(), return_counts=True)
            row["invalid_reasons"] = {str(k): int(n) for k, n in zip(ids, counts)}
            row["first_invalid"] = bad[0].tolist()
        if nonfinite.any():
            k = int(nonfinite.argmax())
            row["first_backward_nonfinite"] = [self.names[k], self.indices[k]]
        for label in ("state", "ctrl", "wrench", "contact"):
            subset = peaks[(np.asarray(self.names) == label) & ~nonfinite]
            row[label + "_peak"] = float(subset.max()) if subset.size else None
        abnormal = (
            len(bad)
            or nonfinite.any()
            or record.get("action_adjoint_nonfinite_fraction", 0)
        )
        if abnormal and self.saved < 4:
            torch.save(
                dict(
                    start=self.snap,
                    actions=torch.stack(self.actions),
                    valid=valid,
                    reason=reason,
                    hooks=list(zip(self.names, self.indices, peaks.tolist())),
                ),
                self.folder / f"replay_{steps}.pt",
            )
            self.saved += 1
        self._clear()
        return row
