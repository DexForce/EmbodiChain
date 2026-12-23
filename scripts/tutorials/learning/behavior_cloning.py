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

"""Fit a proportional controller from a fixed table of position errors."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from embodichain.learning.sl import (
    LossResult,
    SupervisedBatch,
    SupervisedLearner,
    SupervisedTrainer,
    SupervisedTrainerCfg,
    TensorBatchSource,
)


class ActionLoss:
    """Measure how closely the student's command matches the expert label."""

    def compute_loss(self, model: nn.Module, batch: SupervisedBatch) -> LossResult:
        """Average across samples and action dimensions."""
        error = model(batch.inputs) - batch.targets
        return LossResult(error.square().mean(), weight=len(batch.targets))


def main() -> None:
    """Compare learned and expert corrections for an unseen error."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=60)
    args = parser.parse_args()
    torch.manual_seed(7)
    error = torch.linspace(-0.5, 0.5, 100).reshape(-1, 1)
    correction = (0.6 * error).clamp(-0.08, 0.08)
    source = TensorBatchSource(SupervisedBatch(inputs=error, targets=correction))
    policy = nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))
    learner = SupervisedLearner(
        policy, ActionLoss(), torch.optim.Adam(policy.parameters(), lr=0.01)
    )
    trainer = SupervisedTrainer(
        learner,
        source,
        SupervisedTrainerCfg(
            total_updates=args.updates, batch_size=32, output_dir=str(args.output)
        ),
        signature={"recipe": "angular-error-v1"},
    )
    probe = torch.tensor([[0.4]])
    print(f"Initial command: {policy(probe).item():.4f} rad")
    trainer.fit()
    print(f"Learned command: {policy(probe).item():.4f} rad, expert: 0.0800 rad")


if __name__ == "__main__":
    main()
