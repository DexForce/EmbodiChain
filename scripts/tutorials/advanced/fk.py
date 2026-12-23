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

"""Fit Panda joints from tool positions through a fixed kinematic chain."""

from __future__ import annotations

from pathlib import Path
import torch
from torch import nn
from embodichain.compute.kinematics import SerialChainKinematics
from embodichain.data import get_data_path
from embodichain.learning.layers import DifferentiableFKLayer


def main() -> None:
    """Supervise a joint predictor only with Cartesian position error."""
    torch.manual_seed(7)
    urdf = Path(get_data_path("Franka/Panda/PandaWithHand.urdf"))
    chain = SerialChainKinematics.from_urdf(urdf.read_text(), "fr3_hand_tcp", "base")
    fk = DifferentiableFKLayer(chain)
    home = torch.tensor([[0.0, -0.569, 0.0, -2.810, 0.0, 3.037, 0.741]])
    samples = home + 0.1 * (2 * torch.rand(160, 7) - 1)
    goals = fk(samples)[:, :3, 3].detach()
    displacement = (goals - fk(home)[:, :3, 3]) / 0.1
    predictor = nn.Sequential(nn.Linear(3, 32), nn.Tanh(), nn.Linear(32, 7), nn.Tanh())
    optimizer = torch.optim.Adam(predictor.parameters(), lr=0.01)
    for step in range(101):
        q = home + 0.2 * predictor(displacement)
        position = fk(q)[:, :3, 3]
        error = (position - goals).norm(dim=1)
        if step % 25 == 0:
            print(
                f"Step {step}: held-out distance {1000*error[128:].mean().item():.2f} mm"
            )
        if step < 100:
            optimizer.zero_grad()
            error[:128].square().mean().backward()
            optimizer.step()


if __name__ == "__main__":
    main()
