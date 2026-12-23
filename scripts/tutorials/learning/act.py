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

"""Inspect the time axis of a visual action chunk with a small LeRobot ACT."""

from __future__ import annotations

import argparse
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy


def main() -> None:
    """Fit four synthetic visual targets and inspect the decoded sequence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chunk", type=int, default=4)
    args = parser.parse_args()
    if args.chunk < 1:
        parser.error("Choose a positive chunk length.")
    torch.manual_seed(7)
    camera = "observation.images.overhead"
    config = ACTConfig(
        input_features={
            camera: PolicyFeature(FeatureType.VISUAL, (3, 64, 64)),
            "observation.state": PolicyFeature(FeatureType.STATE, (1,)),
        },
        output_features={"action": PolicyFeature(FeatureType.ACTION, (1,))},
        chunk_size=args.chunk,
        n_action_steps=1,
        device="cpu",
        pretrained_backbone_weights=None,
        dim_model=64,
        n_heads=4,
        dim_feedforward=128,
        n_encoder_layers=1,
        use_vae=False,
    )
    # The bright stripe encodes a horizontal goal. Start every cursor at zero.
    goals = torch.tensor([-0.75, -0.25, 0.25, 0.75])
    x = torch.linspace(-1, 1, 64)
    stripes = (x - goals[:, None]).abs() < 0.06
    observations = {
        camera: stripes[:, None, None, :].expand(-1, 3, 64, -1).float(),
        "observation.state": torch.zeros(len(goals), 1),
    }
    times = torch.arange(1, args.chunk + 1) / args.chunk
    batch = {
        **observations,
        "action": goals[:, None, None] * times[:, None],
        "action_is_pad": torch.zeros(len(goals), args.chunk, dtype=torch.bool),
    }
    policy = ACTPolicy(config)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=0.0003)
    for _ in range(5):
        loss, _ = policy(batch)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        print(f"Training loss: {loss.item():.4f}")
    policy.eval()
    with torch.no_grad():
        commands = policy.predict_action_chunk(observations)
    print("Chunk shape", tuple(commands.shape))
    print("First target", batch["action"][0, :, 0].tolist())
    print("First prediction", commands[0, :, 0].tolist())


if __name__ == "__main__":
    main()
