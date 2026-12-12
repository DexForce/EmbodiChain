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

"""Audit locomotion data and calibrate policy action ranges on training worlds."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from newton_neural.data import TrajectoryDataset
from newton_neural.models import NeRDBase

from embodichain.extensions.tasks.locomotion.velocity.contracts.anymal_c.config import (
    load_config,
)

from ._artifacts import split_worlds, write_report


def write_coverage(output: Path, *, lower_quantile: float = 0.01) -> dict[str, Any]:
    if not 0 < lower_quantile < 0.5:
        raise ValueError("The lower action quantile must be between 0 and 0.5")
    dataset = TrajectoryDataset(output / "data")
    system = NeRDBase.load(output / "untrained.pt", device="cpu").system
    config = load_config()
    order = [
        system.spec.actuated_joint_labels.index(name) for name in config.joint_names
    ]
    foot_names = config.data["robot"]["frames"]["foot_link_names"]
    foot_ids = [system.spec.body_labels.index(name) for name in foot_names]
    train_end, _ = split_worlds(dataset.world_count)

    speeds, yaw_rates, targets = [], [], []
    foot_changes = np.zeros(len(foot_ids), dtype=np.int64)
    last_contact = last_valid = None
    world_start = 0
    world_count = 0
    episodes = 0
    for index, shard in enumerate(dataset.shards):
        if not shard["continues"]:
            world_start += world_count
            world_count = shard["world_count"]
            last_contact = last_valid = None
        fields = dataset.arrays(index)
        valid = fields["valid"]
        twist = fields["joint_qd"][valid]
        speeds.append(np.linalg.norm(twist[:, :2], axis=1))
        yaw_rates.append(np.abs(twist[:, 5]))
        count = min(world_count, max(0, train_end - world_start))
        targets.append(fields["joint_target_q"][:count][valid[:count]][:, order])

        touching = np.stack(
            [(fields["contact_links"] == link).any(axis=-1) for link in foot_ids],
            axis=-1,
        )
        start = fields["episode_start"]
        episodes += int(start.sum())
        connected = valid[:, 1:] & valid[:, :-1] & ~start[:, 1:]
        foot_changes += (
            (touching[:, 1:] != touching[:, :-1]) & connected[..., None]
        ).sum(axis=(0, 1))
        if last_contact is not None:
            connected = valid[:, 0] & last_valid & ~start[:, 0]
            foot_changes += ((touching[:, 0] != last_contact) & connected[:, None]).sum(
                axis=0
            )
        last_contact, last_valid = touching[:, -1].copy(), valid[:, -1].copy()

    speed, yaw, target = map(np.concatenate, (speeds, yaw_rates, targets))
    if not len(speed) or not len(target):
        raise ValueError(
            "Coverage requires valid trajectories and valid training-world targets"
        )
    quantiles = [lower_quantile, 1 - lower_quantile]
    target_bounds = np.quantile(target, quantiles, axis=0)
    bounds = (target_bounds - np.asarray(config.default_joint_position)) / np.asarray(
        config.action_scale
    )
    result = {
        "valid_frames": len(speed),
        "worlds": dataset.world_count,
        "episode_starts": episodes,
        "training_worlds_for_bounds": train_end,
        "training_frames_for_bounds": len(target),
        "base_xy_speed_m_s_p50_p90_p99_max": np.quantile(
            speed, [0.5, 0.9, 0.99, 1.0]
        ).tolist(),
        "base_xy_speed_m_s_bin_edges": [0.0, 0.25, 0.5, 1.0],
        "base_xy_speed_m_s_histogram": np.histogram(
            speed, [0.0, 0.25, 0.5, 1.0, np.inf]
        )[0].tolist(),
        "abs_yaw_rate_rad_s_p50_p90_p99_max": np.quantile(
            yaw, [0.5, 0.9, 0.99, 1.0]
        ).tolist(),
        "contact_input_foot_link_transitions": dict(
            zip(foot_names, foot_changes.tolist(), strict=True)
        ),
        "joint_names": list(config.joint_names),
        "target_quantiles": quantiles,
        "target_bounds_rad": target_bounds.tolist(),
        "normalized_bounds": bounds.tolist(),
    }
    write_report(output / "coverage.json", result)
    return result
