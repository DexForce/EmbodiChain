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

"""Contact defaults for the two standalone Robotiq parallelogram hands."""

from __future__ import annotations

from collections.abc import Mapping
import re

from embodichain.lab.sim.cfg import LinkPhysicsOverrideCfg, RigidBodyPhysicsCfg
from embodichain.lab.sim.cfg.gripper import ParallelJawGripperCfg

__all__ = []


def _configure_pad_contacts(
    hand: ParallelJawGripperCfg, init_dict: dict | None, attrs: RigidBodyPhysicsCfg
) -> None:
    # Keep the parallelogram aligned under load and limit pad compression.
    hand.root_props.newton_mimic_solref = (0.005, 1.0)
    hand.root_props.newton_mimic_solimp = (0.999, 0.9999, 0.001, 0.5, 2.0)
    # Existing user groups own their selected links. Same-name overrides
    # still merge into this preset through merge_robot_cfg.
    pads = list(hand.pad_links or ())
    groups = (init_dict or {}).get("link_attrs")
    if isinstance(groups, Mapping):
        for name, group in groups.items():
            if name == "newton_gripper_contacts":
                continue
            patterns = (
                group.get("link_names_expr", ())
                if isinstance(group, Mapping)
                else getattr(group, "link_names_expr", ())
            )
            if isinstance(patterns, str):
                patterns = [patterns]
            pads = [
                pad
                for pad in pads
                if not any(re.fullmatch(pattern, pad) for pattern in patterns)
            ]
    if not pads:
        return
    hand.link_attrs = {
        "newton_gripper_contacts": LinkPhysicsOverrideCfg(
            link_names_expr=pads,
            attrs=attrs,
        ),
    }
