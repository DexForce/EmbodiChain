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

"""Use OpenArm to lift a 50 mm cube and hold it for the last 25 steps."""

from __future__ import annotations

from embodichain.lab.gym.utils.registration import register_env

from ._diff_lift import TableLiftEnv

__all__ = ["DiffOpenarmEnv"]


@register_env("DiffOpenarm-v1", supports_rl=True, supports_handwritten_demo=False)
class DiffOpenarmEnv(TableLiftEnv):
    """Use OpenArm to lift a 50 mm cube and hold it for the last 25 steps."""

    _model = "diff_openarm/openarm.urdf"
    _hold_steps = 25
    _spread = 0.012
    _pad_offset = (0.0, 0.0, 0.08)
    _pad_half = 0.005

    # Calibrated with 17 evenly spaced vertical IK poses from 155 mm to 26.0 mm.
    # The last three postures seed the early curriculum. The action center and
    # scale come from all 17 static gravity-balanced position targets.
    _home = (
        1.3821454,
        0.862699509,
        -1.394449,
        1.20078599,
        1.4499712,
        -0.328135073,
        -1.55579412,
    )
    _starts = (
        (
            1.0740304,
            0.695519686,
            -1.4246732,
            0.904737532,
            1.456429,
            -0.202646136,
            -1.19117236,
        ),
        (
            1.09054542,
            0.713795543,
            -1.42316377,
            0.937734425,
            1.45668709,
            -0.217145264,
            -1.21229029,
        ),
        (
            1.10750484,
            0.730806887,
            -1.42159629,
            0.968291342,
            1.45685554,
            -0.230477482,
            -1.23363864,
        ),
    )
    _center = (
        1.23497486,
        0.800767899,
        -1.40512931,
        1.08884895,
        1.45488131,
        -0.281110436,
        -1.36936975,
    )
    _scale = (
        0.22058779,
        0.162228286,
        0.0764362216,
        0.243002415,
        0.06497401,
        0.138445824,
        0.246425688,
    )
