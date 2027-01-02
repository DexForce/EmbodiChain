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

"""Lift a rigid 6 mm plate with Panda and hold it for the last 15 steps."""

from __future__ import annotations

from embodichain.lab.gym.utils.registration import register_env

from ._diff_lift import TableLiftEnv

__all__ = ["DiffSheetEnv"]


@register_env("DiffSheet-v1", supports_rl=True, supports_handwritten_demo=False)
class DiffSheetEnv(TableLiftEnv):
    """Lift a rigid 6 mm plate with Panda and hold it for the last 15 steps."""

    _model = "diff_sheet/panda.urdf"
    _hold_steps = 15
    _spread = 0.009
    _pad_offset = (0.0, 0.004, 0.0445)
    _pad_half = 0.004
    _shift_z = 0.0135

    # Calibrated with 17 evenly spaced vertical IK poses from 155 mm to 16.5 mm.
    # The last three postures seed the early curriculum. The action center and
    # scale come from all 17 static gravity-balanced position targets.
    _home = (
        1.80854113e-05,
        0.0692900196,
        -1.78543851e-05,
        -2.49818873,
        2.27674491e-06,
        2.56747818,
        0.785396516,
    )
    _starts = (
        (
            1.14535596e-05,
            0.45397982,
            -8.53020538e-06,
            -2.45365167,
            1.61361349e-05,
            2.9076314,
            0.785386205,
        ),
        (
            1.2153133e-05,
            0.42790702,
            -9.36671859e-06,
            -2.46120882,
            1.555979e-05,
            2.88911581,
            0.785386682,
        ),
        (
            1.28517386e-05,
            0.401993334,
            -1.02174836e-05,
            -2.46814919,
            1.49093457e-05,
            2.87014246,
            0.785387218,
        ),
    )
    _center = (
        1.57302184e-05,
        0.217302039,
        0.000270919176,
        -2.4700675,
        0.000707020867,
        2.75039697,
        0.785391271,
    )
    _scale = (
        0.0600042753,
        0.255146235,
        0.0602196641,
        0.0917535424,
        0.0602787845,
        0.236409724,
        0.0600052439,
    )
