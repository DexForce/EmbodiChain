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

"""Build each benchmark variant before allocating the batched solver."""

from __future__ import annotations

import contextlib
import contextvars
from collections.abc import Iterator
import mujoco

__all__: list[str] = []
_scales = contextvars.ContextVar("scales", default=(1.0, 1.0))


@contextlib.contextmanager
def _variant(mass: float = 1.0, friction: float = 1.0) -> Iterator[None]:
    token = _scales.set((mass, friction))
    try:
        yield
    finally:
        _scales.reset(token)


def _model(xml: str) -> mujoco.MjModel:
    m = mujoco.MjModel.from_xml_string(xml)
    mass, friction = _scales.get()
    if mass != 1.0:
        m.body_mass[1:] *= mass
        m.body_inertia[1:] *= mass
        mujoco.mj_setConst(m, mujoco.MjData(m))
    m.geom_friction[:, :] *= friction
    return m
