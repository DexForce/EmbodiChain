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

"""Configuration for DexUni cloth and soft-body connections and controls."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import numpy as np

from embodichain.utils import configclass

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import (
        ParticleCurveDriveControl,
        ParticleSeamReleaseControl,
    )
    from dexsim.spawn import AttachmentDesc

__all__: list[str] = []

_Selection = str | Sequence[int] | np.ndarray
_Points = Sequence[Sequence[float]] | np.ndarray


def _path(arena: str, uid: str) -> str:
    if not isinstance(uid, str) or not uid or "/" in uid or uid in {".", ".."}:
        raise ValueError(f"Expected an arena-local UID, got {uid!r}.")
    return f"{arena}/{uid}"


def _require_attachment_solver(solver_type: str | None, desc: AttachmentDesc) -> None:
    """Check the solver-specific limits of a creation-time attachment."""
    if solver_type == "dexuni":
        return
    if solver_type != "dexunicha":
        raise NotImplementedError(f"Attachment {desc.name!r} requires DexUni.")
    if desc.target_particles is None or desc.damping != 0:
        raise NotImplementedError(
            f"Attachment {desc.name!r}: DexUniCHA requires paired particles and damping=0."
        )
    if desc.rest_length == 0:
        raise ValueError(
            f"Attachment {desc.name!r}: DexUniCHA requires a positive rest length. "
            "Set UsdImportCfg.attachment_rest_lengths for an authored USD seam."
        )


@configclass
class DeformableAttachmentCfg:
    """Mount selected simulation nodes to a body/link or pair them with other nodes.

    Source and target are sibling UIDs in each arena. Particle selections preserve
    their authored order. Stiffness (N/m) and damping (N s/m) are totals distributed
    across the selected rows. Omit body points for a preload-free initial mount.
    """

    uid: str = MISSING
    source: str = MISSING
    target: str = MISSING
    particles: _Selection = MISSING
    stiffness: float = 1.0e4
    damping: float = 0.0
    link_name: str | None = None
    body_points: _Points | None = None
    weights: Sequence[float] | np.ndarray | None = None
    target_particles: _Selection | None = None

    def _descriptor(self) -> AttachmentDesc:
        try:
            from dexsim.spawn import AttachmentDesc
        except ImportError as exc:
            raise NotImplementedError(
                "This DexSim build lacks deformable attachments."
            ) from exc

        return AttachmentDesc(
            name=self.uid,
            source=self.source,
            target=self.target,
            particles=self.particles,
            target_particles=self.target_particles,
            link_name=self.link_name,
            body_points=self.body_points,
            stiffness=self.stiffness,
            damping=self.damping,
            weights=self.weights,
            per_env=True,
        )


@configclass
class ParticleSeamReleaseCfg:
    """Release ordered springs within one particle set.

    Supply an attachment UID for the entire named seam, or a source UID with two
    ordered selections for an explicit subset. An episode reset closes the seam.
    """

    uid: str = MISSING
    attachment: str | None = None
    source: str | None = None
    particles: _Selection | None = None
    target_particles: _Selection | None = None

    def _control(self, arena: str) -> ParticleSeamReleaseControl:
        try:
            from dexsim.engine.newton_physics import ParticleSeamReleaseControl
        except ImportError as exc:
            raise NotImplementedError(
                "This DexSim build lacks particle seam release."
            ) from exc

        if self.attachment is not None:
            if any(
                item is not None
                for item in (self.source, self.particles, self.target_particles)
            ):
                raise ValueError(
                    "A named seam cannot also specify explicit particle pairs."
                )
            bind = getattr(ParticleSeamReleaseControl, "from_attachment", None)
            if bind is None:
                raise NotImplementedError("This DexSim build lacks named seam binding.")
            return bind(_path(arena, self.attachment))
        if (
            self.source is None
            or self.particles is None
            or self.target_particles is None
        ):
            raise ValueError(
                "Explicit seam release requires source, particles and target_particles."
            )
        return ParticleSeamReleaseControl(
            _path(arena, self.source), self.particles, self.target_particles
        )


@configclass
class ParticleCurveDriveCfg:
    """Drive a free VBD body using one to eight ordered material curves.

    Body points are in the target body's local frame. Stiffness and damping apply
    to each guide. Command normalized material progress and velocity between steps.
    """

    uid: str = MISSING
    source: str = MISSING
    target: str = MISSING
    particle_curves: Sequence[_Selection] = MISSING
    body_points: _Points = MISSING
    stiffness: float = 100.0
    damping: float = 0.02
    offsets: Sequence[float] | np.ndarray | None = None

    def _control(self, arena: str) -> ParticleCurveDriveControl:
        try:
            from dexsim.engine.newton_physics import ParticleCurveDriveControl
        except ImportError as exc:
            raise NotImplementedError(
                "This DexSim build lacks particle curve drives."
            ) from exc

        return ParticleCurveDriveControl(
            _path(arena, self.source),
            _path(arena, self.target),
            self.particle_curves,
            self.body_points,
            stiffness=self.stiffness,
            damping=self.damping,
            offsets=self.offsets,
        )
