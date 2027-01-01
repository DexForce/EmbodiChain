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

"""Bounded fixed candidates for scene expansion hosts."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from itertools import islice

from .cfg import SceneExpansionCfg
from .contracts import ScenePoseChange, SceneVariant, _identifier

__all__ = ["FixedSceneCandidateSource"]


class FixedSceneCandidateSource:
    """Snapshot a bounded prefix of authored proposals for repeatable iteration.

    Args:
        cfg: Proposal budget and allowed physical entity UIDs.
        parent_scene_id: Identity of the scene the proposals modify.
        candidates: Iterable of pose-change iterables. At most
            ``cfg.max_candidates`` entries are consumed; later entries are
            deliberately untouched. An empty pose-change iterable describes
            an explicit nominal proposal.
        metadata: Immutable string key/value provenance added to each proposal.

    The source owns no simulator, retries, or execution state. Configuration
    is revalidated at this boundary and no mutable caller configuration is
    retained. Every fresh iteration returns the same immutable proposals.
    """

    def __init__(
        self,
        cfg: SceneExpansionCfg,
        parent_scene_id: str,
        candidates: Iterable[Iterable[ScenePoseChange]],
        *,
        metadata: tuple[tuple[str, str], ...] = (),
    ) -> None:
        if not isinstance(cfg, SceneExpansionCfg):
            raise TypeError("cfg must be a SceneExpansionCfg")
        cfg.validate()
        validated = cfg.copy()
        _identifier(parent_scene_id, "parent_scene_id")
        # Validate source metadata even if no candidates are available.
        source_metadata = SceneVariant(
            parent_scene_id, validated.seed, 0, (), metadata
        ).metadata
        permitted = set(validated.movable_entity_ids)
        variants = []
        for ordinal, changes in enumerate(islice(candidates, validated.max_candidates)):
            variant = SceneVariant(
                parent_scene_id,
                validated.seed,
                ordinal,
                tuple(changes),
                source_metadata,
            )
            unsupported = {
                change.entity_uid for change in variant.pose_changes
            } - permitted
            if unsupported:
                raise ValueError(
                    f"candidate changes entities not declared movable: {sorted(unsupported)}"
                )
            variants.append(variant)
        self._variants = tuple(variants)

    @classmethod
    def from_variants(
        cls,
        cfg: SceneExpansionCfg,
        parent_scene_id: str,
        variants: Iterable[SceneVariant],
        *,
        metadata: tuple[tuple[str, str], ...] = (),
    ) -> FixedSceneCandidateSource:
        """Snapshot a bounded prefix of multi-modal :class:`SceneVariant` proposals.

        Args:
            cfg: Proposal budget and allowed movable entity UIDs.
            parent_scene_id: Expected parent scene identity for every variant.
            variants: Iterable of validated :class:`SceneVariant` objects. At most
                ``cfg.max_candidates`` entries are consumed.
            metadata: Optional immutable provenance merged into each variant
                (per-variant metadata keys take precedence on conflict).

        Returns:
            Bounded :class:`FixedSceneCandidateSource` preserving pose, physics,
            joint-initialization, and asset-swap channels on each variant.
        """
        if not isinstance(cfg, SceneExpansionCfg):
            raise TypeError("cfg must be a SceneExpansionCfg")
        cfg.validate()
        validated = cfg.copy()
        _identifier(parent_scene_id, "parent_scene_id")
        base_meta = dict(
            SceneVariant(parent_scene_id, validated.seed, 0, (), metadata).metadata
        )
        permitted = set(validated.movable_entity_ids)
        normalized: list[SceneVariant] = []
        for ordinal, candidate in enumerate(islice(variants, validated.max_candidates)):
            if not isinstance(candidate, SceneVariant):
                raise TypeError("variants must contain SceneVariant values")
            if candidate.parent_scene_id != parent_scene_id:
                raise ValueError(
                    f"variant parent_scene_id {candidate.parent_scene_id!r} "
                    f"does not match {parent_scene_id!r}"
                )
            unsupported = {
                change.entity_uid for change in candidate.pose_changes
            } - permitted
            if unsupported:
                raise ValueError(
                    f"candidate changes entities not declared movable: {sorted(unsupported)}"
                )
            merged_meta = dict(base_meta)
            merged_meta.update(dict(candidate.metadata))
            normalized.append(
                SceneVariant(
                    parent_scene_id=parent_scene_id,
                    seed=validated.seed,
                    ordinal=ordinal,
                    pose_changes=candidate.pose_changes,
                    metadata=tuple(sorted(merged_meta.items())),
                    physics_changes=candidate.physics_changes,
                    joint_init_changes=candidate.joint_init_changes,
                    asset_swaps=candidate.asset_swaps,
                )
            )
        instance = cls.__new__(cls)
        instance._variants = tuple(normalized)
        return instance

    @property
    def variants(self) -> tuple[SceneVariant, ...]:
        """Return the bounded, immutable snapshot of candidate proposals.

        Returns:
            Candidates in source order, with consecutive zero-based ordinals.
        """
        return self._variants

    def __iter__(self) -> Iterator[SceneVariant]:
        """Return a fresh iterator over the candidate snapshot.

        Returns:
            Iterator independent of previous iterations or caller mutations.
        """
        return iter(self._variants)

    def __len__(self) -> int:
        """Return the number of snapshotted candidates.

        Returns:
            Candidate count, bounded by the source configuration.
        """
        return len(self._variants)
