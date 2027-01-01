# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Bridge registered scenes into ``lab.sim.scene.expansion`` and ExpansionEngine."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from embodichain.scene_registry import (
    SceneExpansionPresetSpec,
    SceneSpec,
    check_scene_compatibility,
    get_scene_spec,
)

from .provider import (
    ExpandableSceneProvider,
    ProceduralSceneProvider,
    SceneBuildOptions,
    resolve_scene_provider,
)

from embodichain.lab.sim.scene.expansion import FixedSceneCandidateSource
from embodichain.lab.sim.scene.feasibility.contracts import (
    JointSceneCandidate,
    RobotDeploymentCandidate,
)

__all__ = [
    "SceneExpansionBundle",
    "SceneExpansionCandidateSource",
    "prepare_scene_expansion",
]


class SceneExpansionCandidateSource(FixedSceneCandidateSource):
    """Bounded scene-variant source satisfying both ``FixedSceneCandidateSource``
    and ``ExpansionEngine``'s ``candidate(ordinal) -> JointSceneCandidate`` contract.

    Args:
        source: Bounded :class:`FixedSceneCandidateSource` of :class:`SceneVariant`s.
        request_id: Stable request identifier attached to each emitted
            :class:`JointSceneCandidate`.
        deployment: Optional robot deployment poses applied alongside each scene
            variant. Defaults to an empty pose mapping for pose-only scene
            expansion without robot relocation.
        mode_id: Mode label attached to each :class:`JointSceneCandidate`.
    """

    def __init__(
        self,
        source: FixedSceneCandidateSource,
        *,
        request_id: str,
        deployment: RobotDeploymentCandidate | None = None,
        mode_id: str = "scene_expansion",
    ) -> None:
        if not isinstance(source, FixedSceneCandidateSource):
            raise TypeError("source must be a FixedSceneCandidateSource")
        self._variants = source.variants
        self.request_id = str(request_id)
        self.mode_id = str(mode_id)
        self.deployment = (
            deployment if deployment is not None else RobotDeploymentCandidate(poses={})
        )
        self.candidates = tuple(
            JointSceneCandidate(
                request_id=self.request_id,
                scene=variant,
                deployment=self.deployment,
                mode_id=self.mode_id,
                parameters=(),
            )
            for variant in self._variants
        )

    def candidate(self, ordinal: int) -> JointSceneCandidate:
        """Return the ``JointSceneCandidate`` for ``ordinal`` for ExpansionEngine."""
        if type(ordinal) is not int or ordinal < 0:
            raise ValueError("ordinal must be nonnegative")
        if not self.candidates:
            raise ValueError("scene expansion source contains no candidates")
        return self.candidates[ordinal % len(self.candidates)]


@dataclass(frozen=True)
class SceneExpansionBundle:
    """Prepared scene expansion candidate source consumable by ExpansionEngine."""

    scene_id: str
    preset_id: str
    preset: SceneExpansionPresetSpec | None
    candidate_source: Any
    layout_input: Any | None = None
    policy: Any | None = None
    fingerprint: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)


def _variants_from_recipe(
    spec: SceneSpec,
    recipe: Any,
    *,
    seed: int,
    candidate_count: int,
    preset: SceneExpansionPresetSpec | None,
) -> Any:
    """Generate a :class:`FixedSceneCandidateSource` by sampling a :class:`SceneRecipe`."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    from embodichain.lab.sim.scene import generate
    from embodichain.lab.sim.scene.expansion import (
        FixedSceneCandidateSource,
        SceneExpansionCfg,
        ScenePoseChange,
    )

    movable_filter = (
        set(preset.movable_entity_ids) if preset and preset.movable_entity_ids else None
    )
    candidate_lists: list[tuple[ScenePoseChange, ...]] = []
    observed_movable: set[str] = set()
    for idx in range(candidate_count):
        sample_seed = int(seed) + idx
        gen = generate(recipe, seed=sample_seed)
        if gen.fragment is None:
            continue
        changes: list[ScenePoseChange] = []
        for cfg in gen.fragment.entities:
            uid = str(cfg.uid)
            if movable_filter is not None and uid not in movable_filter:
                continue
            if movable_filter is None and getattr(cfg, "body_type", None) == "static":
                continue
            mat = np.eye(4, dtype=np.float64)
            mat[:3, :3] = Rotation.from_euler(
                "XYZ", getattr(cfg, "init_rot", (0.0, 0.0, 0.0)), degrees=True
            ).as_matrix()
            mat[:3, 3] = np.asarray(
                getattr(cfg, "init_pos", (0.0, 0.0, 0.0)), dtype=np.float64
            )
            changes.append(ScenePoseChange(entity_uid=uid, arena_pose=mat))
            observed_movable.add(uid)
        if changes:
            candidate_lists.append(tuple(changes))
    if not candidate_lists:
        raise RuntimeError(
            f"Scene {spec.scene_id!r} recipe produced no valid expansion variants."
        )
    exp_cfg = SceneExpansionCfg(
        seed=int(seed),
        max_candidates=len(candidate_lists),
        movable_entity_ids=tuple(sorted(observed_movable)),
    )
    return FixedSceneCandidateSource(
        exp_cfg,
        spec.scene_id,
        candidate_lists,
        metadata=(
            ("preset_id", preset.preset_id if preset else "recipe_default"),
            ("recipe_id", str(recipe.recipe_id)),
        ),
    )


def _effective_scene_seed(
    spec: SceneSpec,
    resolved_params: Mapping[str, Any],
    scene_seed: int | None,
) -> int | None:
    """Resolve the effective scene-build seed matching provider build precedence."""
    if scene_seed is not None:
        return int(scene_seed)
    for key in ("seed", "layout_seed"):
        if key in resolved_params and resolved_params[key] is not None:
            return int(resolved_params[key])
    return spec.runtime.default_seed


def prepare_scene_expansion(
    scene: str | SceneSpec,
    *,
    preset_id: str | None = None,
    seed: int = 0,
    scene_seed: int | None = None,
    candidate_count: int = 8,
    params: Mapping[str, Any] | None = None,
    physics_backend: str | None = None,
    data_root: Path | None = None,
    offline: bool = True,
    deployment: RobotDeploymentCandidate | None = None,
) -> SceneExpansionBundle:
    """Resolve one scene expansion preset into a ready :class:`FixedSceneCandidateSource`.

    Args:
        scene: Registered scene ID or :class:`SceneSpec`.
        preset_id: Expansion preset ID from ``spec.expansion_presets``. When
            omitted, selects the first declared preset.
        seed: Deterministic variant-sampling seed.
        scene_seed: Optional explicit scene-build seed forwarded to
            :class:`SceneBuildOptions`. Defaults to ``None`` so provider-level
            parameter seeds (such as ``params["seed"]`` or ``params["layout_seed"]``)
            match :func:`resolve_scene_for_gym` instead of being overridden by
            the expansion sampling ``seed``.
        candidate_count: Number of bounded scene variants to generate.
        params: Optional validated scene parameter overrides.
        physics_backend: Optional target physics backend.
        data_root: Optional data cache root.
        offline: Disable asset downloads when ``True``.
        deployment: Optional robot deployment poses attached to emitted
            :class:`JointSceneCandidate` instances.

    Returns:
        :class:`SceneExpansionBundle` wrapping a :class:`FixedSceneCandidateSource`
        directly consumable by ``SimulationSceneExpansionHost`` and
        ``ExpansionEngine``.
    """
    spec = scene if isinstance(scene, SceneSpec) else get_scene_spec(scene)
    resolved_params = spec.resolve_params(params) if spec.params else dict(params or {})
    resolved_preset_id = preset_id
    if resolved_preset_id is None and spec.expansion_presets:
        resolved_preset_id = spec.expansion_presets[0].preset_id

    compat = check_scene_compatibility(
        spec,
        physics_backend=physics_backend or spec.runtime.default_physics_backend,
        require_physical=True,
        expansion_preset=resolved_preset_id,
        params=resolved_params if spec.params else None,
    )
    if not compat.compatible:
        raise ValueError("; ".join(compat.reasons))

    preset = (
        spec.expansion_preset_map().get(resolved_preset_id)
        if resolved_preset_id is not None
        else None
    )
    provider = resolve_scene_provider(spec)
    try:
        artifacts = provider.prepare(
            spec,
            data_root=data_root,
            offline=offline,
            include_presentation=False,
            params=resolved_params,
        )  # type: ignore[call-arg]
    except TypeError:
        artifacts = provider.prepare(spec, data_root=data_root, offline=offline)

    options = SceneBuildOptions(
        physics_backend=physics_backend or spec.runtime.default_physics_backend,
        seed=scene_seed,
        params=resolved_params,
        include_presentation=False,
        needs_rendering=False,
    )
    effective_scene_seed = _effective_scene_seed(spec, resolved_params, scene_seed)
    fingerprint = spec.fingerprint(
        params=resolved_params,
        seed=effective_scene_seed,
        physics_backend=options.physics_backend,
    )

    layout_input = None
    policy = None
    if isinstance(provider, ExpandableSceneProvider):
        try:
            layout_input, policy = provider.export_layout_input(
                spec,
                artifacts=artifacts,
                options=options,
                preset_id=resolved_preset_id,
            )
        except NotImplementedError:
            layout_input = None
            policy = None
        source = provider.build_expansion_source(
            spec,
            artifacts=artifacts,
            options=options,
            preset_id=resolved_preset_id,
            seed=seed,
            candidate_count=candidate_count,
        )
        wrapped = SceneExpansionCandidateSource(
            source,
            request_id=f"{spec.scene_id}:{resolved_preset_id or 'default'}",
            deployment=deployment,
        )
        return SceneExpansionBundle(
            scene_id=spec.scene_id,
            preset_id=resolved_preset_id or "default",
            preset=preset,
            candidate_source=wrapped,
            layout_input=layout_input,
            policy=policy,
            fingerprint=fingerprint,
            metadata={"mode": "provider_custom_source"},
        )

    recipe = None
    if isinstance(provider, ProceduralSceneProvider):
        recipe = provider.build_recipe(spec, artifacts=artifacts, options=options)
    if recipe is None:
        build = provider.build_scene(spec, artifacts=artifacts, options=options)
        recipe = build.recipe
    if recipe is None:
        raise ValueError(
            f"Scene {spec.scene_id!r} provides neither ExpandableSceneProvider nor a SceneRecipe."
        )
    source = _variants_from_recipe(
        spec, recipe, seed=seed, candidate_count=candidate_count, preset=preset
    )
    wrapped = SceneExpansionCandidateSource(
        source,
        request_id=f"{spec.scene_id}:{resolved_preset_id or 'recipe_default'}",
        deployment=deployment,
    )
    return SceneExpansionBundle(
        scene_id=spec.scene_id,
        preset_id=resolved_preset_id or "recipe_default",
        preset=preset,
        candidate_source=wrapped,
        fingerprint=fingerprint,
        metadata=deepcopy({"mode": "recipe_sampling", "recipe_id": recipe.recipe_id}),
    )
