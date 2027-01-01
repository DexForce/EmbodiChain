embodichain.lab.sim.scene.expansion
===================================

Scene expansion describes changes to a base scene before a new task execution.
The initial API provides immutable existing-entity pose proposals and a bounded
source of authored candidates. Task Program and GenSim hosts can share these
contracts without introducing their execution or generation dependencies into
the proposal package.

The core owns no physical restoration, task semantics, simulator stepping,
episode acceptance, or dataset writes. Public imports use the normal
``embodichain.lab.sim`` initialization and require the simulation dependencies;
constructing these values creates no simulation world.

See :doc:`/overview/sim/scene/workflows` for source-independent batch generation
and :doc:`/overview/sim/scene/integrations` for Gym reset and Task Program hosts.

.. currentmodule:: embodichain.lab.sim.scene.expansion

.. autosummary::
   :nosignatures:

   SceneExpansionCfg
   ScenePoseChange
   ScenePhysicsChange
   SceneJointInitChange
   SceneAssetSwapChange
   SceneVariant
   FixedSceneCandidateSource
   PlanarRegionConstraint
   PlanarBoxExclusion
   PlanarCircleExclusion
   MinPairwiseClearance
   EntityPlacementSpec
   ConstrainedExpansionSpec
   sample_constrained_variants
   apply_scene_variant_to_fragment
   apply_scene_variant_extras

Frames and proposal identity
----------------------------

``ScenePoseChange.arena_pose`` is a proper homogeneous 4x4 transform from the
entity frame into its local Z-up arena. It excludes replication offsets and
does not use a robot chain-root frame. Nested numeric input is copied into
immutable tuples; nonfinite, reflected, nonorthonormal, or malformed transforms
are rejected.

``SceneVariant.variant_id`` includes the original scene identity, seed,
ordinal, proposed geometry, and provenance. Entity and provenance ordering is
canonicalized. A proposal ID is separate from the actual initial-state identity
captured after physical settling, and neither certifies task completion.
The seed reproduces a proposal schedule; it does not promise identical physics
across engines or versions.

Bounded fixed candidates
------------------------

``FixedSceneCandidateSource`` snapshots at most ``max_candidates`` entries from
its input iterable. It leaves later entries untouched, permits changes only to
declared movable entity UIDs, and returns the same immutable candidates on each
iteration. An empty pose-change tuple is an explicit nominal candidate; an
empty source generates no candidates.

.. code-block:: python

   from embodichain.lab.sim.scene.expansion import (
       FixedSceneCandidateSource,
       SceneExpansionCfg,
       ScenePoseChange,
   )

   source = FixedSceneCandidateSource(
       SceneExpansionCfg(seed=7, max_candidates=1, movable_entity_ids=("cube",)),
       parent_scene_id="pick-place-scene:revision-1",
       candidates=[
           (
               ScenePoseChange(
                   entity_uid="cube",
                   arena_pose=(
                       (1, 0, 0, 0.35),
                       (0, 1, 0, 0.10),
                       (0, 0, 1, 0.76),
                       (0, 0, 0, 1),
                   ),
               ),
           ),
       ],
       metadata=(("source", "authored-layout"),),
   )
   variant = source.variants[0]

This only constructs a proposal. Support, manipulation reachability, collision
checks, and task semantics remain explicit host responsibilities. To evaluate
one proposal through the shared Task Program executor, use
:mod:`embodichain.lab.task_program.integrations.scene_expansion`.

Public contracts
----------------

.. autoclass:: SceneExpansionCfg
   :members:
   :exclude-members: __init__, copy, replace, to_dict, validate

.. autoclass:: ScenePoseChange
   :members:

.. autoclass:: ScenePhysicsChange
   :members:

.. autoclass:: SceneJointInitChange
   :members:

.. autoclass:: SceneAssetSwapChange
   :members:

.. autoclass:: SceneVariant
   :members:

.. autoclass:: FixedSceneCandidateSource
   :members:

Composable spatial constraints and multi-modal sampling
-------------------------------------------------------

Core exposes simulator-free spatial constraints and bounded multi-modal
sampling so scene extensions declare placement regions, keep-out boxes/circles,
pairwise clearance rules, and physics/joint/asset ranges declaratively rather
than hand-coding rejection loops.

.. autoclass:: PlanarRegionConstraint
   :members:

.. autoclass:: PlanarBoxExclusion
   :members:

.. autoclass:: PlanarCircleExclusion
   :members:

.. autoclass:: MinPairwiseClearance
   :members:

.. autoclass:: EntityPlacementSpec
   :members:

.. autoclass:: ConstrainedExpansionSpec
   :members:

.. autofunction:: sample_constrained_variants

.. autofunction:: apply_scene_variant_to_fragment

.. autofunction:: apply_scene_variant_extras

Implementation module exports
-----------------------------

.. currentmodule:: embodichain.lab.sim.scene.expansion.cfg

.. autosummary::

   SceneExpansionCfg

.. currentmodule:: embodichain.lab.sim.scene.expansion.contracts

.. autosummary::

   ScenePoseChange
   ScenePhysicsChange
   SceneJointInitChange
   SceneAssetSwapChange
   SceneVariant

.. currentmodule:: embodichain.lab.sim.scene.expansion.source

.. autosummary::

   FixedSceneCandidateSource

.. currentmodule:: embodichain.lab.sim.scene.expansion.constraints

.. autosummary::

   PlanarRegionConstraint
   PlanarBoxExclusion
   PlanarCircleExclusion
   MinPairwiseClearance
   EntityPlacementSpec
   ConstrainedExpansionSpec
   sample_constrained_variants
   apply_scene_variant_to_fragment
   apply_scene_variant_extras

Source-independent layout generation
------------------------------------

Prepare explicit scaled geometry and support trees once, sample CPU/CUDA batches,
and publish poses only to selected environment rows. JSON/packed v4 packages
validate their source, geometric evidence and identities before exposing lazy
proposals. Hosts retain stepping, cache refresh and task-acceptance ownership.

.. currentmodule:: embodichain.lab.sim.scene.expansion

.. autosummary::
   :nosignatures:

   SceneLayoutInput
   SceneLayoutCondition
   PreparedSceneRandomization
   SceneRandomizationBatch
   SceneVariantApplicationResult
   SceneRandomizationPolicyCfg
   SceneRandomizationJobCfg
   MemberRandomizationCfg
   IntraGroupRandomizationCfg
   SupportOverrideCfg
   scene_layout_input_from_sim
   prepare_scene_randomization
   generate_scene_variants
   apply_scene_variants
   LoadedSceneVariants
   save_scene_variants
   load_scene_variants

.. autoclass:: SceneLayoutInput
   :members:

Conditional layout generation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``generate_scene_variants(..., conditions=SceneLayoutCondition(poses))`` fixes
arena-space anchors while completing the rest of the layout through the same
support and clearance checks. Group-root anchors currently restrict XY only;
selected members retain their support-frame XY/yaw domain. Anchor every moving
ancestor of an absolute member anchor. Conditions cannot change permissions,
height, authored tilt, topology or physics. Invalid domains reject before sampling;
geometric infeasibility consumes the bounded proposal budget without repair.
The prepared source and original policy stay reusable and independently owned.
Omitting conditions, or providing an empty condition, retains the legacy sequence.

.. autoclass:: SceneLayoutCondition
   :members:

.. autoclass:: PreparedSceneRandomization
   :members:

.. autoclass:: SceneRandomizationBatch
   :members:

.. autoclass:: SceneVariantApplicationResult
   :members:

.. autoclass:: SceneRandomizationPolicyCfg
   :members:

.. autoclass:: SceneRandomizationJobCfg
   :members:

.. autoclass:: MemberRandomizationCfg
   :members:

.. autoclass:: IntraGroupRandomizationCfg
   :members:

.. autoclass:: SupportOverrideCfg
   :members:

.. autofunction:: scene_layout_input_from_sim

.. autofunction:: prepare_scene_randomization

.. autofunction:: generate_scene_variants

.. autofunction:: apply_scene_variants

.. autoclass:: LoadedSceneVariants
   :members:

.. autofunction:: save_scene_variants

.. autofunction:: load_scene_variants

Condition implementation module
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. currentmodule:: embodichain.lab.sim.scene.expansion.conditions

.. autoclass:: SceneLayoutCondition
   :members:
   :no-index:
