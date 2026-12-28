# Where Scene Services Are Used

Scene services have several production consumers with different lifecycles.
Choose an integration based on who owns initialization, stepping, and result
acceptance. The paths below are repository-relative change sites.

## Registered scenes, official extensions, and Playground

Reusable SimReady scenes are registered as pure metadata in
`embodichain.scene_registry` (`embodichain.scenes` entry point) and realized by
policy-free providers implementing `embodichain.lab.sim.scene.provider`:

| Owner | Responsibility |
| --- | --- |
| `embodichain/scene_registry.py` | Cold, dependency-free discovery of `SceneSpec` records, anchors, regions, parameter schemas, expansion presets, presentation packs, and 5-axis independent evidence |
| `embodichain/lab/sim/scene/provider.py` & `providers.py` | Core `SceneProvider` / `ProceduralSceneProvider` / `ExpandableSceneProvider` / `GenSimEditableSceneProvider` protocols, generic `UsdSceneProvider`, and bidirectional `GenSimSceneProvider` / `load_gensim_scene_spec()` / `export_fragment_to_gensim()` |
| `extensions/src/embodichain/extensions/scenes/` | Official catalog (`_catalog.py`), shared `prefabs/`, and domain providers (`household/`, `assembly/`, `locomotion/`, `_usd_rooms.py`); strictly isolated from `lab.policy`, `extensions.playground`, and `extensions.tasks` |
| `embodichain/lab/policy/scene_session.py` | Host-owned `DirectSceneSession`, static/runtime/multi-env `validate_scene_spec()`, `run_scene_playground()`, and `run_demo_playground()` backing `embodichain playground scene` and `embodichain list-scene` |
| `embodichain/lab/sim/scene/gym_adapter.py` & `expansion_bridge.py` | Direct `resolve_scene_for_gym()` adapter for Gym `scene.id` + `embodiment.anchor` deployments and `prepare_scene_expansion()` bridge producing `FixedSceneCandidateSource` bundles |

See {doc}`/guides/policy_playground` for the Core SDK vs Extensions dependency
diagram and registration guide, and {doc}`/features/policy_playground` for the
official scene catalog and CLI reference.

## GenSim generation and editing

Scene Engine keeps model calls, asset preparation, its editable support graph,
hierarchy traversal, Y-up conversion, diagnostics, and export. Its adapters reuse
the scene geometry and layout strategies:

| GenSim caller under `embodichain/gen_sim/scene_engine/` | Shared operation |
| --- | --- |
| `pipeline/utils/table_support_surface.py` | Main horizontal support detection |
| `pipeline/utils/assets_group_table_aligner.py` | Shared group-height offset |
| `pipeline/utils/assets_group_support_clamp.py` | Support-valid group translation |
| `pipeline/utils/assets_group_layout_optimizer.py` | Greedy AABB separation |
| `pipeline/utils/table_surface_layout_optimizer.py`, `parent_surface_layout_optimizer.py` | `LayoutProblem` and `solve_layout` |
| `pipeline/utils/gravity_settler.py` | `SceneView` pose readback and `settle_scene`, within a temporary caller-owned simulation |
| `randomization/adapter.py` | Source-independent expansion preparation, generation, and persistence |

The image/edit pipelines do not need to construct a `SceneRecipe`. That API is
the explicit configuration-based route shown in the
[usage workflows](workflows.md). In addition,
`embodichain/lab/sim/scene/providers.py` provides bidirectional GenSim
interoperability: `load_gensim_scene_spec()` wraps a GenSim `scene_export/`
directory, USD, or ZIP archive as a standard `SceneSpec` backed by
`GenSimSceneProvider`, while `export_fragment_to_gensim()` (also exposed via
`embodichain playground scene export-gensim`) exports any compatible registered
scene into editable Y-up GLBs plus `scene_config.json` / `scene_graph.json`.
See [Scene Engine](../../generative_sim/scene_engine.md)
and the [adapter reference](../../../api_reference/embodichain/embodichain.gen_sim.scene_adapters.rst)
for generation commands and adapter APIs.

## Gym initialization for expert and RL tasks

Registered physical scenes can be referenced directly in runnable Gym YAML
deployments via `scene.id` (mutually exclusive with `scene.component`) alongside
`embodiment.anchor`, handled by
`embodichain/lab/gym/utils/_component_composition.py` through
`embodichain/lab/sim/scene/gym_adapter.py:resolve_scene_for_gym()`. The
deployment retains its file-owned `physics` backend, merges task-local entities
by UID (rejecting duplicates), and mounts the embodiment robot onto the named
scene anchor. See {doc}`/guides/configuration` for the full schema.

For runtime layout randomization inside an existing environment,
`embodichain/lab/gym/envs/managers/randomization/_scene_layout.py` implements
`ExpandSceneLayout`. It uses the shared expansion APIs as an ordinary reset
event; handwritten expert and simulator RL environments can use it without a
Task Program.

For an environment that already declares `bench`, `tray`, and `mug`, the event
configuration is:

```yaml
env:
  events:
    scene_layout:
      func: ExpandSceneLayout
      mode: reset
      params:
        entity_cfg: {uid: bench}
        entity_cfgs:
          - {uid: tray}
          - {uid: mug}
        parent_by_uid: {tray: bench, mug: tray}
        source: {kind: online}
        policy:
          backend: batched
          device: cpu
          group_targets: [tray]
        candidate_count: 64
        max_attempts: 10000
```

This is an event fragment for an existing runnable environment, whose physical
environment config still owns its `physics: default|newton` declaration. The
event's `entity_cfgs` covers every non-support entity in the explicit tree.
Schedule it after other pose initialization and before state-registration or
observation events. Overlapping built-in pose/scale randomizers are rejected.

Ordinary selective resets retain prepared geometry and unused candidates.
Explicit reseeding rewinds the candidate stream. A saved source uses
`source: {kind: saved, layout_dir: /absolute/run/path}` to cycle validated v4
layouts without resampling. The event does not step physics. EventManager owns
scheduling and seeds; `episode_context` owns per-row provenance and recording
eligibility. See [manager functors](../../../guides/custom_functors.md) for the
surrounding environment mechanism.

## Task Program scene expansion

Two layers connect proposals to actual expert execution:

| Owner | Responsibility |
| --- | --- |
| `embodichain/lab/task_program/integrations/scene_expansion.py` | `execute_scene_variants`: preparation callback, canonical Task Program execution, and measured result collection |
| `embodichain/lab/task_program/integrations/simulation/scene_expansion.py` | `SimulationSceneExpansionHost`: selected-row physical preparation and restoration, initial checks, sensor/history refresh, and fresh bridge creation |
| `embodichain/lab/gym/envs/base_env.py`, `embodied_env.py`, `demo.py` | Reset ordering, environment stepping, observation/recording initialization, and persistence eligibility |

The simulation host delegates numeric capture/restore, rigid-pose application,
state comparison, and settling to `sim.scene`. It also validates physical
parameter and control-period invariants around reset. It recreates the Task
Program bridge so providers and planners observe the changed scene even if the
simulation clock is unchanged.

Proposal checks, measured initial-state checks, program completion, and measured
task acceptance are separate gates. Rejected recording buffers must be discarded
through reset before retrying. See the
[Task Program scene expansion reference](../../../api_reference/embodichain/embodichain.lab.task_program.integrations.scene_expansion.rst)
and [simulation host reference](../../../api_reference/embodichain/embodichain.lab.task_program.integrations.simulation.scene_expansion.rst)
for the callback and restoration contracts.

(expansion-scene-feasibility)=
## Expansion Engine and scene/robot feasibility

The [Expansion Engine](../../generative_sim/expansion_engine.rst) uses these
services for [layout sampling](../../generative_sim/expansion/scene.md) and offline
collection. In particular, `scene.py` applies joint scene/robot candidates;
`_gym_prepare.py` captures physical and parameter baselines; `visual.py` publishes
saved measured states through `restore_render_state` with physics disabled.
Registered scenes exposing `expansion_presets` or `SceneRecipe` connect directly
through `embodichain/lab/sim/scene/expansion_bridge.py:prepare_scene_expansion()`,
which returns a `SceneExpansionBundle` wrapping a `FixedSceneCandidateSource`.
The host owns execution, reset, recording, and persistence.

`scene.feasibility` searches declared scene-group and robot-installation
variables through explicit evaluation ports. Its Task Program adapters live in
`embodichain/lab/task_program/integrations/feasibility.py` and
`integrations/simulation/feasibility.py`. They retain the canonical program and
physical acceptance path. The
[feasibility reference](../../../api_reference/embodichain/embodichain.lab.sim.scene.feasibility.rst)
documents the runnable UR5 search, budgets, query geometry, and independent
validation. A previously successful proposal still requires fresh execution
evidence when reused.

## Atomic Skills, observations, and planning

`embodichain/lab/sim/atomic_skills/runtime.py` and `source_native_contact.py`
use `scene.native_hand` for strict native hand/rigid geometry and physical
offset capture. Task Program simulation observations use `scene.rigid_mesh`;
the stability adapter uses `NativePlanarPlacement` for measured footprints.
These acquisition routes preserve explicit geometry provenance and unavailable
evidence. Their callers choose grasp policy, thresholds, observation timing,
and semantic acceptance.

The cuRobo adapter in
`embodichain/lab/sim/motion/planners/curobo/curobo_planner.py` uses
`snapshot_collision_sources` to compose explicit shape descriptors and
same-observation poses into owned planner providers. Input envelopes, native
cooked shapes, and contact observations have different contracts; select the
acquisition API required by the consumer. See the
[scene geometry API](../../../api_reference/embodichain/embodichain.lab.sim.scene.rst)
and [cuRobo planner overview](../motion/planners/curobo_planner.md).

## Reusable scene extensions and declarative expansion

Core `embodichain.lab.sim.scene.expansion` defines simulator-free multi-modal
proposal channels (`ScenePoseChange`, `ScenePhysicsChange`,
`SceneJointInitChange`, `SceneAssetSwapChange`) on `SceneVariant` (preserving
pose-only `scene-variant/v1` hashes when extra channels are empty) alongside
composable spatial constraints (`PlanarRegionConstraint`, `PlanarBoxExclusion`,
`PlanarCircleExclusion`, `MinPairwiseClearance`, `ConstrainedExpansionSpec`,
`sample_constrained_variants`) and fragment/runtime application helpers
(`apply_scene_variant_to_fragment`, `apply_scene_variant_extras`). Pure-NumPy
procedural Z-up heightfield generation and triangulation live in
`embodichain.compute.geometry.terrain`.

Concrete domain scene packages under `embodichain.extensions.scenes` declare
their regions, exclusion pads, clearances, and physics/joint ranges using these
core contracts rather than embedding duplicate rejection loops or numerical
triangulation kernels.
