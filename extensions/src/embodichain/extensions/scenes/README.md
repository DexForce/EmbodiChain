# embodichain.extensions.scenes

From the repository root, install the SDK and official extensions together with
`uv sync --locked --all-packages` (which resolves `dexsim_engine` from the
DexSim package index declared in `pyproject.toml`; if using `pip`, pass
`--extra-index-url http://pyp.open3dv.site:2345/simple/ --trusted-host pyp.open3dv.site`
alongside `-e . -e ./extensions`; see [extensions/README.md](../../../../README.md)).
Official reusable scenes are registered through the `embodichain.scenes` entry
point in `extensions/pyproject.toml`.

## Core SDK vs Extension Boundary

`embodichain.extensions.scenes` supplies concrete reusable scenes, shared
prefabs, and domain-specific providers while keeping all contracts, registries,
and cross-subsystem adapters in the core **`embodichain`** package:

| Layer | Owner | Responsibility |
| --- | --- | --- |
| Pure-metadata catalog | `embodichain.scene_registry` | `SceneSpec`, anchors, regions, typed `params`, expansion presets, presentation packs, 5-axis independent `SceneEvidenceSpec`, manifest loading, and compatibility checks |
| Policy-free core protocols & bridges | `embodichain.lab.sim.scene.{provider,providers,gym_adapter,expansion_bridge}` | `SceneProvider`, `ProceduralSceneProvider`, `ExpandableSceneProvider`, `GenSimEditableSceneProvider`, `UsdSceneProvider`, `GenSimSceneProvider`, `resolve_scene_for_gym()`, and `prepare_scene_expansion()` |
| Official scene extension | `embodichain.extensions.scenes` | Pure-metadata `_catalog.py`, shared `prefabs/`, and domain providers (`household/`, `assembly/`, `locomotion/`, `_usd_rooms.py`) |
| Playground & task hosts | `embodichain.lab.policy.scene_session`, `embodichain.lab.gym`, `embodichain.lab.expansion`, `embodichain.gen_sim` | World lifecycle, stepping, headless/viewer rendering policy, Gym `scene.id` + `embodiment.anchor` assembly, and Expansion Engine / GenSim execution |

### Isolation Invariants

1. **Cold-import purity**: `_catalog.py` (loaded by `embodichain.scenes`) must
   contain pure metadata only—no `torch`, `dexsim`, `open3d`, `embodichain.lab`,
   or `embodichain.data` imports at import time.
2. **Policy/Playground/Task independence**: Modules under
   `embodichain.extensions.scenes` must **never** import
   `embodichain.lab.policy`, `embodichain.extensions.playground`, or
   `embodichain.extensions.tasks`. This lets Gym, Expansion Engine, GenSim, and
   Playground share scenes without circular dependencies.
3. **Honest 5-axis evidence**: `rendering`, `physical_stepping`,
   `robot_interaction`, `task_execution`, and `rl_readiness` are tracked
   independently. `rl_readiness="verified"` requires verified multi-environment
   (`num_envs > 1`) stepping and batched reset.

## Package Layout

```text
extensions/src/embodichain/extensions/scenes/
├── __init__.py          # Minimal package marker (no eager runtime imports)
├── _catalog.py          # Pure-metadata SCENE_SPECS registered via embodichain.scenes
├── _usd_rooms.py        # Data-backed SimReady rooms, rough terrains, and visual-only 3DGS
├── _providers.py        # Compatibility shim re-exporting provider classes
├── prefabs/             # Calibrated furniture, Z-up object pools, render-only presentation packs
├── household/           # robocasa-kitchen, kitchen-appliance-workcell, tabletop-four-bases, RoboCasa365 USD converter
├── assembly/            # industrial-assembly-workbench, cabinet-storage-workcell, procedural socket/peg meshes
└── locomotion/          # locomotion-terrain-course, pure-NumPy Z-up terrain & curriculum generator
```

## Official Scenes

- **Three canonical multi-env domain scenes** (`rl_readiness=verified`):
  - `robocasa-kitchen` (`household/kitchen.py`): offline multi-env L-shaped modular kitchen + robot-free RoboCasa365 USD converter (`open_microwave`, `collect_washing`, `set_bowls`, `load_fridge`; CC BY 4.0).
  - `industrial-assembly-workbench` (`assembly/workbench.py`): parametric hollow socket (`round`/`square`/`hex`, `clearance_mm: 0.5..5.0`) + precision peg/pins/trays/drawer.
  - `locomotion-terrain-course` (`locomotion/terrain_course.py`): zero-download procedural terrain & curriculum grid compatible with `HeightScanner` and `TerrainCurriculum`.
- **Interactive workcells & procedural tabletop**: `kitchen-appliance-workcell`, `cabinet-storage-workcell`, `tabletop-four-bases`.
- **SimReady rooms & terrain USD**: `demo-studio`, `wood-lab`, `industrial-workshop`, `clean-lab`, `g1-rough-terrains`.
- **Visual-only 3DGS**: `robosplatter-office-gs`, `discoverse-lab3-gs`, `robosimgs-tabletop-gs` (`visual_only=True`, physical dimensions `unsupported`).

## Usage

```bash
# Discover scenes without loading simulation runtimes
embodichain list-scene
embodichain playground scene info industrial-assembly-workbench --no-cache-check

# Prepare cached assets, then validate static contracts, multi-env stepping, and bridges
embodichain playground scene prepare industrial-assembly-workbench
embodichain playground scene validate industrial-assembly-workbench \
  --runtime --num-envs 4 --check-expansion --check-gym --check-gensim-export --offline

# Preview directly in Playground, export a portable GenSim bundle, or export an editable tabletop GenSim bundle
embodichain playground run --scene robocasa-kitchen --headless --simulate --steps 40
embodichain playground scene export-gensim industrial-assembly-workbench --output ./exports/assembly
embodichain playground scene export-gensim tabletop-four-bases --output ./exports/tabletop
```

## Registering Third-Party Scenes

Expose a pure-metadata mapping through the `embodichain.scenes` entry point:

```toml
[project.entry-points."embodichain.scenes"]
acme = "acme_scenes.catalog:SCENE_SPECS"
```

Providers referenced by `provider_path` (`module:Class`) implement
`embodichain.lab.sim.scene.SceneProvider` (and optionally
`ProceduralSceneProvider`, `ExpandableSceneProvider`,
`GenSimEditableSceneProvider`). See
[Scene Services](../../../../../docs/source/overview/sim/scene/index.md) and
[Compose & Register Playground Policies & Scenes](../../../../../docs/source/guides/policy_playground.md)
for full details.
