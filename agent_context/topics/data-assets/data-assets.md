# Data assets and path resolution

This topic owns asset paths, dataset-class discovery and download coordination.
The data package loads its dataset exports on demand so metadata readers can use
the material catalog independently of Open3D. It also loads the asset namespace
on demand so extension assets can import the dataset base during initialization.
Online sampling and demonstration persistence belong to
[data-pipeline](../data-pipeline/data-pipeline.md).

## Entry points

| Request | Owner |
|---|---|
| Prepared URDF resource snapshots | `embodichain/data/resources.py`: `snapshot_urdf_resources()` |
| XML-only robot assembly and frozen joint derivatives | `embodichain/data/robot_asset.py`: `RobotAssetSpec`, `FixedAttachment`, `load_robot_asset()`, `freeze_robot_asset()` |
| Asset path lookup | `embodichain/data/dataset.py`: `get_data_path()`, `get_data_class()` |
| Cache roots / mirror prefix | `embodichain/data/constants.py` |
| Locked download and ZIP integrity | `embodichain/data/dataset.py`: `EmbodiChainDataset`, `_dataset_download_lock()` |
| Shared class discovery | `embodichain/data/_asset_registry.py`: core modules and `embodichain.assets` catalogs |
| Robot-owned asset definitions | `extensions/src/embodichain/extensions/robots/_asset_catalog.py` → vendor/model `assets.py` |
| YAM source conversion and reproducible archive | `scripts/tools/prepare_yam_i2rt_assets.py` → [source and published assets](../../../docs/source/resources/robot/i2rt/yam.md#published-assets-and-offline-use) |
| DexTrove tabletop candidates, original tags and exclusive analysis categories | `scripts/tools/configs/dextrove/catalog.json` is the pinned inventory. `scripts/tools/prepare_dextrove_subset.py` downloads from it and uses Codex only for an explicit refresh. See the [download and refresh commands](../../../scripts/tools/README.md). |
| CLI list/download | `embodichain/data/download.py`: `get_registry()`, `download_asset()` |
| Default material catalog / provenance | `embodichain/data/default_materials.py`; `embodichain/data/default_materials.json` |
| Default material archive | `embodichain/data/assets/materials.py`: `DefaultMaterials` |
| Dataset class visibility | `embodichain/data/__init__.py`, `embodichain/data/assets/__init__.py` |
| Pretrained policy bundles | `embodichain/data/assets/policy_assets.py`: `download_pretrained_policy()` |
| Unified CLI registration | `embodichain/cli/main.py`: `embodichain data` |

## Resolution path

Root constants are evaluated at import time. `EMBODICHAIN_DATA_ROOT` defaults
to `~/.cache/embodichain_data`; `EMBODICHAIN_DATASET_ROOT` defaults to
`~/.cache/embodichain_datasets`. Database storage uses
`~/.cache/embodichain/database`. `EMBODICHAIN_DOWNLOAD_PREFIX` overrides the
base URL for asset archives (default: the hf-mirror.com copy of
`DexForceAI/embodichain_data`). Set overrides before importing consumers.

`get_data_path(path)` resolves in this order:

1. Absolute input is returned unchanged, without existence checks.
2. An existing relative path under the data root is returned.
3. Otherwise, the first path segment selects a class from the shared core and
   extension asset index. Construct it, then append the subpath under `extract_dir`.

Lookup does not verify the final nested file. Check the shared index and installed
entry points for missing IDs. Explicit loaded modules remain available through
`extra_modules` after registered IDs; package re-exports do not register assets.

Playground offline asset resolution reads prepared files directly and skips
download-capable dataset constructors. The data listing and offline path
share the asset readiness check. For `UnitreeG1Motion` it covers the license,
URDF and all meshes in `motion_sources.json`.

Prepared robot snapshots copy an existing URDF parent tree into a caller-owned
standalone directory, retaining relative OBJ/MTL/texture references. An explicit
provenance root contributes its manifest and model license/notice files without
robot-name rules. Self-snapshots are idempotent; nested source destinations are
rejected before copying. Task adapters own configuration path rewriting and
assembly-specific fidelity; the shared filesystem helper does not import Gym,
simulation or task packages.

## Robot asset geometry

`data.robot_asset` assembles complete URDF trees without simulation or mesh
loading. Ordered `FixedAttachment` values mount source roots with explicit
metre/radian transforms. Native names remain unchanged; colliding link, joint
or incompatible material names are rejected. Source URDFs are never rewritten.
Relative mesh/texture URIs resolve against their own source directory; the
record keeps original and resolved references, source byte hashes and joint
identities alongside the derivative XML hash.

`load_robot_asset()` preserves original mimic relations when no fixed-coordinate
mapping is given. `freeze_robot_asset()` bakes explicit coordinates into joint
origins and derives mimic followers from fixed leaders, preserving all links and
geometry. Dynamic/cyclic mimic dependencies, inconsistent follower coordinates
and invalid limits fail; removing mimic tags without resolving their geometry
is not supported. Construct records through these helpers.

Asset geometry does not own control order, TCP selection, action scales or
scene placement. Consumers can pass derivative XML to the
[pose-only FK](../ik-solvers/pose-fk.md) builder after resolving unsupported
couplings. Existing physical robot assembly remains runtime-owned; this helper
does not instantiate a Robot. Production tests belong to
`tests/data/test_robot_asset.py`.

## Download and registry boundaries

`EmbodiChainDataset` locks `<data_root>/download/.locks/<prefix>.lock` around
both ZIP integrity repair and the Open3D constructor's download/extraction.
Keep the lock outside the directory repair may delete. POSIX uses `flock`;
Windows uses a polled byte lock. Direct Open3D subclasses do not automatically
receive the project's locking/repair behavior.

For `hf-mirror.com/datasets/DexForceAI/embodichain_data/` descriptors, the shared
dataset base appends the matching official `huggingface.co` URL after the
declared sources. Open3D tries it when an earlier download or checksum check
fails, retaining the descriptor's revision, digest and extraction subdirectory.
Custom hosts and other repositories are unchanged; failure of every source
still raises a download error.

The `task` category registers `PourCupAssets` runtime meshes,
`PourCupDemoData` historical recordings and `Rj45Fixture` through
`assets/task_assets.py`. These bundles use the shared download cache and
class-prefixed paths. The RJ45 bundle pins a Hub revision and uses the
`Rj45FixtureV1` cache for the `Rj45Fixture` asset ID.
`GenSimRoboTwinAssets` holds the generated meshes of the
`gensim/robotwin` tasks (`room/`, `lighting/`, `<task>/<object uid>/`).
`LeapHandCubeFaceTurn` and `ShadowHandPen` contain task USD scenes and reset
states. Their existing asset IDs and caches are shared by the task runtimes
and standalone hand presets. They prefer `task_assets/` and fall back to
`robot_assets/` for existing Hub revisions and mirrors.

The CLI honors an asset class's optional `cache_prefix` when checking readiness
and ensuring extraction; otherwise the class name is the cache entry.
The shared registry merges core category modules and `embodichain.assets`
entry-point mappings. Each extension entry maps an asset ID to `class_path`
(`module:Class`) and `category`; metadata must not import implementations.
Dataset lookup and the download CLI use this same index. Duplicate IDs, including
case-only collisions, fail explicitly. CLI categories come from the merged index;
the public `CATEGORY_MODULES` mapping remains a single-module compatibility view.
Catalogs are cached for the process lifetime; refresh editable metadata and restart
after changing entry points.

Migrated robot assets live in `embodichain.extensions.robots`, alongside each model or at
vendor level for shared archives. The legacy `robot_assets`, `w1_assets`,
`so101_assets` and migrated `locomotion_assets` names forward to the same class objects.
The aggregate asset module exposes those aliases in an installation with official
extensions. Core-only installations expose core assets such as `SimResources`.
Registry discovery reads concrete classes from the core modules and gets model-owned
assets from their installed catalog. Keep class names,
asset IDs, URLs, digests and cache prefixes stable across ownership moves.
EEF asset classes live in vendor/model `assets.py` modules
in `embodichain.extensions.robots`, registered once under category `eef` by the same
catalog. Their former `embodichain.data.assets.eef_assets` module and aggregate
class exports are removed; use the canonical modules or `get_data_class()`.
String asset IDs and archive/cache paths remain unchanged. Pika belongs to
`agilex.pika`; WheelTec's `fa2f` namespace records an asset identifier, not a
verified manufacturer SKU. Each owner README is packaged with the wheel and
separates manufacturer/model evidence from archive authorship, known edits
and asset licensing. Missing provenance remains explicit, and Python source
licenses do not establish URDF/mesh licensing.
The six catalog locomotion models register their model-owned archives through
the robot asset catalog. `HumanoidRun` and remaining core robot datasets still
use the core category table, which excludes private helpers. Locomotion archives
keep their existing `robot_assets/<ClassName>.zip` paths. Their common archive
downloader lives in `embodichain/data/_locomotion_asset.py`, outside the eager
legacy asset namespace so asset-first imports do not re-enter model construction.
`download_asset()` returns success or failure; `cmd_download()` finishes the batch
and exits nonzero if any requested asset failed.
`_ensure_extract()` copies non-ZIP downloads into the extract tree
when needed. Solver/planner checkpoint download helpers can have separate paths.

`SO101FollowerAssets` in `embodichain.extensions.robots.the_robot_studio.so101.assets` also belongs to the robot CLI
category. It resolves a pinned official URDF and individual STL/reference files,
verifies every SHA256, and repairs dependencies under the shared dataset lock.
Keep its source revision and complete file checksums together when updating it.

The `SO101Follower` arm and standalone jaw default to `SO101FollowerVis`.
Its `robot_assets/SO101FollowerVisACD8.zip` archive contains eight VisACD
hulls for the fixed jaw and housing plus a separate servo collider.
Keep this cache separate from `SO101FollowerAssets`. When updating
the archive, verify its MD5, the jaw's source SHA256 and the offline URDF fixture.

ZIP bundles must include directory entries before nested files for Open3D
extraction. Validate new bundles through `get_data_path()` with an empty cache.

Captured Gaussian backgrounds register as `RoboSplatterOfficeGS`,
`DiscoverseLab3GS` and `RoboSimGSTabletopGS` in `assets/scene_assets.py`.
Each resolves `asset.usda` from an immutable Hub snapshot and a versioned cache.
The metre/Z-up entry references original or separately decoded PLY data; the
package includes an AssetRevision inventory, source hashes and licensing
evidence. These are visual-only scenes and supply no enclosing collision box.
`scripts/tools/prepare_gaussian_scene_assets.py` owns explicit offline packaging;
normal runtime consumers download the completed archive. Package admission and
native RGB evidence do not certify metric Gaussian depth or industrial readiness.
Official Task Program deployments live under
`extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/gaussian_pick_place/`.
`examples/gym/gaussian_pick_place/` consumes those definitions for RGB recording,
video export and offline acceptance; it does not own another task configuration.

`Franka` also materializes `Panda/Fr3HandV1.urdf` from the pinned integrated
hand subtree, retaining source names and relative mesh paths. Bare FR3 arms
resolve the existing `Panda/Panda.urdf`; embodiments mount the derived hand
explicitly. Source and derived digests are recorded together.

`FrankaPandaArm` is a separate pinned original-Panda asset in
`embodichain.extensions.robots.franka.assets`; FR3 uses `FrankaV5.zip`.
`Franka`, `FrankaRopePads` and `FrankaRj45` share the `FrankaV5` cache.
The native hand uses seven convex parts per finger. Keep the benchmark copy
in sync when revising the source. The Robotiq 85 mm linkage parameters now
come from `Robotiq_V3`. Preserve the Panda arm-base overlay when mounting it.
The original-Panda derivative normalizes only authored rounded right angles,
checks the upstream URDF digest and writes derivation evidence under the shared
dataset lock. Its identity must stay distinct from the FR3 archive; see the
[vendor provenance](../../../extensions/src/embodichain/extensions/robots/franka/README.md).

`UniversalRobots` selects `robot_assets/UniversalRobots_v5.zip`. V5 updates
mass, center of mass and central inertia for the six moving links of UR3e,
UR5, UR5e, UR10 and UR10e in the existing link frames. Preserve each model's
joint dimensions when converting the manufacturer's DH centers. UR3 and the
V4 materials are unchanged. The `UniversalRobotsV5` cache prefix and source
URDF digests refresh assemblies with mounted grippers. Public
`UniversalRobots/...` references remain unchanged.

Demo classes live in `assets/demo_assets.py` and are exported through the existing
asset registry. `TabletopFourBases/scene_export` resolves the four-support rigid
tabletop example from `demo/tabletop_four_bases.zip`. Its portable source contains
only scene configuration, explicit support graph and referenced GLBs; baselines,
support caches, layouts and previews belong to a separate caller-owned workspace.
The registered descriptor respects the configured host and falls back to the
official Hugging Face dataset. The scene tutorial downloads by asset reference
by default and accepts local exports through `--source`.

`Real2SimCarton` resolves the immutable `demo/real2sim_carton/real2sim_carton_v1.zip`
into the revision-specific `Real2SimCartonV1` cache. It includes one original
DROID record, manual annotations, measured/synthetic motion inputs and estimated
box proxies. The class verifies the archive, trusted manifest and extracted
file hashes. Original/derived measured resources retain CC BY 4.0; independent
synthetic resources are Apache-2.0. The example copies raw files into its own
workspace and requalifies the live model; collections and receipts are not part
of this shared input cache. Distribution hashes live in the example's
`resources.lock.json`, while `source.lock.json` preserves original upstream URLs.

The official `carton_stocking` task consumes only the fixed measured inputs.
`data._references` resolves closed `{asset, path}` references through registered
asset initialization, rejects root escapes and preserves owner-relative string
paths. Prototype/evidence consumers still verify their own content hashes.
The carton asset URLs pin the recorded distribution commit. Catalog browsing
reads declarations without initializing these resources.

## Default material resources

`list_default_materials()` and `get_default_material_info()` are exported from
`embodichain.data` and query wheel-packaged metadata without a World or download.
The shared implementation lives in `_material_catalog.py` so CLI catalog queries
can avoid importing the data package's Open3D/download dependencies. Preserve the
public data exports and one catalog implementation. `setup.py` must include
that catalog explicitly. `DefaultMaterials` uses a
revision-specific cache prefix and the shared dataset lock, verifies archive
SHA256 and member digests, and repairs extraction from the verified archive.
Its data CLI registration follows the existing materials category.

The same catalog includes six built-in parameter presets with their own revision,
native parameters and no texture size. Metadata distinguishes `source` and
`requires_download`; only resource entries belong to the `DefaultMaterials`
archive. The runtime resolves built-ins directly from wheel metadata before any
dataset construction. Keep their definitions out of the upstream ZIP checksum.

The original DexSim archive is currently on its internal resource server; an
explicit `EMBODICHAIN_DOWNLOAD_PREFIX` selects the catalog's versioned mirror
path. Do not substitute an unverified public URL or depend on a DexSim source
checkout. Preserve upstream manifests, relative auxiliary texture dependencies
and attribution. The material runtime stages JSON only and does not copy PNGs;
see [visual materials](../simulation-system/materials.md) for renderer, override
and native ownership rules.

## Pretrained policy bundles

`eval-policy --pretrained` reads the official model index at a pinned HF commit,
then downloads only `policies/<model-id>/`. Named revisions resolve once before
both downloads. Files use a revision-specific `local_dir` because RunManifest
rejects paths resolving outside its RUN, including default HF blob symlinks.
The CLI records repository provenance and writes reports outside the model
cache. Robot references still use `get_data_path()` and its existing asset cache.
Task packages must already be installed; downloading weights does not register
new environment implementations. The index's `task_package` accepts a qualified
module name. Published official policy indexes declaring `embodichain_tasks`
resolve their requirement to `embodichain.extensions.tasks`. Test the Hub
boundary with fake downloads and validate a real selected-model download separately.

## Qualified cloth replay inputs

`scripts/tools/prepare_cloth_fold_assets.py` installs the pinned M02 input bundle
into the normal data root. It uses the shared download lock, verifies archive
and task-owned URDF/mesh SHA-256 values, includes URDF-relative visual and
collision dependencies, and rejects conflicting local files. Each input is copied
to a same-directory temporary file, verified and atomically published without
overwriting an existing file, so interrupted copies remain retryable. The packaged
cloth task retains its qualified replay stream and 15 mm final centroid rules.
The installer also supports an explicit custom root; launch with that same
`EMBODICHAIN_DATA_ROOT`. It does not change the global root or substitute the
generic W1 archive for the qualified robot.

## Failure diagnosis and change sites

| Symptom | Inspect |
|---|---|
| Missing class or CLI item | Shared index, installed asset catalogs, first path segment and alias filtering |
| Download races | Inheritance from `EmbodiChainDataset` and one lock scope spanning repair + extraction |
| Corrupt archive repeatedly retained | `check_zip()` MD5 checks and `is_safe_path()` cleanup guard, particularly with custom roots |
| Returned path is absent | Caller-owned absolute path or unverified nested extracted path |
| Unexpected path for a bare class reference | Bare class names resolve to `extract_dir`; a supplied subpath is appended beneath it |
| Automation sees success after download failure | Verify the caller preserves `cmd_download()`'s nonzero exit status |

Change path policy in `dataset.py`, root defaults in `constants.py`, registry
visibility in `_asset_registry.py`/extension catalogs, and asset URLs/checksums in the
owning asset class. Do not alter a global root to repair one caller's path.

## Focused validation

`tests/data/test_dataset.py` covers concurrent locked downloads. For resolver
changes, exercise absolute, existing-relative and class-prefixed paths plus
missing/bare prefixes and a custom data root. For CLI changes, cover category
visibility and failure exit behavior. Use fake download backends for these
contracts; separately validate actual network downloads when asset content changes.

`FlexivRizon4SMenagerie` is a source-file bundle rather than an archive:
`extensions/src/embodichain/extensions/robots/flexiv/rizon4s/rizon4s_sources.json` pins individual Git blob identities and
licenses. The owning asset class verifies each downloaded file before publishing
the source cache, preserving prepared model directories during automatic repair
under the same lock used by preparation. Historical URDF preparation and
model-fidelity metadata are owned by
`embodichain.extensions.benchmarks.assembly.robot_reference`, not the dataset resolver or a
combined arm/gripper catalog preset.

The five classes in `assets/rl_assets.py` use the same archive cache. The
`official_rl` entry point registers four robot entries and the `G1RoughTerrains`
scene entry through the shared `embodichain.assets` catalog. CLI discovery and
`get_data_class()` resolve the same class identities. The G1 Rough asset does not replace
`UnitreeG1Locomotion`; their joint counts and provenance differ. Publication
status is external to code registration and must be verified before release.
