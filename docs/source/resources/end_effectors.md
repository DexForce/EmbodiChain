# End-effector assets and migration

Concrete hand and gripper assets live beside other robot models in
`embodichain.extensions.robots`, under their manufacturer/model namespace. `Robot` describes
an independently controlled runtime entity; EEF describes a role in an assembly.
The same BrainCo hand model therefore serves its standalone preset and W1 mounts.
The core continues to own downloads, caches, generic configuration and runtime
control. Host presets or embodiments own mounting transforms, prefixes, control
group mappings and task-specific TCPs.

For standalone preview IDs, see the {doc}`End Effectors catalog </resources/robot/end-effectors>`.
Use `embodichain preview-robot --robot` with a catalog ID and
`embodichain data download --name` with an asset ID. For example,
`RobotiqArg2F85` selects a preset from the shared `Robotiq` archive.
The separately distributed `Robotiq2F85` archive has a different cache key.

## Canonical asset imports

The previous `embodichain.data.assets.eef_assets` module and its aggregate
`embodichain.data.assets` class exports have been removed. Import download
classes from these canonical modules, or use `get_data_path()` with the existing
asset ID. No compatibility forwarding module is provided.

| Asset ID / class | Canonical import module | Resource page |
| --- | --- | --- |
| `DH_PGC_140_50` | `embodichain.extensions.robots.dh_robotics.pgc_140_50.assets` | {ref}`PGC-140-50 <robot-dh-pgc-140-50>` |
| `DH_PGC_140_50_M` | `embodichain.extensions.robots.dh_robotics.pgc_140_50.assets` | {ref}`PGC modification <robot-dh-pgc-140-50-m>` |
| `DH_PGI_140_80` | `embodichain.extensions.robots.dh_robotics.pgi_140_80.assets` | {ref}`PGI-140-80 <robot-dh-pgi-140-80>` |
| `DH_AG95` | `embodichain.extensions.robots.dh_robotics.ag95.assets` | {ref}`AG95 modification <robot-dh-ag95>` |
| `ZH_CTM2F110` | `embodichain.extensions.robots.changingtek.ctm2f110.assets` | {ref}`CTM2F110 <robot-changingtek-ctm2f110>` |
| `BrainCoHandRevo1` | `embodichain.extensions.robots.brainco.revo1.assets` | {ref}`Revo 1 <robot-brainco-revo-1>` |
| `InspireHand` | `embodichain.extensions.robots.inspire.hand.assets` | {ref}`INSPIRE hand <robot-inspire-hand>` |
| `Robotiq` | `embodichain.extensions.robots.robotiq.assets` | {ref}`Shared Robotiq archive <robotiq-shared>` |
| `Robotiq2F85` | `embodichain.extensions.robots.robotiq.robotiq_2f85.assets` | {ref}`Separate 2F-85 archive <robotiq-standalone>` |
| `WheelTecFA2F` | `embodichain.extensions.robots.wheeltec.fa2f.assets` | {ref}`FA2F asset <robot-wheeltec-fa2f>` |
| `AgxGripper` | `embodichain.extensions.robots.agilex.agx_gripper.assets` | {ref}`AgileX PiPER-X and AGX <robot-agilex-agx-gripper>` |
| `PikaGripper` | `embodichain.extensions.robots.agilex.pika.assets` | {ref}`AgileX Pika <robot-agilex-pika-gripper>` |
| `WujiHand` | `embodichain.extensions.robots.wuji.hand.assets` | {ref}`Wuji Hand <robot-wuji-hand>` |
| `SharpaWave` | `embodichain.extensions.robots.sharpa.wave.assets` | {ref}`Sharpa Wave 01 <robot-sharpa-wave-01>` |
| `RoboPartyRPHand` | `embodichain.extensions.robots.roboparty.rp_hand.assets` | {ref}`RP Hand <robot-roboparty-rp-hand>` |

The existing asset IDs, class names, archive URLs, checksum validation and cache
prefixes are preserved. The entries in this table belong to the `eef` data category and use
the existing `embodichain.assets` entry point. Pika retains its configured mirror
and official Hub fallback order. Catalog discovery does not construct datasets.

```python
from embodichain.data import get_data_path
from embodichain.extensions.robots.agilex.pika.assets import PikaGripper

# Existing references still work; no cache migration is required.
urdf_path = get_data_path("PikaGripper/PikaGripper.urdf")
```

```bash
embodichain data list --category eef
embodichain data download --name PikaGripper
```

## Provenance boundaries

Each owning source directory includes an archive-specific `README.md` recording
manufacturer affiliation, claimed model, model-match status, asset author and
publication source, current distribution archive/digest, known modifications,
license evidence and remaining questions. These records ship with the wheel.

Manufacturer product references establish affiliation; they do not prove that
EmbodiChain's URDF or meshes are manufacturer publications. Asset-specific
licenses remain unverified where the archives contain none. Python Apache
headers are not evidence of asset licensing. In particular:

- `DH_PGC_140_50_M` **and** `DH_AG95` record DexForce connector/finger changes.
- Pika belongs under AgileX; its preparation metadata names a local ROS source
  package but does not pin a verified public upstream commit.
- `InspireHand` cites RH56BFX, while its exact packaged CAD match is unverified.
- WHEELTEC affiliation is known, while FA2F remains an asset identifier with an
  unverified formal commercial model.
- Missing modification records do not establish an original or unmodified asset.

## Standalone hands and mounted tools

`WujiHandCfg` adds a standalone left/right hand with 20 independent
source joints; see {ref}`Wuji Hand <robot-wuji-hand>` for control and physical defaults.

`SharpaWaveCfg` adds a standalone left/right hand with 22 independent
source joints; see {ref}`Sharpa Wave 01 <robot-sharpa-wave-01>` for control and physical defaults.

`RoboPartyRPHandCfg` provides a standalone left/right hand with six
independent source joints and five mimic followers per side. {ref}`RP Hand <robot-roboparty-rp-hand>`

`BrainCoRevo1Cfg` is a standalone joint-controlled hand preset. It uses
six active joints and retains the four source mimic followers. Its native
model specification is also consumed by W1, whose installation calibration and
existing configuration interface remain W1-owned. See {ref}`Revo 1 <robot-brainco-revo-1>`
for variants, commands and physical defaults, and {ref}`W1 <robot-dexforce-w1>` for the
host assembly. The [dexterous grasp tutorial](../tutorial/dexterous_grasp_generator.rst)
uses the standalone right hand with its model-specific contact calibration.

The following hands are also available as standalone robot presets. The
LEAP and Shadow presets share [task archives](task/manipulation/dexterous.md)
with their environments. Use `embodichain data list --category task` to find them.

| Catalog ID | Configuration | Independent joints | Source |
| --- | --- | --- | --- |
| `InspireHand` | `InspireHandCfg` | 12 | {ref}`Left/right URDFs <robot-inspire-hand>` |
| `LeapHand` | `LeapHandCfg` | 16 | {ref}`Right-hand USD <robot-leap-hand>` |
| `ShadowHand` | `ShadowHandCfg` | 24 | {ref}`Pen-task hand USD <robot-shadow-hand>` |

```bash
embodichain preview-robot --robot InspireHand --variant left --viser
embodichain preview-robot --robot LeapHand --viser
embodichain preview-robot --robot ShadowHand --viser
```

These dexterous-hand presets expose native joint control through `eef`.
For the standalone parallel-jaw models and their open/close commands, see
[Parallel-jaw grippers](../guides/parallel_jaw_grippers.md). Archives with no standalone
preset can still be loaded through `get_data_path()` and an explicit assembly.

## Rendered illustrations

Reference images linked under **Model details** show native OfflineRT renders for the listed
asset IDs, including standalone and asset-only hands and both models in the shared
Robotiq archive. Each image has a neighboring JSON manifest with source URDF
SHA256, source reference, image SHA256, camera, root transform, joint positions,
lighting and renderer settings.

The default presentation uses 1600 × 1080 output, 1 sample per pixel, DLSS offscreen
reconstruction at quality 2, 48 warmup frames, tone mapping off, environment
emission intensity 80 and three neutral rectangular studio lights. Meshes and
materials are taken from the current archives. AG95, both models in the shared
Robotiq archive and WHEELTEC FA2F use tone mapping, emission intensity 20 and
quarter-intensity studio lights to retain detail in their white parts. Their
authored black materials are preserved. Presentation root transforms
place the geometry above the ground; no physics steps are taken. Pika uses
the documented display-only removal of zero inertials on its two empty fixed
frames so the native importer can load its unchanged visual geometry. These are
asset illustrations, not evidence of physical calibration or simulated grasp
success.

(robotiq-shared)=
## Robotiq shared gripper archive

The shared `Robotiq` archive contains source-named 85 mm and 140 mm gripper models. It remains a vendor-owned archive and is independent of the separately packaged `Robotiq2F85` asset.

<figure style="text-align: center; margin: 20px auto; max-width: 960px;">
  <img src="../_static/robots/eef/robotiq_2f85_shared.png" alt="Rendered source visual geometry for Robotiq/robotiq_arg2f_85/robotiq_arg2f_85.urdf" width="1600" height="1080" style="display: block; width: 100%; height: auto;"/>
  <figcaption><b>Robotiq/robotiq_arg2f_85/robotiq_arg2f_85.urdf</b></figcaption>
</figure>

[Render manifest](../_static/robots/eef/robotiq_2f85_shared.json).

<figure style="text-align: center; margin: 20px auto; max-width: 960px;">
  <img src="../_static/robots/eef/robotiq_2f140_shared.png" alt="Rendered source visual geometry for Robotiq/robotiq_arg2f_140/robotiq_arg2f_140.urdf" width="1600" height="1080" style="display: block; width: 100%; height: auto;"/>
  <figcaption><b>Robotiq/robotiq_arg2f_140/robotiq_arg2f_140.urdf</b></figcaption>
</figure>

[Render manifest](../_static/robots/eef/robotiq_2f140_shared.json).

The images use the archive's visual meshes and authored materials in native
OfflineRT. They show a zero-coordinate display pose with a presentation root transform,
without stepping physics. Rendering settings and the source URDF checksum are
recorded per image. See [EEF rendering conventions](end_effectors.md#rendered-illustrations).

This page's illustrations enable tone mapping and use emission intensity 20
with quarter-intensity studio lights to retain white-part detail. Source
materials are preserved; the exact settings are recorded in each manifest.

### Standalone presets

Use {ref}`RobotiqArg2F85 <robot-robotiq-2f-85>` or {ref}`RobotiqArg2F140 <robot-robotiq-2f-140>`
to preview the two grippers from this archive. The separate
{ref}`2F-85 archive <robotiq-standalone>` has its own asset ID.

### Resolve and preview

Canonical download-class import:

```python
from embodichain.extensions.robots.robotiq.assets import Robotiq
```

Use the stable asset reference for normal loading:

```python
from embodichain.data import get_data_path

urdf_path = get_data_path("Robotiq/robotiq_arg2f_85/robotiq_arg2f_85.urdf")
```

```bash
embodichain data download --name Robotiq
embodichain preview-asset --asset_path /absolute/path/to/robotiq_arg2f_85.urdf --viser
```

Pass the resolved absolute `urdf_path` to `preview-asset`. Asset listing and
class lookup do not download the archive; resolving its files may download on
first use. The remaining source models in this archive are listed in the image
captions above.

### Ownership and provenance

The download class lives in `extensions/src/embodichain/extensions/robots/robotiq/assets.py` and registers through the
existing `embodichain.assets` catalog with category `eef`. Host assembly owns the
mounting transform, naming prefix, control-group mapping and task-specific TCP.

The [asset provenance record](https://github.com/DexForce/EmbodiChain/blob/main/extensions/src/embodichain/extensions/robots/robotiq/README.md)
separately records manufacturer affiliation, model matching, asset production,
archive distribution, modifications and license status. Missing upstream or
license evidence stays explicitly unverified. The Python implementation's
Apache header is not an asset license statement.

(robotiq-standalone)=
## Robotiq 2F-85 standalone archive

This asset has a separate archive, checksum and cache from `Robotiq`. No equivalence between the two 85 mm URDF revisions is assumed. The manufacturer family is known; the packaged model publication history is unverified.

<figure style="text-align: center; margin: 20px auto; max-width: 960px;">
  <img src="../_static/robots/eef/robotiq_2f85.png" alt="Rendered source visual geometry for Robotiq2F85/Robotiq2F85.urdf" width="1600" height="1080" style="display: block; width: 100%; height: auto;"/>
  <figcaption><b>Robotiq2F85/Robotiq2F85.urdf</b></figcaption>
</figure>

[Render manifest](../_static/robots/eef/robotiq_2f85.json).

The images use the archive's visual meshes and authored materials in native
OfflineRT. They show a zero-coordinate display pose with a presentation root transform,
without stepping physics. Rendering settings and the source URDF checksum are
recorded per image. See [EEF rendering conventions](end_effectors.md#rendered-illustrations).

### Resolve and preview

Canonical download-class import:

```python
from embodichain.extensions.robots.robotiq.robotiq_2f85.assets import Robotiq2F85
```

Use the stable asset reference for normal loading:

```python
from embodichain.data import get_data_path

urdf_path = get_data_path("Robotiq2F85/Robotiq2F85.urdf")
```

```bash
embodichain data download --name Robotiq2F85
embodichain preview-asset --asset_path /absolute/path/to/Robotiq2F85.urdf --viser
```

Pass the resolved absolute `urdf_path` to `preview-asset`. Asset listing and
class lookup do not download the archive; resolving its files may download on
first use. The remaining source models in this archive are listed in the image
captions above.

### Ownership and provenance

The download class lives in `extensions/src/embodichain/extensions/robots/robotiq/robotiq_2f85/assets.py` and registers through the
existing `embodichain.assets` catalog with category `eef`. This asset-only
package does not introduce a standalone robot preset. Host assembly owns the
mounting transform, naming prefix, control-group mapping and task-specific TCP.

The [asset provenance record](https://github.com/DexForce/EmbodiChain/blob/main/extensions/src/embodichain/extensions/robots/robotiq/robotiq_2f85/README.md)
separately records manufacturer affiliation, model matching, asset production,
archive distribution, modifications and license status. Missing upstream or
license evidence stays explicitly unverified. The Python implementation's
Apache header is not an asset license statement.
