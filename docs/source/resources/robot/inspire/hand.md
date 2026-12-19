The existing asset reference cites INSPIRE ROBOTS RH56BFX. Exact matching of the packaged left/right CAD revision to that SKU is unverified, so the Python namespace remains the asset-family name `inspire.hand`.

<a href="../../_static/robots/eef/inspire_left.png">Reference render · InspireHand/InspireLeftHand/InspireLeftHand.urdf</a>

[Render manifest](../../_static/robots/eef/inspire_left.json).

<a href="../../_static/robots/eef/inspire_right.png">Reference render · InspireHand/InspireRightHand/InspireRightHand.urdf</a>

[Render manifest](../../_static/robots/eef/inspire_right.json).

The images use the archive's visual meshes and authored materials in native
OfflineRT. They show a zero-coordinate display pose with a presentation root transform,
without stepping physics. Rendering settings and the source URDF checksum are
recorded per image. See [EEF rendering conventions](../end_effectors.md#rendered-illustrations).

**Resolve and preview**

Canonical download-class import:

```python
from embodichain.extensions.robots.inspire.hand.assets import InspireHand
```

Use the stable asset reference for normal loading:

```python
from embodichain.data import get_data_path

urdf_path = get_data_path("InspireHand/InspireLeftHand/InspireLeftHand.urdf")
```

```bash
embodichain data download --name InspireHand
embodichain preview-asset --asset_path /absolute/path/to/InspireLeftHand.urdf --viser
```

Pass the resolved absolute `urdf_path` to `preview-asset`. Asset listing and
class lookup do not download the archive; resolving its files may download on
first use.

**Ownership and provenance**

The download class lives in `extensions/src/embodichain/extensions/robots/inspire/hand/assets.py` and registers through the
existing `embodichain.assets` catalog with category `eef`. Host assembly owns the
mounting transform, naming prefix, control-group mapping and task-specific TCP.

The [asset provenance record](https://github.com/DexForce/EmbodiChain/blob/main/extensions/src/embodichain/extensions/robots/inspire/hand/README.md)
separately records manufacturer affiliation, model matching, asset production,
archive distribution, modifications and license status. Missing upstream or
license evidence stays explicitly unverified. The Python implementation's
Apache header is not an asset license statement.

**Standalone preset**

Use `embodichain preview-robot --robot InspireHand --variant left --viser`
or select `right`, the default. The standalone preset preserves the 12 active
joints of the selected URDF and starts them at zero clamped to their native
position limits. The `eef` group supports joint position commands. The archive
provides no standalone finger IK or retargeting strategy.
