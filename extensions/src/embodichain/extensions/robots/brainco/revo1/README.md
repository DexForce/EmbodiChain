# BrainCo Revo 1 assets

Manufacturer references establish product affiliation separately from asset provenance. Unknown entries below are intentional; ownership migration does not assert that the packaged URDFs or meshes are manufacturer originals.

## `BrainCoHandRevo1`

- **Manufacturer / brand:** BrainCo (强脑科技); [official product or brand reference](https://www.brainco-hz.com/docs/revolimb-hand/revo1/parameters.html).
- **Asset-declared model:** Revo 1, left and right hand.
- **Model matching:** The official documentation confirms the Revo 1 family and six active joints. The packaged hand revision/SKU and original CAD/URDF release are unverified.
- **Original asset production / publication:** Unverified. The URDF includes the generic SolidWorks-to-URDF exporter credit and build information. This credits the exporter tooling, not the robot model author or publisher.
- **Current distribution** — [`eef_assets/BrainCoHandRevo01_visacd_v1.zip`](https://huggingface.co/datasets/DexForceAI/embodichain_data/resolve/main/eef_assets/BrainCoHandRevo01_visacd_v1.zip) with MD5 `328599fdc52841ee0591db6247d92b95`. The asset ID remains `BrainCoHandRevo1`. Its cache prefix is `BrainCoHandRevo1_visacd_v1`.
- **Known modifications** — Left-hand inertials are mirrored estimates from the matching right-hand links. Palm and four fingers reflect X, while both thumb links exchange X and Z. DexSim VisACD supplies up to four convex parts per phalanx, mirrored onto the left hand. Visual and palm geometry comes from the previous multi-hull archive at revision `c7e300a4ae81feeb4fd789b51db0a07893fe831b`.
- **Asset license:** Unverified. No asset-specific license was found in this archive. The Apache 2.0 header in `assets.py` covers the Python download implementation and is not evidence of a URDF or mesh license.
- **Inspection evidence** — The source archive and the modified URDF were compared. The original SHA-256 is `df1f96d56063cbe74e5ffe8b37fc07a351a99afcf35dd803c906093bea5bba83`.
- **Pending verification:** Original CAD/URDF author and upstream revision, complete modification history, asset license, and exact product/CAD release match.
- **Reviewed** — 2026-12-28.

Resolve the model through the stable asset reference:

```python
from embodichain.data import get_data_path

urdf_path = get_data_path("BrainCoHandRevo1/BrainCoLeftHand/BrainCoLeftHand.urdf")
```

The same archive contains `BrainCoRightHand/BrainCoRightHand.urdf`. Both hands retain their native asset identifiers.
