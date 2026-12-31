# changingtek / ctm2f110 assets

Manufacturer references establish product affiliation separately from asset provenance. Unknown entries below are intentional; ownership migration does not assert that the packaged URDFs or meshes are manufacturer originals.

## `ZH_CTM2F110`

- **Manufacturer / brand:** ChangingTek Robotics (知行机器人); [official product or brand reference](https://en.changingtek.com/diandong/159).
- **Asset-declared model:** CTM2F110.
- **Model matching:** The official product page names CTM2F110. The packaged URDF has not been matched to a manufacturer-published CAD/URDF release.
- **Original asset production / publication:** Unverified. No original model author, upstream repository/revision or manufacturer URDF publication has been established.
- **Current distribution** — [`eef_assets/ZH_CTM2F110_inertia_v1.zip`](https://huggingface.co/datasets/DexForceAI/embodichain_data/resolve/main/eef_assets/ZH_CTM2F110_inertia_v1.zip) with MD5 `0593d6ec2d9f46bbb0795f8f8448a797`. The asset ID remains `ZH_CTM2F110`. Its cache prefix is `ZH_CTM2F110_inertia_v1`.
- **Known modifications** — Both pad inertials are volume integrals over their local STL surfaces at an assumed density of 1000 kg/m³. The simulation estimate requires physical calibration.
- **Asset license:** Unverified. No asset-specific license was found in this archive. The Apache 2.0 header in `assets.py` covers the Python download implementation and is not evidence of a URDF or mesh license.
- **Inspection evidence** — The source archive and the modified URDF were compared. The original SHA-256 is `994dab3b391137410bd7201445ee4125dc3442fa59061d9b2462782d7b9bbaf2`.
- **Pending verification:** Original CAD/URDF author and upstream revision, complete modification history, asset license, and exact product/CAD release match.
- **Reviewed** — 2026-12-28.

Resolve the model through the stable asset reference:

```python
from embodichain.data import get_data_path

urdf_path = get_data_path("ZH_CTM2F110/ZH_CTM2F110.urdf")
```
