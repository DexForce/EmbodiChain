# robotiq assets

Manufacturer references establish product affiliation separately from asset provenance. Unknown entries below are intentional; ownership migration does not assert that the packaged URDFs or meshes are manufacturer originals.

## `Robotiq`

- **Manufacturer / brand:** Robotiq; [official product or brand reference](https://robotiq.com/products/adaptive-grippers).
- **Asset-declared model:** 2F-85 and 2F-140 shared archive.
- **Model matching:** The official product page documents both models. The packaged URDFs have not been matched to a manufacturer source revision.
- **Original asset production / publication:** Unverified. No original model author, upstream repository/revision or manufacturer URDF publication has been established.
- **Current distribution** — [`eef_assets/Robotiq_V3.zip`](https://huggingface.co/datasets/DexForceAI/embodichain_data/resolve/main/eef_assets/Robotiq_V3.zip) with MD5 `d1255635da8021c16bd66c7d4c22d380`. The asset ID remains `Robotiq`. Its cache prefix is `Robotiq_V3`.
- **Known modifications** — V3 restores missing inertial data for ten 2F-85 links. Eight link parameters come from [the matched model](https://github.com/google-deepmind/mujoco_menagerie/blob/f3b6013629c7b94f8ee93fd977b161fa8350f9bc/robotiq_2f85/2f85.xml). See the BSD notice in `robotiq_arg2f_85/LICENSE-inertials.txt`. Each simulated pad uses a 5 g box. The 2F-140 model is unchanged.
- **Asset license:** Unverified. The included license for 2F-85 inertial parameters applies only to those parameters. The original geometry license is unverified. The Apache 2.0 header in `assets.py` covers the Python download implementation and is not evidence of a URDF or mesh license.
- **Inspection evidence** — The source archive and the modified URDF were compared. The original SHA-256 is `c37c1745e6742a77d57fe94d3f81bc7377dd657f3ceb7570c88b5bdc7733d359`.
- **Pending verification:** Original CAD/URDF author and upstream revision, complete modification history, asset license, and exact product/CAD release match.
- **Reviewed** — 2026-12-28.

Resolve the model through the stable asset reference:

```python
from embodichain.data import get_data_path

urdf_path = get_data_path("Robotiq/robotiq_arg2f_85/robotiq_arg2f_85.urdf")
```

The second model resolves as `Robotiq/robotiq_arg2f_140/robotiq_arg2f_140.urdf`.
