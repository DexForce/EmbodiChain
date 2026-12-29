# EmbodiChain image licensing

The EmbodiChain framework and its official extensions use Apache-2.0 except
where individual files specify other terms. The image also contains the
proprietary DexSim runtime and other separately licensed software. The
framework license does not cover the entire image.

Obtain the terms for your runtime version from DexForce or your distributor
before installation. Check whether your agreement covers internal copies,
delivery of an image or preinstalled device to a customer, and providing
simulation through a hosted service. Review the licenses of the base image,
additional libraries and any assets you add.

## Inspect the installed distributions offline

Run this in the active Python environment. The command reads package metadata
without loading the simulator. Check each environment you intend to distribute.

```bash
python - <<'PY'
from importlib.metadata import distribution

for name in ("embodichain", "embodichain-extensions", "dexsim-engine"):
    dist = distribution(name)
    meta = dist.metadata
    print(name, dist.version, meta.get("License-Expression") or meta.get("License"))
    for path in dist.files or ():
        if ".dist-info/licenses/" in str(path):
            print(path.locate())
PY
```

The DexSim 0.7.1rc1 wheels report `LicenseRef-Proprietary` and include
`LICENSE.txt` and `THIRD_PARTY_NOTICES.txt`. The metadata label alone grants
no redistribution rights. Keep the terms supplied for your version with your
deployment records. Retain component-specific license and attribution files.
