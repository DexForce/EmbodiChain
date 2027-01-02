# Licensing

The EmbodiChain framework and official extensions use Apache-2.0, subject to
any component-specific terms and
[NOTICE](https://github.com/DexForce/EmbodiChain/blob/main/NOTICE)
attributions. The required `dexsim-engine` package is proprietary software
from DexForce. Both physics backends—default and Newton—use this runtime.

Starting with `dexsim-engine` `0.7.1`, package metadata declares
`License-Expression: LicenseRef-Proprietary` and bundles the full
**DexSim Runtime License Agreement v1.0** (`LICENSE.txt`, English text followed
by a Chinese reference translation) and `THIRD_PARTY_NOTICES.txt` in
`.dist-info/licenses/`. Earlier releases (such as `0.7.0`) carried only a
legacy `Proprietary` label without a bundled agreement; obtain the applicable
terms from DexForce or your distributor before installing those versions.

## DexSim Runtime License Agreement v1.0 summary

The table below summarizes common scenarios for `dexsim-engine` `0.7.1`.
The bundled `LICENSE.txt` is the authoritative text—review it in full
(especially Sections 4, 5, and 7–9) and keep a copy with your release or
deployment records.

| Scenario | Status under v1.0 | Key conditions |
| --- | --- | --- |
| **Development, research, teaching, and internal production** (Section 2) | **Permitted, royalty-free** | Covers personal and commercial development, teaching, research, and internal production (simulation, data generation, training, testing, evaluation, validation) with no license fees and no license limits on team size, concurrent users, GPUs, compute nodes, parallel environments, or batch jobs. Deploy on owned or rented infrastructure whose access you control (including a self-managed private cloud), and make reasonable internal copies (backups, offline installs, private package repos, build caches, container images) while restricting access and retaining notices. Organizations may authorize employees, enrolled students, and contractors working on their behalf; other legal entities (including affiliates) need their own license unless authorized in writing. |
| **Your applications, datasets, and trained models** (Section 3) | **Permitted; you retain your rights** | Publish, distribute, deploy, license, or sell independent applications (under open-source or proprietary terms, with instructions for recipients to obtain DexSim separately) and outputs containing **no copy of DexSim** (such as trajectories, synthetic datasets, videos, trained weights, and production robot policies) without additional DexSim fees or revenue sharing. Using DexSim gives DexForce no ownership of your inputs, applications, or outputs and no permission to use them for its own model training. Still verify third-party libraries, models, and assets contained in your deployment or reconstructible from outputs. |
| **Non-commercial teaching and free preset demos** (Section 5.3) | **Permitted without separate approval** | Covers non-commercial classes, workshops, labs, and online instruction (instructor-led exercises), as well as free, non-commercial public interactive demos of preset scenarios within provided options and parameter ranges. You must retain control of the runtime and may not distribute DexSim or expose a general-purpose endpoint for external users to upload custom scenes or code or submit arbitrary jobs. |
| **Redistribution and preinstallation** (Section 4) | **Prior written authorization required** | Required before supplying any part of DexSim outside Section 2 (free or paid), including bundled apps, installers, offline packages, **container images**, public mirrors, and preinstalled or OEM devices. Assisting a licensed customer as an authorized contractor to install their licensed version from an authorized source in a customer-controlled environment is permitted (Section 4.2), but does not authorize supplying your own copy. |
| **Hosted simulation services** (Sections 5.1–5.2) | **Prior written authorization required** | Required before letting third parties initiate, configure, or control DexSim jobs (web interfaces, cloud simulation APIs, remote sessions, multitenant training, interactive data generation, including asynchronous jobs and free trials), even if users cannot download DexSim. Running workflows under your own control for a customer and delivering only outputs is permitted (Section 5.2); standalone inference using trained models without running DexSim is outside Section 5.1. |

Additional points to check before deploying:

- **Open-source integration and third-party notices (Section 6):** Integrating
  DexSim with EmbodiChain and Apache-2.0, MIT, BSD, or other compatible
  projects is permitted; combinations or distributions that would require
  disclosing or freely redistributing DexSim's proprietary parts require prior
  written consent. Bundled third-party components (such as Newton/DexUniCHA,
  `yyjson`, streaming libraries, and sample assets) retain their own terms and
  attributions—see `THIRD_PARTY_NOTICES.txt` and component notice files.
- **Restrictions, safety validation, and version continuity (Sections 7–9):**
  Do not reverse engineer, decompile, bypass license controls, or remove
  proprietary notices. The runtime is provided as is—independently validate
  simulation results, datasets, and trained policies for suitability and safety
  before deploying on physical equipment. Lawfully obtained versions remain
  usable under their version's terms; later terms do not apply retroactively.
- **Docker images:** The EmbodiChain Docker image includes the DexSim runtime
  and other separately licensed software. Review the
  [container image licensing guide](https://github.com/DexForce/EmbodiChain/blob/main/docker/LICENSING.md)
  before transferring or redistributing an image.
- **Licensing questions and written authorization:** Contact
  `contact@dexforce.com` with your DexSim version and intended use.

## Inspect the bundled license offline

**Before installing**, download the `dexsim-engine` wheel without installing it
(from the [DexForce index](quick_start/install.md#package-indexes)) and read `LICENSE.txt`
and `THIRD_PARTY_NOTICES.txt` directly from the wheel archive:

```bash
python -m pip download --no-deps --only-binary=:all: \
  -d /tmp/dexsim-license dexsim-engine==0.7.1 \
  --extra-index-url http://pyp.open3dv.site:2345/simple/ \
  --trusted-host pyp.open3dv.site

python - <<'PY'
import glob
import zipfile

wheel = sorted(glob.glob("/tmp/dexsim-license/dexsim_engine-*.whl"))[-1]
with zipfile.ZipFile(wheel) as archive:
    for name in archive.namelist():
        if ".dist-info/licenses/" in name:
            print(f"=== {name} ===")
            print(archive.read(name).decode("utf-8"))
PY
```

**After installing**, inspect the runtime version, license metadata, and
installed notice file paths without importing or starting the simulator:

```bash
python - <<'PY'
from importlib.metadata import distribution

dist = distribution("dexsim-engine")
meta = dist.metadata
print("dexsim-engine", dist.version, meta.get("License-Expression") or meta.get("License"))
for path in dist.files or ():
    if ".dist-info/licenses/" in str(path):
        print(path.locate())
PY
```

## Next steps

- {doc}`Installation </quick_start/install>`
- [Container image licensing guide](https://github.com/DexForce/EmbodiChain/blob/main/docker/LICENSING.md)
