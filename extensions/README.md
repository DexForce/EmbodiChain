# EmbodiChain extensions

The optional `embodichain-extensions` wheel installs the official extensions
under `embodichain.extensions` and requires the matching `embodichain[learning]` version.
A release with both distributions supports `pip install 'embodichain[extensions]'`.

Upgrade a bundled release with `pip install --upgrade 'embodichain[extensions]'`
to keep the official features available. To switch to a core-only installation
after the upgrade, run `pip uninstall embodichain-extensions`.

| Package | Responsibility |
| --- | --- |
| [`embodichain.extensions.tasks`](src/embodichain/extensions/tasks/README.md) | Official tasks, deployments, and reusable task components |
| [`embodichain.extensions.robots`](src/embodichain/extensions/robots/README.md) | Concrete robot presets and the official robot catalog |
| [`embodichain.extensions.models`](src/embodichain/extensions/models/README.md) | Bundled model implementations |
| [`embodichain.extensions.solvers`](src/embodichain/extensions/solvers/README.md) | Native-physics deployment adapters |
| [`embodichain.extensions.sensors`](src/embodichain/extensions/sensors/vlp16.py) | Official sensor presets |
| [`embodichain.extensions.benchmarks`](src/embodichain/extensions/benchmarks/motion_generation/README.md) | Evaluation suites, planner adapters, scoring policies, and reports |

Add an official extension as
`extensions/src/embodichain/extensions/<name>/__init__.py`. The build discovers it
as `embodichain.extensions.<name>` and packages JSON, YAML,
URDF, README, license, attribution, and `preview.png` resources under
`embodichain/extensions/`. Declare any additional resource types in
`extensions/pyproject.toml`, alongside the plugin entry points.

Official task configuration references beginning with
`embodichain/extensions/tasks/configs/` resolve from the checkout or installed
wheel. Use the complete Python import path in configuration values that name a
factory or class, such as
`embodichain.extensions.models.dynamics.nerd.sl_recipe:build_supervised_trainer`.

## Licensing

The extension code uses the [Apache License 2.0](LICENSE) except where a component
has its own terms. Preserve the applicable [attributions](NOTICE) and check the
licenses for robot assets, models, and datasets separately. The matching SDK
requires DexSim, a proprietary runtime licensed separately by DexForce.

## Develop from a checkout

The SDK and the `extensions/` project are members of one uv workspace. From
the repository root, select one of these installation methods. The lock covers
the Linux x86-64 Python 3.11 and 3.12 profiles. The native DexSim wheels use
the project index and the same hashes as the Docker profiles.
After changing workspace dependencies or the release version, run `uv lock`
and commit the updated `uv.lock`. CI checks it with `uv lock --check`.

```bash
uv sync --locked --all-packages --python 3.12
# Or, with pip and the configured DexSim index
python -m pip install -e . -e ./extensions
```

Use `python -m pip install -e .` in a fresh environment for the core alone.
`python scripts/install_dev.py --extra gensim` is a convenience wrapper for
pip. Both editable projects point directly to the checkout. Reinstall both
after switching worktrees, changing entry points, or updating VERSION.
`embodichain doctor` reports the selected packages and checks their versions.

## Build a paired release

The extension project links to the repository version and license files.
The source archive includes copies so that it can build outside the checkout.

```bash
python -m build
python -m build --outdir "$PWD/dist" extensions
python -m twine check dist/*
```

### First paired release

1. Check the existing SDK publisher and the
   [pending PyPI publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
   for `embodichain-extensions`. Both must authorize owner `DexForce`, repository
   `EmbodiChain`, workflow `release-publish.yml` and environment `pypi`.
   The GitHub environment alone does not grant PyPI upload rights.
2. Choose a new version for both packages, update the root `VERSION` file,
   refresh `uv.lock` and verify the builds above. Do not reuse the bundled
   0.3.3 release. The Git tag must match `v<VERSION>`.
3. Packaging PRs exercise the build and distribution checks. Only the tag
   build uploads `python-distributions`. Before publishing a GitHub release,
   verify that the successful run for the tag and commit contains both
   wheels and both source archives.
4. Publishing the GitHub release triggers `release-publish.yml`. It downloads
   the validated files for that tag and commit, checks the complete set,
   and uploads it to PyPI. Verify both package versions on PyPI and run
   `embodichain doctor` in clean SDK-only and paired environments.

### Migration notes for the release announcement

The default install now contains the SDK. Upgrade with
`python -m pip install --upgrade 'embodichain[extensions]'` to retain the
official catalog and training integrations, or choose `embodichain[learning]`
for training without the official catalog. Users of the old top-level
packages such as `embodichain_tasks` should update imports and YAML class
references to `embodichain.extensions.tasks` and the corresponding module
names. Existing `embodichain.extensions.*` imports and logical task config
paths remain valid. Source users should install both editable projects
from the same checkout.
