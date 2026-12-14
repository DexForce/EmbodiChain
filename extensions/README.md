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

## Develop from a checkout

The SDK and the `extensions/` project are members of one uv workspace. From
the repository root, select one of these installation methods. The lock covers
the Linux x86-64 Python 3.11 and 3.12 profiles. The native DexSim wheels use
the project index and the same hashes as the Docker profiles.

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

The first release of `embodichain-extensions` requires a PyPI Trusted Publisher
for DexForce/EmbodiChain, workflow `release-publish.yml`, environment `pypi`.
