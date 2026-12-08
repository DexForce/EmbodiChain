# EmbodiChain extensions

The optional `embodichain-extensions` wheel installs the official extensions
under `embodichain.extensions` and requires the matching `embodichain` version.
A release with both distributions supports `pip install 'embodichain[extensions]'`.

Upgrade a bundled release with `pip install --upgrade 'embodichain[extensions]'`
to keep the official features available. To switch to a core-only installation
after the upgrade, run `pip uninstall embodichain-extensions`.

| Package | Responsibility |
| --- | --- |
| [`embodichain.extensions.tasks`](tasks/README.md) | Official tasks, deployments, and reusable task components |
| [`embodichain.extensions.robots`](robots/README.md) | Concrete robot presets and the official robot catalog |
| [`embodichain.extensions.models`](models/README.md) | Bundled model implementations |
| [`embodichain.extensions.solvers`](solvers/README.md) | Native-physics deployment adapters |
| [`embodichain.extensions.sensors`](sensors/vlp16.py) | Official sensor presets |
| [`embodichain.extensions.benchmarks`](benchmarks/motion_generation/README.md) | Evaluation suites, planner adapters, scoring policies, and reports |

Add an official extension as
`extensions/src/embodichain/extensions/<name>/__init__.py`. The build discovers it
as `embodichain.extensions.<name>` and packages JSON, YAML,
URDF, README, license, attribution, and `preview.png` resources under
`embodichain/extensions/`. Declare any additional resource types in
`packaging/extensions/pyproject.toml`, alongside the plugin entry points.

Official task configuration references beginning with
`embodichain/extensions/tasks/configs/` resolve from the checkout or installed
wheel. Use the complete Python import path in configuration values that name a
factory or class, such as
`embodichain.extensions.models.dynamics.nerd.sl_recipe:build_supervised_trainer`.

The development installer installs both distributions from the current checkout
in editable mode. Run it from the repository root.

```bash
python scripts/install_dev.py
```

Use `--extra gensim` to add an optional core feature and pass pip options
after `--`. Keep the staged project under `build/` for the life of the editable
installation. Use `pip install -e .` for a core-only development environment.

Build the core and extensions wheels and source distributions from the same
checkout and version.

```bash
extension_project="$(mktemp -d)/embodichain-extensions"
python scripts/stage_extensions.py "$extension_project"
python -m build
python -m build --outdir dist "$extension_project"
```

The first release of `embodichain-extensions` requires a PyPI Trusted Publisher
for DexForce/EmbodiChain, workflow `release-publish.yml`, environment `pypi`.
