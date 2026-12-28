# EmbodiChain extensions

The official extensions are a local project in this repository. PyPI publishes
only the SDK. From the repository root, install the SDK and extensions together
with `python -m pip install -e . -e ./extensions`. The local distribution
`embodichain-extensions` requires the same version of `embodichain[learning]`
and exposes `embodichain.extensions.*`. Keep the checkout in place.

| Package | Responsibility |
| --- | --- |
| [`embodichain.extensions.tasks`](src/embodichain/extensions/tasks/README.md) | Official tasks, deployments, and reusable task components |
| [`embodichain.extensions.robots`](src/embodichain/extensions/robots/README.md) | Concrete robot presets and the official robot catalog |
| [`embodichain.extensions.scenes`](src/embodichain/extensions/scenes/README.md) | Official reusable SimReady scenes, shared prefabs, and domain scene providers (`embodichain.scenes` entry point) |
| [`embodichain.extensions.models`](src/embodichain/extensions/models/README.md) | Bundled model implementations and policy catalog (`embodichain.policies` entry point) |
| [`embodichain.extensions.playground`](src/embodichain/extensions/playground/) | Playground policy providers, curated demo presets (`embodichain.playground_demos`), scenarios, and presentations |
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

## Validate the workspace before release

The extension project links to the repository version and license files.
The source archive includes copies so that it can build outside the checkout.

```bash
python -m build
python -m build --outdir "$PWD/dist" extensions
python -m twine check dist/*
```

CI validates both projects, including their version match and entry points.
Only the SDK wheel and source archive enter the `python-distributions` tag
artifact and the PyPI publisher. The extensions project carries the
`Private :: Do Not Upload` classifier. Keep it out of the SDK dependencies
and extras.

### Upgrading from a bundled release

Choose the matching Git tag and use the checkout installation above.
Replace legacy Python imports and YAML references such as `embodichain_tasks`
with `embodichain.extensions.tasks`. The logical task configuration paths
are unchanged. Run `python -m pip uninstall embodichain-extensions` to
remove the local extensions while keeping the SDK.
