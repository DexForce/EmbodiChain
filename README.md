# EmbodiChain

![teaser](assets/imgs/teaser.jpg)

[![License](https://img.shields.io/github/license/DexForce/EmbodiChain?style=for-the-badge)](LICENSE)
[![Website](https://img.shields.io/badge/website-dexforce.com-yellow?style=for-the-badge&logo=google-chrome&logoColor=white)](https://dexforce.com/embodichain/index.html#/)
[![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-docs-blue?style=for-the-badge&logo=github&logoColor=white)](https://dexforce.github.io/EmbodiChain/main/index.html)
[![Python](https://img.shields.io/badge/python-3.11%20|%203.12-blue?style=for-the-badge&logo=python&logoColor=white)](https://docs.python.org/3/whatsnew/3.12.html)
[![Version](https://img.shields.io/github/v/release/DexForce/EmbodiChain?style=for-the-badge&label=version)](https://github.com/DexForce/EmbodiChain/releases)
---

EmbodiChain is an end-to-end, GPU-accelerated framework for embodied AI. It brings
robot simulation, generative data pipelines, and learning workflows together
so you can build environments, collect demonstrations, train policies, and
evaluate them in simulation.

> [!NOTE]
> EmbodiChain is in Alpha and under active development. See the
> [roadmap](https://dexforce.github.io/EmbodiChain/main/resources/roadmap.html)
> for planned work, and share bug reports or feature requests through
> [GitHub Issues](https://github.com/DexForce/EmbodiChain/issues).

## Key Features

- 🚀 **High-Fidelity GPU Simulation**: Realistic physics for rigid & deformable objects, advanced ray-traced sensors, all GPU-accelerated for high-throughput batch simulation.
- 🤖 **Unified Robot Learning Environment**: Standardized interfaces for Imitation Learning, Reinforcement Learning, and more.
- 📊 **Scalable Data Pipeline**: Automated data collection, efficient processing, and large-scale generation for model training.
- ⚡ **Efficient Training & Evaluation**: Online data streaming, parallel environment rollouts, and modern training paradigms.
- 🧩 **Modular & Extensible**: Easily integrate new robots, environments, and learning algorithms.

The figure below illustrates the overall architecture of EmbodiChain:

<p align="center">
  <img src="assets/imgs/frameworks.jpg" alt="architecture" width="90%"/>
</p>

Explore EmbodiChain's module relationships with the [interactive architecture visualization](https://dexforce.github.io/EmbodiChain/main/overview/architecture/index.html#).

## Getting Started

1. **Set up your environment** with the [Installation Guide](https://dexforce.github.io/EmbodiChain/main/quick_start/install.html), including Docker, local installation, Python compatibility, and optional dependencies.
2. **Create your first scene or preview an official task** with the [First Run guide](https://dexforce.github.io/EmbodiChain/main/quick_start/first_run.html).
3. **Explore runnable workflows** in the [examples](examples/README.md), or consult the [API Reference](https://dexforce.github.io/EmbodiChain/main/api_reference/index.html) to build your own.

After installing the [official extensions](#official-extensions), discover the
available tasks, robots, and examples.

```bash
embodichain list-task
embodichain list-robot
embodichain run-example --list
```

### Task Environments

Use `embodichain list-task` to discover tasks and `embodichain run-task` to launch
one with its configuration. See [Tasks](https://dexforce.github.io/EmbodiChain/main/resources/task/index.html)
for available tasks, runnable configurations, and task authoring guides.

Use the [external task template](templates/external_task/README.md) to install
and run a task maintained in a separate Python project.

Preflight a configured Task Program deployment with the installed CLI.

```bash
embodichain task-program inspect \
  embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.ur5.yaml \
  --explain
```

The example uses an official deployment from the extensions package. Add
`--json` for the compiled calls, scene bindings, parameter sources, and
acceptance conditions in a machine-readable report.

### Third-party Training Frameworks

EmbodiChain supports **RLinf** and **LeRobot** alongside its native trainers.
EmbodiChain owns simulation, task configuration and demonstration collection;
the selected framework owns its training runtime and checkpoints.

| Workflow | Entry point |
| --- | --- |
| RLinf: train against EmbodiChain Gym environments; the upstream example uses CartPole PPO | [RLinf integration](https://dexforce.github.io/EmbodiChain/main/guides/rlinf.html) |
| LeRobot: collect demonstrations, train official ACT and evaluate in simulation | [LeRobot integration](https://dexforce.github.io/EmbodiChain/main/guides/lerobot.html) · [Runnable ACT example](examples/learning/act/README.md) |
| Export finalized recordings for LeRobot 0.6.1 consumers | [Dataset export](https://dexforce.github.io/EmbodiChain/main/guides/lerobot_export.html) |

See [training framework selection](https://dexforce.github.io/EmbodiChain/main/guides/training_frameworks.html)
for dependency profiles, ownership and compatibility boundaries.

## Official Extensions

For a release that provides both wheels, use `pip install embodichain` for the
core SDK, or add the six official extensions with this extra.

```bash
pip install 'embodichain[extensions]'
```

The extra installs the matching `embodichain-extensions` distribution, which
provides the `embodichain.extensions` Python packages. For development from a
checkout, `python scripts/install_dev.py` installs the core and all official
extensions in editable mode.

| Module | What it provides | Explore |
| --- | --- | --- |
| `embodichain.extensions.tasks` | Official task environments, runnable deployments, and reusable scene and embodiment components for manipulation, locomotion, and classic control. | [Task configurations and authoring](extensions/src/embodichain/extensions/tasks/README.md) |
| `embodichain.extensions.robots` | Concrete robot presets, model assets, and calibrated defaults, organized by vendor and model. | [Robot catalog and configuration](extensions/src/embodichain/extensions/robots/README.md) |
| `embodichain.extensions.models` | Policy models for action prediction, and world models / neural dynamics models for predicting future states and environment dynamics. | [Model families and workflows](extensions/src/embodichain/extensions/models/README.md) |
| `embodichain.extensions.solvers` | Native physics deployment adapters. | [Solver adapters](extensions/src/embodichain/extensions/solvers/README.md) |
| `embodichain.extensions.sensors` | Official sensor presets, including the nominal VLP-16 lidar. | [Sensor backend support](docs/source/overview/sim/sensors/backend_support.md) |
| `embodichain.extensions.benchmarks` | Motion planning and Atomic Skill evaluation suites with scenarios, planner adapters, scoring, and reports. | [Benchmark suites and usage](extensions/src/embodichain/extensions/benchmarks/motion_generation/README.md) |

The core provides shared simulation, data, and learning infrastructure.
Extensions build on those APIs for specific workflows. See each workflow's
guide for model weights, datasets, and optional runtime dependencies.

See the [extension development guide](extensions/src/embodichain/extensions/README.md) for
installation from a checkout and package layout.

## Contribution Guide

We welcome contributions! Please see the [contribution guide](CONTRIBUTING.md) for guidelines on how to get started.

## Publications

See [Academic Publications](https://dexforce.github.io/EmbodiChain/main/resources/publications/README.html) for a complete list of academic papers related to EmbodiChain.

## Citation

If you find EmbodiChain helpful for your research, please consider citing our work:

```bibtex
@misc{EmbodiChain,
  author = {EmbodiChain Developers},
  title = {EmbodiChain: An end-to-end, GPU-accelerated, and modular platform for building generalized Embodied Intelligence},
  month = {November},
  year = {2025},
  url = {https://github.com/DexForce/EmbodiChain}
}
```

```bibtex
@misc{GS-World,
   author = {Guiliang Liu and Yueci Deng and Zhen Liu and Kui Jia},
   title = {GS-World: An Efficient, Engine-driven Learning Paradigm for Pursuing Embodied Intelligence using World
      Models of Generative Simulation},
   month = {October},
   year = {2025},
   journal = {TechRxiv}
}
```
