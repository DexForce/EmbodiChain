# <img src="assets/imgs/embodichain-mark.svg" alt="" height="25"> EmbodiChain

<img src="assets/imgs/embodichain-architecture-animated.svg" alt="EmbodiChain system architecture, from simulation inputs and task execution to robot learning, deployment, and evaluation" width="100%">

[![License](https://img.shields.io/github/license/DexForce/EmbodiChain?style=for-the-badge)](LICENSE)
[![Website](https://img.shields.io/badge/website-dexforce.github.io-yellow?style=for-the-badge&logo=google-chrome&logoColor=white)](https://dexforce.github.io/embodichain-site/)
[![GitHub Pages](https://img.shields.io/badge/GitHub%20Pages-docs-blue?style=for-the-badge&logo=github&logoColor=white)](https://dexforce.github.io/EmbodiChain/main/index.html)
[![Python](https://img.shields.io/badge/python-3.11%20|%203.12-blue?style=for-the-badge&logo=python&logoColor=white)](https://docs.python.org/3/whatsnew/3.12.html)
[![Version](https://img.shields.io/github/v/release/DexForce/EmbodiChain?style=for-the-badge&label=version)](https://github.com/DexForce/EmbodiChain/releases)
---

**EmbodiChain** is a unified, GPU-accelerated platform for **Generative
Simulation and Model Learning in Physical AI**. It integrates multiphysics
simulation, reusable task execution, and Real2Sim/Gen2Sim workflows so you can
build interactive worlds, scale robot experience, and learn both policies and
dynamics models in simulation.

**DexSim** is the required GPU-accelerated simulation runtime from DexForce. It provides
multiphysics and batched sensor rendering for parallel robot environments.
See the [EmbodiChain Technical Report (PDF)](https://dexforce.github.io/embodichain-site/downloads/2026-12-11/EmbodiChain-Technical-Report.pdf).

## Key Features

- 🚀 **GPU-parallel multiphysics** in DexSim uses DexUni to simulate rigid
  bodies, articulated robots, deformable objects, and fluids.
- 🎥 **Multimodal batch rendering** produces color, depth, and segmentation
  with rasterization and ray tracing. DexSim also supports differentiable
  3D Gaussian Splatting and relightable Gaussian–mesh rendering.
- 🤖 **Declarative robot tasks** compose reusable Atomic Skills in Task
  Programs that bind to compatible robots and scenes. Expert demonstrations
  and policy rollouts share the same physical outcome checks.
- 🌐 **Generative Simulation** combines Real2Sim and Gen2Sim to build assets,
  scenes, and executable tasks from observations, demonstrations, and
  instructions. Expand experience by varying layouts, motions, appearance,
  and physical properties under the same task objectives.
  See the [Real2Sim and Gen2Sim settings](https://dexforce.github.io/EmbodiChain/main/overview/generative_sim/index.html#real2sim-and-gen2sim-settings).
- ⚡ **Policy and dynamics model learning** covers imitation learning,
  model-free and model-based reinforcement learning, and supervised dynamics
  fitting from measured transitions. Online Data Streaming delivers expert
  demonstrations during training, and learned dynamics support prediction,
  planning, and differentiable policy optimization.

Explore EmbodiChain's module relationships with the [interactive architecture visualization](https://dexforce.github.io/EmbodiChain/main/overview/architecture/index.html#).

## Getting Started

1. **Set up your environment** with the [Installation Guide](https://dexforce.github.io/EmbodiChain/main/quick_start/install.html), including Docker, local installation, Python compatibility, and optional dependencies.
2. **Create your first scene or preview an official task** with the [First Run guide](https://dexforce.github.io/EmbodiChain/main/quick_start/first_run.html).
3. **Learn by doing** with the [simulation fundamentals](https://dexforce.github.io/EmbodiChain/main/tutorial/basics/index.html), browse runnable scripts in [examples](examples/README.md), or consult the [API Reference](https://dexforce.github.io/EmbodiChain/main/api_reference/index.html) to build your own.
4. **Learn while simulating** with the [Streaming DAgger tutorial](https://dexforce.github.io/EmbodiChain/main/tutorial/advanced/streaming.html) and the [Advanced Tutorials](https://dexforce.github.io/EmbodiChain/main/tutorial/advanced/index.html) on online data and interactive imitation.

After installing the [official extensions](#official-extensions), discover the
available tasks, robots, and examples.

```bash
embodichain list-task
embodichain list-robot
embodichain run-example --list --featured
embodichain run-example --list
```

### Task Environments

Use `embodichain list-task` to discover tasks and `embodichain run-task` to launch
one with its configuration. See [Tasks](https://dexforce.github.io/EmbodiChain/main/resources/task/index.html)
for available tasks, runnable configurations, and task authoring guides.

### Third-party Training Frameworks

EmbodiChain runs the simulation and records expert demonstrations. Each
framework trains the policy and saves its own checkpoints.
[Compare these workflows with EmbodiChain's native trainers](https://dexforce.github.io/EmbodiChain/main/guides/training_frameworks.html).

| Framework | Use case | Example |
| --- | --- | --- |
| [RLinf](https://dexforce.github.io/EmbodiChain/main/guides/rlinf.html) | Distributed reinforcement learning on EmbodiChain Gym tasks | [Train a CartPole policy with PPO](https://rlinf.readthedocs.io/en/latest/rst_source/examples/embodied/embodichain.html) |
| [LeRobot](https://dexforce.github.io/EmbodiChain/main/guides/lerobot.html) | Visual imitation learning from recorded demonstrations | [Train and evaluate ACT on Franka PushCube](examples/learning/act/README.md) |

For CartPole, install RLinf separately in the worker environment. For
PushCube, use Python 3.12 with LeRobot 0.7.1.

To use finalized recordings with LeRobot 0.6.1, run the
[standalone dataset exporter](https://dexforce.github.io/EmbodiChain/main/guides/lerobot_export.html)
in a separate environment.

## Official Extensions

PyPI provides the `embodichain` SDK. For the official tasks, robot presets,
models, Playground scenarios, solvers, sensors and benchmarks, clone the
repository and install both projects from its root. Choose the release tag
you want to run and [configure the DexSim index](https://dexforce.github.io/EmbodiChain/main/quick_start/install.html#package-indexes)
before installing.

```bash
git clone --branch v0.4.0 --depth 1 https://github.com/DexForce/EmbodiChain.git
cd EmbodiChain
python -m pip install -e . -e ./extensions
embodichain doctor
```

For development on `main`, omit `--branch v0.4.0`. On Linux x86-64 you can
also use `uv sync --locked --all-packages --python 3.12`. Keep the checkout
in place for editable installs. The local `embodichain-extensions` project
selects the matching SDK and its learning dependencies.

Use `embodichain[learning]` for training with your own tasks. To add GenSim
or ONNX deployment to an official setup, run `python -m pip install -e ".[gensim,policy-deploy]" -e ./extensions`
from the same checkout. See the [workspace guide](extensions/README.md).

| Module | What it provides | Explore |
| --- | --- | --- |
| `embodichain.extensions.tasks` | Official task environments, runnable deployments, and reusable scene and embodiment components for manipulation, locomotion, and classic control. | [Task configurations and authoring](extensions/src/embodichain/extensions/tasks/README.md) |
| `embodichain.extensions.robots` | Concrete robot presets, model assets, and calibrated defaults, organized by vendor and model. | [Robot catalog and configuration](extensions/src/embodichain/extensions/robots/README.md) |
| `embodichain.extensions.models` | Policy models for action prediction, and world models / neural dynamics models for predicting future states and environment dynamics. | [Model families and workflows](extensions/src/embodichain/extensions/models/README.md) |
| `embodichain.extensions.playground` | Policy providers, scenarios and presentations. | [Playground sources](https://github.com/DexForce/EmbodiChain/tree/main/extensions/src/embodichain/extensions/playground) |
| `embodichain.extensions.solvers` | Native physics deployment adapters. | [Solver adapters](extensions/src/embodichain/extensions/solvers/README.md) |
| `embodichain.extensions.sensors` | Official sensor presets, including the nominal VLP-16 lidar. | [Sensor backend support](docs/source/overview/sim/sensors/backend_support.md) |
| `embodichain.extensions.benchmarks` | Motion-generation evaluation suites for offline planners and online controllers, with workloads, adapters, scoring, and reports. | [Benchmark suites and usage](extensions/src/embodichain/extensions/benchmarks/motion_generation/README.md) |

The core provides shared simulation, data, and learning infrastructure.
Extensions build on those APIs for specific workflows. See each workflow's
guide for model weights, datasets, and optional runtime dependencies.

See the [extension development guide](extensions/README.md) for
installation from a checkout and package layout.

## Licensing

The EmbodiChain framework and official extensions use the [Apache License 2.0](LICENSE)
except where separately indicated. See [NOTICE](NOTICE) and the license files
included with individual components and assets.

DexSim is a proprietary dependency with separate terms. Both the default and
Newton physics backends use it. Before installing, obtain the terms for your
DexSim version from DexForce or your distributor. Check redistribution rights
before sharing a [container image](docker/LICENSING.md) that includes the runtime.

## Contribution Guide

We welcome contributions! Please see the [contribution guide](CONTRIBUTING.md) for guidelines on how to get started.

## Publications

See [Academic Publications](https://dexforce.github.io/embodichain-site/en/research/) for a complete list of academic papers related to EmbodiChain.

## Citation

If you find EmbodiChain helpful for your research, please consider citing our work:

```bibtex
@article{deng2026embodichaingenerativesimulationmodel,
  title={{EmbodiChain}: Generative Simulation and Model Learning for {Physical AI}},
  author={Yueci Deng and Junhui Chen and Yulong Wu and Menghong Xie and Yang Ju and Tao Wang and Siyuan Chen and Chen Ma and Keqi Ye and Zihao Yang and LiZhe Chen and Jian Chen and Jietao Chen and Lihao Zheng and Yunxin Tai and Yanjun Wei and Sheng Xu and Muzi Wang and Jiadong Lin and Wenda Shi and Xudong Han and Chen Yang and Chunhui Wen and Ruiyi Zhao and Ruixiang Wang and Zhen Yang and Ruixin Wu and Fengkai Liu and Chengkun Li and Kecheng Li and Ruixin Jin and Guiliang Liu and Kui Jia},
  journal={arXiv preprint arXiv:2612.18550},
  year={2026},
  url={https://arxiv.org/abs/2612.18550}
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
