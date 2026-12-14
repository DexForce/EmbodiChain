EmbodiChain
============

**EmbodiChain** is a unified, GPU-accelerated platform for **Generative
Simulation and Model Learning in Physical AI**. It integrates
multiphysics simulation, reusable task execution, and Real2Sim/Gen2Sim
workflows so you can build interactive worlds, scale robot experience,
and learn both policies and dynamics models in simulation.

**DexSim** is EmbodiChain’s GPU-accelerated simulation engine. It
provides multiphysics and batched sensor rendering for parallel robot
environments. See the `EmbodiChain Technical Report
(PDF) <https://dexforce.github.io/embodichain-site/downloads/2026-12-11/EmbodiChain-Technical-Report.pdf>`__.

Key Features
------------

- 🚀 **GPU-parallel multiphysics** in DexSim uses DexUni to simulate
  rigid bodies, articulated robots, deformable objects, and fluids.
- 🎥 **Multimodal batch rendering** produces color, depth, and
  segmentation with rasterization and ray tracing. DexSim also supports
  differentiable 3D Gaussian Splatting and relightable Gaussian–mesh
  rendering.
- 🤖 **Declarative robot tasks** compose reusable Atomic Skills in Task
  Programs that bind to compatible robots and scenes. Expert
  demonstrations and policy rollouts share the same physical outcome
  checks.
- 🌐 **Generative Simulation** combines Real2Sim and Gen2Sim to build
  assets, scenes, and executable tasks from observations,
  demonstrations, and instructions. Expand experience by varying
  layouts, motions, appearance, and physical properties under the same
  task objectives. See the `Real2Sim and Gen2Sim
  settings <features/generative_sim/index.html#real2sim-and-gen2sim-settings>`__.
- ⚡ **Policy and dynamics model learning** covers imitation learning,
  model-free and model-based reinforcement learning, and supervised
  dynamics fitting from measured transitions. Online Data Streaming
  delivers expert demonstrations during training, and learned dynamics
  support prediction, planning, and differentiable policy optimization.

Explore EmbodiChain’s module relationships with the `interactive
architecture visualization <overview/architecture/index.html#>`__.

Getting Started
---------------

1. **Set up your environment** with the `Installation
   Guide <quick_start/install.html>`__, including Docker, local
   installation, Python compatibility, and optional dependencies.
2. **Create your first scene or preview an official task** with the
   `First Run guide <quick_start/first_run.html>`__.
3. **Explore runnable workflows** in the
   `examples <https://github.com/DexForce/EmbodiChain/blob/main/examples/README.md>`__,
   or consult the `API Reference <api_reference/index.html>`__ to build
   your own.

After installing the `official extensions <#official-extensions>`__,
discover the available tasks, robots, and examples.

.. code:: bash

   embodichain list-task
   embodichain list-robot
   embodichain run-example --list

Task Environments
~~~~~~~~~~~~~~~~~

Use ``embodichain list-task`` to discover tasks and
``embodichain run-task`` to launch one with its configuration. See
`Tasks <resources/task/index.html>`__ for available tasks, runnable
configurations, and task authoring guides.

Create a standalone `external task
project <https://github.com/DexForce/EmbodiChain/blob/main/templates/external_task/README.md>`__
using only the SDK. The generated package includes a robot asset,
deployment, task registration, and a test.

.. code:: bash

   embodichain new project my_robot
   cd my_robot
   python -m pip install -e '.[test]'
   python -m pytest tests
   embodichain show-task my_robot.tasks:slider

Preflight a configured Task Program deployment with the installed CLI.

.. code:: bash

   embodichain task-program inspect \
     embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.ur5.yaml \
     --explain

The example uses an official deployment from the extensions package. Add
``--json`` for the compiled calls, scene bindings, parameter sources,
and acceptance conditions in a machine-readable report.

Third-party Training Frameworks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

EmbodiChain supports **RLinf** and **LeRobot** alongside its native
trainers. EmbodiChain owns simulation, task configuration and
demonstration collection; the selected framework owns its training
runtime and checkpoints.

+-----------------------------------+------------------------------------------------------------------------------------------------+
| Workflow                          | Entry point                                                                                    |
+===================================+================================================================================================+
| RLinf: train against EmbodiChain  | `RLinf integration <guides/rlinf.html>`__                                                      |
| Gym environments; the upstream    |                                                                                                |
| example uses CartPole PPO         |                                                                                                |
+-----------------------------------+------------------------------------------------------------------------------------------------+
| LeRobot: collect demonstrations,  | `LeRobot integration <guides/lerobot.html>`__ · `Runnable ACT                                  |
| train official ACT and evaluate   | example <https://github.com/DexForce/EmbodiChain/blob/main/examples/learning/act/README.md>`__ |
| in simulation                     |                                                                                                |
+-----------------------------------+------------------------------------------------------------------------------------------------+
| Export finalized recordings for   | `Dataset export <guides/lerobot_export.html>`__                                                |
| LeRobot 0.6.1 consumers           |                                                                                                |
+-----------------------------------+------------------------------------------------------------------------------------------------+

See `training framework selection <guides/training_frameworks.html>`__
for dependency profiles, ownership and compatibility boundaries.

Official Extensions
-------------------

The default installation contains the SDK. To keep the official tasks,
robots, models, solvers, sensors, and benchmarks when upgrading from a
bundled release, install both matching distributions together.

.. code:: bash

   pip install --upgrade 'embodichain[extensions]'

The extra installs the matching ``embodichain-extensions`` distribution,
which provides the ``embodichain.extensions`` Python packages. Run
``embodichain doctor`` to check the active versions and paths. Use
``pip uninstall embodichain-extensions`` to return to the SDK alone
after upgrading.

For training and LeRobot without official tasks, install
``embodichain[learning]``. The official package already selects this
profile for its learning workflows. Add ``[gensim]`` for scene
generation, ``[dev]`` for Black and pytest, or ``[all]`` for all runtime
profiles. The SDK includes the simulation engine and Torch.

From a checkout, install the two editable projects using
``python -m pip install -e . -e ./extensions`` or
``uv sync --locked --all-packages --python 3.12`` on Linux x86-64. See
the `workspace
guide <https://github.com/DexForce/EmbodiChain/blob/main/extensions/README.md>`__
for build and installation details.

+---------------------------------------+-----------------------+-------------------------------------------------------------------------------------------------------------------------------------------+
| Module                                | What it provides      | Explore                                                                                                                                   |
+=======================================+=======================+===========================================================================================================================================+
| ``embodichain.extensions.tasks``      | Official task         | `Task configurations and                                                                                                                  |
|                                       | environments,         | authoring <https://github.com/DexForce/EmbodiChain/blob/main/extensions/src/embodichain/extensions/tasks/README.md>`__                    |
|                                       | runnable deployments, |                                                                                                                                           |
|                                       | and reusable scene    |                                                                                                                                           |
|                                       | and embodiment        |                                                                                                                                           |
|                                       | components for        |                                                                                                                                           |
|                                       | manipulation,         |                                                                                                                                           |
|                                       | locomotion, and       |                                                                                                                                           |
|                                       | classic control.      |                                                                                                                                           |
+---------------------------------------+-----------------------+-------------------------------------------------------------------------------------------------------------------------------------------+
| ``embodichain.extensions.robots``     | Concrete robot        | `Robot catalog and                                                                                                                        |
|                                       | presets, model        | configuration <https://github.com/DexForce/EmbodiChain/blob/main/extensions/src/embodichain/extensions/robots/README.md>`__               |
|                                       | assets, and           |                                                                                                                                           |
|                                       | calibrated defaults,  |                                                                                                                                           |
|                                       | organized by vendor   |                                                                                                                                           |
|                                       | and model.            |                                                                                                                                           |
+---------------------------------------+-----------------------+-------------------------------------------------------------------------------------------------------------------------------------------+
| ``embodichain.extensions.models``     | Policy models for     | `Model families and                                                                                                                       |
|                                       | action prediction,    | workflows <https://github.com/DexForce/EmbodiChain/blob/main/extensions/src/embodichain/extensions/models/README.md>`__                   |
|                                       | and world models /    |                                                                                                                                           |
|                                       | neural dynamics       |                                                                                                                                           |
|                                       | models for predicting |                                                                                                                                           |
|                                       | future states and     |                                                                                                                                           |
|                                       | environment dynamics. |                                                                                                                                           |
+---------------------------------------+-----------------------+-------------------------------------------------------------------------------------------------------------------------------------------+
| ``embodichain.extensions.solvers``    | Native physics        | `Solver adapters <https://github.com/DexForce/EmbodiChain/blob/main/extensions/src/embodichain/extensions/solvers/README.md>`__           |
|                                       | deployment adapters.  |                                                                                                                                           |
+---------------------------------------+-----------------------+-------------------------------------------------------------------------------------------------------------------------------------------+
| ``embodichain.extensions.sensors``    | Official sensor       | `Sensor backend support <https://github.com/DexForce/EmbodiChain/blob/main/docs/source/overview/sim/sensors/backend_support.md>`__        |
|                                       | presets, including    |                                                                                                                                           |
|                                       | the nominal VLP-16    |                                                                                                                                           |
|                                       | lidar.                |                                                                                                                                           |
+---------------------------------------+-----------------------+-------------------------------------------------------------------------------------------------------------------------------------------+
| ``embodichain.extensions.benchmarks`` | Motion planning and   | `Benchmark suites and                                                                                                                     |
|                                       | Atomic Skill          | usage <https://github.com/DexForce/EmbodiChain/blob/main/extensions/src/embodichain/extensions/benchmarks/motion_generation/README.md>`__ |
|                                       | evaluation suites     |                                                                                                                                           |
|                                       | with scenarios,       |                                                                                                                                           |
|                                       | planner adapters,     |                                                                                                                                           |
|                                       | scoring, and reports. |                                                                                                                                           |
+---------------------------------------+-----------------------+-------------------------------------------------------------------------------------------------------------------------------------------+

The core provides shared simulation, data, and learning infrastructure.
Extensions build on those APIs for specific workflows. See each
workflow’s guide for model weights, datasets, and optional runtime
dependencies.

See the `extension development
guide <https://github.com/DexForce/EmbodiChain/blob/main/extensions/README.md>`__
for installation from a checkout and package layout.

Contribution Guide
------------------

We welcome contributions! Please see the `contribution
guide <https://github.com/DexForce/EmbodiChain/blob/main/CONTRIBUTING.md>`__
for guidelines on how to get started.

Publications
------------

See `Academic
Publications <https://dexforce.github.io/embodichain-site/en/research/>`__
for a complete list of academic papers related to EmbodiChain.

Citation
--------

If you find EmbodiChain helpful for your research, please consider
citing our work:

.. code-block:: bibtex

   @article{deng2026embodichaingenerativesimulationmodel,
     title={{EmbodiChain}: Generative Simulation and Model Learning for {Physical AI}},
     author={Yueci Deng and Junhui Chen and Yulong Wu and Menghong Xie and Yang Ju and Tao Wang and Siyuan Chen and Chen Ma and Keqi Ye and Zihao Yang and LiZhe Chen and Jian Chen and Jietao Chen and Lihao Zheng and Yunxin Tai and Yanjun Wei and Sheng Xu and Muzi Wang and Jiadong Lin and Wenda Shi and Xudong Han and Chen Yang and Chunhui Wen and Ruiyi Zhao and Ruixiang Wang and Zhen Yang and Ruixin Wu and Fengkai Liu and Chengkun Li and Kecheng Li and Ruixin Jin and Guiliang Liu and Kui Jia},
     journal={arXiv preprint arXiv:2612.18550},
     year={2026},
     url={https://arxiv.org/abs/2612.18550}
   }

.. code-block:: bibtex

   @misc{GS-World,
      author = {Guiliang Liu and Yueci Deng and Zhen Liu and Kui Jia},
      title = {GS-World: An Efficient, Engine-driven Learning Paradigm for Pursuing Embodied Intelligence using World
         Models of Generative Simulation},
      month = {October},
      year = {2025},
      journal = {TechRxiv}
   }
