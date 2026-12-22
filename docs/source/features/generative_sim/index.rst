Generative Simulation
=====================

Prepare existing meshes with the Asset Engine, generate and edit
scenes with Scene Engine, or use Task Engine to interpret an instruction and
photograph into a semantic task graph. Their guides explain the separate asset,
scene, declaration, and execution responsibilities and the handoff to simulation.

Real2Sim and Gen2Sim settings
-----------------------------

Real2Sim anchors the simulation to a particular observed scene or interaction.
Gen2Sim starts from task requirements that can admit several layouts and
procedures. A reference image can fix the layout to reconstruct in Real2Sim or
specify the objects and spatial relations for a generated scene in Gen2Sim
(technical report, Section 3.3.1).

.. list-table:: Constraints and validation by setting (technical report, Table 3)
   :header-rows: 1
   :widths: 18 41 41

   * - Aspect
     - Real2Sim
     - Gen2Sim
   * - **Input constraints**
     - Observations or demonstrations specify a particular scene or episode
       to reconstruct.
     - Instructions and optional visual references specify required objects,
       spatial relations, and the intended outcome.
   * - Assets
     - Match observed geometry, scale, and joint information where available.
     - Generate geometry and articulations consistent with the requested objects.
   * - Scene
     - Reconstruct observed object poses and support relations, and align
       cameras to the source when calibration is available.
     - Construct a layout that satisfies the specified object roles and
       spatial relations.
   * - Motion
     - Use recorded poses, gripper signals, and event timing to guide replay
       where available.
     - Plan motions or compose a skill sequence that satisfies the instruction.
   * - **Validation goal**
     - Check agreement with the source where measurable. Calibration
       determines which poses, distances, and events can be compared.
     - Check the generated scene against the generation constraints and
       measure whether execution achieves the requested task outcome.

Both settings bind a Task Program to a prepared scene and a compatible robot,
then measure the physical outcome to determine task success. A task can
combine reconstructed assets with generated layouts or motions.

In the technical report, Real2Sim reconstructs an ALOHA Static handover from
calibrated views and synchronized robot states (Figure 14). For Gen2Sim, an
image and an instruction specify the pieces and assembly order in RoboDojo
Build Tower (Figure 13).

.. figure:: /_static/report_figures/generative-simulation.svg
   :alt: Real2Sim and Gen2Sim feed GenSim workflows, task execution, and validation. A second panel shows how engines use model providers.
   :class: dark-light
   :target: ../../_static/report_figures/generative-simulation.svg
   :width: 100%

   GenSim workflows and model-service integration. The dashed arrow from
   TaskSpec to the Expansion Engine marks planned constraint propagation
   (technical report, Figure 12).

Choose a workflow
-----------------

* :doc:`asset_engine` prepares an existing mesh for simulation.
* :doc:`scene_engine` generates or edits a scene from an image.
* :doc:`scene_providers` uses an installed third-party generator in a GenSim run.
* :doc:`task_engine` turns an instruction and image into a semantic task graph.

For execution, continue with :doc:`Task Program </overview/task_program/index>`
and :doc:`scene preparation </overview/sim/scene/workflows>` to bind and validate
the selected assets, scene, robot, and task declarations.

Run a prepared Task20 example
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Task20 provides tasks 1171 through 1190 for Franka, UR10, and Tianji. You can
run them from reset with :doc:`run-task </guides/run_task>` without generating
a new scene.

Use ``examples/gensim/task20/prepare_stock_cli.py`` to download and verify the
assets pinned by ``sources.yaml``. For offline runs, prefetch with
``--download-only``, transfer the dataset cache, then prepare the selected task
and robot with ``--offline``. Use a fresh cache when switching revisions and a
separate empty ``--state-root`` for each run.

See the `Task20 walkthrough <https://github.com/DexForce/EmbodiChain/blob/940686bc2bcfd151b11322b902797cfd53bacd27/examples/gensim/task20/README.md#stage-assets-and-inspect-a-deployment>`_
for the preparation and launch commands, including how to pass the grasp labels.

Architecture
------------

GenSim lives in ``embodichain.gen_sim``. Its three engines have independent CLI
and Python entry points. Role-bound model services, asset-processing workers, and task
contracts support these workflows; explicit runtime integrations turn their
outputs into physical scenes and executable tasks.

Solid arrows show how engine outputs reach a caller-owned integration. Dashed
arrows show selected service dependencies; each workflow selects the services
it needs.

.. mermaid::

   flowchart TB
       subgraph gensim["GenSim"]
           subgraph engines["Engine workflows"]
               asset["Asset Engine<br/>Prepared assets"]
               scene["Scene Engine<br/>Scene exports"]
               task["Task Engine<br/>Task declarations"]
           end
           subgraph support["Supporting modules"]
               models["GenSimServices<br/>Roles / adapters / ownership"]
               blender["Isolated Blender worker"]
               spec["TaskSpec"]
           end
           asset -.-> models
           scene -.-> models
           task -.-> models
           asset -.-> blender
           scene -.-> blender
           task -.-> spec
       end
       binding["Caller-owned runtime integration<br/>Scene / robot / program bindings<br/>Task Program / Atomic Skills / Gym"]
       asset --> binding
       scene --> binding
       task --> binding
       models ~~~ binding
       blender ~~~ binding
       spec ~~~ binding

Scene Engine reuses Asset Engine's articulated-generation service while owning
its own graph-conditioned mesh preparation and scene layout. The general
``asset-engine`` ingestion path is a separate entry point. Task Engine can plan from
an image and instruction without first running either asset or scene generation.

Executing a task requires explicit scene entities, robot profiles, Semantic
Call bindings, and acceptance checks. Callers can reuse existing assets, scenes,
and task declarations at this boundary. Physical success is established through
measured runtime evidence and the selected task criteria.

Engine modules
--------------

Module paths below are relative to ``embodichain.gen_sim``.

.. list-table::
   :header-rows: 1
   :widths: 22 43 35

   * - Module
     - Responsibility and input
     - Main output
   * - :doc:`Asset Engine <asset_engine>`

       ``asset_engine/``
     - Prepare an existing mesh through SimReady ingestion, normalization,
       semantic/physics annotation, and export. A separate service generates
       articulated assets from image/text observations.
     - Mesh/USD assets, physical and semantic metadata, and asset registry
       entries for ingestion runs; articulated USDCs for service-based generation.
   * - :doc:`Scene Engine <scene_engine>`

       ``scene_engine/``
     - Understand an image, generate assets and a support graph, refine layout,
       and export the scene. Edit an existing export or generate layout variants
       through the corresponding scene workflows.
     - Portable ``scene_export/`` containing assets, poses, and support
       relationships; optional scene USD packages and saved layout variants.
   * - :doc:`Task Engine <task_engine>`

       ``task_engine/``
     - Interpret an instruction and image, derive task requirements, plan
       canonical Semantic Calls, and check declaration coverage and binding needs.
     - Candidates, TaskSpec, image evidence, semantic graph, pending runtime
       bindings, validation reports, and an offline HTML viewer.

Supporting modules
------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Module
     - Role
   * - ``task_spec/``
     - Simulator-independent task requirements, semantic identity, predicate and
       milestone evaluation, and content-addressed caching. It evaluates supplied
       evidence; callers acquire physical observations.
   * - :doc:`Model services <model_services>`

       ``services/``
     - Capability contracts, role/profile configuration, adapter factories,
       lazy run-scoped ownership and safe call records. Existing engine client
       modules retain compatibility import paths.
   * - Blender process boundary
     - ``_blender_runtime.py`` sends file-based jobs to ``_blender_worker.py`` in
       an isolated Python environment. Asset and scene processing select the
       required mesh operations without mixing Blender's native dependencies
       into the main framework process.
   * - ``gradio_ui/``
     - Browser interfaces for asset and scene workflows, previews, and runtime
       tooling. Configuration, callbacks, and session-owned subprocess management
       keep presentation separate from engine and execution implementations.
   * - ``scene_engine/randomization/``
     - Adapt exported assets and support trees to shared scene expansion APIs;
       retain source identities, policies, saved variants, and replay behavior.

Shared numerical algorithms and physical scene operations are owned by
:doc:`Scene Services </overview/sim/scene/index>` and
``embodichain.compute.geometry``. GenSim adapts its assets, coordinate conventions,
and support graph to these services. Motion planning, explicit physics stepping,
observations, and recording belong to the simulation and Gym layers.

.. toctree::
   :maxdepth: 2

   Asset Engine <asset_engine.md>
   Scene Engine <scene_engine.md>
   External scene providers <scene_providers.md>
   Task Engine <task_engine.md>
   Model services <model_services.md>
