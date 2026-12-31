Generative Simulation
=====================

Prepare an object, construct a scene, describe a task or collect many
demonstrations of it. Choose an engine based on the input you already
have. An existing deployment can go straight to expansion.

.. toctree::
   :hidden:
   :maxdepth: 1

   asset_engine
   scene_engine
   task_engine
   expansion_engine
   task_spec
   model_services

Choose a workflow
-----------------

.. grid:: 1 1 2 2
   :gutter: 2

   .. grid-item-card:: Asset Engine
      :link: asset_engine
      :link-type: doc

      Prepare a mesh for simulation or generate an articulated asset.

   .. grid-item-card:: Scene Engine
      :link: scene_engine
      :link-type: doc

      Reconstruct a table from an image, edit the layout and export it.

   .. grid-item-card:: Task Engine
      :link: task_engine
      :link-type: doc

      Turn an instruction into requirements and a graph of Semantic Calls.

   .. grid-item-card:: Expansion Engine
      :link: expansion_engine
      :link-type: doc

      Vary a scene, motion or appearance and collect validated episodes.

**Try it.** :doc:`Generate a scene and plan from one photograph </tutorial/generative_sim>`.
To inspect a complete run without live model calls, follow the
:doc:`scripted deployment </guides/gensim_scripted_deployment>`.
To compare variations of one demonstration, see
:doc:`expansion_engine`.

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

See the `Task20 walkthrough <https://github.com/DexForce/EmbodiChain/blob/ec673e59f227400d3c618d9ac774d7a16344c547/examples/gensim/task20/README.md#stage-assets-and-inspect-a-deployment>`_
for the preparation and launch commands, including how to pass the grasp labels.

Architecture
------------

Consider the instruction “Pick up the red cup and place it on the tray.”
The scene must provide an accessible cup and tray. The task describes where
the cup should end up. A robot deployment connects those roles to physical
objects and supplies a policy for executing the calls. Expansion can
then vary the starting poses, grasp or camera while keeping the placement
goal fixed.

.. figure:: /_static/report_figures/generative-simulation.svg
   :alt: Real2Sim and Gen2Sim feed GenSim workflows, task execution, and validation. A second panel shows how engines use model providers.
   :class: dark-light
   :target: ../../_static/report_figures/generative-simulation.svg
   :width: 100%

   GenSim workflows and model-service integration. The dashed arrow from
   TaskSpec to the Expansion Engine marks planned constraint propagation
   (technical report, Figure 12).

The Asset, Scene and Task engines live in ``embodichain.gen_sim``.
Scene Engine can prepare geometry itself or reuse Asset Engine's
articulated-generation service. Task Engine can plan before a scene exists.

The :doc:`expansion_engine` lives in ``embodichain.lab.expansion``.
It works with a configured task and can use motion from a prepared real
demonstration. The job explicitly selects variations and validation rules.

Engine modules
--------------

.. list-table::
   :header-rows: 1
   :widths: 21 39 40

   * - Component
     - Output to inspect
     - How to use it
   * - :doc:`asset_engine`
     - Mesh or USD assets with physical and semantic metadata
     - Check dimensions, orientation and collision geometry before loading an asset.
   * - :doc:`scene_engine`
     - ``scene_export/`` with poses, assets and support relationships
     - Inspect the layout, generate variants or prepare it with
       :doc:`Scene Services </overview/sim/scene/index>`.
   * - :doc:`task_engine`
     - A task plan with a specification, graph and binding requirements
     - Review the intended outcome and proposed calls before selecting a robot.
   * - :doc:`expansion_engine`
     - Confirmed episodes, measured trajectories and optional RGB-D recordings
     - Compare physical outcomes, check coverage and export a training dataset.

From a plan to a measured result
--------------------------------

#. **Specify success.** A :doc:`Task Specification <task_spec>` describes
   what must hold. A candidate graph describes how to achieve it.
#. **Bind the roles.** For a qualified deployment, match each logical
   role to a physical entity. Inspect ``scene_qualification.json`` for
   missing objects or incompatible geometry.
#. **Prepare execution.** The :doc:`Task Program </overview/task_program/index>`
   binds calls to robot resources and an execution policy. Check the
   preflight report before running the episode.
#. **Measure the outcome.** The :doc:`Environment Framework </overview/gym/index>`
   steps the simulation. Inspect ``execution_report.json`` to see whether
   the cup was acquired, released and placed on the tray.
#. **Collect variations.** For a compatible deployment, configure an
   :doc:`expansion job <expansion/concepts>`. Inspect the number of
   committed episodes and the reasons other attempts failed.

To connect a service, choose the output it supplies. A segmentation
model handles one :doc:`model role <model_services>`. A generator that
returns a whole scene uses the :doc:`/guides/scene_providers` interface.

Diagnose a configured Task Program
----------------------------------

From a source checkout with the official extensions and required assets,
inspect a failing deployment without starting a model session:

.. code-block:: bash

   python -m embodichain.gen_sim.task_program_agent diagnose \
       --deployment path/to/task.yaml --seeds 0,101,202 --output diagnosis.json

The diagnosis runs simulation. For world-frame grasp approaches it uses
the scene binding to look up the physical object behind the semantic ID.
An unresolved pose is an inspection error, not evidence of an empty cone.

For assisted debugging, the ``run`` subcommand requires Linux, bubblewrap,
an authenticated local Codex CLI and a fresh ``--output`` directory.
Use ``--blind-mask`` to hide the deployment directory and resolved source
configs elsewhere in the checkout. Keep other copies of solutions outside
the checkout. Inspect ``report.json`` for the submitted configuration's
development gate and independent results. The latter include the primary
development seed as well as the confirmation seeds. Supply at least one
held-out seed with ``--confirm-seeds`` or omit the flag to sample two.
Only ``--skip-eval`` permits an explicitly empty ``--confirm-seeds`` list.
A successful run in this mode is ``completed_unverified``, never ``verified``.

Staging accepts official short names for embodiments and execution policies,
as well as deployment-relative files. Inline Task Program declarations are
staged under the same frozen or editable boundaries as their file equivalents.
With a standalone ``scene.component``, the agent stages its scene file and
relative assets for both debugging and independent evaluation. If the
deployment selects an environment by backend, the agent uses Gym's
``default`` entry (direct or under ``environment.variants``). To use a
different backend, select its file explicitly with ``environment.component``.
The selected file still owns the physics backend.

The selector and its components share one staged ``./assets/`` tree. If
two roots provide different files at the same relative path, staging
stops before simulation. Give those assets distinct paths and update their
references. Byte-identical copies can share a path.

Diagnosis and checkpoint resumes do not qualify a submission. By default,
``--eval-mode per-seed`` starts a separate process for each independent
verification seed with a read-only ``/bundle``. The optional
``--eval-mode single-boot`` reuses one process and is experimental.
Check recorded initial states before treating seeds as distinct layouts.
Use ``--stop-tokens`` to bound cumulative token spend and
``--skip-preflight-diagnose`` to omit baseline preflight diagnosis.

To check the client and sandbox without a robot, use ``smoke --output``
with a fresh directory. Success requires the Python probe to exit cleanly,
print ``221`` on stdout and the agent to return that same answer.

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

To execute a task in either setting, bind a Task Program to a prepared
scene and a compatible robot, then measure the physical outcome. A task can
combine reconstructed assets with generated layouts or motions.

In the technical report, Real2Sim reconstructs an ALOHA Static handover from
calibrated views and synchronized robot states (Figure 14). For Gen2Sim, an
image and an instruction specify the pieces and assembly order in RoboDojo
Build Tower (Figure 13).

Supporting modules
------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Module
     - Role
   * - :doc:`Task Specification <task_spec>`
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
