Environment Framework
=====================

A simulation gives you a robot and a scene. An environment defines what a
controller can do, what it observes and when an episode ends. EmbodiChain
exposes these decisions through the Gymnasium API. Each arena occupies one
row in the batch, so two episodes can end on different steps.

.. grid:: 1 1 2 2
   :gutter: 2

   .. grid-item-card:: Environments
      :link: environments
      :link-type: doc

      Choose a custom Gym loop, a scene assembled from configuration or a
      differentiable transition.

   .. grid-item-card:: Environment Configuration
      :link: configuration
      :link-type: doc

      Bind a physical environment and a robot to a task ID. Find which
      file owns a setting.

   .. grid-item-card:: Runtime & Lifecycle
      :link: runtime
      :link-type: doc

      Follow a control step, reset selected arenas and recover the final
      observation before reset.

   .. grid-item-card:: Managers & Functors
      :link: managers
      :link-type: doc

      Connect actions, events, observations, rewards, termination
      conditions and dataset writers.

   .. grid-item-card:: Task Execution & Evaluation
      :link: execution
      :link-type: doc

      Compare policy and expert execution. Distinguish a completed motion
      from an accepted task.

   .. grid-item-card:: Recording & Replay
      :link: recording
      :link-type: doc

      Choose what to capture, commit selected episodes and replay them
      with or without physics.

One step in two arenas
----------------------

:download:`Download inspect_push_cube.py <examples/inspect_push_cube.py>`
and run ``python inspect_push_cube.py`` with the
:doc:`SDK and official extensions installed </quick_start/install>`.
This CPU example needs no renderer or trained policy. The first run may
download assets.

The script loads :download:`the PushCube deployment <../../../../extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/push_cube/env.configured_rl.yaml>`
and shortens its 100-step limit to three for the reset experiment.
``config_to_cfg()`` registers this configuration-defined task in the current
process. Run the example in a fresh interpreter.

.. literalinclude:: examples/inspect_push_cube.py
   :language: python
   :start-at: path = resolve_config_path(
   :end-at: print("Goal positions"
   :dedent: 4

A zero action asks the six controlled arm joints to hold their current
positions. The action has shape ``(2, 6)``, the reward ``(2,)``. Each
arena supplies a 4 × 4 cube transform and a three-coordinate goal.
See :doc:`how the configuration defines these fields <configuration>`.

What happens if you restart only the second arena? Follow the rest of
the script in :doc:`Runtime & Lifecycle <runtime>` to see why the final
observation can have fewer rows than the live observation.

Where the environment fits
--------------------------

.. figure:: /_static/report_figures/task-execution.svg
   :alt: Expert and policy commands enter the same Gym host. Measured outcomes inform task acceptance, rewards and termination.
   :class: dark-light
   :target: ../../_static/report_figures/task-execution.svg
   :width: 100%

   :doc:`Simulation </overview/sim/index>` advances the physical world.
   :doc:`Task Programs </overview/task_program/index>` and
   :doc:`learned policies </overview/learning/index>` can use the same
   environment to act in it.

For a walkthrough, :doc:`build a Gym environment </tutorial/basic_env>`.
To launch an existing task, see :doc:`/guides/run_task`.

.. toctree::
   :hidden:
   :maxdepth: 2

   environments
   configuration
   runtime
   managers
   execution
   recording
