Expansion Engine
================

How many ways can a robot pick up the same cube and put it on a target?
The Expansion Engine collects offline demonstrations from a configured
task. It proposes variations, asks a host to execute them and counts an
episode when the result passes the required checks and storage confirms
the write.

.. toctree::
   :hidden:
   :maxdepth: 1

   expansion/concepts
   expansion/scene
   expansion/trajectory
   expansion/visual
   expansion/execution

.. image:: /_static/examples/featured/expansion.jpg
   :alt: Comparison of task variants in the expansion showcase.
   :width: 100%

Explore the `expansion showcase example <https://github.com/DexForce/EmbodiChain/blob/main/examples/expansion/engine/showcase/README.md>`__ or
:doc:`run the UR5 exercise </tutorial/data/expansion>`.

Choose what to vary
-------------------

.. list-table::
   :header-rows: 1
   :widths: 26 36 38

   * - Question
     - Change
     - Inspect
   * - :doc:`expansion/scene`
     - Move the cube or goal, or vary the robot installation.
     - Can the robot still reach, lift and place the cube?
   * - :doc:`expansion/trajectory`
     - Choose another grasp, alter a free-motion path or adjust its timing.
     - Do the measured joints and tool path preserve the required contacts?
   * - :doc:`expansion/visual`
     - Change the material, lighting or camera calibration.
     - Which images describe the same physical episode?

Where it fits
-------------

The three engines in ``embodichain.gen_sim`` can supply assets, layouts
and task declarations. The Expansion Engine in ``embodichain.lab.expansion``
starts from a runnable deployment. You can reuse an existing
:doc:`Task Program </overview/task_program/index>` or bind a prepared
Real2Sim motion prototype to the program. Neither path requires a new
generation request.

The job declares the allowed variations and checks. Automatic propagation
of :doc:`TaskSpec constraints <task_spec>` into expansion remains planned.
The host owns simulation stepping and records evidence. The engine manages
which candidates run and which results count towards the quota.

Start with a job
----------------

From a checkout with the SDK, extensions and simulation dependencies
installed, inspect the bundled UR5 job before starting physics.

.. code-block:: bash

   embodichain expansion preflight --job examples/expansion/engine/job.default.yaml

Look for ``mode: cohort``, ``batch_size: 8`` and ``target_episodes: 8``.
The first eight attempts might yield fewer than eight demonstrations.
Read :doc:`expansion/concepts` to choose a collection mode and
:doc:`expansion/execution` to interpret the result.

For a learner that consumes batches while a producer runs, see
:doc:`Online Data Streaming </features/online_data>`.
