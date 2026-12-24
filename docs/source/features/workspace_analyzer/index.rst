Robot Workspace
===============

Measure where a robot arm can reach, cache valid reachability envelopes for
fast runtime pose sampling, and connect workspace constraints to scene and
robot feasibility checks before launching task execution or data expansion.

.. image:: /_static/workspace_analyzer/robot_workspace_hero.webp
   :alt: FrankaPanda 3D reachability and manipulability cutaway envelope, tabletop grasp feasibility screening, and Jacobian manipulability ellipsoids.
   :width: 100%

Choose a workflow
-----------------

.. list-table::
   :header-rows: 1
   :widths: 26 42 32

   * - Workflow
     - What it delivers
     - Where to start
   * - Offline reachability analysis
     - Sample joint, Cartesian, or planar workspaces with manipulability and
       constraint checks, then persist results to disk.
     - :doc:`workspace_analyzer` and :doc:`cli`
   * - Runtime pose sampling
     - Load cached reachable envelopes inside Gym reset/randomization events
       without solving IK from scratch.
     - :doc:`runtime` and :doc:`caches`
   * - Scene & robot feasibility
     - Screen object placements and robot installations jointly with
       ``RobotSceneWorkspace`` and ``scene.feasibility`` before Expansion
       Engine runs.
     - :ref:`expansion-scene-feasibility` and
       :doc:`/overview/generative_sim/expansion/scene`

Minimal runnable start
----------------------

Analyze and cache a predefined robot's joint-space reachability (requires
the local ``extensions/`` project for official robot presets, or pass ``--asset``
for a standalone URDF/USD):

.. code-block:: bash

   embodichain analyze-workspace \
       --robot FrankaPanda --mode joint_space --num-samples 20000

For an end-to-end example, see the
:doc:`red/green scene initialization showcase </tutorial/robot_workspace>`:
visualize fixed-grasp reachability on a round table, reject a red start, and
execute Task Program pick-and-place trials from green starts.

Documentation
-------------

.. toctree::
   :maxdepth: 2

   Overview and Usage <workspace_analyzer.md>
   Runtime Sampling <runtime.md>
   CLI <cli.md>
   Configuration System <configs.md>
   Sampling Strategies <samplers.md>
   Visualization Options <visualizers.md>
   Caching System <caches.md>
   Constraint Handling <constraints.md>
   Metric Computation <metrics.md>
