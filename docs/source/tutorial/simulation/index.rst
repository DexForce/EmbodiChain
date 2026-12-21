Simulation guides
==========================

Choose a topic independently after :doc:`../basics/index`. The detailed
scene example covers mesh assets and video export. The SR5 and BrainCo
lessons cover multi-component URDF assembly and camera mounting.

The general simulation scripts start with Newton and DexUni. For scripts
that support both backends, pass ``--physics default`` to compare results.
The :doc:`rigid constraint example <../rigid_constraint>` needs the Default
backend for native welds. The G1 USD tutorial also needs Default to preserve
the four closed gripper joints. The custom solver lesson supplies its own
Newton solver. Cloth and soft bodies use DexUni with VBD particle options.

Multiphysics and scene objects
------------------------------


.. toctree::
   :maxdepth: 1

   ../create_scene
   ../articulation
   tabletop_layout
   ../rigid_object_group
   ../rigid_constraint
   ../create_softbody
   ../create_cloth
   ../simple_newton_solver

For cables and fluids, run ``scripts/tutorials/sim/create_cable.py`` or
``scripts/tutorials/sim/create_fluid.py`` with ``--headless --renderer no-render``
on CUDA. Inspect the reported heights and reset checks.

Robots, sensors and visualization
---------------------------------


.. toctree::
   :maxdepth: 1

   panda_arm
   ../robot
   ../robot_articulation
   ../sensor
   ../point_cloud_visualization
   ../gizmo

For the low-level browser runtime see ``scripts/tutorials/visualization/README.md``.
For another robot see :doc:`/guides/add_robot`.

Motion and workspace
--------------------


.. toctree::
   :maxdepth: 1

   ../solver
   ../motion_gen
   ../trajectory_planning
   ../robot_workspace

* Try antipodal annotation with ``scripts/tutorials/grasp/grasp_generator.py``.
* Compare solutions using ``scripts/tutorials/sim/ik_manipulability_selection.py``.
* Color the workspace with ``scripts/tutorials/sim/workspace_manipulability_visualization.py``
  or compare path variants in ``scripts/tutorials/sim/planner/manipulability_augmentation_plot.py``.
* Explore :doc:`scene composition </overview/sim/scene/workflows>`, then use
  ``scripts/tutorials/sim/export_usd.py`` and ``scripts/tutorials/sim/import_usd.py``
  for USD exchange. For a closed-loop robot asset, see ``scripts/tutorials/sim/import_g1_usd.py``.
