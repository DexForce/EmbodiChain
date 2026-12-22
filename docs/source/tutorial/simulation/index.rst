Simulation
==========

Pick a topic after :doc:`../basics/index`. Most scripts use Newton with
DexUni. When a script supports both backends, pass ``--physics default``
to compare the results.

Scenes and assets
-----------------

.. toctree::
   :maxdepth: 1

   ../create_scene
   ../articulation
   tabletop_layout
   ../rigid_object_group
   ../rigid_constraint

The rigid constraint exercise uses the Default backend for native welds.
For :doc:`scene composition </overview/sim/scene/workflows>` and USD exchange,
try ``scripts/tutorials/sim/export_usd.py`` and ``scripts/tutorials/sim/import_usd.py``.
The G1 import in ``scripts/tutorials/sim/import_g1_usd.py`` uses Default to
preserve four closed gripper joints.

Multiphysics
------------

Start with :doc:`rigid contact with cloth <../basics/cloth_contact>` in
DexUni's composed kernel. The cloth and soft-body exercises below explore
VBD particle settings. For panel materials and full surface contact,
see :doc:`cloth and gel with DexUniCHA <../advanced/multiphysics>`.

.. toctree::
   :maxdepth: 1

   ../create_cloth
   ../create_softbody
   ../simple_newton_solver

For cables and fluids, run ``scripts/tutorials/sim/create_cable.py`` or
``scripts/tutorials/sim/create_fluid.py`` with ``--headless --renderer no-render``
on CUDA. Inspect the reported heights and reset checks.

Sensors and visualization
-------------------------

Start with :doc:`a fixed camera <../data/camera>` or mount a sensor
on the SR5 arm.

.. toctree::
   :maxdepth: 1

   ../sensor
   ../point_cloud_visualization
   ../gizmo

For the browser runtime, see ``scripts/tutorials/visualization/README.md``.
For kinematics, planning and robot setup, see :doc:`../robotics/index`.
