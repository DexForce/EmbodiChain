Rigid object group tutorial
===========================

.. currentmodule:: embodichain.lab.sim

Create three cubes with different sizes and keep their names in one
``RigidObjectGroup``. Each cube can fall independently. Compare their
landing heights before giving a task a more complex layout.

The Code
~~~~~~~~

Start with the :doc:`single cube <basics/scene>` if you want to review
how the simulation is constructed. This exercise changes the declaration
of the objects.

.. dropdown:: Code for create_rigid_object_group.py
   :icon: code

   .. literalinclude:: ../../../scripts/tutorials/sim/create_rigid_object_group.py
      :language: python
      :linenos:


The Code Explained
~~~~~~~~~~~~~~~~~~


Adding a RigidObjectGroup
-------------------------

Pass a mapping from object IDs to ``RigidObjectCfg`` entries to
``sim.add_rigid_object_group()``. The cubes share physical properties.
Their edge lengths are 0.1, 0.2 and 0.3 m, and all centres start at 1 m.

.. literalinclude:: ../../../scripts/tutorials/sim/create_rigid_object_group.py
   :language: python
   :start-at: obj_group: RigidObjectGroup = sim.add_rigid_object_group(
   :end-before: print("[INFO]: Scene setup complete!")
   :dedent: 4


Running the tutorial
~~~~~~~~~~~~~~~~~~~~

To run the script from the repository root:

.. code-block:: bash

   python scripts/tutorials/sim/create_rigid_object_group.py

You can pass flags such as ``--headless``, ``--num_envs <n>``, and
``--device <cpu|cuda>`` to customize the run.

Use ``--viser`` to publish every constituent object in the group to the browser:

.. code-block:: bash

   python scripts/tutorials/sim/create_rigid_object_group.py --viser

Each group member has its own pose and browser node. Shared geometry remains
batched by the Viser backend. See
:doc:`/overview/sim/visualization/viser` for server and environment-selection
options.


Try it yourself
~~~~~~~~~~~~~~~

Predict the resting centre height of each cube. Double the edge length of
``cube_1`` and compare it with ``cube_2``. Stop the loop with Ctrl+C.

For objects that must keep a fixed offset, try :doc:`rigid_constraint`.
For different starting poses in every run, :doc:`sample a layout
<environments/tabletop_layout>`.
