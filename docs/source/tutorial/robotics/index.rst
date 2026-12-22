Robotics
========

Use the table and cube from :doc:`../basics/scene` as a workspace.
Start by reading seven joint angles. Finish by moving four arms to
different targets in a single batched command. Each of the four scripts declares its
own table, cube and robot. You can start with any lesson once the SDK
and official extensions are installed.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item::

      .. image:: /_static/tutorials/panda_tabletop.png
         :alt: A Panda arm mounted beside the red cube on the table.

   .. grid-item::

      **Before you start**

      Run these lessons on CPU with the official robot presets. Install
      both packages from the checkout root. The first run may download
      the Panda assets.

      .. code-block:: bash

         python -m pip install -e . -e ./extensions

Control a Panda
---------------

.. toctree::
   :maxdepth: 1

   01 · Mount a Panda arm <robot>
   02 · Control a joint <control>
   03 · Reach above the cube <reach>
   04 · Reach four targets <parallel>

.. _choose-what-to-build-next:

Robot models and joints
-----------------------

Load an arm and hand, inspect a passive drawer, then move the drawer
through contact with a robot.

.. toctree::
   :maxdepth: 1

   Assemble an arm and hand <../robot>
   Inspect a passive articulation <../articulation>
   Open a drawer with contact <../robot_articulation>

Motion and manipulation
-----------------------

.. toctree::
   :maxdepth: 1

   Control a robot with Gizmo <../gizmo>
   Follow a straight line with IK <../solver>
   Plan motion <../motion_gen>
   Generate a trajectory <../trajectory_planning>
   Compose skills and check grasps <../manipulation/index>

To add a new model, see :doc:`/guides/add_robot`. To turn commands into
episodes, :doc:`build a Gym environment <../basic_env>`.
