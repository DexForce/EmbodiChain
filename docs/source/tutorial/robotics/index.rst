Robotics
========

Use the table and cube from :doc:`../basics/scene` as a workspace.
Start by reading seven joint angles. Finish by moving four arms to
different targets in a single batched command. Each script declares its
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

Choose what to build next
-------------------------

.. toctree::
   :maxdepth: 1

   Robot manipulation <../manipulation/index>
   Assemble an arm and hand <../robot>
   Open a drawer with contact <../robot_articulation>
   Follow a straight line with IK <../solver>
   Plan motion <../motion_gen>
   Generate a trajectory <../trajectory_planning>

For another robot, see :doc:`/guides/add_robot`. To turn commands into
episodes, continue with :doc:`../environments/index`.
