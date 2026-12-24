Robotics
========

Follow the four numbered lessons in order, or choose an independent
topic below. Each Panda lesson includes its own table, cube and robot.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item::

      .. image:: /_static/tutorials/panda_tabletop.png
         :alt: A Panda arm mounted beside the red cube on the table.

   .. grid-item::

      **Before you start**

      The four Panda lessons run on CPU. Install the core SDK and
      official extensions (``pip install 'embodichain[extensions]'``, or from
      a checkout root below). The first run may download the Panda assets.

      .. code-block:: bash

         python -m pip install -e . -e ./extensions

.. _control-a-panda:

Panda learning path
-------------------

Read the seven joint angles, command a joint and reach above a cube.
Then run the same calculation for four arms at once.

.. toctree::
   :maxdepth: 1

   01 · Mount a Panda arm <robot>
   02 · Control a joint <control>
   03 · Reach above the cube <reach>
   04 · Reach four targets <parallel>

.. _choose-what-to-build-next:

Independent topics
------------------

Choose a model or a control problem. These exercises use different
robots and can be run in any order.

Robot models and joints
^^^^^^^^^^^^^^^^^^^^^^^

Load an arm and hand, inspect a passive drawer, then move the drawer
through contact with a robot.

.. toctree::
   :maxdepth: 1

   Assemble an arm and hand <../robot>
   Inspect a passive articulation <../articulation>
   Open a drawer with contact <../robot_articulation>

Motion and manipulation
^^^^^^^^^^^^^^^^^^^^^^^

.. toctree::
   :maxdepth: 1

   Control a robot with Gizmo <../gizmo>
   Follow a straight line with IK <../solver>
   Plan motion <../motion_gen>
   Generate a trajectory <../trajectory_planning>
   Compose skills and check grasps <../manipulation/index>

To add a new model, see :doc:`/guides/add_robot`. To turn commands into
episodes, :doc:`build a Gym environment <../basic_env>`.
