Mount a Panda arm
=================

Load an official robot and inspect its joint order.

Use the :ref:`official extensions <official-task-environments>`. The first run may download Panda assets. From the checkout root, run ``python -m pip install -e . -e ./extensions``.

**Expected result** — One row of seven joint angles in radians.

Run the lesson
--------------

Run the inspection script from the repository root.

.. code-block:: bash

   python -m scripts.tutorials.robotics.robot

How it works
------------

The base sits on the table surface. Select the original Panda explicitly. The default Franka model is FR3. The bare arm ends at the flange and has no finger joints.

.. literalinclude:: ../../../../scripts/tutorials/robotics/robot.py
   :language: python
   :pyobject: add_arm

After preparation, select the arm columns by control group. The first
dimension of the result counts arenas, even with a single robot.

.. literalinclude:: ../../../../scripts/tutorials/robotics/robot.py
   :language: python
   :start-at: joints = robot.get_joint_ids
   :end-at: print("Angles (rad)"

Try it yourself
---------------

Print the joint positions before and after advancing 20 steps. Compare the first and fourth angles.

.. dropdown:: Check your prediction

   The joint order stays fixed. Small changes as the drives settle are normal. If model lookup fails, check the extensions installation and asset access.

.. dropdown:: Complete code for robot.py

   .. literalinclude:: ../../../../scripts/tutorials/robotics/robot.py
      :language: python

Continue with :doc:`control` to command joint targets, or :doc:`../robot` to assemble a separate arm and hand. See the :doc:`example gallery </examples/index>` for applications.
