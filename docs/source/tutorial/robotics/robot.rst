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

:download:`Download robot.py <../../../../scripts/tutorials/robotics/robot.py>`
and run ``python robot.py`` in the download directory.

Mount the arm
-------------

``FrankaCfg`` defaults to FR3. Select the bare Panda explicitly and set
the base height to the tabletop height. The wrist joints have lower
torque limits, so they use lower stiffness and damping. Keep the handle
returned by ``sim.add_robot()``.

.. literalinclude:: ../../../../scripts/tutorials/robotics/robot.py
   :language: python
   :start-at: robot_cfg = FrankaCfg
   :end-at: sim.prepare()
   :dedent: 8

Read seven joint angles
-----------------------

``get_joint_ids("arm")`` gives the column indices in control-group order.
Select these columns for every arena with ``[:, joints]``. One arena and
seven joints give a tensor of shape ``(1, 7)``. The bare arm ends at the
flange and has no finger joints.

.. literalinclude:: ../../../../scripts/tutorials/robotics/robot.py
   :language: python
   :start-at: joints = robot.get_joint_ids
   :end-before: if __name__
   :dedent: 8

Try it yourself
---------------

Print the joint positions before and after advancing 20 steps. Compare the first and fourth angles.

.. dropdown:: Check your prediction

   The joint order stays fixed. Small changes as the drives settle are normal. If model lookup fails, check the extensions installation and asset access.

.. dropdown:: Complete code for robot.py

   .. literalinclude:: ../../../../scripts/tutorials/robotics/robot.py
      :language: python

Continue with :doc:`control` to command joint targets, or :doc:`../robot` to assemble a separate arm and hand. See the :doc:`example gallery </examples/index>` for applications.
