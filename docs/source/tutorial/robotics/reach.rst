Reach above the cube
====================

Turn a Cartesian target into joint commands and measure the tracking error.

Use the :ref:`official extensions <official-task-environments>`. The first run may download Panda assets.

**Expected result** — The reported flange position approaches (0.50, 0.10, 0.675) m in the local arena.

Run the lesson
--------------

This file includes the Panda setup from :doc:`control`.

.. code-block:: bash

   python -m scripts.tutorials.robotics.reach

:download:`Download reach.py <../../../../scripts/tutorials/robotics/reach.py>`
and run ``python reach.py`` in the download directory.

Build a flange target
---------------------

Let the cube settle. Add 0.25 m to the measured **centre** height to
get the desired flange position. Forward kinematics (FK) converts the
current arm angles into a 4 × 4 transform for each arena. Replacing
``target[:, :3, 3]`` preserves the current orientation.

.. literalinclude:: ../../../../scripts/tutorials/robotics/reach.py
   :language: python
   :start-at: sim.update(step=100)
   :end-at: target[:, :3, 3] = goals
   :dedent: 8

Solve and check the motion
---------------------------

Inverse kinematics (IK) starts from the current joint angles. Check
the success mask before sending the solution to the drives.

.. literalinclude:: ../../../../scripts/tutorials/robotics/reach.py
   :language: python
   :start-at: success, angles = robot.compute_ik
   :end-at: sim.update(step=150)
   :dedent: 8

Use FK again with the **measured** angles after stepping. This checks
where the flange actually moved. The CPU run ended about 2.1 mm from
the goal.

.. literalinclude:: ../../../../scripts/tutorials/robotics/reach.py
   :language: python
   :start-at: measured = robot.compute_fk
   :end-before: if __name__
   :dedent: 8

Try it yourself
---------------

Increase the vertical offset from 0.25 to 0.30 m. Compare the target height and measured error.

.. dropdown:: Check your prediction

   The target rises by 50 mm. Tracking error measures the executed motion. An IK failure means the solver did not find a solution for this position, orientation and seed.

.. dropdown:: Complete code for reach.py

   .. literalinclude:: ../../../../scripts/tutorials/robotics/reach.py
      :language: python

Move the target two metres higher. Check that the script stops before
sending commands if the solver reports failure. Restore the original
offset before :doc:`running the same calculation in parallel <parallel>`.
