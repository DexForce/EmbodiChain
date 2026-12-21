Reach above the cube
====================

Turn a Cartesian target into joint commands and measure the tracking error.

Use the :ref:`official extensions <official-task-environments>`. The first run may download Panda assets.

**Expected result** — The reported flange position approaches (0.50, 0.10, 0.675) m in the local arena.

Run the lesson
--------------

Use the same Panda configuration as in :doc:`control`.

.. code-block:: bash

   python -m scripts.tutorials.robotics.reach

How it works
------------

Forward kinematics (FK) gives the current flange transform. Replace its translation with the cube centre plus 25 cm, keeping its orientation. Inverse kinematics (IK) starts from the current joint angles. Check the success flag before sending commands, then recompute FK from measured joints.

.. literalinclude:: ../../../../scripts/tutorials/robotics/reach.py
   :language: python
   :pyobject: reach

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
