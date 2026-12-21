Control a robot
===============

How can you tell whether a joint actually reached the angle you requested?
Attach a Panda to the table and compare its target and measured positions.
Run from the repository root:

.. code-block:: bash

   python -m pip install -e . -e ./extensions
   python -m scripts.tutorials.basics.control

The first run may download Panda assets. Expect seven starting angles
and samples every 20 physics steps. Joint one should approach 0.25 rad.

Mount the arm
-------------

Use the same tabletop height as :doc:`scene`. Select the original Panda
explicitly. The bare arm has seven joints and ends at the flange.
The last three joints have lower torque limits. We use lower stiffness and
damping at the wrist to reduce overshoot when sending a new target.

.. literalinclude:: ../../../../scripts/tutorials/basics/robot.py
   :language: python
   :pyobject: add_arm

Read, command and measure
-------------------------

After preparation, select the arm columns in control-group order. Clone the
measured positions before changing the first column. Only stepping the
simulation lets the drives respond.

.. literalinclude:: ../../../../scripts/tutorials/basics/control.py
   :language: python
   :pyobject: move

Try it yourself
---------------

Change the increment to -0.15. Predict the sign of the reading at step 100.
Compare it to step zero. How long does it take to get within 0.01 rad?

.. dropdown:: Check your prediction

   The final angle should be negative. A target changes immediately, while
   measured positions evolve over time. Each sample interval is 0.2 s.

.. dropdown:: Complete controller

   .. literalinclude:: ../../../../scripts/tutorials/basics/control.py
      :language: python

Next, :doc:`turn a Cartesian position into joint angles <reach>`.
For a separate inspection script, see :doc:`../simulation/panda_arm`.
