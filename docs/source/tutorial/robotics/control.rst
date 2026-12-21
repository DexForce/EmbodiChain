Control a joint
===============

How can you tell whether a joint actually reached the angle you requested?
Run this experiment from the checkout root to compare a joint target
with the measured position as the drive responds.

.. code-block:: bash

   python -m pip install -e . -e ./extensions
   python -m scripts.tutorials.robotics.control

The first run may download Panda assets. Expect seven starting angles
and samples every 20 physics steps. Joint one should approach 0.25 rad.

Use the :doc:`same bare Panda <robot>` as in the first robotics lesson.
The wrist has lower torque limits, so the setup uses gentler drives on
the last three joints.

Read, command and measure
-------------------------

After preparation, select the arm columns in control-group order. Clone the
measured positions before changing the first column. Only stepping the
simulation lets the drives respond.

.. literalinclude:: ../../../../scripts/tutorials/robotics/control.py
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

   .. literalinclude:: ../../../../scripts/tutorials/robotics/control.py
      :language: python

Next, :doc:`turn a Cartesian position into joint angles <reach>`.
