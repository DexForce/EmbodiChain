Compare a hinge and a robot
===========================

Two identical levers start at −0.70 rad. Gravity acts on both. What will
happen if you command only the right lever to hold +0.70 rad?

.. begin-preview

.. raw:: html

   <div class="tutorial-recording">
     <video controls loop muted playsinline preload="metadata" poster="../../_static/tutorials/fundamentals/joints.jpg" aria-label="The left hinge swings under gravity and the right robot tracks an angle.">
       <source src="../../_static/tutorials/fundamentals/joints.mp4" type="video/mp4">
       <a href="../../_static/tutorials/fundamentals/joints.mp4">Watch the two joints move</a>
     </video>
   </div>

.. end-preview

.. code-block:: bash

   python -m scripts.tutorials.basics.joints

:download:`Download joints.py <../../../../scripts/tutorials/basics/joints.py>`
and run ``python joints.py`` with the core SDK. The file contains the
complete URDF, so this experiment needs no robot asset download.

Give the joints different drives
--------------------------------

Each model has a fixed mount and one moving link. A revolute joint lets
the link rotate about a horizontal axis. At zero radians it hangs straight
down. Fixing the base leaves the joint free to rotate.

.. literalinclude:: ../../../../scripts/tutorials/basics/joints.py
   :language: python
   :start-at: START =
   :end-before: def main(

The passive articulation uses ``drive_type="none"``. The robot has a
position drive that applies torque. Stiffness determines how strongly
the drive responds to position error. Damping resists motion.

Command one joint and read both
-------------------------------

Use ``sim.add_articulation()`` for the passive lever and ``sim.add_robot()``
for the driven one. Both load the same model. The drive settings determine
how they respond.

.. literalinclude:: ../../../../scripts/tutorials/basics/joints.py
   :language: python
   :start-at: hinge = sim.add_articulation(
   :end-before: # The centre of mass
   :dedent: 8

``target=True`` changes the drive target. Both measured angles are still
−0.70 rad at step zero. Each call to ``sim.update(step=20)`` advances
0.20 seconds. One GPU run produced the following readings.

.. list-table::
   :header-rows: 1

   * - Step
     - Passive hinge (rad)
     - Driven robot (rad)
   * - 0
     - −0.700
     - −0.700
   * - 20
     - −0.251
     - +0.652
   * - 40
     - +0.274
     - +0.669
   * - 200
     - −0.021
     - +0.670

The passive link swings past vertical and loses speed through joint
damping. The driven link settles slightly below its target. The small
position error lets the drive supply torque against gravity.

Try it yourself
---------------

Change ``TARGET`` to 0.0. Which readings should change? Compare the
two angles at step 40.

.. dropdown:: Check your prediction

   Only the robot receives the command. Its drive brings the link close
   to vertical while the passive link continues to swing.

.. dropdown:: Complete code for joints.py

   .. literalinclude:: ../../../../scripts/tutorials/basics/joints.py
      :language: python

Next, :doc:`catch a rigid ball with cloth <cloth_contact>`. For more joint
control, :doc:`mount a seven-joint Panda <../robotics/robot>` or
:doc:`move a passive drawer with force <../articulation>`.
