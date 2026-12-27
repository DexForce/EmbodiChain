Control simulation states
=========================

Launch the cube at 0.4 m/s along X. Before it lands, how far should it
travel horizontally in 0.1 seconds?

.. begin-preview

.. raw:: html

   <div class="tutorial-recording">
     <video controls loop muted playsinline preload="metadata" poster="../../_static/tutorials/fundamentals/states.jpg" aria-label="The cube moves 40 mm along X before the position and velocity reset.">
       <source src="../../_static/tutorials/fundamentals/states.mp4" type="video/mp4">
       <a href="../../_static/tutorials/fundamentals/states.mp4">Watch the simulation</a>
     </video>
   </div>

.. end-preview

.. code-block:: bash

   python -m scripts.tutorials.basics.states

:download:`Download states.py <../../../../scripts/tutorials/basics/states.py>`
and run ``python states.py`` in the download directory.

Read and write state
--------------------

Each row of a state tensor belongs to one arena. Even this single cube
takes a velocity with shape ``(1, 3)``. Take an independent copy of the
starting pose with ``clone()`` so you can compare it with the later reading.

.. literalinclude:: ../../../../scripts/tutorials/basics/states.py
   :language: python
   :start-at: start = cube.get_local_pose()
   :end-before: sim.reset_objects_state()
   :dedent: 8

The first three pose columns are X, Y and Z. In ``body_state``, four
quaternion components follow the position, so columns ``7:10`` contain the
linear velocity. After ten steps you should see about **0.040 m** of
horizontal travel and a downward velocity near **−0.981 m/s**.

Reset the object
----------------

.. literalinclude:: ../../../../scripts/tutorials/basics/states.py
   :language: python
   :start-at: sim.reset_objects_state()
   :end-before: if __name__
   :dedent: 8

After ``reset_objects_state()``, the cube is back at (0.50, 0.10, 0.60) m
with zero velocity. The physics step counter still reads **10**. A reset
restores the initial object state and leaves the simulation clock alone.

Try it yourself
---------------

Set ``LAUNCH_SPEED`` to −0.4 m/s and repeat. Predict the signs of the
horizontal displacement and vertical velocity.

.. dropdown:: Check your prediction

   The displacement changes to −0.040 m. Gravity still accelerates the
   cube downwards, so the vertical velocity stays negative.

.. dropdown:: Complete code for states.py

   .. literalinclude:: ../../../../scripts/tutorials/basics/states.py
      :language: python

Next, :doc:`reset only two rows in a batch of four <parallel>`.
