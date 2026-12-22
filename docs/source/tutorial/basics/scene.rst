Build a simulation
==================

A cube falls onto a table. The surface is 0.40 m above the origin and
the cube is 0.05 m tall. What should the **centre** height be at rest?

.. begin-preview

.. raw:: html

   <div class="tutorial-recording">
     <video controls muted playsinline preload="none" poster="../../_static/tutorials/fundamentals/scene.jpg" aria-label="A falling cube settles with its centre at 0.425 metres.">
       <source src="../../_static/tutorials/fundamentals/scene.mp4" type="video/mp4">
       <a href="../../_static/tutorials/fundamentals/scene.mp4">Watch the simulation</a>
     </video>
   </div>

.. end-preview

Run the experiment
------------------

Run the script from the root of your :doc:`source checkout </quick_start/install>`.

.. code-block:: bash

   python -m scripts.tutorials.basics.scene

Expect the centre to move from 0.60 m to about **0.425 m**. The cube's
bottom face meets the table, leaving the centre half a side above it.

Build the scene
---------------

The table is static. Its centre sits half a slab thickness below the surface.
The cube is dynamic, so gravity moves it when the simulation advances.

.. literalinclude:: ../../../../scripts/tutorials/basics/scene.py
   :language: python
   :start-at: def add_table(
   :end-before: def main(

Prepare, step and measure
-------------------------

Call ``prepare()`` once all objects have been declared. Read the local pose
at row zero, the first arena. The third column is the height in metres.
One hundred 10 ms steps advance the simulation by one second.

.. literalinclude:: ../../../../scripts/tutorials/basics/scene.py
   :language: python
   :pyobject: main

.. dropdown:: How the CPU simulation is configured

   The shared ``make_sim()`` helper returns a ``SimulationManager`` with a fixed
   time step. Read the cube pose inside ``with make_sim() as sim:``. Leaving
   the block closes this simulation, even if a step raises an exception.

   Each 10 ms step contains ten 1 ms solver substeps. For the drop, the
   cube and tabletop share ``DROP_SOLREF = (0.0021, 2.0)``. The first value
   is the contact response time in seconds. The second is the damping
   ratio. Together they limit how far the cube sinks on impact and how
   much it rebounds. A small overlap can still occur before it settles.

   .. literalinclude:: ../../../../scripts/tutorials/basics/scene.py
      :language: python
      :pyobject: make_sim

Try it yourself
---------------

Change the starting clearance from 0.20 to 0.40 m. Which of the two
printed heights should change?

.. dropdown:: Check your prediction

   The initial centre rises to 0.80 m. The cube has time to settle in
   both runs, so the final height stays near 0.425 m.

.. dropdown:: Complete code for scene.py

   .. literalinclude:: ../../../../scripts/tutorials/basics/scene.py
      :language: python

Next, :doc:`compare three objects on this table <objects>`.
