Build a simulation
==================

A cube falls onto a table. The surface is 0.40 m above the origin and
the cube is 0.05 m tall. What should the **centre** height be at rest?

.. begin-preview

.. raw:: html

   <div class="tutorial-recording">
     <video controls loop muted playsinline preload="metadata" poster="../../_static/tutorials/fundamentals/scene.jpg" aria-label="A falling cube settles with its centre at 0.425 metres.">
       <source src="../../_static/tutorials/fundamentals/scene.mp4" type="video/mp4">
       <a href="../../_static/tutorials/fundamentals/scene.mp4">Watch the simulation</a>
     </video>
   </div>

.. end-preview

Run the experiment
------------------

Run from the root of your :doc:`source checkout </quick_start/install>`.

.. code-block:: bash

   python -m scripts.tutorials.basics.scene

:download:`Download scene.py <../../../../scripts/tutorials/basics/scene.py>`
and run ``python scene.py`` in the download directory.

Expect the centre to move from 0.60 m to about **0.425 m**. The cube's
bottom face meets the table, leaving the centre half a side above it.

Describe the two bodies
-----------------------

A ``RigidObjectCfg`` describes one body. The tabletop is 4 cm thick, so its
centre sits 2 cm below the surface. The static table stays fixed. Gravity
moves the dynamic cube, which starts 20 cm above the surface.

.. literalinclude:: ../../../../scripts/tutorials/basics/scene.py
   :language: python
   :start-at: TABLE_Z =
   :end-before: def main(
   :dedent: 0

.. dropdown:: Why do both bodies use DROP_SOLREF?

   The two contact surfaces share a response time of 0.0021 seconds and
   a damping ratio of 2.0. These settings limit penetration and rebound.
   A small overlap can still occur during impact.

Create the simulation and measure the fall
------------------------------------------

``SimulationManagerCfg`` selects the physics backend, device and time step.
Set ``device="cuda:0"`` to run physics on the first visible GPU. Leaving
``solver_cfg`` unset selects DexUni's ``composed`` kernel. The experiment
uses no renderer. Each 10 ms step contains ten 1 ms solver substeps.

.. literalinclude:: ../../../../scripts/tutorials/basics/scene.py
   :language: python
   :start-at: sim_cfg = SimulationManagerCfg(
   :end-at: sim.prepare()
   :dedent: 4

Call ``sim.add_rigid_object()`` for each configuration. Keep the returned
cube handle so you can read its position after ``sim.prepare()``.
In ``get_local_pose()[0, 2]``, row zero selects the first arena and column
two selects Z. One hundred steps advance the simulation by one second.

.. literalinclude:: ../../../../scripts/tutorials/basics/scene.py
   :language: python
   :start-at: print(f"Initial height
   :end-before: if __name__
   :dedent: 8

Leaving the ``with`` block closes this simulation, including when a step
raises an exception. Read the final height before leaving the block.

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

Next, :doc:`compare three objects on this table <objects>`. To load a chair
mesh and save a video, follow :doc:`../data/video`.
