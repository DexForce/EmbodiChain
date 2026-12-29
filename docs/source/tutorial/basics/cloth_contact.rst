Explore multiphysics with DexUni
================================

Drop a rigid ball onto a flexible sheet. The ball pushes the cloth down,
and the cloth slows the ball until it rebounds. Can you spot the first
dip in the cloth **before** the ball touches it?

.. begin-preview

.. raw:: html

   <div class="tutorial-recording">
     <video controls loop muted playsinline preload="metadata" poster="../../_static/tutorials/fundamentals/cloth_contact.jpg" aria-label="A rigid orange ball lands on a teal cloth. Two plots track ball height and cloth sag.">
       <source src="../../_static/tutorials/fundamentals/cloth_contact.mp4" type="video/mp4">
       <a href="../../_static/tutorials/fundamentals/cloth_contact.mp4">Watch the ball land on the sheet</a>
     </video>
   </div>

.. end-preview

Run the experiment
------------------

Use the core SDK and a CUDA GPU. The script generates its own mesh and
runs without a renderer.

.. code-block:: bash

   python -m scripts.tutorials.basics.cloth_contact

:download:`Download cloth_contact.py <../../../../scripts/tutorials/basics/cloth_contact.py>`
and run ``python cloth_contact.py`` in the download directory.

One scene, two kinds of motion
-------------------------------

A rigid body has a position and orientation. Its shape stays fixed. The
sheet can bend, so its state includes a position for every node of a
triangle mesh. The two short edges stay fixed at a height of 0.30 m.
The dark rails in the recording mark those edges.

Add both objects to the same ``SimulationManager`` before ``prepare()``.
Newton's DexUni solver uses the ``composed`` kernel by default. The script
selects it explicitly and prints the resolved kernel so you can check it.

.. literalinclude:: ../../../../scripts/tutorials/basics/cloth_contact.py
   :language: python
   :start-at: sim_cfg = SimulationManagerCfg(
   :end-at: print("Kernel"
   :dedent: 4

.. dropdown:: How the sheet is built and pinned

   Split each grid cell into two triangles. Set the particle flags of the
   first and last columns to zero to hold these nodes in place.

   .. literalinclude:: ../../../../scripts/tutorials/basics/cloth_contact.py
      :language: python
      :pyobject: sheet_config

Measure both objects at the same time
-------------------------------------

Each ``sim.update(step=5)`` advances both objects by 0.05 s. Read the
ball's centre height from its pose and the lowest cloth node from
``nodal_pos_w``. The single arena is at the world origin, so both readings
share the same height reference. The distance below the fixed edges is
the **sag**.

.. literalinclude:: ../../../../scripts/tutorials/basics/cloth_contact.py
   :language: python
   :start-at: for step in range(
   :end-before: if __name__
   :dedent: 8

.. list-table:: Sample readings with a 150 g ball
   :header-rows: 1

   * - Step
     - Ball centre (m)
     - Cloth sag (mm)
   * - 0
     - 0.540
     - 0
   * - 10
     - 0.490
     - 49
   * - 30
     - 0.299
     - 72
   * - 40
     - 0.357
     - 17

At step 10 the bottom of the ball is still about 0.425 m high, well
above the sheet. Gravity already pulls the cloth down under its own
weight. From step 30 to 40 the ball rises as the sheet springs back.

Try it yourself
---------------

Change ``MASS`` from ``0.15`` to ``0.05`` kg. Predict which readings will
change at steps 10 and 30, then compare your two runs.

.. dropdown:: Check your prediction

   At step 10 both runs gave the same readings. At step 30 the lighter
   ball produced about 55 mm of sag, compared with 72 mm for the heavier
   ball. Compare the trend across runs. Exact values can vary by GPU.

.. dropdown:: Complete code for cloth_contact.py

   .. literalinclude:: ../../../../scripts/tutorials/basics/cloth_contact.py
      :language: python

Continue to :doc:`build a cloth mesh <../create_cloth>` or try
:doc:`the advanced DexUniCHA experiment <../advanced/multiphysics>`
for directional cloth materials and a solid gel cube.
