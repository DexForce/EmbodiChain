Measure plastic deformation
===========================

Two cylindrical dies press equally far into two blocks. The blue block
is elastic. The orange block can yield like clay. While the dies are down,
the blocks look almost identical. How much of each dent will remain when
the dies lift?

.. raw:: html

   <div class="tutorial-recording">
     <video controls loop muted playsinline preload="metadata" poster="../../_static/tutorials/advanced/plasticity.jpg" aria-label="Two dies press into an elastic blue block and orange clay. The clay keeps a dent until it is reset.">
       <source src="../../_static/tutorials/advanced/plasticity.mp4" type="video/mp4">
       <a href="../../_static/tutorials/advanced/plasticity.mp4">Watch the clay stamping experiment</a>
     </video>
   </div>

Pause at **1.7 s** under load, then at **4.8 s** after release. The depth
that remains after unloading is the **residual indentation**. At **5.5 s**
the clay returns to its original shape because the script resets it.

Run the experiment
------------------

**Without a GPU**, use the recordings and measured values on this page.
**With a CUDA GPU**, use the :doc:`core SDK </quick_start/install>` with
the DexSim 0.7.1rc1 plasticity and object reset APIs. Run from the checkout
root. The lesson uses Newton's composed DexUni kernel and needs no renderer.

.. code-block:: bash

   python -m scripts.tutorials.advanced.plasticity

To run outside the checkout, save
:download:`plasticity.py <../../../../scripts/tutorials/advanced/plasticity.py>`,
:download:`clay_stamp.py <../../../../examples/sim/plasticity/clay_stamp.py>` and
:download:`_scene.py <../../../../examples/sim/plasticity/_scene.py>`
in one directory. Run ``python plasticity.py`` there.

Keep the load fixed
-------------------

Both blocks use the same :doc:`tetrahedral mesh <../create_softbody>`,
Young's modulus and contact settings. Their bottom nodes are fixed.
The dies follow the same path in zero gravity. Only the orange block
has a ``SoftBodyPlasticityCfg``. Its dimensionless ``tet_yield_strain``
sets the strain threshold at which a tetrahedron can start to yield.

.. literalinclude:: ../../../../examples/sim/plasticity/clay_stamp.py
   :language: python
   :start-at: for i, (x, y) in enumerate(_scene.CENTERS):
   :end-before: blocks.append(
   :dedent: 4

Track the same patch of material
--------------------------------

Choose the top nodes within 21 mm of the centre **before** pressing.
Keep their indices even if a node moves sideways. For each node, subtract
its current world Z coordinate from its starting Z coordinate. Average
over nodes and convert metres to millimetres. Positive depth means the
surface moved down.

.. literalinclude:: ../../../../examples/sim/plasticity/clay_stamp.py
   :language: python
   :start-at: def indentation()
   :end-at: return torch.stack(depths)
   :dedent: 4

Each row of the resulting tensor represents a material. Each column
represents one of two independent copies of the scene, called arenas.
The recording shows arena 0. The script samples both arenas at step 360
with the dies held down and at step 1,200 after they have lifted.

.. literalinclude:: ../../../../scripts/tutorials/advanced/plasticity.py
   :language: python
   :start-at: for step in range(
   :end-at: _report("After release"
   :dedent: 8

.. list-table:: Measured depths in arena 0 with a yield strain of 0.012
   :header-rows: 1

   * - Stage
     - Elastic block
     - Clay
   * - Under load at 0.60 s
     - 26.48 mm
     - 26.50 mm
   * - After release at 2.00 s
     - Below 0.01 mm
     - 23.32 mm

The clay recovers about **3.18 mm**. The rest of the dent remains.
These times are simulation times. The recording plays the motion at
half speed and holds still before and after reset.

Change the yield strain
-----------------------

Raise the threshold tenfold without changing the die motion. Which depth
will change more, the one under load or the one after release?

.. code-block:: bash

   python -m scripts.tutorials.advanced.plasticity --yield-strain 0.12

.. dropdown:: Compare the two runs

   Under load the clay depth barely changed, from 26.50 to 26.49 mm.
   After release it fell from **23.32 to 15.40 mm**. At the higher
   threshold more of the deformation was recoverable. Compare the trend
   across runs. Exact readings depend on the hardware and solver version.

Reset one block in one arena
----------------------------

Predict which of the four readings will change. The ``clay`` object
represents both replicas. Passing ``env_ids=[0]`` narrows the reset to arena 0.

.. literalinclude:: ../../../../scripts/tutorials/advanced/plasticity.py
   :language: python
   :start-at: elastic_before =
   :end-at: torch.testing.assert_close(elastic.data.nodal_state_w,
   :dedent: 8

Only the clay in arena 0 returns to zero depth. The other clay block keeps
its dent. Both elastic blocks keep their positions and velocities, and
simulation time stays at 2.00 s. The :doc:`object reset </overview/sim/sim_volume_deformable_object>`
also clears the selected block's plastic history. Writing node positions
alone leaves that history intact.

Extension exercises
-------------------

Run the examples below from a checkout. Omit ``--headless`` for the native
viewer. Each recording shows the original settings. Compare arena 0
before and after changing one parameter in the indicated file.

Fold a sheet
~~~~~~~~~~~~

.. raw:: html

   <div class="tutorial-recording">
     <video controls loop muted playsinline preload="metadata" poster="../../_static/tutorials/advanced/sheet_bending.jpg" aria-label="Rollers bend two clamped sheets. The blue sheet springs back and the orange sheet retains a fold.">
       <source src="../../_static/tutorials/advanced/sheet_bending.mp4" type="video/mp4">
       <a href="../../_static/tutorials/advanced/sheet_bending.mp4">Watch the sheets bend</a>
     </video>
   </div>

.. code-block:: bash

   python -m examples.sim.plasticity.sheet_bending --headless

In ``examples/sim/plasticity/sheet_bending.py``, increase
``ClothPlasticityCfg.edge_bend_yield_angle`` from 0.065 to 0.30 **radians**.
Keep the roller path fixed. Will the :doc:`sheet </overview/sim/sim_surface_deformable_object>`
retain a larger or smaller fold? The script reports the angle in **degrees**.

.. dropdown:: Check the residual angle

   The orange sheet retained a smaller fold, **35.17°** compared with
   **54.61°** originally. The elastic reference returned to within 0.3°
   of flat in both runs.

Bend a wire
~~~~~~~~~~~

.. raw:: html

   <div class="tutorial-recording">
     <video controls loop muted playsinline preload="metadata" poster="../../_static/tutorials/advanced/wire_bending.jpg" aria-label="Two clamped wires bend under torque. Only the orange wire keeps a visible bend after release.">
       <source src="../../_static/tutorials/advanced/wire_bending.mp4" type="video/mp4">
       <a href="../../_static/tutorials/advanced/wire_bending.mp4">Watch the wires bend</a>
     </video>
   </div>

.. code-block:: bash

   python -m examples.sim.plasticity.wire_bending --headless

The :doc:`cable </overview/sim/sim_cable_object>` uses Dahl hysteresis.
The orange wire's response depends on its bending history. In
``examples/sim/plasticity/wire_bending.py``, halve the hysteresis envelope
``dahl_eps_max`` from 0.18 to 0.09. Leave ``dahl_tau`` at 0.025 and apply
the same 0.15 s torque pulse. Does the residual displacement halve too?

.. dropdown:: Check the displacement

   The last segment's centre moved **34.14 mm** along X in the original
   run and **21.71 mm** with the smaller envelope. The offset decreased
   by about 36%. The elastic wire returned to within 0.01 mm of its
   starting X coordinate.

.. dropdown:: Record the native camera

   With ImageIO and FFmpeg installed, run these commands from the checkout.
   The examples use the default EmbodiChain renderer selection.

   .. code-block:: bash

      python -m examples.sim.plasticity.clay_stamp --video output/clay.mp4
      python -m examples.sim.plasticity.sheet_bending --video output/sheet.mp4
      python -m examples.sim.plasticity.wire_bending --video output/wire.mp4

Next, :doc:`explore directional cloth and gel contact with DexUniCHA <multiphysics>`.
