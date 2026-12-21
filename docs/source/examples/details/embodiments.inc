Change the hardware
-------------------

.. code-block:: bash

   embodichain run-example sim/atomic_skill/embodiment_switching --robot ur5 --n_sample 64 --headless --renderer no-render
   embodichain run-example sim/atomic_skill/embodiment_switching --robot arx5 --headless --renderer no-render

The three runs use the same object-level recipe and each has its own
reachable setup, hand commands, solver and tool frame. The Franka command
above lifted the cube 12.2 cm and placed it 19.9 mm from the target in one
Newton DexUni CPU run. In an earlier local Default
physics check, the measured placement errors were 1.85 mm for UR5, 1.92 mm
for Franka and 3.24 mm for ARX5. These are individual trials. ARX5 uses
the full sampling budget because a reduced candidate set can miss feasible
grasps. For the earlier recordings and their settings see
:ref:`skill-recipe-switching`.

.. dropdown:: Inspect the shared recipe

   .. literalinclude:: ../../../examples/sim/atomic_skill/embodiment_switching.py
      :language: python
      :pyobject: pick_place

.. _demo-handover:

Transfer between arms
---------------------

For a handover, the source and destination each need their own arm and
gripper. Compare their timing in the recorded runs.

.. raw:: html

   <video controls playsinline preload="none" style="width:100%" poster="../_static/atomic_actions/embodiment_switching/dual-arm-comparison.png" aria-label="CobotMagic, Tianji and W1 handovers">
     <source src="../_static/atomic_actions/embodiment_switching/dual-arm-comparison.mp4" type="video/mp4">
   </video>

Switch to the handover recipe, or use the standalone two-arm can demo
with a rendering GPU and FFmpeg.

.. code-block:: bash

   embodichain run-example sim/atomic_skill/embodiment_switching --task handover --robot cobotmagic --headless --renderer no-render
   embodichain run-example sim/atomic_skill/handover --n_sample 12 --headless --auto_play --auto_play_video_path outputs/handover.mp4
