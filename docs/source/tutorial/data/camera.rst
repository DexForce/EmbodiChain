Observe the table in RGB-D
==========================

Capture two channels from the same simulated instant.

Use the :ref:`official extensions <official-task-environments>`. The first run may download Panda assets. This lesson requires an NVIDIA GPU and Hybrid rendering. Use a fresh directory for outputs or move existing captures first.

**Expected result** — The working directory receives a 640 × 480 image and a depth array.

.. image:: /_static/tutorials/panda_tabletop.png
   :alt: The red cube is visible to the right of the robot base.
   :width: 480px

Run the lesson
--------------

Run from the repository root:

.. code-block:: bash

   python -m scripts.tutorials.basics.camera

How it works
------------

The camera looks from eye toward target with Z up. The intrinsics set the focal lengths and principal point in pixels. Update the camera once after stepping, then select arena zero in both buffers. The saved depth array retains metric values.

.. literalinclude:: ../../../../scripts/tutorials/basics/camera.py
   :language: python
   :pyobject: main

Try it yourself
---------------

Move the eye sideways and capture another frame in a fresh directory. Compare the cube location and depth.

.. dropdown:: Check your prediction

   The image changes while the cube stays at the same local position. If rendering fails, check the GPU driver and rendering setup.

.. dropdown:: Complete code for camera.py

   .. literalinclude:: ../../../../scripts/tutorials/basics/camera.py
      :language: python

Next, :doc:`record a complete episode <record>` or compare :ref:`two cameras in a Gaussian scene <demo-gaussian>`.
