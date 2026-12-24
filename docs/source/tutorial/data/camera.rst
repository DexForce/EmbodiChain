Observe the table in RGB-D
==========================

Capture two channels from the same simulated instant.

The camera observes the :doc:`table and cube <../basics/scene>`.
Use the core SDK with an NVIDIA GPU and Hybrid rendering.
Move any existing captures before running the script.

**Expected result** — The working directory receives a 640 × 480 image and a depth array.

.. image:: /_static/tutorials/cube_tabletop.png
   :alt: The red cube rests on the dark tabletop in the fixed camera view.
   :width: 480px

Run the lesson
--------------

Run the capture script from the repository root.

.. code-block:: bash

   python -m scripts.tutorials.data.camera

:download:`Download camera.py <../../../../scripts/tutorials/data/camera.py>`
and run ``python camera.py`` in the download directory.

How it works
------------

The camera looks towards the resting cube with Z pointing up. The intrinsics
set the focal lengths and principal point in pixels. After stepping,
``render_camera_group()`` publishes the settled poses and renders the frame.
Read it with ``fetch_only=True`` and select arena zero from both buffers.
The saved depth array retains metric values.

.. literalinclude:: ../../../../scripts/tutorials/data/camera.py
   :language: python
   :start-at: camera = sim.add_sensor(
   :end-at: frame = camera.get_data()
   :dedent: 8

Each buffer contains one row per arena. Select the first row and move it to
CPU memory before writing it. Keep the first three colour channels for the PNG.

.. literalinclude:: ../../../../scripts/tutorials/data/camera.py
   :language: python
   :start-at: rgb = frame[
   :end-before: if __name__
   :dedent: 8

Try it yourself
---------------

Move the eye sideways and capture another frame in a fresh directory. Compare the cube location and depth.

.. dropdown:: Check your prediction

   The image changes while the cube stays at the same local position. If rendering fails, check the GPU driver and rendering setup.

.. dropdown:: Complete code for camera.py

   .. literalinclude:: ../../../../scripts/tutorials/data/camera.py
      :language: python

Next, :doc:`mount the camera on a robot <../sensor>` or
:doc:`record a complete episode <record>`. For multi-camera rendering in 3D
Gaussian scenes, see :doc:`/features/gaussian_splatting`.
