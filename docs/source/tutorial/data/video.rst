Record a scene video
====================

Use ``create_scene.py`` to save a falling cube and a mesh chair as an MP4.
The :doc:`first simulation <../basics/scene>` explains how to declare
bodies and advance time. Here you need a renderer and video encoder.

Headless recording
------------------

Run from a checkout. Leave ``--max_steps`` at 1000 for ten seconds of
simulated motion, or use 100 for a quick one-second check.

.. code-block:: bash

   python scripts/tutorials/sim/create_scene.py \
       --headless \
       --max_steps 100 \
       --record-fps 20 \
       --record-save-path outputs/videos/one_second.mp4

Open the file after the command exits. With a physics step of 0.01 s and
a recording rate of 20 FPS, expect about 20 frames. Changing the frame
rate changes how often frames are captured. The physics clock still
advances only when ``sim.update()`` runs.

.. literalinclude:: ../../../../scripts/tutorials/sim/create_scene.py
   :language: python
   :start-at: if args.headless and not args.viser:
   :end-before: # Run the simulation
   :dedent: 4

The fixed ``look_at`` pose sets the view. The manager stops the recording,
waits for video export and releases the scene when the context ends.
Without an explicit save path, check the printed path under ``outputs/videos``.

Load a mesh
-----------

The cube uses a primitive shape. The chair uses a GLB mesh. Its collision
configuration decomposes the geometry into at most 32 convex hulls.
The render mesh determines how the chair looks. The hulls determine
where the cube can make contact.

.. literalinclude:: ../../../../scripts/tutorials/sim/create_scene.py
   :language: python
   :start-at: path = get_data_path("Chair/chair.glb")
   :end-before: # Materialize
   :dedent: 4

Browser visualization
---------------------

Pass ``--viser`` to run headlessly and inspect the live scene in a browser:

.. code-block:: bash

   python scripts/tutorials/sim/create_scene.py --viser

The endpoint is printed in the terminal and defaults to
``http://127.0.0.1:8080``. The browser contains the rigid cube, the chair's
complete multi-segment mesh, and a ground grid with 1 m cells. Assets added or
removed after the server starts are refreshed on the next simulation update.

Use ``--viser-env-ids`` for selected parallel environments and
``--viser-fps`` to limit pose updates:

.. code-block:: bash

   python scripts/tutorials/sim/create_scene.py \
       --num_envs 4 \
       --viser \
       --viser-env-ids 0 2 \
       --viser-fps 15

See :doc:`/overview/sim/visualization/viser` for the complete object support
matrix, server settings, telemetry, and remote-access guidance.

Try it yourself
---------------

Keep the frame rate fixed and run the longer recording. How many frames
do you expect? The step limit uses the underscore spelling ``--max_steps``.

.. code-block:: bash

   python scripts/tutorials/sim/create_scene.py \
       --headless \
       --max_steps 1000 \
       --record-fps 20 \
       --record-save-path outputs/videos/my_scene.mp4

For the native window, run the script without flags. To record several
arenas, choose a count and a device.

.. code-block:: bash

   python scripts/tutorials/sim/create_scene.py
   python scripts/tutorials/sim/create_scene.py --headless --num_envs 4 --device cuda

Complete script
---------------

:download:`Download create_scene.py <../../../../scripts/tutorials/sim/create_scene.py>`

.. dropdown:: Full scene and recording loop

   .. literalinclude:: ../../../../scripts/tutorials/sim/create_scene.py
      :language: python

To inspect individual frames with depth, try :doc:`camera`. To save
actions and states for replay, :doc:`record a demonstration <record>`.
