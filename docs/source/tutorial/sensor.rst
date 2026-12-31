.. _tutorial_simulate_sensor:

Attach a camera to the SR5
==========================

.. currentmodule:: embodichain.lab.sim

How does a wrist-mounted camera change what you see? Use the official
SR5 preset and a rendering GPU to compare a fixed view with one attached
to the end effector.

Run these commands separately. Move the first pair of images to another
directory before the second run because both use the same filenames.

.. code-block:: bash

   python scripts/tutorials/sim/create_sensor.py --headless --steps 101
   python scripts/tutorials/sim/create_sensor.py --headless --steps 101 --attach_sensor

Compare ``sensor_views_0.png`` and ``sensor_views_100.png`` from each run.
Each contains colour, depth, a segmentation mask and normals for arena zero.

Source Code
~~~~~~~~~~~

The :doc:`fixed RGB-D exercise <data/camera>` explains intrinsics and
metric depth. This script adds the arm and switches the camera parent.

.. dropdown:: Show code for create_sensor.py
   :icon: code

   .. literalinclude:: ../../../scripts/tutorials/sim/create_sensor.py
      :language: python
      :linenos:

Overview
~~~~~~~~

Sensor creation and attachment
------------------------------

``--attach_sensor`` sets the parent to ``ee_link``. The position and
quaternion now describe the camera relative to the moving link. In
the fixed view they locate the camera in the scene. For details on
the SR5 model, see :doc:`robot`.

.. literalinclude:: ../../../scripts/tutorials/sim/create_sensor.py
   :language: python
   :start-at: def create_sensor
   :end-at: return camera

Visualizing sensor output
--------------------------

The script rescales depth for the four-panel preview. To keep distances
in metres, read the original depth buffer before normalization.

.. literalinclude:: ../../../scripts/tutorials/sim/create_sensor.py
   :language: python
   :start-at: camera.update()
   :end-at: normals = data["normal"]
   :dedent: 4

Simulation loop
---------------

The script advances physics before setting a new target at loop indices
0 and 100. A new target takes effect over subsequent steps. The second
snapshot therefore shows the response to the first command.

.. literalinclude:: ../../../scripts/tutorials/sim/create_sensor.py
   :language: python
   :start-at: sim.update(step=1)
   :end-before: step_count += 1
   :dedent: 12

Running the Example
~~~~~~~~~~~~~~~~~~~

To run the sensor simulation script:

.. code-block:: bash

   python scripts/tutorials/sim/create_sensor.py

You can customize the simulation with the following command-line options:

.. code-block:: bash

   # Use GPU physics
   python scripts/tutorials/sim/create_sensor.py --device cuda

   # Simulate multiple environments
   python scripts/tutorials/sim/create_sensor.py --num_envs 4

   # Run in headless mode (no GUI, images saved to disk)
   python scripts/tutorials/sim/create_sensor.py --headless

   # View camera frustums and all sensor RGB previews in Viser
   python scripts/tutorials/sim/create_sensor.py --viser

   # Select a renderer backend
   python scripts/tutorials/sim/create_sensor.py --renderer rt

   # Attach the camera to the robot end-effector
   python scripts/tutorials/sim/create_sensor.py --attach_sensor

With ``--viser``, use the browser's **Cameras** panel to select the environment
and camera frustum. Its expanded **RGB previews** folder shows every camera
in that environment at once, with separate **Record cameras** and **Sensor
cameras** subfolders. The previews default to 2 FPS and can be changed with
``--viser-image-fps``. Depth, masks, and normals remain available through the
sensor API but are not currently shown in the Viser image panel.

.. _key-features-demonstrated:

Try it yourself
~~~~~~~~~~~~~~~

Choose one feature in the background. Does it move across the image
when the wrist turns? Compare both camera placements. The fixed view
keeps the background in place while the arm moves through it.

Next Steps
~~~~~~~~~~

- :doc:`point_cloud_visualization` — Check the orientation of XYZ samples.
- :doc:`data/record` — Save an episode for replay.
- :doc:`/overview/sim/visualization/viser` — Inspect cameras remotely.
