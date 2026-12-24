Data Generation
===============

Start with one observation. Then decide whether you need a video to
inspect motion or a recorded episode for replay and learning.

Sensors and perception
----------------------

.. toctree::
   :maxdepth: 1

   Capture RGB-D from a fixed camera <camera>
   Attach a camera to the SR5 <../sensor>
   Visualize a point cloud <../point_cloud_visualization>

The camera lessons require GPU rendering. For browser inspection,
see :doc:`/overview/sim/visualization/viser` and
``scripts/tutorials/visualization/README.md``.

Recording and augmentation
---------------------------

.. toctree::
   :maxdepth: 1

   Record a scene video <video>
   Record and replay an episode <record>
   Expand a UR5 demonstration <expansion>

A video stores images. An episode can also preserve states, actions and
task segments. The last two lessons use their own calibrated deployments.

Use the :doc:`/overview/generative_sim/expansion_engine` to decide what
can change across episodes and how each result earns credit.

See :doc:`/guides/data_expansion` for the expert recording contract or
:doc:`supply online batches <../advanced/ods>` to train during collection.
