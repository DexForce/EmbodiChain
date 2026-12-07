X-Humanoid
==========

Place the prepared PBR ZIP files under ``$EMBODICHAIN_DATA_ROOT/source/``.
The default data root is ``~/.cache/embodichain_data``.

.. list-table::
   :class: robot-catalog
   :header-rows: 1

   * - Model
     - Catalog ID
     - Prepared archive
   * - :doc:`Tianyi 2.0 Pro <tianyi2_pro>`
     - ``XHumanoidTianyi2Pro``
     - ``XHumanoidTianyi2Pro-PBR-v1.zip``
   * - :doc:`Tiangong 3.0 V3 <tiangong3>`
     - ``XHumanoidTiangong3``
     - ``XHumanoidTiangong3-PBR-v1.zip``

.. code-block:: bash

   embodichain data download --category robot-local
   embodichain preview-robot --robot XHumanoidTianyi2Pro
   embodichain preview-robot --robot XHumanoidTiangong3

Each ZIP contains the default URDF, GLBs with embedded PBR materials,
source STL colliders, and a provenance manifest. The data CLI verifies and
extracts the prepared archives. Both presets use the photo-referenced
appearance by default. The colors, roughness and metallic values are
estimates based on the manufacturer's product imagery.

Rebuilding the archives
-----------------------

If you have the original ``robot_description-TY2_Pro_ROS2.zip`` and
``tiangong3_urdf-V3.zip``, put them in the same source directory. In a
checkout with the ``geometry`` extra installed, run the authoring tool to
bake the GLBs and write the two prepared ZIP files.

.. code-block:: bash

   python -m scripts.tools.prepare_x_humanoid_appearance

The authoring tool verifies the source URDF and mesh revision before baking.
The assets retain the source link frames, joint limits, inertials and collision
geometry.

Hand-motion example
-------------------

The :file:`sim/motion/x_humanoid_hand_motion.py` example records a wave,
a wrist turn and a two-hand reach. It writes an MP4 and the named joint
trajectory JSON for the selected robot. The gestures use kinematic arm
and wrist poses with a fixed base. Run it with an OfflineRT-capable DexSim
environment and FFmpeg with libx264.

.. code-block:: bash

   embodichain run-example sim/motion/x_humanoid_hand_motion --robot XHumanoidTianyi2Pro
   embodichain run-example sim/motion/x_humanoid_hand_motion --robot XHumanoidTiangong3

.. toctree::
   :maxdepth: 1
   :hidden:

   tianyi2_pro
   tiangong3
