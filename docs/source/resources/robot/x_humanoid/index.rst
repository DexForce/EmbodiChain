X-Humanoid
==========

The Tianyi 2.0 Pro and Tiangong 3.0 V3 presets fetch their versioned PBR
archives from the EmbodiChain data catalog. The model pages include direct
downloads and render previews.

.. list-table::
   :class: robot-catalog
   :header-rows: 1

   * - Model
     - Catalog ID
   * - :doc:`Tianyi 2.0 Pro <tianyi2_pro>`
     - ``XHumanoidTianyi2Pro``
   * - :doc:`Tiangong 3.0 V3 <tiangong3>`
     - ``XHumanoidTiangong3``

Each archive contains the default URDF, GLBs with embedded PBR materials,
source STL colliders, and a provenance manifest. The materials approximate
the manufacturer's product imagery. The assets retain the source link
frames, joint limits, inertials and collision geometry.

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
