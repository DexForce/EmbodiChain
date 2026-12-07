X-Humanoid
==========

The Beijing Humanoid Robot Innovation Center presets use user-supplied ROS 2
description archives. Place the original ZIP files under
``$EMBODICHAIN_DATA_ROOT/source/``. The default data root is
``~/.cache/embodichain_data``. Prepare both assets with
``embodichain data download --category robot-local``.
The ``--all`` option selects remote assets.

.. list-table::
   :class: robot-catalog
   :header-rows: 1

   * - Model
     - Catalog ID
     - Source archive
   * - :doc:`Tianyi 2.0 Pro <tianyi2_pro>`
     - ``XHumanoidTianyi2Pro``
     - ``robot_description-TY2_Pro_ROS2.zip``
   * - :doc:`Tiangong 3.0 V3 <tiangong3>`
     - ``XHumanoidTiangong3``
     - ``tiangong3_urdf-V3.zip``

The cache verifies the archive checksums and prepares a URDF with relative
mesh paths. The supplied ROS launch files and scripts are unnecessary for
simulation. The original archives are stored in the local cache.

Photo-referenced finish
-----------------------

From a checkout with the ``geometry`` extra installed, prepare the local
finish for both models. The script prints the paths of the generated URDFs.

.. code-block:: bash

   python -m scripts.tools.prepare_x_humanoid_appearance

The output goes under ``$EMBODICHAIN_DATA_ROOT/derived/x_humanoid``. Each
``reference-v1`` directory contains the URDF, its material-bearing GLBs, the
source collision meshes, and an appearance manifest. Pass the generated
URDF through the standard ``fpath`` override in ``preview-robot``.

.. code-block:: bash

   embodichain preview-robot --robot XHumanoidTianyi2Pro \
     --robot-params '{"fpath":"derived/x_humanoid/XHumanoidTianyi2Pro/reference-v1/tianyi_urdf.urdf"}'
   embodichain preview-robot --robot XHumanoidTiangong3 \
     --robot-params '{"fpath":"derived/x_humanoid/XHumanoidTiangong3/reference-v1/tiangong3.urdf"}'

The colors, roughness and metallic values are estimates based on the
manufacturer's product imagery. The bundles retain the source link frames,
joint limits, inertials and collision geometry.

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

Add ``--reference-finish`` to either command after preparing its PBR bundle.

.. toctree::
   :maxdepth: 1
   :hidden:

   tianyi2_pro
   tiangong3
