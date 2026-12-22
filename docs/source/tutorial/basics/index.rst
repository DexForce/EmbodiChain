Fundamentals
============

Start with a falling cube. Change its motion, run four drops in parallel,
then compare a swinging hinge with a robot holding an angle.

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Experiment
     - What you will measure
   * - :doc:`01 · Build a simulation <scene>`
     - Predict the resting height of a cube.
   * - :doc:`02 · Work with objects <objects>`
     - Compare sliding and rolling on the same table.
   * - :doc:`03 · Control simulation states <states>`
     - Set a velocity, read the motion and reset the scene.
   * - :doc:`04 · Simulate in parallel <parallel>`
     - Track four heights and reset only two arenas.
   * - :doc:`05 · Compare a hinge and a robot <joints>`
     - Compare a passive joint with a position drive.

Choose a recording to compare the motion with the measured values. The
clock shows simulated time. Playback slows down brief events and holds the
reset frame so you can inspect what changed.

.. tab-set::

   .. tab-item:: 01 · Drop

      .. include:: scene.rst
         :start-after: .. begin-preview
         :end-before: .. end-preview

   .. tab-item:: 02 · Friction

      .. include:: objects.rst
         :start-after: .. begin-preview
         :end-before: .. end-preview

   .. tab-item:: 03 · Reset

      .. include:: states.rst
         :start-after: .. begin-preview
         :end-before: .. end-preview

   .. tab-item:: 04 · Parallel

      .. include:: parallel.rst
         :start-after: .. begin-preview
         :end-before: .. end-preview

   .. tab-item:: 05 · Joints

      .. include:: joints.rst
         :start-after: .. begin-preview
         :end-before: .. end-preview

Getting started
---------------

All five scripts run headlessly on a CUDA GPU using the
:doc:`core SDK </quick_start/install>`. Each includes its own scene, so
you can download any one file or run it from a checkout. Newton uses
DexUni's default ``composed`` kernel throughout this sequence.

.. code-block:: bash

   python -m scripts.tutorials.basics.scene

The first cube should settle near **0.425 m**. Look for the same sequence
in each file. Declare objects inside ``with SimulationManager(sim_cfg)``,
call ``sim.prepare()``, then advance time with ``sim.update()``. The context
closes the simulation when you leave the block.

Predict a result, run the script, then change one input to test your prediction.

.. dropdown:: Record your own experiment

   With an OfflineRT-capable GPU, Pillow, ImageIO with FFmpeg and DejaVu
   Sans, run the camera recorder from the repository root. Replace ``1``
   with a lesson number from 1 to 5. It saves an MP4 and a poster in the
   chosen directory. These tools are optional for running the lessons.

   .. code-block:: bash

      python -m docs.scripts.record_fundamentals 1 --output recordings

.. toctree::
   :hidden:
   :maxdepth: 1

   01 · Build a simulation <scene>
   02 · Work with objects <objects>
   03 · Control simulation states <states>
   04 · Simulate in parallel <parallel>
   05 · Compare a hinge and a robot <joints>
