Fundamentals
============

**Which cube lands first?** Start with one object, change how it moves,
then run four drops in parallel. In the last experiment, watch cloth and gel
deform against rigid surfaces.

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
   * - :doc:`05 · Explore multiphysics <multiphysics>`
     - Measure cloth drape and gel compression on CUDA or follow the recording.

Getting started
---------------

Install the :doc:`core SDK from source </quick_start/install>` and run the
lessons from the repository root. The first four run headlessly on CPU with
Newton and DexUni. They use simple shapes and require no asset downloads or
official extensions.

.. code-block:: bash

   python -m scripts.tutorials.basics.scene

The first cube should settle near **0.425 m**. Each lesson runs independently.
Predict a result, run the script, then change one input to test your prediction.

.. figure:: /_static/tutorials/drop_heights.svg
   :alt: Four falling cubes start at 0.50 to 0.80 metres and reach the same resting height at different times.
   :width: 100%

   :doc:`Lesson 04 <parallel>` · One row per arena, one physics clock.

.. toctree::
   :hidden:
   :maxdepth: 1

   01 · Build a simulation <scene>
   02 · Work with objects <objects>
   03 · Control simulation states <states>
   04 · Simulate in parallel <parallel>
   05 · Explore multiphysics <multiphysics>
