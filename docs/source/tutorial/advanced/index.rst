Advanced Tutorials
==================

Deformable simulation
---------------------

Measure cloth drape and gel compression with the DexUniCHA kernel.
You can run the experiment on CUDA with the core SDK or inspect the
recorded measurements.

.. toctree::
   :maxdepth: 1

   multiphysics

Online learning
---------------

.. toctree::
   :maxdepth: 1

   ods
   dagger
   streaming

Run any of these three labs independently. They share a Panda base-joint
control experiment and use two files.
``imitation.py`` selects the collection rule and trains the policy.
``panda.py`` defines the task, expert and student. The ODS worker imports
its factory from this module in a separate process.

Use a Linux environment with the SDK,
DexSim and matching :ref:`extensions <official-task-environments>`.
The Panda exercises use Newton with DexUni on CPU for both collection
and evaluation. They need no camera or training dataset.
Use a new output directory for each experiment.

Short on time? :doc:`Explore the recorded run </examples/streaming>`
without installing anything.

Learning with physical models
-----------------------------

Fit a joint predictor through forward kinematics, then see where a
free-flight model fails when a cube hits the table.

.. toctree::
   :maxdepth: 1

   fk
   dynamics
