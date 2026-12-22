Advanced Tutorials
==================

Choose the question you want to answer. The first three labs share a
Panda base-joint control experiment. The last two explore what happens when a physical
model is part of a learning system.

.. toctree::
   :maxdepth: 1

   ods
   dagger
   streaming
   fk
   dynamics

Run any of the first three labs independently. They use two files.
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
