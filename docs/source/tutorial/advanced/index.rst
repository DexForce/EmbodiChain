Advanced Tutorials
==================

.. _deformable-simulation:

Advanced physics
----------------

Start with :doc:`a rigid ball and cloth <../basics/cloth_contact>` for a
first contact experiment. The cloth and soft-body lessons below use VBD
particle settings in DexUni's composed kernel. Choose DexUniCHA to study
directional cloth materials and full surface contact.

.. toctree::
   :maxdepth: 1

   Attach and release rigid bodies <../rigid_constraint>
   Build a cloth mesh <../create_cloth>
   Simulate a soft volume <../create_softbody>
   Cloth and gel with DexUniCHA <multiphysics>
   Build a custom Newton solver <../simple_newton_solver>

The rigid weld lesson runs on both Default and composed Newton/DexUni. The
custom solver lesson defines its own Newton solver. For cables and fluids, run
``scripts/tutorials/sim/create_cable.py`` or
``scripts/tutorials/sim/create_fluid.py`` with
``--headless --renderer no-render`` on CUDA.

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
