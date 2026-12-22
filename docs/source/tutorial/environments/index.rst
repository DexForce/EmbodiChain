Task Development
================

Use Gym to turn a simulation into episodes with observations, actions
and resets. Use a Task Program to describe the steps of a task.

Build an environment
--------------------

.. toctree::
   :maxdepth: 1

   Run a Gym loop <../basic_env>
   Configure environment managers <../modular_env>

Define a task
-------------

.. toctree::
   :maxdepth: 1

   Generate a scene and a task plan <../generative_sim>
   Write a Task Program in Python <../task_program_python>
   Edit an existing program </overview/task_program/quickstart>
   Bind a program to a robot <../task_program>

For a runnable bridge from a program to a Gym episode, install the
official extensions and run the following from a checkout.

.. code-block:: bash

   python scripts/tutorials/gym/simple_task_program.py --headless --seed 7

The UR10 should return within 20 mm of its starting position. Compare
``completed`` with ``accepted``. The first reports execution and the second
checks the measured result.

:download:`Download simple_task_program.py <../../../../scripts/tutorials/gym/simple_task_program.py>`

For direct control of a grasp or handover, see
:doc:`../manipulation/index`. Once you have a working episode,
:doc:`record and replay it <../data/record>`.
