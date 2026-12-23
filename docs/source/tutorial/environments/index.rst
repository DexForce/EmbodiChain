Task Development
================

Choose what changes between episodes. Set up the scene, expose actions
and observations in Gym, then define what counts as success.

Scene construction
------------------

.. toctree::
   :maxdepth: 1

   Manage a group of objects <../rigid_object_group>
   Generate and check tabletop layouts <tabletop_layout>

Start with :doc:`one rigid object <../basics/scene>` if this is your
first scene. For reusable assemblies and USD exchange, see
:doc:`/overview/sim/scene/workflows` and the
:ref:`USD examples <tabletop-usd>`.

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
   Bind a program to a robot <../task_program>

To edit an existing deployment before authoring your own, follow the
:doc:`Task Program quickstart </overview/task_program/quickstart>`.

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
