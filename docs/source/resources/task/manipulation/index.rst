Manipulation Tasks
==================

The manipulation domain combines RL environments, Task Program expert
demonstrations, and environment-only tasks. This page lists the tasks directly
under ``manipulation/``. The child pages cover tableware and dexterous tasks.

.. list-table::
   :header-rows: 1
   :widths: 18 30 31 21

   * - Task
     - Environment ID and deployment
     - Embodiment
     - Capability
   * - Hand Over
     - ``HandOver-v1``
     - Dual UR5 with PGI-140-80 grippers
     - Task Program expert demo
   * - Open Drawer
     - ``TaskProgramOpenDrawer-v1`` (UR5) and
       ``TaskProgramOpenDrawer-Franka-v1`` (Franka); choose ``default`` or
       ``newton`` from the same task config with ``--physics``
     - UR5 or Franka Panda
     - Task Program expert demo
   * - Push Cube
     - ``PushCubeRL``
     - UR robot
     - RL
   * - Repeated Pick and Place
     - ``TaskProgramRepeatedPickPlace-v1`` and
       ``TaskProgramRepeatedPickPlace-Franka-v1``; choose ``default`` or
       ``newton`` from the same task config with ``--physics``
     - UR5 or Franka Panda
     - Task Program expert demo

Use ``show-task`` before launch when a logical task has several deployments:

.. code-block:: bash

   embodichain show-task embodichain.extensions.tasks:repeated_pick_place
   embodichain run-task \
       --gym_config embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.franka.yaml --physics newton

The UR5 deployment keeps its augmentation settings in the task-facing
``expansion/repeated_pick_place.yaml`` file referenced by
``expansion.config``; the physical ``default`` and ``newton`` components stay
under ``envs/``.

.. toctree::
   :maxdepth: 1

   tableware
   dexterous
