Robot manipulation
==================

Can the arm reach a grasp pose, and can it keep the object in hand?
Start with the :doc:`Panda reach experiment <../robotics/reach>` if you
are new to joint targets and inverse kinematics.

.. toctree::
   :maxdepth: 1

   Compose Atomic Skills <../atomic_skills>
   Check workspace and grasp feasibility <../robot_workspace>
   Generate dexterous grasps with Revo1 <../dexterous_grasp_generator>

* Try antipodal annotation with ``scripts/tutorials/grasp/grasp_generator.py``.
* Compare solutions with ``scripts/tutorials/sim/ik_manipulability_selection.py``.
* Inspect a workspace with ``scripts/tutorials/sim/workspace_manipulability_visualization.py``
  or vary a path with ``scripts/tutorials/sim/planner/manipulability_augmentation_plot.py``.

For a reusable sequence, :doc:`write a Task Program <../task_program_python>`.
For observations, actions and resets, :doc:`build a Gym environment <../basic_env>`.
