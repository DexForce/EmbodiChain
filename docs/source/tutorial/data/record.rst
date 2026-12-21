Collect and replay one demonstration
====================================

Use the official extensions, rendering runtime and recorder from the
:doc:`installation guide </quick_start/install>`. Start with the installed
Franka task. It selects an FR3 with a mounted hand, unlike the bare Panda
in :doc:`../robotics/robot`. Both commands below select the task's Newton
environment with DexUni. Use the same backend for recording and replay.

Save one episode
----------------

From an empty working directory, prepare grasps and request both a training
dataset and a native replay file. Initial grasp validation can take several
minutes.

.. code-block:: bash

   TASK=embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.franka.yaml
   embodichain affordance precompute-grasp-cache --gym-config "$TASK" --physics newton
   embodichain run-task --gym_config "$TASK" --physics newton --headless \
       --max_episodes 1 --num_envs 1 --seed 7 --dataset-dir datasets \
       --record_trajectory --trajectory_save_dir trajectories

Inspect and replay
------------------

.. code-block:: bash

   embodichain preview_lerobot_data datasets --latest --episode 0
   embodichain run-task --gym_config "$TASK" --physics newton --num_envs 1 \
       --replay --replay_trajectory trajectories/traj_env0_000000.pt

The first command checks recorded frames and segment annotations. The second
opens the native trajectory with the original deployment on a display.
Use the filename printed by the recorder if your run assigned another index.
If no file appears, check the episode outcome and commit before trying replay.

Try it yourself
---------------

Follow :doc:`/overview/task_program/quickstart` to change three repetitions to
two. Record into fresh directories. Expect four Pick/Place segments in the
edited episode. Compare the segment count separately from the frame count.
Continue with :doc:`expansion` or isolate the layout step in :doc:`../simulation/tabletop_layout`.
