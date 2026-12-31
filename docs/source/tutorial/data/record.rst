Collect and replay one demonstration
====================================

Use the official extensions, rendering runtime and recorder from the
:doc:`installation guide </quick_start/install>`. Start with the installed
Franka task. It selects an FR3 arm with a Panda hand.
The commands below use the Newton environment with DexUni for both
recording and replay.

Save one episode
----------------

Download :download:`the short transfer program <../../overview/task_program/examples/short_transfer.yaml>`
and save it as ``program.yaml`` in an empty working directory. It checks the
stability and final position of the cube after each placement. Prepare
grasps and request both a training dataset and a native replay file. Initial
grasp validation can take several minutes.

.. code-block:: bash

   TASK=embodichain/extensions/tasks/configs/tasks/manipulation/repeated_pick_place/task.franka.yaml
   embodichain affordance precompute-grasp-cache --gym-config "$TASK" --physics newton
   embodichain run-task --gym_config "$TASK" --physics newton --headless \
       --task-program program.yaml --max_episodes 1 --num_envs 1 --seed 7 \
       --dataset-dir datasets \
       --record_trajectory --trajectory_save_dir trajectories

Inspect and replay
------------------

.. code-block:: bash

   embodichain preview_lerobot_data datasets --latest --episode 0 --expect-segments 4
   embodichain run-task --gym_config "$TASK" --physics newton --num_envs 1 \
       --seed 7 --task-program program.yaml --replay --replay_mode dynamic \
       --replay_trajectory trajectories/traj_env0_000000.pt

The reader checks the recorded frames and four segment annotations. Dynamic
replay sends the saved actions through ``env.step()`` again. Add ``--headless``
to replay without a display. Use the filename printed by the recorder if
your run assigned another index.

Choose ``--replay_mode kinematic`` to inspect recorded poses. Check the reported
maximum joint-position error for differences from the recording. Neither a
complete replay nor a valid file proves the cube reached its targets. Read
the two Place validation records as shown in the
:doc:`Task Program walkthrough </overview/task_program/quickstart>`.

Try it yourself
---------------

Follow :doc:`/overview/task_program/quickstart` to change the second transfer
from the Y axis to the X axis. Record into fresh directories. Expect four Pick/Place segments in the
edited episode. Compare the segment count separately from the frame count.
Continue with :doc:`expansion` or isolate the layout step in :doc:`../environments/tabletop_layout`.
