Reading the replay
------------------

The embedded view compares three runs using Newton with DexUni on CPU. The command above opens a
live page and leaves it in the output directory. The left arm shows the
initial policy. The right arm uses the chosen update. Drag either view
to rotate both, or scrub the 24 measured steps together. The drawing uses
the simulator's link origins. The orange circle is the target flange
position. Each policy sees joint error and controls the first three joints.

Each method starts from the same initialization and shares a 960-label
collection budget and 240 optimizer steps. The evaluation seed is separate from
collection. In this recording, all three policies reached all eight
goals within 25 mm by the last update. Compare earlier updates and the
number of labels used before drawing conclusions. The examples illustrate
scheduling and data use on a small local reach task.

.. list-table::
   :header-rows: 1

   * - Method
     - Collection
     - What changes during learning
   * - Offline BC
     - Expert trajectories before training
     - The dataset stays fixed.
   * - Standard DAgger
     - A fresh group before every round
     - Expert corrections accumulate on student-visited states.
   * - Streaming DAgger
     - One ODS group per frozen student
     - The learner can update from history while collection proceeds.

At update 240, the worker had published four of five requested groups.
That is 32 episodes through a 16-slot ring. The final group brought the
archive to 40 episodes. In the recording, 192 labels arrived after the
final optimizer update.
They are in the archive but received no training credit. Find this count
in the streaming run's ``drained`` field. Arrival order may vary on your host.
See :doc:`/tutorial/advanced/ods` and :doc:`/tutorial/advanced/dagger` to
isolate the two mechanisms.

.. _demo-prediction:

Another learning target — predict the next state
------------------------------------------------

RigidFormer predicts motion from four observed samples. Compare the model
rollout on the right with Newton on the left.

.. raw:: html

   <video controls playsinline preload="none" style="width:100%" poster="../_static/examples/featured/prediction.jpg" aria-label="Newton and RigidFormer spheres">
     <source src="../_static/examples/featured/prediction.mp4" type="video/mp4">
   </video>

Follow the :doc:`learned dynamics lab </tutorial/advanced/dynamics>` to measure prediction error.
