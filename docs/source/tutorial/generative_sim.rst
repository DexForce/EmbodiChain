Generate a scene and a task plan
================================

Can a photograph tell you both where the cup is and where it should go?
Use one image for two independent workflows, then compare the outputs.

Install the :doc:`GenSim extra </quick_start/install>` and
:doc:`configure the model services </guides/gensim_model_services>` required
for scene generation and task planning. These commands send inputs to
your configured providers and may incur charges. For an exercise without
live model calls, use the :doc:`scripted example </guides/gensim_scripted_deployment>`.

Choose a tabletop photograph showing a red cup outside an empty tray.
Save it as ``table.png`` and use fresh output directories.

Inspect the initial layout
--------------------------

.. code-block:: bash

   embodichain scene-engine --image table.png --output_root outputs/table

Open ``outputs/table/scene_export/scene_graph.json`` and locate the cup,
tray and table. Which object supports the cup? Compare the result with the
photograph. If the layout needs correction, see
:doc:`Scene Engine </overview/generative_sim/scene_engine>`.

Plan the change
---------------

.. code-block:: bash

   embodichain gensim task plan --image table.png \
       --instruction "Pick up the red cup and place it on the tray." \
       --task-id cup_on_tray --output outputs/cup_on_tray

Inspect ``outputs/cup_on_tray/task_plan_manifest.json``. Compare the goal in
``task_spec_v1.json`` with the calls in ``semantic_task_graph.json``.
Identify the source and destination roles. A logical role still needs to
be matched to a physical object before a robot can act.

Try it yourself
---------------

Keep the image fixed and change the instruction to “Pick up the red cup
and put it back on the table.” Use a new task ID and output directory.
Which files would you expect to change?

.. dropdown:: Check your prediction

   The original scene export remains unchanged. The destination in the
   :doc:`task specification </overview/generative_sim/task_spec>` should
   change. Compare the generated calls and inspect any unresolved roles.

To see binding and execution, follow
:doc:`the scripted deployment </guides/gensim_scripted_deployment>`.
The two commands above stop before physical execution.
