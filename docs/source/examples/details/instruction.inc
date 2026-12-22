Trace the task
--------------

For “Put the cube on the table”, compare the graph with the execution
report. The viewer shows the plan before the simulator starts. The
binding report identifies the physical cube, workspace and manipulator.
Check acquisition and release independently in the execution report.

.. image:: /_static/examples/featured/instruction.jpg
   :alt: A semantic graph with a Pick call followed by a Place call.

To record the actual deployment, add ``--record`` with a compatible GPU and
FFmpeg. Inspect ``run/recording/cam_high.mp4`` and ``states.jsonl``.

For live generation, configure the model services and provide a photograph
from a checkout. This separate route may use paid services.

.. code-block:: bash

   embodichain gensim run --config examples/gensim/run.yaml \
       --image /path/to/table.png --instruction "Put the cup on the tray" \
       --output outputs/live-generation

See :doc:`/overview/generative_sim/index` for the handoff to execution.
To use your own inputs, :doc:`configure the model services </guides/gensim_model_services>`
and :doc:`try a photograph and instruction </tutorial/generative_sim>`.
