Trace a GenSim instruction into a deployment
============================================

Install the GenSim extra and official extensions. Use frozen model responses and a procedural scene to isolate how the task is bound and executed.

Run the experiment
------------------

Use a fresh output directory for each run.

.. code-block:: bash

   embodichain run-example gensim/scripted_pick_place --output generated

Read the result
---------------

Open ``generated/run/task/semantic_task_graph.html``. Find Pick and Place.
Trace the source object in ``binding_report.json`` under ``generated/run``,
then inspect ``execution_report.json`` for measured outcomes.
The graph can be ready even if physical execution fails.

Try it yourself
---------------

Repeat with ``--output generated2 --compare generated``. Inspect
``comparison.json``. Separate the semantic decisions from variation in
execution time. These scripted responses cannot measure image recognition.

.. dropdown:: Complete source

   .. literalinclude:: ../../../examples/gensim/scripted_pick_place/__main__.py
      :language: python

To use your own photograph, try :doc:`/tutorial/generative_sim`. See
:doc:`/overview/generative_sim/index` for the engine outputs and
:doc:`/guides/scene_providers` to supply a complete scene generator.
