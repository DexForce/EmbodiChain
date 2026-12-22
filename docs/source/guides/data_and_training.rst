Data & Training
===============

1. :doc:`Add task and segment instructions <expert_task_language>` if needed,
   then :doc:`collect expert demonstrations </tutorial/data_expansion>`.
2. :doc:`Validate and split the dataset <offline_expert_datasets>`. Use
   :doc:`lerobot_export` when the training environment requires that format.
3. :doc:`Choose a training framework <training_frameworks>` and
   :doc:`evaluate the resulting policy <policy_evaluation>`.

For offline variations, use the :doc:`/overview/generative_sim/expansion_engine`
to collect scenes, motions and observations under the same task criteria.

For live training batches during collection, see :doc:`/tutorial/advanced/ods` and :doc:`/features/online_data`.

.. toctree::
   :maxdepth: 1

   /tutorial/data_expansion
   expert_task_language
   offline_expert_datasets
   lerobot_export
   training_frameworks
   configured_manipulation_rl
   policy_evaluation
