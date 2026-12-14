:orphan:

Official LeRobot ACT and PushCube
========================================

See the :doc:`ACT model guide </resources/models/policy/act>` for the observation and
action contract.

The ACT integration uses LeRobot 0.6.1 on Python 3.12. EmbodiChain owns
collection, declared action contracts, corpus provenance and simulator evaluation.
LeRobot owns its model, processors, training loop and native checkpoints.
The example invokes the upstream trainer directly; it does not use the shared SL trainer.

Load a ``pretrained_model`` directory with its ``embodichain_act.json`` manifest.
Call ``reset()`` after every environment reset. The adapter returns physical
commands on the requested device and uses the official temporal ensemble.

Historical EmbodiChain ACT ``.pt`` checkpoints require retraining.

.. autosummary::

   embodichain.extensions.models.policy.act.ACTInferencePolicy
   embodichain.extensions.models.policy.act.build_act_train_config
   embodichain.extensions.models.policy.act.dataset_fingerprint
   embodichain.extensions.models.policy.act.load_act_policy
   embodichain.extensions.models.policy.act.policy_fingerprint
   embodichain.extensions.models.policy.act.runtime.ACTInferencePolicy
   embodichain.extensions.models.policy.act.runtime.load_act_policy
   embodichain.extensions.models.policy.act.runtime.policy_fingerprint
   embodichain.extensions.models.policy.act.training.build_act_train_config
   embodichain.extensions.models.policy.act.training.dataset_fingerprint

.. autoclass:: embodichain.extensions.models.policy.act.ACTInferencePolicy
   :members:

.. autofunction:: embodichain.extensions.models.policy.act.build_act_train_config

.. autofunction:: embodichain.extensions.models.policy.act.dataset_fingerprint

.. autofunction:: embodichain.extensions.models.policy.act.load_act_policy

.. autofunction:: embodichain.extensions.models.policy.act.policy_fingerprint

DAgger supervision and inference
--------------------------------

The optional DAgger objective uses the native ACT loss through the shared
supervised learner. Step labels supervise only the first output; direct expert
chunks and executed expert traces have distinct encoding paths. Step inference
queries every control and ignores temporal ensembling of unsupervised future
outputs. Explicit chunk inference supports per-lane caches and ensembling.
Observation and action processors must be identical during training and inference.

.. autosummary::

   embodichain.extensions.models.policy.act.ACTDaggerEncoder
   embodichain.extensions.models.policy.act.ACTDaggerObjective
   embodichain.extensions.models.policy.act.ACTDaggerPolicy
   embodichain.extensions.models.policy.act.act_expert_segment_batch

.. automodule:: embodichain.extensions.models.policy.act.dagger
   :members:
