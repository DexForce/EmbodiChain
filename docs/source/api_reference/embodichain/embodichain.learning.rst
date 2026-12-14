embodichain.learning
====================
.. automodule:: embodichain.learning

   .. rubric:: Submodules

   .. autosummary::

      il
      layers
      models
      rl
      sl
      dynamics
      inference

Interactive imitation learning
------------------------------

A DAgger collector uses the pre-action observation to request an expert label.
Pass the executed command to the environment and the labelled target to the
supervised learner. Preserve the environment control index when cutting
intervention segments out of an episode. The expert window mask stops at the
first unavailable label or segment change.

.. currentmodule:: embodichain.learning.il

.. autosummary::

   DaggerActions
   DaggerRound
   advance_round
   dagger_actions
   expert_window_mask
   mixed_rollout_step
   BetaScheduleCfg
   DaggerCfg
   ExpertLabels
   ExpertPolicy
   PolicyAdapter
   CollectionRequest
   CollectionBackend
   TorchPolicyAdapter
   DaggerCollector
   DaggerDataset
   DaggerDataView
   single_step_batch
   DaggerTrainer
   DaggerPhaseCfg
   DaggerPhaseController
   StageReplayCfg
   StageReplayPolicy
   CoverageReleaseCfg
   CoverageReleaseLedger
   StreamingDaggerCfg
   StreamingDaggerTrainer
   TaskProgramExpertCfg
   TaskProgramExpert
   TaskProgramExpertUnavailable

.. automodule:: embodichain.learning.il.dagger
   :members:

Standard rounds freeze collection policies, label every visited state, aggregate
the complete historical corpus and update through the shared supervised learner.
Policies and experts reset private randomness from each collection request.
Recovery binds the committed round, data contents, optimizer and random streams;
older checkpoints require a fresh destination if newer output already exists.

.. automodule:: embodichain.learning.il.types
   :members:

.. automodule:: embodichain.learning.il.collector
   :members:

.. automodule:: embodichain.learning.il.dataset
   :members:

.. automodule:: embodichain.learning.il.trainer
   :members:

``DaggerPhaseController`` keeps bootstrap and BC warm-up at expert-only execution.
Activation and subsequent beta decay depend on committed optimizer updates,
independently of collection rounds or attempted updates. Its checkpoint records
configuration, phase, activation reason and collecting-policy version. Both
round and streaming trainers accept it as an optional training-state participant;
restoring that state does not restore an in-flight environment or producer.

.. automodule:: embodichain.learning.il.phases
   :members:

Optional ODS collection archives complete groups before acknowledging reuse.
The worker factory owns task-specific policy and expert construction. Streaming
is a separate asynchronous variant; its saved artifacts support warm starts,
not exact restoration of live producers. Stage and coverage mechanisms are
explicit experiments and do not imply a measured learning improvement.

.. automodule:: embodichain.learning.il.ods
   :members:

.. automodule:: embodichain.learning.il.experiments
   :members:

.. automodule:: embodichain.learning.il.streaming
   :members:

Task Program experts use explicit full-joint controller targets and actual-step
receipts. Nominal mode accepts expert-only execution. Feedback mode requires
measured effects and in-flight tracking; this admission check is not a physical
success certificate or an arbitrary-state recovery guarantee. The native adapter
binds one environment and must be collected through its manual-reset wrapper.

.. automodule:: embodichain.learning.il.task_program
   :members:

Reinforcement Learning
----------------------

.. automodule:: embodichain.learning.rl
   :members:
   :undoc-members:
   :show-inheritance:

   .. autosummary::
      :toctree: .

      algo
      buffer
      collector
      train
      utils

Differentiable layers
---------------------

``learning.layers`` composes simulation-independent computation as Torch modules.
``DifferentiableFKLayer.forward`` maps joints to root-frame TCP transforms without
constructing a geometric Jacobian; ``evaluate`` returns both in one FK pass.
The layer owns fixed TCP and limit buffers, and its copied PK geometry follows
``to(device/dtype)``. Reconstruct the same robot model before loading a checkpoint;
its geometry fingerprint is checked. ``DifferentiableIKLayer`` composes an FK layer:
its ``forward`` returns joints for network composition, while ``solve`` returns
residuals and a success mask.
Both retain input gradients in training and evaluation mode. Callers own rollout
state, optimizers, and detach boundaries.

.. currentmodule:: embodichain.learning.layers

.. autosummary::

   DifferentiableFKLayer
   DifferentiableIKLayer
   DifferentiableRetimingLayer

.. automodule:: embodichain.learning.layers.fk
   :members:

.. automodule:: embodichain.learning.layers.ik
   :members:

``DifferentiableRetimingLayer`` is a stateless Torch module with numerical
hyperparameters in its constructor and positions/motion limits in ``forward``.
It returns ``(q, qd, qdd, dt, success, lengths)`` as ordinary tensors. Compute
owns fixed-width quantity padding. The layer has no parameters, limit buffers,
custom device migration or extra checkpoint state; callers reconstruct settings
and can store fixed robot limits as buffers on their own model. ``eval()`` keeps
gradients, and duration remains the tensor expression ``dt.sum(-1)``.
Only first-order derivatives on the current discrete branch are supported.

.. automodule:: embodichain.learning.layers.toppra
   :members:

Shared trainable models
-----------------------

``learning.models`` owns general MLPs, feature normalization and MLP configuration
builders. RL-specific ``Policy``, ``ActorCritic``, ``ActorOnly`` and policy
registration/builders remain in ``learning.rl.policies``. Shared components and
standalone IK layers do not import RL, simulation or TensorDict.
Concrete model families and their adapters are documented in the
:doc:`official model library </api_reference/model_catalogs>`.

.. toctree::
   :maxdepth: 1

   embodichain.learning.models

Supervised learning
-------------------

Policies and learned dynamics share tensor-tree batches, objective-owned losses,
optimizer updates and committed-update recovery through ``learning.sl``.

.. toctree::
   :maxdepth: 1

   embodichain.learning.sl

Online dynamics and policy learning
-----------------------------------

``OnlineModelBasedSchedule`` separates physical prefill, model-only warmup and
fractional online update credit. Model callbacks finish before a policy callback
collects and differentiates its trajectory. The schedule checkpoints counters;
its caller checkpoints models, optimizers, random streams and sampling state.

.. currentmodule:: embodichain.learning.dynamics

.. autosummary::

   OnlineModelBasedScheduleCfg
   OnlineModelBasedSchedule

.. automodule:: embodichain.learning.dynamics.schedule
   :members:
