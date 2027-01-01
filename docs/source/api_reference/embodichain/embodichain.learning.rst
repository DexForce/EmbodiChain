embodichain.learning
====================
.. automodule:: embodichain.learning

   .. rubric:: Submodules

   .. autosummary::

      checkpoint
      il
      layers
      optim
      models
      rl
      sl
      dynamics
      inference

Coordinated learning checkpoints
--------------------------------

At an update boundary, collect each learner's state and serialize it before
any tensors change. Validate every component and cross-check the update
counters before loading weights. Restore the process RNGs and any named
generators after loading the learners and before sampling the next batch.
The caller owns the file format and the environment's reset policy.

.. currentmodule:: embodichain.learning.checkpoint

.. autosummary::

   TrainingState
   atomic_write
   capture_rng
   validate_rng
   restore_rng

.. automodule:: embodichain.learning.checkpoint
   :members:

Optimizer parameter groups
--------------------------

Call ``bind_parameters`` once after constructing the optimizer. It checks
that every trainable parameter appears exactly once and records its name
in update order. During recovery, ``validate_parameter_groups`` checks that
order and the bound groups' static options. The schedule owns the current
learning rate.

.. currentmodule:: embodichain.learning.optim.parameter_groups

.. autosummary::

   bind_parameters
   validate_parameter_groups

.. automodule:: embodichain.learning.optim.parameter_groups
   :members:

Optimizers, schedulers, and averaging
-------------------------------------

``embodichain.learning.optim`` owns shared optimizer and LR-scheduler configs
and factories alongside ``HiddenMuon`` and exponential moving averages. Use
:func:`build_optimizer` with ``name="muon"`` and ``modules=...`` to apply
:class:`HiddenMuon` to interior ``nn.Linear`` weights (or input plus hidden
linear weights when ``include_input_layer=True``) while keeping output heads,
biases, and non-linear parameters on Adam or AdamW. Callers can also pass
projection hooks directly on ``HiddenMuon`` and average projected actors after
successful updates.

.. currentmodule:: embodichain.learning.optim

.. autosummary::

   OptimizerCfg
   LRSchedulerCfg
   build_optimizer
   build_lr_scheduler
   coerce_optimizer_cfg
   coerce_lr_scheduler_cfg
   get_registered_optimizer_names
   get_registered_lr_scheduler_names
   scheduler_needs_horizon
   bind_scheduler_horizon
   bind_parameters
   validate_parameter_groups
   HiddenMuon
   enable_muon_graph
   build_ema
   update_ema

.. automodule:: embodichain.learning.optim.config
   :members:

.. automodule:: embodichain.learning.optim.factory
   :members:

.. automodule:: embodichain.learning.optim.muon
   :members:

.. automodule:: embodichain.learning.optim.ema
   :members:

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
   dagger_actions
   expert_window_mask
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
not exact restoration of live producers.

.. automodule:: embodichain.learning.il.ods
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

.. toctree::
   :maxdepth: 1

   embodichain.learning.rl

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

``OnlineModelBasedLoop`` binds collection, model and policy callbacks to an
``OnlineModelBasedSchedule``. Call ``prepare`` with the number of missing replay
rows to refill them and finish any remaining model-only warmup. Each ``step``
then collects one vector step. The schedule tracks fractional update credit
and runs the configured model updates before each policy update. It checkpoints
progress independently of models, optimizers and replay.

.. currentmodule:: embodichain.learning.dynamics

.. autosummary::

   OnlineModelBasedScheduleCfg
   OnlineModelBasedSchedule
   OnlineModelBasedLoop
   TransitionReplay
   ReplayWindowSampler

.. automodule:: embodichain.learning.dynamics.schedule
   :members:

.. automodule:: embodichain.learning.dynamics.online
   :members:

Measured transition replay
~~~~~~~~~~~~~~~~~~~~~~~~~~

``TransitionReplay`` stores a bounded ring of detached physical transitions.
Append the measured successor before resetting an environment. Use
``sample_windows`` for batches with a validity mask after terminal steps.
For sampled starts, ``history_complete`` distinguishes valid padding at an
episode start from missing history after a ring overwrite.

Use ``ReplayWindowSampler`` when training requires intact windows. A task can
name a boolean validity field, require consecutive indices and supply a
preference mask indexed by each candidate's first step. Selection reads only
the necessary metadata before gathering the requested fields. The
:class:`RWM adapter <embodichain.extensions.models.dynamics.rwm.replay.TransitionReplay>`
keeps its frame-based options and returns the fields used by the model objective.

.. automodule:: embodichain.learning.dynamics.replay
   :members:
