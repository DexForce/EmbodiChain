Locomotion tasks
================

Task definitions, tensor contracts and downloadable robot assets for the locomotion environments. See :doc:`/resources/task/locomotion/velocity` for configuration, data preparation and controls.

Package entry points
--------------------

The Humanoid package exports its effort-controlled running environment. The
task manager package exports actor/critic observation builders and reward
functions. Joint-position actions and root-velocity disturbances are standard
EmbodiChain manager components configured by these tasks.

.. autosummary::

   embodichain.extensions.tasks.classic_control.humanoid.HumanoidRunEnv
   embodichain.lab.gym.envs.managers.actions.DefaultJointPositionAction
   embodichain.lab.gym.envs.managers.randomization.physics.push_articulation_by_setting_velocity
   embodichain.extensions.tasks.locomotion.managers.velocity_locomotion_observation
   embodichain.extensions.tasks.locomotion.managers.velocity_locomotion_reward
   embodichain.extensions.tasks.locomotion.managers.velocity_locomotion_total_reward

Robot configuration loaders
---------------------------

Each velocity package exports a configuration type and ``load_config()`` for
its packaged ``task.json``. These loaders preserve the robot's joint order,
action scale, observation dimensions and control timing.

.. autosummary::

   embodichain.extensions.tasks.locomotion.velocity.contracts.anymal_c.ANYmalCVelocityConfig
   embodichain.extensions.tasks.locomotion.velocity.contracts.anymal_c.load_config
   embodichain.extensions.tasks.locomotion.velocity.contracts.g1.G1VelocityConfig
   embodichain.extensions.tasks.locomotion.velocity.contracts.g1.load_config
   embodichain.extensions.tasks.locomotion.velocity.contracts.go1.Go1VelocityConfig
   embodichain.extensions.tasks.locomotion.velocity.contracts.go1.load_config
   embodichain.extensions.tasks.locomotion.velocity.contracts.go2.Go2VelocityConfig
   embodichain.extensions.tasks.locomotion.velocity.contracts.go2.load_config
   embodichain.extensions.tasks.locomotion.velocity.contracts.h1_2.H12VelocityConfig
   embodichain.extensions.tasks.locomotion.velocity.contracts.h1_2.load_config
   embodichain.extensions.tasks.locomotion.velocity.contracts.microduck.MicroDuckVelocityConfig
   embodichain.extensions.tasks.locomotion.velocity.contracts.microduck.load_config

Shared velocity terms
---------------------

The rough-terrain tasks and differentiable locomotion benchmark share
position targets, policy inputs and unweighted rewards. Supply velocities in
the command frame. Both tracking functions return the reward and its squared
error so that additional shaping can reuse the same computation graph.
Each task applies its own weights and control period.

.. currentmodule:: embodichain.extensions.tasks.locomotion.velocity.terms

.. autosummary::

   action_rate_l2
   angular_tracking
   joint_l2
   joint_limit_cost
   joint_target
   linear_tracking
   planar_l2
   policy_observations

.. automodule:: embodichain.extensions.tasks.locomotion.velocity.terms
   :members:
   :imported-members:

Implementation reference
------------------------

.. automodule:: embodichain.extensions.tasks.locomotion.managers.observations
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: embodichain.extensions.tasks.locomotion.managers.rewards
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: embodichain.extensions.tasks.locomotion.velocity.anymal_c_flat
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: embodichain.extensions.tasks.locomotion.velocity.contracts.anymal_c.config
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: embodichain.extensions.tasks.locomotion.velocity.contracts.anymal_c.mdp
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: embodichain.extensions.tasks.locomotion.velocity.contracts.g1.config
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: embodichain.extensions.tasks.locomotion.velocity.contracts.g1.mdp
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: embodichain.extensions.tasks.locomotion.velocity.contracts.go1.config
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: embodichain.extensions.tasks.locomotion.velocity.contracts.go1.mdp
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: embodichain.extensions.tasks.locomotion.velocity.contracts.go2.config
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: embodichain.extensions.tasks.locomotion.velocity.contracts.go2.mdp
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: embodichain.extensions.tasks.locomotion.velocity.contracts.h1_2.config
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: embodichain.extensions.tasks.locomotion.velocity.contracts.h1_2.mdp
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: embodichain.extensions.tasks.locomotion.velocity.contracts.microduck.config
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: embodichain.extensions.tasks.locomotion.velocity.contracts.microduck.mdp
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: embodichain.extensions.tasks.locomotion.velocity.g1_flat
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: embodichain.extensions.tasks.locomotion.velocity.go1_flat
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: embodichain.extensions.tasks.locomotion.velocity.go2_flat
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: embodichain.extensions.tasks.locomotion.velocity.h1_2_flat
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: embodichain.extensions.tasks.locomotion.velocity.microduck_flat
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: embodichain.extensions.tasks.classic_control.humanoid.humanoid_run
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: embodichain.extensions.tasks.classic_control.humanoid.mdp
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: embodichain.data.assets.locomotion_assets
   :members:
   :undoc-members:
   :show-inheritance:


.. rubric:: Configurable reference motion tracking

.. currentmodule:: embodichain.extensions.tasks.locomotion.tracking.motion_tracking

.. autosummary::

   MotionTrackingEnv
   MeasuredStep

.. autoclass:: MeasuredStep

.. autoclass:: MotionTrackingEnv
   :members: reference_action, measured_step

   Build the environment through Gym ID ``MotionTrackingRL-v1``. The
   ``env.extensions.motion_tracking`` block selects a vendor/model
   ``profile`` and a default ``motion_path``. The physical component selects either Newton with
   MuJoCo Warp or Newton with DexUni.
   Select the training algorithm independently when launching the run.
   The task derives the actor, critic and action widths from the selected
   joint order, history and reference preview.

   A measured transition captures the state before automatic resets.
   Gym manages episode state for every deployment. The trainer refills
   measured replay after restoring a checkpoint. See
   :doc:`/resources/task/locomotion/tracking` for deployment files and
   :doc:`/overview/rl/model_based` for collection and update counts.

.. rubric:: Training and frozen evaluation

.. automodule:: embodichain.extensions.tasks.locomotion.tracking.workflow
   :members:
   :imported-members:

.. automodule:: embodichain.extensions.tasks.locomotion.tracking.evaluation.runner
   :members:

.. automodule:: embodichain.extensions.tasks.locomotion.tracking.evaluation.physical
   :members:

.. automodule:: embodichain.extensions.tasks.locomotion.tracking.evaluation.prediction
   :members:
