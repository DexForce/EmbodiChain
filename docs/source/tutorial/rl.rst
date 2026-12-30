.. _tutorial_rl:

Balance CartPole with PPO
=========================

Install the :ref:`official extensions <official-task-environments>` to get the
training dependencies and the CartPole recipe. Use a CUDA host for its
default settings. The goal is to keep the pole upright by moving the cart.
Read the rollout budget first, then evaluate a saved policy.

.. _rl-training-config:
.. _overview:
.. _architecture:
.. _configuration-via-json-or-yaml:
.. _example-configuration:
.. _configuration-sections:
.. _runtime-settings:
.. _environment-configuration:
.. _policy-configuration:
.. _algorithm-configuration:

Choose a Configuration
----------------------

The YAML or JSON agent recipe defines three blocks:

* ``trainer`` selects the environment and configures the device, rollout size,
  training budget, evaluation, and checkpoint frequency.
* ``policy`` selects the actor and, where needed, the critic. Network settings
  and observation groups belong in this block.
* ``algorithm`` selects the update rule via ``name`` and its options via ``cfg``.
  See the :doc:`algorithm reference </api_reference/embodichain/embodichain.learning.rl.algo>`
  and :doc:`policy reference </api_reference/embodichain/embodichain.learning.rl.policies>`.

.. dropdown:: CartPole PPO recipe (YAML)

   .. literalinclude:: ../../../extensions/src/embodichain/extensions/tasks/configs/tasks/classic_control/cart_pole/agents/ppo.yaml
      :language: yaml

.. _rl-training-launch:
.. _training-script:
.. _the-script-explained:
.. _launching-training:
.. _training-process:

Launch Training
---------------

Run from the repository root with the training dependencies installed:

.. code-block:: bash

   RL_CONFIG=embodichain/extensions/tasks/configs/tasks/classic_control/cart_pole/agents/ppo.yaml
   embodichain train-rl --config "$RL_CONFIG"

For a first exercise, inspect the CartPole recipe above. Predict how many
environment transitions are collected in one iteration from its parallel
width and rollout length. Compare that with the training log. Save a
checkpoint and evaluate it using the same deployment before changing the seed.

.. dropdown:: Check your calculation

   For the shipped recipe, 64 environments each supply 1,024 transitions,
   giving 65,536 transitions per iteration on one device. Halving the number
   of environments halves this count at fixed rollout length.

.. dropdown:: Other training modes and example recipes

   Use ``trainer.gym_config`` for simulator tasks—both standard environments such
   as CartPole and PushCube (PPO/GRPO) and registered differentiable
   :class:`~embodichain.lab.gym.envs.differentiable_env.DifferentiableEnv` tasks
   such as DifferentiableHover (APG/APG Actor-Critic). The referenced Gym
   deployment owns its physics backend, observations, actions, rewards, and
   optional ``env.differentiation`` transition settings. See
   :doc:`/guides/configuration` to customize that file. Use
   ``trainer.learning_env`` for registered tensor-only or model environments such
   as PointMass or NeRD. For motion tracking, select ``trainer.gym_config``
   and a top-level ``workflow`` as shown in :doc:`/resources/task/locomotion/tracking`.
   For generic differentiable trainers, set ``trainer.rollout_mode`` (``segmented``,
   ``complete``, ``checkpointed_bptt``, or ``adaptive_truncated_bptt`` / ``ahac``),
   optional ``trainer.bptt_options``, and optional ``trainer.adversarial_dr`` for
   differentiable training; see :doc:`/overview/rl/model_based`.

   Standard PPO/GRPO Gym runs reset all training environments together, so every
   environment reaches its time limit on the same step and a rollout shorter than
   an episode covers the same stretch of the episode in all of them. Set
   ``trainer.random_initial_episode_progress: true`` to draw the elapsed step
   count of each environment uniformly below the time limit before the first
   rollout, and again after a resumed run resets the environments. Only the
   first episode of an environment is cut short. The option is off by default
   and needs an environment with a per-environment ``elapsed_steps`` tensor.

   .. dropdown:: PushCube PPO recipe (JSON)

      .. literalinclude:: ../../../extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/push_cube/agents/ppo.json
         :language: json

   .. dropdown:: PointMass APG recipe (YAML)

      .. literalinclude:: ../../../extensions/src/embodichain/extensions/tasks/configs/tasks/classic_control/point_mass/agents/apg.yaml
         :language: yaml

   .. dropdown:: DifferentiableHover Dynamics APG + Grad-AdvDR recipe (YAML)

      .. literalinclude:: ../../../extensions/src/embodichain/extensions/tasks/configs/tasks/classic_control/differentiable_hover/agents/apg.yaml
         :language: yaml

   .. dropdown:: DifferentiableHover Dynamics Gym config (YAML)

      .. literalinclude:: ../../../extensions/src/embodichain/extensions/tasks/configs/tasks/classic_control/differentiable_hover/env.yaml
         :language: yaml

   To compare policy updates on the same analytic PointMass dynamics, choose one
   of these recipes:

   .. code-block:: bash

      POINTMASS_AGENTS=embodichain/extensions/tasks/configs/tasks/classic_control/point_mass/agents
      embodichain train-rl --config "$POINTMASS_AGENTS/apg.yaml"
      embodichain train-rl --config "$POINTMASS_AGENTS/apg_actor_critic.yaml"
      embodichain train-rl --config "$POINTMASS_AGENTS/ppo.yaml"

   To run a differentiable Newton Gym task through either kinematic FK commands
   or DexUni MuJoCo dynamics with Grad-AdvDR (dynamics requires CUDA and an
   adjoint-capable DexSim build):

   .. code-block:: bash

      HOVER_TASK=embodichain/extensions/tasks/configs/tasks/classic_control/differentiable_hover
      embodichain train-rl --config "$HOVER_TASK/agents/apg.fk.yaml"
      embodichain train-rl --config "$HOVER_TASK/agents/apg.yaml"

   The dynamics recipe (``apg.yaml``) varies body mass. See the
   :doc:`Grad-AdvDR guide </overview/rl/adversarial_dr>` to verify the update
   schedule in TensorBoard and compare checkpoints at fixed masses.

   For differentiable routes (both ``trainer.gym_config`` and
   ``trainer.learning_env``), ``trainer.iterations`` counts update attempts unless
   ``trainer.total_timesteps`` is explicitly set, and headless ``eval-policy``
   inherits the saved Gym renderer (``no-render``) unless overridden. For learned
   dynamics recipes with their own entry points, see
   :doc:`/overview/rl/model_based`. The :doc:`command reference </guides/cli>`
   covers ``train-rl`` options such as simulator profiling.

.. _outputs:

Runs write logs and checkpoints under ``outputs/``. A run manifest tracks the
best and latest checkpoints. When training-time evaluation is enabled,
``num_eval_episodes`` counts completed episodes across the evaluation batch.
Follow :doc:`/guides/policy_evaluation` to evaluate saved simulator policies
and open them in the Viewer.

.. _rl-training-resume:

Resume Training
---------------

Set ``trainer.iterations`` to the new total training budget and select a saved
checkpoint. Replace ``RL_RUN`` with the output directory from the source run:

.. code-block:: bash

   RL_RUN="outputs/<source_run>"
   embodichain train-rl --config "$RL_CONFIG" --resume latest --run "$RL_RUN"

Use ``--resume best --run "$RL_RUN"`` to select the indexed best checkpoint, or
pass a checkpoint file directly with ``--resume``. Each resumed launch records
its outputs in a new run directory. Set ``--resume-scheduler restart`` to start
a new learning-rate schedule from the loaded optimizer state.

For Gym runs, ``trainer.save_frequency_updates`` schedules saves by optimizer
updates. An explicit ``trainer.save_freq`` also enables saves by environment
steps on standard PPO/GRPO runs. Checkpoints store update and step counters
alongside differentiable strategy state (such as AHAC's adaptive segment cap)
and Grad-AdvDR parameter/RNG state when enabled.

.. _rl-training-multi-gpu:

Multi-GPU Training
------------------

Use distributed training with PPO or GRPO and a simulator ``trainer.gym_config``.
Select one process per GPU. The launcher assigns each rank its own environment
batch and CUDA device:

.. code-block:: bash

   CUDA_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 -m embodichain \
       train-rl --config "$RL_CONFIG" --distributed

Ranks synchronize gradients and keep rollout storage local. Each rank uses a
seed offset and contributes its environment steps to the training budget.
Rank zero writes logs and checkpoints and runs the configured evaluation.

.. _policy-interface:
.. _available-policies:
.. _algorithms:
.. _available-algorithms:
.. _adding-a-new-algorithm:
.. _adding-a-new-policy:
.. _adding-a-new-environment:
.. _best-practices:

.. raw:: html

   <span id="see-also"></span>

See the :doc:`RL Python API </api_reference/embodichain/embodichain.learning.rl>`
for custom collectors, policies, and algorithms. Use :doc:`basic_env` or
:doc:`modular_env` when defining a new environment.
