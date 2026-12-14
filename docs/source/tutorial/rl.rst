.. _tutorial_rl:

Reinforcement Learning Training
===============================

Install the :ref:`official extensions <official-task-environments>` to get the
training dependencies and agent recipes used here. Launch ``train-rl``, then
resume or evaluate from the saved run. See :doc:`/overview/rl/index` to choose a learning route.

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

Use ``trainer.gym_config`` for simulator tasks such as CartPole and PushCube.
The referenced Gym deployment owns its physics backend, observations, actions,
rewards, and episode rules. See :doc:`/guides/configuration` to customize that
file. Use ``trainer.learning_env`` for a registered learning environment such as
PointMass. APG and APG Actor-Critic require the differentiable learning route.

.. dropdown:: CartPole PPO recipe (YAML)

   .. literalinclude:: ../../../extensions/src/embodichain/extensions/tasks/configs/tasks/classic_control/cart_pole/agents/ppo.yaml
      :language: yaml

.. dropdown:: PushCube PPO recipe (JSON)

   .. literalinclude:: ../../../extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/push_cube/agents/ppo.json
      :language: json

.. dropdown:: PointMass APG recipe (YAML)

   .. literalinclude:: ../../../extensions/src/embodichain/extensions/tasks/configs/tasks/classic_control/point_mass/agents/apg.yaml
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

To compare policy updates on the same analytic PointMass dynamics, choose one
of these recipes:

.. code-block:: bash

   POINTMASS_AGENTS=embodichain/extensions/tasks/configs/tasks/classic_control/point_mass/agents
   embodichain train-rl --config "$POINTMASS_AGENTS/apg.yaml"
   embodichain train-rl --config "$POINTMASS_AGENTS/apg_actor_critic.yaml"
   embodichain train-rl --config "$POINTMASS_AGENTS/ppo.yaml"

For learned dynamics recipes with their own entry points, see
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
steps. Checkpoints store the update count and environment step count.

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
