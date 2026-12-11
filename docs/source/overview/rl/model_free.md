# Model-Free RL

PPO and GRPO improve a policy from sampled rewards. The environment supplies
forward steps, so the training path works with simulator tasks and registered
learning environments.

## Sampled rollouts and policy updates

`Trainer` collects transitions from parallel environments with `SyncCollector`
and stores them in a shared `RolloutBuffer`. The algorithm estimates advantages
from the stored experience and updates the policy over minibatches. PPO also
stores the final observation and value for bootstrap. The
{doc}`rollout buffer reference </api_reference/embodichain/embodichain.learning.rl.buffer>`
describes the padded slot and the transition view used during optimization.

(rl-model-free-algorithms)=
## Choose PPO or GRPO

| Algorithm | Advantage estimate | Policy |
| --- | --- | --- |
| **PPO** (`ppo`) | Uses a critic with generalized advantage estimation. The clipped probability ratio limits the policy update. | `actor_critic` |
| **GRPO** (`grpo`) | Compares discounted returns among environments in the same group. | `actor_only` |

For GRPO, set `group_size` to a divisor of the number of training environments.
`truncate_at_first_done` masks episode suffixes from the group statistics.
The CartPole GRPO recipe sets `kl_coef: 0` for training from scratch. A positive
coefficient enables KL regularization against a frozen reference policy.

See the {doc}`algorithm reference </api_reference/embodichain/embodichain.learning.rl.algo>`
for PPO options such as adaptive KL scheduling and value clipping, and the
{doc}`policy reference </api_reference/embodichain/embodichain.learning.rl.policies>`
for separate actor and critic observation groups.

## Train a first task

Run the CartPole PPO recipe from the repository root.

```bash
embodichain train-rl --config embodichain/extensions/tasks/configs/tasks/classic_control/cart_pole/agents/ppo.yaml
```

The task also ships `agents/grpo.yaml`. Use the {doc}`training tutorial </tutorial/rl>`
to configure the run and resume a checkpoint. Find robot training recipes in
{doc}`/resources/task/locomotion/velocity` and
{doc}`/resources/task/manipulation/dexterous`.
