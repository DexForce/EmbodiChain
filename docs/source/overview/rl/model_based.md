# Model-Based RL with APG

Model-based reinforcement learning uses a known or learned transition model to
improve a policy. Analytic Policy Gradients (APG) differentiate the predicted
return through the rollout, including the effect of an action on later states,
actions, and rewards.

## Differentiable rollouts

1. **Choose a transition.** Use known differentiable dynamics, such as the
   PointMass equations, or fit a dynamics model to offline sequences or
   simulator replay. See {ref}`learning-dynamics-models` for aligning and
   fitting recorded transitions.
2. **Roll out the policy.** Initialize from the task's reset state or from
   replayed state and history. Apply each policy action through the model and
   compute the task reward. Keep learned model parameters fixed during the
   policy update, with state and action gradients connected.
3. **Update the actor.** Backpropagate the discounted return through the
   rollout. Accumulate gradients over a complete horizon or across shorter
   segments before the actor optimizer step.

The `train-rl` entry uses a registered `trainer.learning_env` with
`DifferentiableTrainer` and `DifferentiableCollector`. The environment preserves
state and action gradients and provides `detach_state()` for segmented training.
For robot motion, see {doc}`/overview/learning/differentiable_kinematics` and
[the Newton kinematics bridge](../sim/sim_manager/physics/newton/runtime_qualification.md#differentiable-route).

(rl-apg-variants)=
## APG variants and horizons

| Algorithm | Actor objective | Policy |
| --- | --- | --- |
| **APG** (`apg`) | Discounted rewards over the rollout by default. | `actor_only` |
| **APG Actor-Critic** (`apg_actor_critic`) | Discounted rewards and a critic estimate at the rollout boundary when bootstrap is valid. | Disjoint actor and scalar critic |

APG Actor-Critic keeps the final reward at a true termination and sets the
bootstrap value to zero. A time limit uses the observation before reset. The
critic keeps its parameters fixed during the actor update while gradients flow
through its input. A separate optimizer fits the critic to detached
lambda-return targets.

- **Complete** (`trainer.rollout_mode: complete`) keeps one graph for the full
  horizon and masks rewards after each environment's first episode boundary.
  The environment's rollout schedule supplies the horizon when available.
  Otherwise the trainer uses `update_horizon`.
- **Segmented** (`trainer.rollout_mode: segmented`, the default) backpropagates
  through `segment_length` steps at a time and detaches the graph while
  preserving the numerical state. Each actor update accumulates
  `update_horizon` steps. Basic APG carries discounting across segments until
  the episode ends. APG Actor-Critic restarts discounting and continuation
  weights at the start of each segment.

See the {doc}`algorithm reference </api_reference/embodichain/embodichain.learning.rl.algo>`
for terminal-value inputs, continuation masks, and programmatic updates.

(rl-apg-pointmass)=
## Examples and evaluation

| Example | Transition for policy training | What to run |
| --- | --- | --- |
| **PointMass** | Known differentiable dynamics. | Start with the {ref}`PointMass recipes <rl-training-launch>` for APG, APG Actor-Critic, and PPO. The three recipes use the same transition. |
| **NeRD CartPole** | A fitted neural dynamics model with fixed weights. | Set the recipe's checkpoint to a matching export and run `learning/nerd train-policy` as shown in the {doc}`NeRD guide </resources/models/neural_dynamics/nerd>`. |
| **G1 + RWM** | A world model fitted online to simulator transitions. | The [G1 motion-tracking recipe](https://github.com/DexForce/EmbodiChain/tree/main/examples/learning/motion_tracking#train-and-resume) alternates supervised RWM updates with APG Actor-Critic rollouts initialized from replay. |

(rl-apg-evaluation)=

- **Model prediction.** Replay recorded controls open loop from the same
  initial states. Compare predicted and measured states across rollout horizons.
- **Policy performance.** Run the trained policy closed loop in an independent
  physics environment. Report return, task-specific outcomes, and failures.

The G1 recipe provides `evaluate_world_model.py` for model prediction and
`evaluate_online.py` for closed-loop policy evaluation. The
[NeRD policy benchmark](https://github.com/DexForce/EmbodiChain/blob/main/scripts/benchmark/rl/nerd_policy.md)
also evaluates trained policies against matched analytical physics.
