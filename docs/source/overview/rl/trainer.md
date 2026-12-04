# Trainer

This module implements the main RL training loop, logging management, and event-driven extension.

## Main Classes and Structure

### Trainer
- RL training coordinator, responsible for the interaction between algorithm, environment, and policy.
- Main responsibilities:
    - Manage training loop, evaluation, and model saving.
    - Event-driven extension (e.g., environment randomization, data logging, evaluation events).
    - Logging output (TensorBoard/WandB/console), tracking rewards, episode length, loss, etc.
- Key fields:
    - `policy`: RL policy object.
    - `algorithm`: RL algorithm object.
    - `env`/`eval_env`: Training and evaluation environments.
    - `writer`: TensorBoard logger.
    - `env.event_manager`/`eval_env.event_manager`: Environment-owned event managers
      on hosts that support events.
    - `global_step`, `ret_window`, `len_window`: Training statistics.

## Main Methods
- `train(total_timesteps)`: Main training loop, automatically collects data, updates policy, and logs.
- `_collect_rollout()`: Collect one rollout through `SyncCollector`, supports custom callback statistics.
- `_log_train(losses)`: Log training loss, reward, sampling speed, etc.
- `_eval_once()`: Calls the shared evaluator and records exact completed
  episode metrics.
- `save_checkpoint()`: Save model parameters and training state.

### DifferentiableTrainer
- Coordinates APG rollouts without copying graph-connected transitions into
  the standard preallocated buffer.
- Accumulates pathwise gradients across `segment_length` TBPTT segments until
  `update_horizon` is reached.
- Uses the same episode statistics, deterministic evaluator, TensorBoard/W&B
  namespaces, best-checkpoint selection, and global-step semantics as
  `Trainer`.

The trainers remain separate because their rollout ownership and autograd
requirements differ. `train-rl` selects between them through each algorithm's
`RolloutKind`.

## Event Management
- Training and evaluation events are installed through each environment's
  `add_events()` lifecycle. Enabling events requires a host that supports it.
- The environment runs startup, reset, and interval events. Newly added startup
  events run immediately; reset and interval events participate in subsequent
  resets and steps.

## Logging and Monitoring
- Supports TensorBoard and WandB logging, automatically records reward, episode length, loss, sampling speed, etc.
- Console output for training progress and statistics.

## Usage Example
```python
trainer = Trainer(
    policy=policy,
    env=env,
    algorithm=algorithm,
    buffer_size=buffer_size,
    writer=writer,
)
trainer.train(total_steps)
trainer.save_checkpoint()
```

## Extension and Customization
- Custom event modules can be implemented for environment reset, data collection, evaluation, etc.
- Supports multi-environment parallelism and distributed training.
- Training process can be flexibly adjusted via config files.
- The collector owns the training rollout `TensorDict` with `[N, T + 1]` layout
  and writes policy and environment transitions. Algorithms consume the valid
  first `T` steps through `transition_view()`. Native environments borrow previous
  action/done views during collection; explicitly bound environment buffers retain
  their separate recording path. Minibatch size belongs to the algorithm config.

## Practical Tips
- It is recommended to perform periodic evaluation and model saving to prevent loss of progress during training.
- The event mechanism can be used for automated experiments, data collection, and environment reset.
- Logging and monitoring help analyze training progress and tune hyperparameters.
