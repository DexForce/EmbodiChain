(reward-functors)=
# Rewards

```{currentmodule} embodichain.lab.gym.envs.managers
```

`RewardManager` computes one value per arena from the observation,
action and task information. A dense reward can improve as a cube approaches
its goal. The {doc}`success condition <termination_functors>` independently
determines whether the placement counts.

## Score a PushCube transition

The goal-distance term uses the same `cube` and `goal_pose` as the
termination condition. The smoothness term penalizes changes in commands.
The success bonus reads `info["success"]`.

```{literalinclude} ../../../../extensions/src/embodichain/extensions/tasks/configs/tasks/manipulation/push_cube/env.configured_rl.yaml
:language: yaml
:start-at: goal_distance_reward:
:end-before: actions:
:dedent: 4
```

## Quick Reference

- Each `RewardCfg` supplies a weight and a mode. A term returns a tensor of
  shape `(num_envs,)`. `info["rewards"]` contains the unweighted term values.
- `add` accumulates the weighted value. `replace` sets the manager's running
  result to that weighted value. `EmbodiedEnv` adds the manager result to
  the task's base reward.
- `rl_task.reward_composition` can expand skill rewards from a configured
  task. A composed transition uses the captured frame and cached outcome.
  See {doc}`/guides/configured_manipulation_rl`.
- For a new term, see {doc}`/guides/custom_functors`.

## Distance-Based Rewards

```{list-table} Distance-Based Reward Functors
:header-rows: 1
:widths: 25 75

* - Functor Name
  - Description
* - {func}`~rewards.distance_between_objects`
  - Reward based on distance between two rigid objects. Supports either linear negative distance or exponential Gaussian-shaped reward. Higher when objects are closer.

    ```json
    {"func": "distance_between_objects", "weight": 0.5,
     "params": {"source_entity_cfg": {"uid": "bottle"},
                "target_entity_cfg": {"uid": "cup"},
                "exponential": true, "sigma": 0.2}}
    ```
* - {func}`~rewards.distance_to_target`
  - Reward based on absolute distance to a virtual target pose. Uses target pose stored in env by randomize_target_pose event. Can use exponential or linear reward, and supports XY-only distance.

    ```json
    {"func": "distance_to_target", "weight": 1.0,
     "params": {"source_entity_cfg": {"uid": "bottle"},
                "target_pose_key": "goal_pose",
                "exponential": true, "sigma": 0.3}}
    ```
* - {func}`~rewards.incremental_distance_to_target`
  - Incremental reward for progress toward a virtual target pose. Rewards getting closer compared to previous timestep. Uses tanh shaping and supports asymmetric weighting for approach vs. retreat.

    ```json
    {"func": "incremental_distance_to_target", "weight": 1.0,
     "params": {"source_entity_cfg": {"uid": "bottle"},
                "target_pose_key": "goal_pose",
                "tanh_scale": 10.0, "positive_weight": 2.0,
                "negative_weight": 0.5, "use_xy_only": true}}
    ```
```

## Alignment Rewards

```{list-table} Alignment Reward Functors
:header-rows: 1
:widths: 25 75

* - Functor Name
  - Description
* - {func}`~rewards.orientation_alignment`
  - Reward rotational alignment between two rigid objects. Uses rotation matrix trace to measure alignment. Ranges from -1 to 1 (1.0 = perfect alignment).

    ```json
    {"func": "orientation_alignment", "weight": 0.5,
     "params": {"source_entity_cfg": {"uid": "bottle"},
                "target_entity_cfg": {"uid": "cup"}}}
    ```
```

## Task-Specific Rewards

```{list-table} Task-Specific Reward Functors
:header-rows: 1
:widths: 25 75

* - Functor Name
  - Description
* - {func}`~rewards.reaching_behind_object`
  - Reward for positioning end-effector behind object for pushing. Encourages reaching a position behind the object along the object-to-goal direction.

    ```json
    {"func": "reaching_behind_object", "weight": 1.0,
     "params": {"robot_uid": "CobotMagic", "part_name": "left_arm",
                "object_cfg": {"uid": "bottle"},
                "target_cfg": {"uid": "cup"}}}
    ```
* - {func}`~rewards.success_reward`
  - Sparse bonus reward when task succeeds. Reads success status from info['success'] which should be set by the environment.

    ```json
    {"func": "success_reward", "weight": 10.0, "params": {}}
    ```
```

## Penalty Rewards

```{list-table} Penalty Reward Functors
:header-rows: 1
:widths: 25 75

* - Functor Name
  - Description
* - {func}`~rewards.joint_velocity_penalty`
  - Penalize high joint velocities to encourage smooth motion. Computes L2 norm of joint velocities and returns negative value as penalty.

    ```json
    {"func": "joint_velocity_penalty", "weight": 0.001,
     "params": {"robot_uid": "CobotMagic", "part_name": "left_arm"}}
    ```
* - {func}`~rewards.action_smoothness_penalty`
  - Penalize large action changes between consecutive timesteps. Encourages smooth control commands. Reads previous action from env.episode_action_buffer.

    ```json
    {"func": "action_smoothness_penalty", "weight": 0.01, "params": {}}
    ```
* - {func}`~rewards.joint_limit_penalty`
  - Penalize robot joints that are close to their position limits. Prevents joints from reaching physical limits. Penalty increases as joints approach limits within a margin.

    ```json
    {"func": "joint_limit_penalty", "weight": 0.01,
     "params": {"robot_uid": "CobotMagic", "part_name": "left_arm",
                "margin": 0.1}}
    ```
```

## Usage Example

```python
from embodichain.lab.gym.envs.managers.cfg import RewardCfg, SceneEntityCfg

# Example: Distance-based reward with exponential shaping
rewards = {
    "approach_object": RewardCfg(
        func="distance_between_objects",
        weight=0.5,
        params={
            "source_entity_cfg": SceneEntityCfg(uid="cube"),
            "target_entity_cfg": SceneEntityCfg(uid="target"),
            "exponential": True,
            "sigma": 0.2,
        },
    ),
}

# Example: Joint velocity penalty
rewards = {
    "joint_velocity_penalty": RewardCfg(
        func="joint_velocity_penalty",
        weight=0.001,
        params={
            "robot_uid": "robot",
            "part_name": "arm",
        },
    ),
}

# Example: Action smoothness penalty
rewards = {
    "action_smoothness": RewardCfg(
        func="action_smoothness_penalty",
        weight=0.01,
        params={},
    ),
}

# Example: Success reward
rewards = {
    "success": RewardCfg(
        func="success_reward",
        weight=10.0,
        params={},
    ),
}

# Example: Incremental distance reward
rewards = {
    "incremental_progress": RewardCfg(
        func="incremental_distance_to_target",
        weight=1.0,
        params={
            "source_entity_cfg": SceneEntityCfg(uid="cube"),
            "target_pose_key": "goal_pose",
            "tanh_scale": 10.0,
            "positive_weight": 2.0,
            "negative_weight": 0.5,
            "use_xy_only": True,
        },
    ),
}
```

## Reward Function Signature

All reward functors follow the same signature:

```python
def reward_functor(
    env: EmbodiedEnv,
    obs: dict,
    action: torch.Tensor | dict,
    info: dict,
    **params,
) -> torch.Tensor:
    """Reward functor.

    Args:
        env: The environment instance.
        obs: Current observation dictionary.
        action: Current action from policy.
        info: Info dictionary from environment.
        **params: Additional parameters from config.

    Returns:
        Reward tensor of shape (num_envs,).
    """
```

Compare each unweighted term in `info["rewards"]` with the configured weight and mode before interpreting the total reward.
