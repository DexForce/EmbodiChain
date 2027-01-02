# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

"""Training orchestration for truncated differentiable rollouts."""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

from embodichain.learning.rl.adversarial_dr import (
    AdversarialDRCfg,
    GradAdvDRController,
)
from embodichain.learning.rl._trainer_reporting import (
    _evaluation_improved,
    _write_scalars,
)
from embodichain.learning.rl.algo import APG
from embodichain.learning.rl.bptt import (
    BPTTStrategy,
    build_bptt_strategy,
    normalize_rollout_mode,
)
from embodichain.learning.rl.collector import (
    DifferentiableCollector,
    DifferentiableRollout,
    DifferentiableTransition,
)
from embodichain.learning.rl.env import (
    DifferentiableEnvProtocol,
    ScheduledDifferentiableEnvProtocol,
    _differentiation_spec,
    _check_episode_evaluation,
)
from embodichain.learning.rl.env_checker import _preserve_random_state
from embodichain.learning.rl.evaluation import evaluate_episodes
from embodichain.learning.rl.policies import Policy
from embodichain.learning.rl.normalization import RunningObservationNormalizer
from embodichain.learning.rl.checkpoint import (
    _load,
    _save,
    _validate_state_layout,
    _validate_observation_normalizer,
)
from embodichain.learning.rl.utils import scheduler_needs_horizon
from embodichain.utils import configclass

if TYPE_CHECKING:
    from torch.utils.tensorboard import SummaryWriter

__all__ = ["DifferentiableTrainer", "DifferentiableTrainerCfg"]


@configclass
class DifferentiableTrainerCfg:
    """Configuration for segmented or complete graph-preserving training.

    ``action_adjoint_max_norm`` bounds each environment's action-adjoint L2
    norm in unscaled per-environment return units—decoupled from ``num_envs``,
    ``normalize_return`` horizon averaging, and ``gradient_accumulation_steps``.
    Zero disables clipping.
    """

    segment_length: int = 16
    update_horizon: int | None = None
    rollout_mode: str = "segmented"
    gradient_accumulation_steps: int = 1
    deterministic_actions: bool = False
    clip_actions_to_space: bool = False
    action_adjoint_max_norm: float = 0.0
    action_adjoint_clip_quantile: float = 0.0
    normalize_observations: bool = False
    random_initial_episode_progress: bool = False
    rollout_seed: int | None = None
    checkpoint_dir: str = "outputs/checkpoints"
    experiment_name: str = "apg"
    save_frequency_updates: int = 0
    eval_frequency_steps: int = 0
    num_eval_episodes: int = 5
    eval_seed: int | None = None
    use_wandb: bool = False
    best_eval_metric: str = "eval/avg_reward"
    best_eval_mode: str = "max"
    adversarial_dr: AdversarialDRCfg | None = None
    bptt_options: dict[str, Any] | None = None
    use_cuda_graph: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.use_cuda_graph, bool):
            raise TypeError("DifferentiableTrainerCfg.use_cuda_graph must be a bool.")
        if self.adversarial_dr is not None:
            if isinstance(self.adversarial_dr, Mapping):
                self.adversarial_dr = AdversarialDRCfg(**self.adversarial_dr)
            elif not isinstance(self.adversarial_dr, AdversarialDRCfg):
                raise TypeError(
                    "DifferentiableTrainerCfg.adversarial_dr must be an "
                    "AdversarialDRCfg, mapping, or None."
                )
        if self.bptt_options is not None:
            if not isinstance(self.bptt_options, Mapping):
                raise TypeError(
                    "DifferentiableTrainerCfg.bptt_options must be a mapping or None."
                )
            self.bptt_options = dict(self.bptt_options)


class DifferentiableTrainer:
    """Coordinate APG updates, full rollouts, and optional TBPTT boundaries."""

    def __init__(
        self,
        cfg: DifferentiableTrainerCfg,
        env: DifferentiableEnvProtocol,
        policy: Policy,
        algorithm: APG,
        writer: SummaryWriter | None = None,
        eval_env: DifferentiableEnvProtocol | None = None,
        observation_normalizer: RunningObservationNormalizer | None = None,
        bptt_strategy: BPTTStrategy | None = None,
        adversarial_dr_controller: GradAdvDRController | None = None,
    ) -> None:
        if cfg.segment_length <= 0:
            raise ValueError("segment_length must be positive.")
        update_horizon = (
            cfg.segment_length if cfg.update_horizon is None else cfg.update_horizon
        )
        if bptt_strategy is not None and cfg.bptt_options:
            raise ValueError("Specify an explicit strategy or bptt_options, not both.")
        if bptt_strategy is None:
            strategy_options = dict(cfg.bptt_options or {})
            if cfg.use_cuda_graph:
                if "use_cuda_graph" in strategy_options and not bool(
                    strategy_options["use_cuda_graph"]
                ):
                    raise ValueError(
                        "Conflicting use_cuda_graph settings between "
                        "DifferentiableTrainerCfg.use_cuda_graph and bptt_options."
                    )
                strategy_options["use_cuda_graph"] = True
            try:
                strategy = build_bptt_strategy(cfg.rollout_mode, **strategy_options)
            except TypeError as exc:
                if strategy_options.get("use_cuda_graph"):
                    raise ValueError(
                        f"rollout_mode={cfg.rollout_mode!r} does not support "
                        "use_cuda_graph=True."
                    ) from exc
                raise
        else:
            strategy = bptt_strategy
            if cfg.use_cuda_graph and not getattr(strategy, "use_cuda_graph", False):
                raise ValueError(
                    "DifferentiableTrainerCfg.use_cuda_graph=True requires the "
                    "provided bptt_strategy to have use_cuda_graph=True."
                )
        if cfg.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be positive.")
        strategy.validate_config(cfg, update_horizon)
        spec = _differentiation_spec(env)
        self._fixed_horizon = spec is not None and spec.lifecycle == "fixed_horizon"
        if eval_env is not None:
            _check_episode_evaluation(eval_env)
        if spec is not None:
            if spec.lifecycle == "deferred" or not spec.recurrent_grad:
                raise ValueError(
                    "BPTT requires recurrent gradients and cannot collect deferred resets."
                )
            if self._fixed_horizon and (
                not strategy.supports_fixed_horizon
                or not isinstance(env, ScheduledDifferentiableEnvProtocol)
            ):
                raise ValueError(
                    "fixed_horizon requires a scheduled environment and complete or checkpointed_bptt rollouts."
                )
            if (
                not self._fixed_horizon
                and algorithm.supports_transition_weights
                and not spec.terminal_batch
            ):
                raise ValueError(
                    "Actor-critic truncation requires a full terminal observation batch."
                )
            if (
                spec.signals.intersection({"valid", "next_valid", "continuation"})
                and not algorithm.supports_transition_weights
            ):
                raise ValueError(
                    "Soft continuation and validity masks require apg_actor_critic."
                )
            if (
                adversarial_dr_controller is not None
                or (cfg.adversarial_dr is not None and cfg.adversarial_dr.enabled)
            ) and not spec.physics_params:
                raise ValueError(
                    "Grad-AdvDR requires declared physical parameter support."
                )
        strategy.validate_env(env)
        if cfg.action_adjoint_max_norm < 0.0:
            raise ValueError("action_adjoint_max_norm cannot be negative.")
        if not 0.0 <= cfg.action_adjoint_clip_quantile < 1.0:
            raise ValueError("action_adjoint_clip_quantile must be in [0, 1).")
        if cfg.save_frequency_updates < 0:
            raise ValueError("save_frequency_updates cannot be negative.")
        if cfg.eval_frequency_steps < 0:
            raise ValueError("eval_frequency_steps cannot be negative.")
        if cfg.best_eval_mode not in {"min", "max"}:
            raise ValueError("best_eval_mode must be 'min' or 'max'.")
        if cfg.random_initial_episode_progress and (
            normalize_rollout_mode(cfg.rollout_mode) != "segmented"
            or self._fixed_horizon
        ):
            raise ValueError(
                "random_initial_episode_progress requires segmented rollout mode "
                "on an episodic environment."
            )
        if algorithm.policy is not policy:
            raise ValueError("Trainer and APG must reference the same policy instance.")
        if torch.device(env.device) != algorithm.device:
            raise ValueError("Environment and APG must use the same device.")

        self.cfg = cfg
        self.bptt_strategy = strategy
        self.update_horizon = update_horizon
        self.env = env
        self.policy = policy
        self.algorithm = algorithm
        self.writer = writer
        self.eval_env = eval_env
        if observation_normalizer is None and cfg.normalize_observations:
            from .runtime import _observation_space_dim

            observation_dim = _observation_space_dim(
                env.single_observation_space, getattr(policy, "actor_obs_groups", None)
            )
            normalize_mask = getattr(env, "observation_normalize_mask", None)
            observation_normalizer = RunningObservationNormalizer(
                observation_dim,
                algorithm.device,
                normalize_mask=normalize_mask,
            )
        self.observation_normalizer = observation_normalizer
        self.collector = DifferentiableCollector(
            env=env,
            policy=policy,
            device=algorithm.device,
            observation_normalizer=observation_normalizer,
            clip_actions_to_space=cfg.clip_actions_to_space,
            action_adjoint_max_norm=cfg.action_adjoint_max_norm,
            action_adjoint_clip_quantile=cfg.action_adjoint_clip_quantile,
        )
        self.global_step = 0
        self.num_updates = 0
        self.num_skipped_updates = 0
        self.train_history: list[dict[str, float]] = []
        self.eval_history: list[dict[str, float]] = []
        self.last_eval_metrics: dict[str, float] = {}
        self.latest_checkpoint_path: str | None = None
        self.best_checkpoint_path: str | None = None
        self.best_eval_value: float | None = None
        self.start_time = time.time()
        self._start_step = 0
        self.ret_window: deque[float] = deque(maxlen=100)
        self.len_window: deque[float] = deque(maxlen=100)
        self._episode_return = torch.zeros(
            env.num_envs, dtype=torch.float32, device=algorithm.device
        )
        self._episode_length = torch.zeros(
            env.num_envs, dtype=torch.long, device=algorithm.device
        )
        self._next_eval_step = (
            cfg.eval_frequency_steps if cfg.eval_frequency_steps > 0 else None
        )
        self._rollout_index = 0
        if adversarial_dr_controller is not None:
            self.adversarial_dr: GradAdvDRController | None = adversarial_dr_controller
        elif cfg.adversarial_dr is not None and cfg.adversarial_dr.enabled:
            self.adversarial_dr = GradAdvDRController(cfg.adversarial_dr, env)
        else:
            self.adversarial_dr = None

    def train(
        self,
        total_timesteps: int | None = None,
        *,
        total_updates: int | None = None,
    ) -> dict[str, Any]:
        """Train to a vector-transition or attempted-update budget.

        ``total_updates`` is the stable budget for scheduled variable-horizon
        training. Exactly one budget may be supplied.

        Args:
            total_timesteps: Optional absolute vector-transition budget.
            total_updates: Optional absolute attempt budget, including skipped updates.

        Returns:
            Current training counters, metrics, histories, and checkpoint paths.

        Raises:
            ValueError: If neither/both budgets are supplied or one is negative.
        """
        if total_timesteps is None and total_updates is None:
            raise ValueError("Provide total_timesteps or total_updates.")
        if total_timesteps is not None and total_updates is not None:
            raise ValueError("Provide only one training budget.")
        if total_timesteps is not None and total_timesteps < 0:
            raise ValueError("total_timesteps cannot be negative.")
        if total_updates is not None and total_updates < 0:
            raise ValueError("total_updates cannot be negative.")

        scheduled = self.bptt_strategy.is_scheduled_variable_horizon(self.env)
        if total_updates is not None:
            estimated_updates = total_updates
            remaining_updates = max(0, total_updates - self.num_updates)
        elif scheduled:
            if self.global_step < total_timesteps and scheduler_needs_horizon(
                self.algorithm._lr_scheduler_cfg
            ):
                raise ValueError(
                    "Variable-horizon APG requires total_updates or an explicit scheduler horizon."
                )
            # Environment-provided horizons are known only when collecting.
            # Check the explicit LR horizon before each actual update.
            estimated_updates = remaining_updates = int(
                self.global_step < total_timesteps
            )
        else:
            assert total_timesteps is not None
            steps_per_update = self.bptt_strategy.steps_per_update(
                self.cfg,
                self.env,
                self.update_horizon,
            )
            if steps_per_update is None or steps_per_update <= 0:
                raise ValueError(
                    "Fixed-budget training requires a positive steps_per_update."
                )
            estimated_updates = math.ceil(total_timesteps / steps_per_update)
            remaining_updates = math.ceil(
                max(0, total_timesteps - self.global_step) / steps_per_update
            )
        self.algorithm._prepare_schedule(estimated_updates, remaining_updates)
        self.start_time = time.time()
        self._start_step = self.global_step

        self.policy.train()
        while (
            self.num_updates < total_updates
            if total_updates is not None
            else self.global_step < total_timesteps
        ):
            update_steps = self.update_horizon
            if total_timesteps is not None:
                remaining_vector_steps = math.ceil(
                    (total_timesteps - self.global_step) / self.env.num_envs
                )
                update_steps = min(self.update_horizon, remaining_vector_steps)
            self.update_once(num_steps=update_steps)

            saved_best = False
            if (
                self._next_eval_step is not None
                and self.eval_env is not None
                and self.global_step >= self._next_eval_step
            ):
                previous_best = self.best_checkpoint_path
                self._evaluate()
                saved_best = self.best_checkpoint_path != previous_best
                while self._next_eval_step <= self.global_step:
                    self._next_eval_step += self.cfg.eval_frequency_steps

            if (
                not saved_best
                and self.cfg.save_frequency_updates > 0
                and self.num_updates % self.cfg.save_frequency_updates == 0
            ):
                self.save_checkpoint()
            if getattr(self, "_checkpoint_stop_requested", False):
                break

        return self.get_summary()

    def update_once(self, *, num_steps: int | None = None) -> dict[str, float]:
        """Collect and optimize one update, recording counters and training metrics.

        A model-learning workflow can call this method between real-data
        collection and supervised fitting. Evaluation and scheduled checkpoints
        are managed by :meth:`train` or by the surrounding workflow.

        Args:
            num_steps: Vector steps for segmented mode; defaults to update_horizon.
                Complete mode obtains its horizon from the rollout schedule.

        Returns:
            Actor and critic optimization metrics for this update.
        """
        self.algorithm._check_schedule_horizon(1)
        self.policy.train()
        if (
            self.cfg.random_initial_episode_progress
            and self.collector._observation is None
        ):
            seed = self.cfg.rollout_seed if self._rollout_index == 0 else None
            self.collector.reset(seed=seed)
            self._randomize_episode_progress()
        if self.adversarial_dr is not None:
            self.adversarial_dr.before_update(self.num_updates)
        try:
            collected_steps, metrics = self.bptt_strategy.run_update(
                self, update_steps=num_steps
            )
        except BaseException as exc:
            if self.adversarial_dr is not None:
                try:
                    self.adversarial_dr.cancel_update()
                except Exception as cleanup_error:
                    exc.add_note(f"Grad-AdvDR cleanup also failed: {cleanup_error!r}")
            raise
        if self.adversarial_dr is not None:
            adv_metrics = self.adversarial_dr.after_update(self.num_updates, metrics)
            metrics = {**metrics, **adv_metrics}
        self.global_step += collected_steps * self.env.num_envs
        self.num_updates += 1
        self.num_skipped_updates += int(bool(metrics.get("skipped_update", 0.0)))
        elapsed = max(time.time() - self.start_time, 1e-6)
        entry = {
            "global_step": float(self.global_step),
            "num_updates": float(self.num_updates),
            "num_skipped_updates": float(self.num_skipped_updates),
            "num_successful_updates": float(
                self.num_updates - self.num_skipped_updates
            ),
            "charts/SPS": float((self.global_step - self._start_step) / elapsed),
            "charts/episode_reward_avg_100": (
                float(sum(self.ret_window) / len(self.ret_window))
                if self.ret_window
                else float("nan")
            ),
            "charts/episode_length_avg_100": (
                float(sum(self.len_window) / len(self.len_window))
                if self.len_window
                else float("nan")
            ),
            **{f"train/{key}": value for key, value in metrics.items()},
        }
        self.train_history.append(entry)
        self._log(entry)
        return metrics

    def _randomize_episode_progress(self) -> None:
        """Start every training environment at a random point of its time limit."""
        from embodichain.learning.rl.utils.trainer import _resolve_env_attr

        elapsed = _resolve_env_attr(self.env, "elapsed_steps")
        limit = _resolve_env_attr(self.env, "max_episode_steps")
        if not torch.is_tensor(elapsed) or limit is None or int(limit) <= 0:
            raise RuntimeError(
                "random_initial_episode_progress needs an environment with a "
                "per-environment elapsed_steps tensor and a positive "
                "max_episode_steps."
            )
        elapsed.copy_(
            torch.randint(
                0,
                int(limit),
                elapsed.shape,
                device=elapsed.device,
                dtype=elapsed.dtype,
            )
        )
        self._episode_return.zero_()
        self._episode_length.zero_()

    def _update_observation_normalizer(
        self,
        rollout: DifferentiableRollout,
    ) -> None:
        if self.observation_normalizer is None:
            return
        observations = rollout.observations
        alive_observations = observations[rollout.alive_mask]
        self.observation_normalizer.update(alive_observations.detach())

    def state_dict(self) -> dict[str, Any]:
        """Capture learning and episode state at a completed update boundary.

        Returns:
            A PyTorch-style mapping to serialize before the next update. The
            caller owns environment state, RNG streams and run metadata.
        """
        state = dict(
            policy=self.policy.state_dict(),
            algorithm=self.algorithm.state_dict(),
            global_step=self.global_step,
            num_updates=self.num_updates,
            num_skipped_updates=self.num_skipped_updates,
            rollout_index=self._rollout_index,
            bptt_state=self.bptt_strategy.state_dict(),
            episode_return=self._episode_return,
            episode_length=self._episode_length,
            returns=list(self.ret_window),
            lengths=list(self.len_window),
        )
        if self.observation_normalizer is not None:
            state["observation_normalizer"] = self.observation_normalizer.state_dict()
        if self.adversarial_dr is not None:
            state["adversarial_dr"] = self.adversarial_dr.state_dict()
        return state

    def validate_state_dict(
        self, state: Mapping[str, Any], *, resume_scheduler: str = "restore"
    ) -> None:
        """Validate a complete update boundary without changing the trainer.

        Args:
            state: Candidate state from :meth:`state_dict`.
            resume_scheduler: Whether to restore or restart the learning-rate curve.
        """
        required = {
            "policy",
            "algorithm",
            "global_step",
            "num_updates",
            "num_skipped_updates",
            "rollout_index",
            "bptt_state",
            "episode_return",
            "episode_length",
            "returns",
            "lengths",
        }
        if self.observation_normalizer is not None:
            required.add("observation_normalizer")
        if self.adversarial_dr is not None:
            required.add("adversarial_dr")
        if not isinstance(state, Mapping) or state.keys() != required:
            raise ValueError("Incompatible differentiable trainer state fields")
        for name in (
            "global_step",
            "num_updates",
            "num_skipped_updates",
            "rollout_index",
        ):
            if type(state[name]) is not int or state[name] < 0:
                raise ValueError(f"Invalid checkpoint {name}.")
        if state["num_skipped_updates"] > state["num_updates"]:
            raise ValueError("Invalid checkpoint num_skipped_updates.")
        for key, value in (
            ("episode_return", self._episode_return),
            ("episode_length", self._episode_length),
        ):
            saved = state[key]
            if (
                not isinstance(saved, torch.Tensor)
                or saved.shape != value.shape
                or saved.dtype != value.dtype
            ):
                raise ValueError(f"Incompatible checkpoint {key} shape or dtype.")
        if (
            len(state["returns"]) != len(state["lengths"])
            or len(state["returns"]) > self.ret_window.maxlen
            or any(
                type(value) not in (float, int)
                for key in ("returns", "lengths")
                for value in state[key]
            )
        ):
            raise ValueError("Incompatible episode statistics")
        policy = self.policy.state_dict()
        _validate_state_layout(policy, state["policy"], "policy")
        self.bptt_strategy.validate_state_dict(state["bptt_state"], self.cfg)
        _validate_observation_normalizer(
            self.observation_normalizer, state.get("observation_normalizer")
        )
        if self.adversarial_dr is not None:
            self.adversarial_dr._decode_state(state["adversarial_dr"])
        self.algorithm.validate_state_dict(
            state["algorithm"], resume_scheduler=resume_scheduler
        )

    def load_state_dict(
        self, state: Mapping[str, Any], *, resume_scheduler: str = "restore"
    ) -> None:
        """Restore a compatible in-memory state, including episode statistics.

        Args:
            state: Component state from :meth:`state_dict`.
            resume_scheduler: Whether to restore or restart the learning-rate curve.
        """
        self.validate_state_dict(state, resume_scheduler=resume_scheduler)
        self.policy.load_state_dict(state["policy"])
        self.algorithm._load_state_dict(
            state["algorithm"], resume_scheduler=resume_scheduler
        )
        if self.observation_normalizer is not None:
            self.observation_normalizer.load_state_dict(state["observation_normalizer"])
        if self.adversarial_dr is not None:
            self.adversarial_dr.load_state_dict(state["adversarial_dr"])
        self.global_step = state["global_step"]
        self.num_updates = state["num_updates"]
        self.num_skipped_updates = state["num_skipped_updates"]
        self._rollout_index = state["rollout_index"]
        self.bptt_strategy.load_state_dict(state["bptt_state"], self.cfg)
        self._episode_return.copy_(state["episode_return"])
        self._episode_length.copy_(state["episode_length"])
        for window, key in ((self.ret_window, "returns"), (self.len_window, "lengths")):
            window.clear()
            window.extend(state[key])
        self.collector._observation = None
        self._last_saved_update = None
        frequency = self.cfg.eval_frequency_steps
        self._next_eval_step = (
            (self.global_step // frequency + 1) * frequency if frequency > 0 else None
        )
        self.start_time = time.time()
        self._start_step = self.global_step

    def _standalone_state(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Adapt the flat RL file format, starting the environment with fresh episodes."""
        return {
            "policy": payload["policy"],
            "algorithm": {
                key: payload[key]
                for key in self.algorithm.state_dict()
                if key in payload
            },
            "global_step": payload["global_step"],
            "num_updates": payload["num_updates"],
            "num_skipped_updates": payload.get("num_skipped_updates", 0),
            "rollout_index": payload["rollout_index"],
            "bptt_state": payload.get("bptt_state", {}),
            "episode_return": torch.zeros_like(self._episode_return),
            "episode_length": torch.zeros_like(self._episode_length),
            "returns": [],
            "lengths": [],
            **{
                key: payload[key]
                for key in ("adversarial_dr", "observation_normalizer")
                if key in payload
            },
        }

    def save_checkpoint(self, path: str | Path | None = None) -> str:
        """Atomically save learning state and update the run index.

        Args:
            path: Destination, or the current step's default checkpoint path.

        Returns:
            Saved checkpoint path.
        """
        if path is None:
            path = (
                Path(self.cfg.checkpoint_dir)
                / f"{self.cfg.experiment_name}_step_{self.global_step}.pt"
            )
        return _save(self, path, {})

    def load_checkpoint(
        self, path: str | Path, *, resume_scheduler: str = "restore"
    ) -> None:
        """Validate and restore learning state, starting with a fresh rollout.

        Args:
            path: Checkpoint file using the current schema.
            resume_scheduler: Restore the saved LR curve or restart the
                configured curve while preserving optimizer momentum.
        """
        _load(self, path, resume_scheduler)

    def get_summary(self) -> dict[str, Any]:
        """Return the current in-memory training summary."""
        elapsed = max(1e-6, time.time() - self.start_time)
        return {
            "global_step": self.global_step,
            "num_updates": self.num_updates,
            "num_skipped_updates": self.num_skipped_updates,
            "num_successful_updates": self.num_updates - self.num_skipped_updates,
            "elapsed_time_sec": float(elapsed),
            "training_fps": float((self.global_step - self._start_step) / elapsed),
            "last_train_metrics": (
                dict(self.train_history[-1]) if self.train_history else {}
            ),
            "last_eval_metrics": dict(self.last_eval_metrics),
            "train_history": list(self.train_history),
            "eval_history": list(self.eval_history),
            "latest_checkpoint_path": self.latest_checkpoint_path,
            "best_checkpoint_path": self.best_checkpoint_path,
        }

    def _collect_rollout(
        self,
        num_steps: int,
        *,
        stop_condition: Callable[[DifferentiableTransition], bool] | None = None,
    ) -> DifferentiableRollout:
        """Collect with bounded episode snapshots and preserve custom callbacks."""
        if self._fixed_horizon:
            # Model horizons have validity masks but never emit episode ends.
            with self.algorithm.rollout_context():
                return self.collector.collect(
                    num_steps,
                    deterministic=self.cfg.deterministic_actions,
                    stop_condition=stop_condition,
                )
        callback = self._on_step
        if (
            not self._episode_return.is_cuda
            or getattr(callback, "__func__", None) is not DifferentiableTrainer._on_step
        ):
            with self.algorithm.rollout_context():
                return self.collector.collect(
                    num_steps,
                    deterministic=self.cfg.deterministic_actions,
                    on_step_callback=callback,
                    stop_condition=stop_condition,
                )

        # At most 100 controls are retained, even for a scheduled full trajectory.
        # FP32 returns, int64 lengths and bool masks cost 13 * capacity * N bytes.
        capacity = min(num_steps, 100)
        returns = self._episode_return.new_empty((capacity, self.env.num_envs))
        lengths = self._episode_length.new_empty((capacity, self.env.num_envs))
        dones = torch.empty_like(lengths, dtype=torch.bool)
        count = 0

        def flush() -> None:
            nonlocal count
            if count == 0:
                return
            completed = dones[:count].reshape(-1).nonzero().flatten()
            completed = completed[-self.ret_window.maxlen :]
            # Convert lengths to the same Python-float precision as _on_step,
            # without first rounding them through FP32 when packing both fields.
            records = (
                torch.stack(
                    (
                        returns[:count].reshape(-1)[completed].to(torch.float64),
                        lengths[:count].reshape(-1)[completed].to(torch.float64),
                    ),
                    dim=-1,
                )
                .cpu()
                .tolist()
            )
            count = 0
            self.ret_window.extend(record[0] for record in records)
            self.len_window.extend(record[1] for record in records)

        def on_step(transition: Any) -> None:
            nonlocal count
            done = transition.done.detach()
            self._episode_return += transition.reward.detach()
            self._episode_length += 1
            returns[count].copy_(self._episode_return)
            lengths[count].copy_(self._episode_length)
            dones[count].copy_(done)
            self._episode_return.masked_fill_(done, 0.0)
            self._episode_length.masked_fill_(done, 0)
            count += 1
            if count == capacity:
                flush()

        try:
            with self.algorithm.rollout_context():
                rollout = self.collector.collect(
                    num_steps,
                    deterministic=self.cfg.deterministic_actions,
                    on_step_callback=on_step,
                    stop_condition=stop_condition,
                )
        except BaseException as error:
            # Completed controls were observable before a later collection error.
            try:
                flush()
            except Exception as cleanup_error:
                error.add_note(f"Episode statistics also failed: {cleanup_error!r}")
            raise
        flush()
        return rollout

    def _on_step(self, transition: Any) -> None:
        reward = transition.reward.detach()
        done = transition.done.detach()
        self._episode_return += reward
        self._episode_length += 1
        done_indices = torch.nonzero(done, as_tuple=False).squeeze(-1)
        if done_indices.numel() == 0:
            return
        self.ret_window.extend(
            float(value) for value in self._episode_return[done_indices].cpu().tolist()
        )
        self.len_window.extend(
            float(value) for value in self._episode_length[done_indices].cpu().tolist()
        )
        self._episode_return[done_indices] = 0.0
        self._episode_length[done_indices] = 0

    def _evaluate(self) -> dict[str, float]:
        if self.eval_env is None:
            return {}
        with _preserve_random_state():
            metrics = evaluate_episodes(
                policy=self.policy,
                env=self.eval_env,
                num_episodes=self.cfg.num_eval_episodes,
                device=self.algorithm.device,
                seed=self.cfg.eval_seed,
                observation_transform=(
                    self.observation_normalizer.normalize
                    if self.observation_normalizer is not None
                    else None
                ),
                clip_actions_to_space=self.cfg.clip_actions_to_space,
            )
        entry = {"global_step": float(self.global_step), **metrics}
        self.eval_history.append(entry)
        self.last_eval_metrics = entry
        _write_scalars(
            {key: value for key, value in metrics.items() if math.isfinite(value)},
            step=self.global_step,
            writer=self.writer,
            use_wandb=self.cfg.use_wandb,
        )
        candidate = metrics.get(self.cfg.best_eval_metric)
        if _evaluation_improved(
            candidate, self.best_eval_value, self.cfg.best_eval_mode
        ):
            self.best_eval_value = candidate
            path = (
                Path(self.cfg.checkpoint_dir)
                / f"{self.cfg.experiment_name}_best_step_{self.global_step}.pt"
            )
            previous_best = self.best_checkpoint_path
            self.best_checkpoint_path = str(path)
            try:
                self.save_checkpoint(path)
            except Exception:
                self.best_checkpoint_path = previous_best
                raise
        return metrics

    def _log(self, entry: dict[str, float]) -> None:
        """Write the update's existing scalar snapshot to enabled sinks."""
        values = {
            key: value for key, value in entry.items() if key.startswith("train/")
        }
        values["charts/SPS"] = entry["charts/SPS"]
        values["train/num_skipped_updates"] = entry["num_skipped_updates"]
        values["train/num_successful_updates"] = entry["num_successful_updates"]
        if self.ret_window:
            for key in (
                "charts/episode_reward_avg_100",
                "charts/episode_length_avg_100",
            ):
                values[key] = entry[key]
        _write_scalars(
            values,
            step=self.global_step,
            writer=self.writer,
            use_wandb=self.cfg.use_wandb,
        )
