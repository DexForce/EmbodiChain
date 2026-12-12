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

"""Fine-tune an ANYmal-C checkpoint through its live-contact rollouts."""

from __future__ import annotations

from collections.abc import Iterable
from itertools import islice
import math
from pathlib import Path
from typing import TYPE_CHECKING

import newton
import torch
import warp as wp
import yaml
from dexsim.engine.newton_physics.backend_registry import get_newton_backend
from newton_neural import Frames
from newton_neural.contacts import ContactInputSet
from newton_neural.data import TrajectoryBatch, TrajectoryDataset, TrajectoryWindows
from newton_neural.models import FlashNeRD, NeRDBase
from newton_neural.predictions import PredictionStateIncrement
from newton_neural.solvers import same_duration
from newton_neural.systems import SystemArticulation
from newton_neural.training import LossOneStep, create_optimizer

from embodichain.extensions.solvers.physics.newton_neural import _physics_fingerprint
from embodichain.lab.gym.utils.registration import (
    discover_task_packages,
    execute_init_hooks,
)
from embodichain.lab.sim import SimulationManager
from embodichain.learning.rl.runtime import build_gym_policy_runtime
from embodichain.utils.device_utils import current_warp_stream
from embodichain.utils.math import quat_apply, quat_apply_inverse

from ._artifacts import runtime_info, split_worlds, write_report
from ._train import _episode_start_weights

if TYPE_CHECKING:
    from dexsim.engine.newton_physics.newton_backend import NewtonBackend

__all__ = []

_STATE = ("joint_q", "joint_qd")
_VALIDATION_STEPS = 32
_VALIDATION_START_FRACTION = 0.25
_YAW_PERTURBATION_RAD_S = 0.08


class _LiveContacts:
    def __init__(self, model: newton.Model, nerd: NeRDBase) -> None:
        self.model = model
        self.binding = nerd.system.bind(model)
        if nerd.metadata["embodichain_physics_sha256"] != _physics_fingerprint(
            model, self.binding
        ):
            raise ValueError("The reference scene differs from the checkpoint physics")
        self.state = model.state()
        self.pipeline = newton.CollisionPipeline(
            model, broad_phase="explicit", reduce_contacts=False
        )
        self.contacts = self.pipeline.contacts()
        self.sensor = nerd.contact_input.sensor(model, self.binding)
        self.stream = current_warp_stream(nerd.device)
        self.overflow = wp.to_torch(self.sensor.overflow)
        self.contact_count = wp.to_torch(self.contacts.rigid_contact_count)[:1]
        self.exceeded = torch.zeros((), dtype=torch.bool, device=nerd.device)

    @torch.no_grad()
    def __call__(self, predicted: Frames) -> Frames:
        with wp.ScopedStream(self.stream):
            self.binding.write_state(
                self.state, {name: value.detach() for name, value in predicted.items()}
            )
            newton.eval_fk(
                self.model, self.state.joint_q, self.state.joint_qd, self.state
            )
            self.pipeline.collide(self.state, self.contacts)
            fields = self.sensor.update(self.state, self.contacts)
        self.exceeded.logical_or_(
            self.overflow.any()
            | (self.contact_count >= self.contacts.rigid_contact_max).any()
        )
        # Contact buffers are reused by Warp, including during the next step.
        return {name: value.clone() for name, value in fields.items()}

    def check_capacity(self) -> None:
        if bool(self.exceeded):
            raise RuntimeError("ANYmal-C fine-tuning exceeded the contact capacity")


def _body_tracking_velocity(frames: Frames) -> torch.Tensor:
    orient = frames["joint_q"][..., 3:7]
    twist = frames["joint_qd"]
    linear = quat_apply_inverse(orient, twist[..., :3])
    angular = quat_apply_inverse(orient, twist[..., 3:6])
    return torch.cat((linear[..., :2], angular[..., 2:3]), dim=-1)


class _DexUniLabels:
    """Label visited states and their local yaw response with native DexUni."""

    def __init__(self, backend: NewtonBackend, contacts: _LiveContacts) -> None:
        self.backend = backend
        self.contacts = contacts
        self.body_up = torch.tensor([0.0, 0.0, 1.0], device=contacts.exceeded.device)
        # This offline scene steps from explicitly restored states on the Torch stream.
        backend.cfg.use_cuda_graph = False

    @torch.no_grad()
    def _reference_step(self, state: Frames, control: Frames, dt: float) -> Frames:
        backend = self.backend
        binding = self.contacts.binding
        with wp.ScopedStream(self.contacts.stream):
            native = backend.state_0
            binding.write_state(native, state)
            newton.eval_fk(backend.model, native.joint_q, native.joint_qd, native)
            backend.clear_solver_state(sync_joint_state=True)
            binding.write_control(backend.control, control)
            backend.step(dt=dt)
        return {
            name: value.clone()
            for name, value in binding.read_state(backend.state_0).items()
        }

    def __call__(
        self,
        model: NeRDBase,
        state: Frames,
        control: Frames,
        history: dict[str, torch.Tensor],
        dt: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q, qd = (state[name].detach() for name in _STATE)
        axis = quat_apply(q[:, 3:7], self.body_up.expand(q.shape[0], -1))
        yaw_errors = []
        state_errors = []
        for delta in (-_YAW_PERTURBATION_RAD_S, _YAW_PERTURBATION_RAD_S):
            perturbed_qd = qd.clone()
            perturbed_qd[:, 3:6] += axis * delta
            perturbed = {"joint_q": q, "joint_qd": perturbed_qd}
            reference = self._reference_step(perturbed, control, dt)
            following = model.step(
                perturbed | self.contacts(perturbed) | control,
                {name: value.detach().clone() for name, value in history.items()},
            )
            yaw_errors.append(
                _body_tracking_velocity(following)[:, 2]
                - _body_tracking_velocity(reference)[:, 2]
            )
            state_error = model.system.increment(reference, following)
            state_errors.append(
                state_error.abs().div(model.output_normalizer.std).mean()
            )
        gain_error = (yaw_errors[1] - yaw_errors[0]).abs().mean() / (
            2 * _YAW_PERTURBATION_RAD_S
        )
        rate_error = (yaw_errors[1] + yaw_errors[0]).abs().mean() / 2
        return gain_error, rate_error, (state_errors[0] + state_errors[1]) / 2


def _rollout_errors(
    model: NeRDBase,
    batch: TrajectoryBatch,
    contacts: _LiveContacts,
    *,
    context: int,
    steps: int,
    native_labels: _DexUniLabels | None = None,
    base_pose_weight: float = 0.0,
) -> torch.Tensor:
    size = batch.episode_start.numel()
    rows = torch.arange(size, device=model.device)
    start = torch.where(batch.episode_start, 0, context)
    times = start[:, None] + torch.arange(steps + 1, device=model.device)
    states = {name: batch.frames[name][rows[:, None], times] for name in _STATE}
    targets = batch.frames["joint_target_q"][rows[:, None], times[:, :-1]]
    current = {name: value[:, 0] for name, value in states.items()}
    history = model.history(size)
    with torch.no_grad():
        for frame in range(context):
            model.predict(
                {name: v[:, frame] for name, v in batch.frames.items()}, history
            )
        model.reset_history(history, batch.episode_start)

    predictions = {name: [] for name in _STATE}
    label_errors = ()
    for step in range(steps):
        control = {"joint_target_q": targets[:, step]}
        if native_labels is not None and step == steps // 2:
            label_errors = native_labels(
                model, current, control, history, batch.frame_dt
            )
        if torch.is_grad_enabled():
            history = {name: value.clone() for name, value in history.items()}
        current = model.step(current | contacts(current) | control, history)
        for name in _STATE:
            predictions[name].append(current[name])

    predicted = {name: torch.stack(seq, dim=1) for name, seq in predictions.items()}
    reference = {name: value[:, 1:] for name, value in states.items()}
    std = model.output_normalizer.std
    normalized_error = model.system.increment(reference, predicted).abs().div(std)
    state_error = normalized_error.mean()
    if base_pose_weight:
        # Base height and the two horizontal rotation components determine
        # when the base reaches the ground in the flat-locomotion benchmark.
        state_error = state_error + base_pose_weight * normalized_error[..., 2:5].mean()
    twist_error = _body_tracking_velocity(predicted) - _body_tracking_velocity(
        reference
    )
    planar_error = torch.linalg.vector_norm(twist_error[..., :2], dim=-1).mean()
    yaw_error = twist_error[..., 2].abs().mean()
    return torch.stack((state_error, planar_error, yaw_error) + label_errors)


@torch.no_grad()
def _expand_state_normalization(
    model: FlashNeRD, batches: Iterable[TrajectoryBatch]
) -> dict[str, list[float]]:
    """Cover PPO base motion while preserving the old map before input clipping."""
    normalizer = model.feature_normalizer
    samples = torch.cat(
        [
            normalizer.normalize(model.system.features(batch.frames))
            .abs()
            .flatten(0, 1)
            for batch in batches
        ],
        dim=0,
    )
    positions = model.system.joint_coord_count - 7
    velocities = model.system.joint_dof_count - 6
    groups = {
        "base_twist": slice(positions, positions + 6),
        "gravity": slice(positions + 6 + velocities, positions + 9 + velocities),
    }
    factors = torch.ones_like(normalizer.std)
    for columns in groups.values():
        # Target an interior point of the upstream 10-standard-deviation clip.
        factors[columns] = (samples[:, columns].quantile(0.995, dim=0) / 8).clamp_min(1)
    normalizer.std.mul_(factors)
    normalizer._squares64.mul_(factors.double().square())
    # The normalized features enter all three projections. Scaling those
    # columns cancels the changed std for inputs inside the previous range.
    network = model.network
    network.embed.weight.mul_(factors)
    network.direct.weight.mul_(factors)
    network.readout_hidden.weight[:, -factors.numel() :].mul_(factors)
    return {name: factors[columns].tolist() for name, columns in groups.items()}


def _preservation_loss(
    model: NeRDBase, reference: NeRDBase, batch: TrajectoryBatch, context: int
) -> torch.Tensor:
    current, _ = model.training_frames(batch.frames)
    with torch.no_grad():
        target = reference(current)
    error = (model(current) - target).abs().mean(dim=-1)
    valid = batch.episode_start[:, None] | (
        torch.arange(error.shape[1], device=error.device) >= context
    )
    return (error * valid).sum() / valid.sum()


def _fit(
    model: NeRDBase,
    dataset: TrajectoryDataset,
    backend: NewtonBackend,
    output: Path,
    *,
    checkpoint: Path,
    recording: Path,
    seed: int,
    updates: int,
    batch_size: int,
    steps: int,
    validation_steps: int | None,
    learning_rate: float,
    episode_start_fraction: float,
    yaw_loss_weight: float,
    yaw_response_weight: float,
    yaw_label_weight: float,
    state_label_weight: float,
    ppo_recording: Path | None,
    ppo_steps: int,
    ppo_fraction: float,
    one_step_updates: int,
    expand_state_normalization: bool,
    preserve_checkpoint: Path | None,
    preserve_weight: float,
    ppo_base_pose_weight: float,
    joint_updates: bool,
) -> None:
    train_end, test_start = split_worlds(dataset.world_count)
    if model.metadata.get("test_world_start") != test_start:
        raise ValueError("The recording and checkpoint must use the same world split")
    contacts = _LiveContacts(backend.model, model)
    native_labels = (
        _DexUniLabels(backend, contacts)
        if yaw_response_weight or yaw_label_weight or state_label_weight
        else None
    )
    context = model.receptive_field - 1
    preservation_model = None
    if preserve_checkpoint is not None:
        preservation_model = NeRDBase.load(
            preserve_checkpoint, device=model.device
        ).eval()
        if (
            preservation_model.signals != model.signals
            or preservation_model.metadata.get("embodichain_physics_sha256")
            != model.metadata.get("embodichain_physics_sha256")
            or not torch.equal(
                preservation_model.output_normalizer.std, model.output_normalizer.std
            )
            or not torch.equal(
                preservation_model.output_normalizer.mean, model.output_normalizer.mean
            )
        ):
            raise ValueError(
                "The preservation checkpoint must share physics and output units"
            )
    training = TrajectoryWindows(
        dataset, context + steps, worlds=slice(train_end), device=model.device
    )
    if validation_steps is None:
        validation_steps = max(2 * steps, _VALIDATION_STEPS)
    if native_labels is not None:
        validation_steps = max(validation_steps, 64)
    validation = TrajectoryWindows(
        dataset,
        context + validation_steps,
        worlds=slice(train_end, test_start),
        device=model.device,
    )
    random = torch.Generator(device=model.device).manual_seed(seed)
    holdout = list(
        islice(
            validation.loader(
                batch_size,
                weights=_episode_start_weights(validation, _VALIDATION_START_FRACTION),
                generator=torch.Generator(device=model.device).manual_seed(seed + 1),
            ),
            4,
        )
    )
    ppo_batches = None
    ppo_holdout = []
    ppo_validation_steps = max(2 * ppo_steps, 16)
    if ppo_recording is not None:
        ppo_data = TrajectoryDataset(ppo_recording / "data")
        if (
            not ppo_data.generation["complete"]
            or ppo_data.generation.get("embodichain_physics_sha256")
            != dataset.generation.get("embodichain_physics_sha256")
            or not same_duration(ppo_data.frame_dt, dataset.frame_dt)
            or ppo_data.signals != dataset.signals
        ):
            raise ValueError(
                "PPO dynamics must match the original signal and physics contract"
            )
        ppo_train_end, ppo_test_start = split_worlds(ppo_data.world_count)
        ppo_training = TrajectoryWindows(
            ppo_data,
            context + ppo_steps,
            worlds=slice(ppo_train_end),
            device=model.device,
        )
        ppo_validation = TrajectoryWindows(
            ppo_data,
            context + ppo_validation_steps,
            worlds=slice(ppo_train_end, ppo_test_start),
            device=model.device,
        )
        ppo_batches = ppo_training.loader(
            batch_size,
            epochs=None,
            weights=_episode_start_weights(ppo_training, episode_start_fraction),
            generator=torch.Generator(device=model.device).manual_seed(seed + 2),
        )
        ppo_holdout = list(
            islice(
                ppo_validation.loader(
                    batch_size,
                    weights=_episode_start_weights(
                        ppo_validation, _VALIDATION_START_FRACTION
                    ),
                    generator=torch.Generator(device=model.device).manual_seed(
                        seed + 3
                    ),
                ),
                4,
            )
        )
        if expand_state_normalization:
            expansion = _expand_state_normalization(
                model,
                islice(
                    ppo_training.loader(
                        batch_size,
                        generator=torch.Generator(device=model.device).manual_seed(
                            seed + 4
                        ),
                    ),
                    64,
                ),
            )
    # The increment uses 6 floating pose components and the actuated positions
    # before the free-base linear and angular velocity increments.
    velocity_start = 6 + (model.system.joint_coord_count - 7)
    std = model.output_normalizer.std
    yaw_scale = std[velocity_start + 5].reciprocal()
    weights = (
        std.new_ones(()),
        std[velocity_start : velocity_start + 2].mean().reciprocal(),
        yaw_loss_weight * yaw_scale,
    )
    if native_labels is not None:
        weights += (
            std.new_tensor(yaw_response_weight),
            yaw_label_weight * yaw_scale,
            std.new_tensor(state_label_weight),
        )
    metric_weights = torch.stack(weights)
    anchor = LossOneStep(noise=0.05)
    optimizer = create_optimizer(model, "adamw", lr=learning_rate)
    report = {
        "recording": str(recording),
        "initial_checkpoint": str(checkpoint),
        "seed": seed,
        "batch_size": batch_size,
        "rollout_steps": steps,
        "validation_steps": validation_steps,
        "validation_windows": batch_size * len(holdout),
        "learning_rate": learning_rate,
        "yaw_loss_weight": yaw_loss_weight,
        "yaw_response_weight": yaw_response_weight,
        "yaw_label_weight": yaw_label_weight,
        "state_label_weight": state_label_weight,
        "one_step_updates": one_step_updates,
        "preserve_checkpoint": (
            str(preserve_checkpoint) if preserve_checkpoint else None
        ),
        "preserve_weight": preserve_weight,
        "episode_start_fraction": episode_start_fraction,
        "validation_episode_start_fraction": _VALIDATION_START_FRACTION,
        "train_worlds": [0, train_end],
        "validation_worlds": [train_end, test_start],
        "test_world_start": test_start,
        "metric_weights": metric_weights.tolist(),
        "runtime": runtime_info(model.device),
        "history": [],
    }
    if native_labels is not None:
        report["yaw_perturbation_rad_s"] = _YAW_PERTURBATION_RAD_S
    if ppo_recording is not None:
        report["ppo_supervision"] = {
            "recording": str(ppo_recording),
            "rollout_steps": ppo_steps,
            "validation_steps": ppo_validation_steps,
            "validation_windows": batch_size * len(ppo_holdout),
            "update_fraction": ppo_fraction,
            "base_pose_weight": ppo_base_pose_weight,
            "joint_updates": joint_updates,
            "train_worlds": [0, ppo_train_end],
            "validation_worlds": [ppo_train_end, ppo_test_start],
            "test_world_start": ppo_test_start,
        }
        if expand_state_normalization:
            report["ppo_supervision"]["state_normalizer_expansion"] = expansion
    best = math.inf
    best_ppo = math.inf
    training_loss = None
    initial_losses = None

    def validate(update: int) -> None:
        nonlocal best, best_ppo, initial_losses
        model.eval()
        with torch.no_grad():
            errors = torch.stack(
                [
                    _rollout_errors(
                        model,
                        batch,
                        contacts,
                        context=context,
                        steps=validation_steps,
                        native_labels=native_labels,
                    )
                    for batch in holdout
                ]
            ).mean(dim=0)
            rollout_loss = float(errors[:3].dot(metric_weights[:3]))
            score = float(errors.dot(metric_weights))
            ppo_error = None
            if ppo_holdout:
                ppo_error = torch.stack(
                    [
                        _rollout_errors(
                            model,
                            batch,
                            contacts,
                            context=context,
                            steps=ppo_validation_steps,
                        )
                        for batch in ppo_holdout
                    ]
                ).mean(dim=0)
                ppo_loss = float(ppo_error.dot(metric_weights[:3]))
                if initial_losses is None:
                    initial_losses = (max(score, 1e-8), max(ppo_loss, 1e-8))
                score = score / initial_losses[0] + ppo_loss / initial_losses[1]
        contacts.check_capacity()
        state, planar, yaw, *response = errors.tolist()
        if not math.isfinite(score) or (
            training_loss is not None and not math.isfinite(training_loss)
        ):
            raise RuntimeError(f"ANYmal-C fine-tuning diverged at update {update}")
        row = {
            "update": update,
            "training_loss": training_loss,
            "validation_loss": score,
            "validation_rollout_loss": rollout_loss,
            "normalized_state_mae": state,
            "planar_velocity_mae_m_s": planar,
            "yaw_rate_mae_rad_s": yaw,
        }
        if response:
            row["yaw_response_mae"] = response[0]
            row["yaw_label_mae_rad_s"] = response[1]
            row["normalized_state_label_mae"] = response[2]
        if ppo_error is not None:
            ppo_state, ppo_planar, ppo_yaw = ppo_error.tolist()
            row["ppo_validation"] = {
                "rollout_loss": ppo_loss,
                "normalized_state_mae": ppo_state,
                "planar_velocity_mae_m_s": ppo_planar,
                "yaw_rate_mae_rad_s": ppo_yaw,
            }
            if ppo_loss < best_ppo:
                pending = output / "ppo-model.pending.pt"
                model.save(pending)
                pending.replace(output / "ppo-model.pt")
                report["selected_ppo_update"] = update
                best_ppo = ppo_loss
        report["history"].append(row)
        if score < best:
            pending = output / "model.pending.pt"
            model.save(pending)
            pending.replace(output / "model.pt")
            report["selected_update"] = update
            best = score
        write_report(output / "finetune.json", report)
        ppo_log = f" ppo_state={ppo_state:.5f}" if ppo_error is not None else ""
        print(
            f"update={update} validation={score:.5f} planar={planar:.5f}m/s "
            f"yaw={yaw:.5f}rad/s{ppo_log} best_update={report['selected_update']}",
            flush=True,
        )
        model.train()

    validate(0)
    batches = training.loader(
        batch_size,
        epochs=None,
        weights=_episode_start_weights(training, episode_start_fraction),
        generator=random,
    )

    def objective(batch: TrajectoryBatch, use_ppo: bool, update: int) -> torch.Tensor:
        loss = anchor(model, batch)
        if update > one_step_updates:
            error = _rollout_errors(
                model,
                batch,
                contacts,
                context=context,
                steps=ppo_steps if use_ppo else steps,
                native_labels=None if use_ppo else native_labels,
                base_pose_weight=ppo_base_pose_weight if use_ppo else 0,
            )
            loss = loss + error.dot(metric_weights[:3] if use_ppo else metric_weights)
        return loss

    for update in range(1, updates + 1):
        optimizer.zero_grad(set_to_none=True)
        if joint_updates:
            nominal = next(batches)
            loss = (1 - ppo_fraction) * objective(nominal, False, update)
            loss = loss + ppo_fraction * objective(next(ppo_batches), True, update)
        else:
            use_ppo = ppo_batches is not None and int(update * ppo_fraction) > int(
                (update - 1) * ppo_fraction
            )
            batch = next(ppo_batches) if use_ppo else next(batches)
            loss = objective(batch, use_ppo, update)
            if preservation_model is not None:
                nominal = next(batches) if use_ppo else batch
        if preservation_model is not None:
            loss = loss + preserve_weight * _preservation_loss(
                model, preservation_model, nominal, context
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        if update % 100 == 0 or update == updates:
            training_loss = float(loss.detach())
            validate(update)


def finetune_anymal(
    output: Path,
    *,
    recording: Path,
    checkpoint: Path,
    device: str,
    seed: int,
    updates: int,
    batch_size: int,
    steps: int,
    validation_steps: int | None,
    learning_rate: float,
    episode_start_fraction: float,
    yaw_loss_weight: float,
    yaw_response_weight: float,
    yaw_label_weight: float,
    state_label_weight: float,
    ppo_recording: Path | None = None,
    ppo_steps: int = 12,
    ppo_fraction: float = 0.5,
    one_step_updates: int = 0,
    expand_state_normalization: bool = False,
    preserve_checkpoint: Path | None = None,
    preserve_weight: float = 1.0,
    ppo_base_pose_weight: float = 0.0,
    joint_updates: bool = False,
) -> None:
    """Fit short live-contact rollouts on the training-world split."""
    if (output / "model.pt").resolve() == checkpoint:
        raise ValueError("Fine-tuning needs a separate output directory")
    if min(updates, batch_size, steps) < 1 or not 0 < learning_rate < math.inf:
        raise ValueError(
            "Steps, updates, batch size and learning rate must be positive"
        )
    if validation_steps is not None and validation_steps < steps:
        raise ValueError("The validation horizon must cover the training horizon")
    if not 0 < episode_start_fraction < 1:
        raise ValueError("Fine-tuning episode_start_fraction must be in (0, 1)")
    if not 0 < yaw_loss_weight < math.inf:
        raise ValueError("Fine-tuning yaw_loss_weight must be finite and positive")
    if not 0 <= yaw_response_weight < math.inf:
        raise ValueError(
            "Fine-tuning yaw_response_weight must be finite and nonnegative"
        )
    if not 0 <= yaw_label_weight < math.inf:
        raise ValueError("Fine-tuning yaw_label_weight must be finite and nonnegative")
    if not 0 <= state_label_weight < math.inf:
        raise ValueError(
            "Fine-tuning state_label_weight must be finite and nonnegative"
        )
    if ppo_steps < 1 or not 0 < ppo_fraction < 1:
        raise ValueError(
            "PPO rollout steps must be positive and the update fraction in (0, 1)"
        )
    if not 0 <= one_step_updates <= updates:
        raise ValueError("The one-step update budget must be within the total budget")
    if preserve_checkpoint is not None and not 0 < preserve_weight < math.inf:
        raise ValueError("The preservation loss weight must be finite and positive")
    if not 0 <= ppo_base_pose_weight < math.inf:
        raise ValueError("The PPO base-pose loss weight must be finite and nonnegative")
    dataset = TrajectoryDataset(recording / "data")
    generation = dataset.generation
    model = NeRDBase.load(checkpoint, device=device)
    if expand_state_normalization and (
        ppo_recording is None or not isinstance(model, FlashNeRD)
    ):
        raise ValueError(
            "Expanding state normalization needs PPO data and a FlashNeRD checkpoint"
        )
    if joint_updates and ppo_recording is None:
        raise ValueError("Joint updates require a PPO recording")
    fingerprint = model.metadata.get("embodichain_physics_sha256")
    if (
        not generation["complete"]
        or generation.get("robot") != "anymal_c"
        or model.metadata.get("robot") != "anymal_c"
        or not fingerprint
        or generation.get("embodichain_physics_sha256") != fingerprint
        or not model.fitted
        or not isinstance(model.system, SystemArticulation)
        or not model.system.floating_base
        or model.system.spec.control != ("joint_target_q",)
        or not isinstance(model.prediction, PredictionStateIncrement)
        or not isinstance(model.contact_input, ContactInputSet)
        or model.receptive_field is None
        or model.frame_dt is None
        or not same_duration(model.frame_dt, dataset.frame_dt)
    ):
        raise ValueError("Use a fitted ANYmal-C checkpoint and its complete recording")
    reference = Path(generation["teacher_config"])
    torch.manual_seed(seed)
    discover_task_packages()
    execute_init_hooks()
    runtime = build_gym_policy_runtime(
        yaml.safe_load(reference.read_text()),
        config_dir=reference.parent,
        device=model.device,
        num_envs=batch_size,
        headless=True,
        renderer="no-render",
        gpu_id=model.device.index or 0,
        seed=seed,
    )
    try:
        env = runtime.env.unwrapped
        if (
            runtime.env_id != "ANYmalCFlatNeuralBench-v1"
            or env.sim.physics.solver_type != "dexuni"
        ):
            raise ValueError("Fine-tuning requires the DexUni ANYmal-C benchmark scene")
        backend = get_newton_backend(env.sim.get_world())
        _fit(
            model,
            dataset,
            backend,
            output,
            checkpoint=checkpoint,
            recording=recording,
            seed=seed,
            updates=updates,
            batch_size=batch_size,
            steps=steps,
            validation_steps=validation_steps,
            learning_rate=learning_rate,
            episode_start_fraction=episode_start_fraction,
            yaw_loss_weight=yaw_loss_weight,
            yaw_response_weight=yaw_response_weight,
            yaw_label_weight=yaw_label_weight,
            state_label_weight=state_label_weight,
            ppo_recording=ppo_recording,
            ppo_steps=ppo_steps,
            ppo_fraction=ppo_fraction,
            one_step_updates=one_step_updates,
            expand_state_normalization=expand_state_normalization,
            preserve_checkpoint=preserve_checkpoint,
            preserve_weight=preserve_weight,
            ppo_base_pose_weight=ppo_base_pose_weight,
            joint_updates=joint_updates,
        )
    finally:
        runtime.close()
        SimulationManager.flush_cleanup_queue()
