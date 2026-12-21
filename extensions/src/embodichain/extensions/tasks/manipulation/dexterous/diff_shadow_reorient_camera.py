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

"""Differentiable Shadow hand cube reorientation from a camera image."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import torch

from embodichain.extensions.tasks.manipulation.dexterous._diff_shadow_camera import (
    CubePoseEncoder,
    HandCamera,
)
from embodichain.extensions.tasks.manipulation.dexterous.diff_shadow_reorient import (
    DiffShadowReorientEnv,
)
from embodichain.lab.gym.utils.registration import register_env

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import FunctionalSolverState

__all__ = ["DiffShadowReorientCameraEnv"]


@register_env(
    "DiffShadowReorientCamera-v1", supports_rl=True, supports_handwritten_demo=False
)
class DiffShadowReorientCameraEnv(DiffShadowReorientEnv):
    """Shadow hand cube reorientation where the policy sees the cube through a camera.

    Scene, control, reward and success are those of
    :class:`DiffShadowReorientEnv`. The observation holds no cube state.
    Instead a fixed top-down camera image is drawn by the task and encoded by
    a convolutional network into 27 cube pose features, as in the Isaac Lab
    Shadow hand camera task. The observation is the hand state, the target
    orientation, the fingertip states, the previous action, the image
    features and the corners of the cube in its target orientation.

    The image is not differentiable. It is drawn without gradients and its
    features enter the observation detached, so analytic policy gradients
    reach the cube only through the dynamics and the reward, not through
    what the policy sees of it.

    The encoder belongs to the environment. While ``train_encoder`` is set,
    every control step fits it to the true cube centre and corners of the
    state it reached; the observation carries the features from before that
    update. An environment that fits its encoder does not repeat a rollout
    exactly, because the encoder has moved on by the second time.

    The encoder is not part of a policy checkpoint. Under
    ``env.extensions.encoder``, ``train`` turns the fitting on, ``save`` names
    the file :meth:`close` writes the fitted encoder to, and ``load`` names a
    file to start from. :meth:`encoder_state` and :meth:`load_encoder` do the
    same from code. The ``env.yaml`` deployment trains the encoder alongside
    the policy; ``env.play.yaml`` runs a trained policy with a fixed encoder.
    """

    _ENV_ID: ClassVar[str] = "DiffShadowReorientCamera-v1"
    _OBSERVATION_SIZE: ClassVar[int] = 191
    #: Environments encoded at a time, which bounds the image memory.
    _IMAGE_BATCH: ClassVar[int] = 512

    def _setup_differentiation(self) -> None:
        super()._setup_differentiation()
        options = (self.cfg.extensions or {}).get("encoder") or {}
        if not isinstance(options, Mapping):
            raise ValueError("env.extensions.encoder must be a mapping.")
        unknown = set(options) - {"train", "load", "save", "learning_rate"}
        if unknown:
            raise ValueError(f"Unknown encoder options {sorted(unknown)}.")
        self._camera = HandCamera(self._URDF, self._joints, self.device)
        self._encoder = CubePoseEncoder().to(self.device)
        self._encoder_optimizer = torch.optim.Adam(
            self._encoder.parameters(),
            lr=float(options.get("learning_rate", 1.0e-4)),
            # The update also runs inside captured CUDA graphs.
            capturable=True,
        )
        #: Whether control steps fit the encoder to the true cube pose.
        self.train_encoder: bool = bool(options.get("train", False))
        #: Loss of the latest encoder update.
        self.encoder_loss: torch.Tensor = torch.zeros((), device=self.device)
        if options.get("load") is not None:
            self._encoder.load_state_dict(
                torch.load(
                    Path(options["load"]),
                    map_location=self.device,
                    weights_only=True,
                )
            )
        save = options.get("save")
        self._encoder_file = None if save is None else Path(save)
        # Set by a control step: its observation is the one the encoder learns from.
        self._fit_next = False
        # Poses whose image features are known, so that a partial reset draws
        # only the environments it changed.
        self._seen_pose = torch.full(
            (self.num_envs, self._hand_q.numel() + 7), torch.nan, device=self.device
        )
        self._seen_features = torch.zeros((self.num_envs, 27), device=self.device)

    def encoder_state(self) -> dict[str, torch.Tensor]:
        """Return the weights of the image encoder."""
        return self._encoder.state_dict()

    def load_encoder(self, state: Mapping[str, torch.Tensor]) -> None:
        """Load image encoder weights and stop fitting the encoder."""
        self._encoder.load_state_dict(state)
        self._encoder.eval()
        self.train_encoder = False
        # Features of the previous encoder are no longer valid.
        self._seen_pose.fill_(torch.nan)

    def close(self, *, exit_process: bool | None = None) -> None:
        path = getattr(self, "_encoder_file", None)
        if path is not None and self.train_encoder:
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(self._encoder.state_dict(), path)
        super().close(exit_process=exit_process)

    def _learned_tensors(self) -> list[torch.Tensor]:
        state = self._encoder_optimizer.state.values()
        return [
            *self._encoder.parameters(),
            *(v for entry in state for v in entry.values() if torch.is_tensor(v)),
        ]

    def _encode(self, pose: torch.Tensor, fit: bool) -> torch.Tensor:
        """Draw and encode ``(hand joints, cube position, cube orientation)`` rows.

        Returns:
            Features shaped ``(B, 27)``, from before the update when fitting.
        """
        joints = self._hand_q.numel()
        scale = 100.0 / (pose.shape[0] * 27)
        loss = pose.new_zeros(())
        features = []
        if fit:
            self._encoder_optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(fit):
            for rows in pose.split(self._IMAGE_BATCH):
                centre, quat = rows[:, joints : joints + 3], rows[:, joints + 3 :]
                predicted = self._encoder(
                    self._camera.render(rows[:, :joints], centre, quat)
                )
                if fit:
                    corners = self._camera.cube_corners(quat) + centre[:, None]
                    label = torch.cat((centre, corners.flatten(1)), dim=1)
                    error = (predicted - label).square().sum() * scale
                    error.backward()
                    loss = loss + error.detach()
                features.append(predicted.detach())
        if fit:
            self._encoder_optimizer.step()
            self.encoder_loss = loss
        return torch.cat(features)

    def _image_features(self, pose: torch.Tensor, fit: bool) -> torch.Tensor:
        """Return detached image features, fitting the encoder when asked to."""
        with torch.inference_mode(False):
            pose = pose.detach().clone()
            if self.graph_capture_mode:
                # The rollouts that precede a graph capture exist to allocate
                # buffers: their encoder updates are undone, so a captured
                # update starts from the same encoder as an eager one.
                undo = fit and not torch.cuda.is_current_stream_capturing()
                if undo:
                    known = self._learned_tensors()
                    saved = [value.detach().clone() for value in known]
                features = self._encode(pose, fit)
                if undo:
                    with torch.no_grad():
                        for value, old in zip(known, saved):
                            value.copy_(old)
                        for value in self._learned_tensors()[len(known) :]:
                            value.zero_()
                return features
            if fit:
                features = self._encode(pose, True)
            else:
                rows = (pose != self._seen_pose).any(dim=1).nonzero().flatten()
                features = self._seen_features
                if rows.numel():
                    features = features.index_copy(
                        0, rows, self._encode(pose.index_select(0, rows), False)
                    )
            self._seen_pose, self._seen_features = pose, features
            return features

    def _observe(
        self, state: FunctionalSolverState, task: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        hand, cube, tips, action = self._features(state, task)
        position, quat, x = self._object(state)
        # A replayed step repeats a step that has already been learned from.
        fit = self.train_encoder and self._fit_next and not self._replaying
        self._fit_next = False
        features = self._image_features(
            torch.cat((x[:, self._hand_q], position, quat), dim=1), fit
        )
        return torch.cat(
            (
                hand,
                # Anchor position and target orientation of the cube block.
                cube[:, 13:20],
                tips,
                action,
                features,
                self._camera.cube_corners(self._target(task)).flatten(1),
            ),
            dim=1,
        )

    def _evaluate_transition(
        self,
        previous: FunctionalSolverState,
        action: torch.Tensor,
        successor: FunctionalSolverState,
        task: dict[str, torch.Tensor],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        dict[str, torch.Tensor],
        dict[str, Any],
    ]:
        self._fit_next = True
        return super()._evaluate_transition(previous, action, successor, task)
