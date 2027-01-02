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

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

import torch

from embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation._diff_shadow_camera import (
    CUBE_FACE_COLOURS,
    CUBE_SEGMENTATION,
    HAND_SEGMENTATION,
    IMAGE_SIZE,
    CubePoseEncoder,
    HandCamera,
)
from embodichain.extensions.benchmarks.model_based_rl.tasks.free_object_manipulation.diff_shadow_reorient import (
    DiffShadowReorientEnv,
)
from embodichain.lab.gym.utils.registration import register_env
from embodichain.utils.math import matrix_from_quat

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

    A deployment that configures the sensor named :attr:`CAMERA` reads the
    image from that scene camera instead of drawing it. Colour and depth are
    the rendered ones, the segmentation colours are assigned from the instance
    mask, and depth is zero away from the hand and the cube, as in the drawn
    image. The cube primitive takes a single material, so it is rendered white
    and each of its pixels is tinted with the colour of the face its rendered
    normal belongs to. That deployment cannot be captured in a CUDA graph.

    The encoder belongs to the environment. While ``train_encoder`` is set,
    every control step fits it to the true cube centre and corners of the
    state it reached; the observation carries the features from before that
    update. An environment that fits its encoder does not repeat a rollout
    exactly, because the encoder has moved on by the second time, so it refuses
    the backward replay of ``checkpointed_bptt``; a truncated rollout, eager or
    captured, does not replay.

    The encoder is not part of a policy checkpoint. Under
    ``env.extensions.encoder``, ``train`` turns the fitting on, ``save`` names
    the file :meth:`close` writes the fitted encoder to, and ``load`` names a
    file to start from. :meth:`encoder_state` and :meth:`load_encoder` do the
    same from code. The ``env.yaml`` deployment trains the encoder alongside
    the policy; ``env.play.yaml`` runs a trained policy with a fixed encoder.
    """

    _camera_observations = True
    #: Scene sensor read by deployments that configure it.
    CAMERA: ClassVar[str] = "camera"
    #: Rigid object whose instance mask is the cube segmentation.
    CUBE: ClassVar[str] = "cube"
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
        if self._reads_cameras:
            sensor = self.sensors.get(self.CAMERA)
            cube = self.sim.get_rigid_object(self.CUBE)
            if sensor is None or cube is None:
                raise ValueError(
                    f"{self._ENV_ID} reads the sensor {self.CAMERA!r} and the "
                    f"rigid object {self.CUBE!r}."
                )
            cfg = sensor.cfg
            if (
                (cfg.height, cfg.width) != (IMAGE_SIZE, IMAGE_SIZE)
                or not cfg.enable_color
                or not cfg.enable_depth
                or not cfg.enable_mask
                or not cfg.enable_normal
            ):
                raise ValueError(
                    f"Sensor {self.CAMERA!r} must give {IMAGE_SIZE}x{IMAGE_SIZE} "
                    "colour, depth, mask and normal images."
                )
            self._face_colours = torch.tensor(CUBE_FACE_COLOURS, device=self.device)
            # Instance id to owner: its environment plus one for the cube,
            # the negative of that for the hand, zero for anything else.
            cube_ids = cube.user_ids.long()
            hand_ids = self.robot.user_ids.long()
            owner = torch.arange(1, self.num_envs + 1, device=self.device)
            table = torch.zeros(
                int(max(cube_ids.max(), hand_ids.max())) + 2,
                dtype=torch.long,
                device=self.device,
            )
            table[hand_ids] = -owner[:, None].expand_as(hand_ids)
            table[cube_ids] = owner
            self._mask_owner = table
            self._owner = owner.view(-1, 1, 1)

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

    @contextmanager
    def checkpoint_replay(self) -> Iterator[None]:
        """Refuse a backward replay while the encoder is being fitted.

        A replay would encode its images with the encoder the forward pass left
        behind, so its observations and actions would not be those of the
        rollout it differentiates.

        Raises:
            RuntimeError: If ``train_encoder`` is set.
        """
        if self.train_encoder:
            raise RuntimeError(
                "DiffShadowReorientCamera-v1 cannot replay a checkpoint while it "
                "fits its encoder: the replayed observations would come from a "
                "later encoder. Use a truncated rollout, or hold the encoder fixed "
                "(env.play.yaml, or env.extensions.encoder.train: false)."
            )
        with super().checkpoint_replay():
            yield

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

    def _scene_image(self, state: FunctionalSolverState) -> torch.Tensor:
        """Read the scene camera at ``state`` in the layout of the drawn image.

        Returns:
            Images shaped ``(num_envs, 120, 120, 7)``: rendered colour with
            the cube tinted by face, depth in metres on the hand and the cube
            and zero elsewhere, and the segmentation colours of the drawn
            image.
        """
        data = self._camera_observation(state)[self.CAMERA]
        owner = self._mask_owner[
            data["mask"].long().clamp(0, self._mask_owner.numel() - 1)
        ]
        cube, hand = owner == self._owner, owner == -self._owner
        depth = torch.where(cube | hand, data["depth"], 0.0)
        segmentation = cube.unsqueeze(-1) * depth.new_tensor(
            CUBE_SEGMENTATION
        ) + hand.unsqueeze(-1) * depth.new_tensor(HAND_SEGMENTATION)
        colour = data["color"][..., :3].float() / 255.0
        # Face of each cube pixel: the axis its normal follows in the cube frame.
        _, quat, _ = self._object(state)
        local = torch.einsum("bji,bhwj->bhwi", matrix_from_quat(quat), data["normal"])
        axis = local.abs().argmax(dim=-1, keepdim=True)
        face = 2 * axis + (local.gather(-1, axis) > 0)
        tint = self._face_colours[face.squeeze(-1)]
        colour = torch.where(cube.unsqueeze(-1), colour * tint, colour)
        return torch.cat((colour, depth.unsqueeze(-1), segmentation), dim=-1)

    def _encode(
        self, pose: torch.Tensor, fit: bool, images: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Encode the images of ``(hand joints, cube position, cube orientation)`` rows.

        Args:
            pose: Poses shaped ``(B, J + 7)``.
            fit: Whether to fit the encoder to the cube pose of these rows.
            images: Images of the rows shaped ``(B, 120, 120, 7)``. The rows
                are drawn from ``pose`` when omitted.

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
            for start in range(0, pose.shape[0], self._IMAGE_BATCH):
                rows = pose[start : start + self._IMAGE_BATCH]
                centre, quat = rows[:, joints : joints + 3], rows[:, joints + 3 :]
                predicted = self._encoder(
                    self._camera.render(rows[:, :joints], centre, quat)
                    if images is None
                    else images[start : start + self._IMAGE_BATCH]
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

    def _image_features(
        self, pose: torch.Tensor, fit: bool, state: FunctionalSolverState
    ) -> torch.Tensor:
        """Return detached image features, fitting the encoder when asked to."""
        with torch.inference_mode(False):
            pose = pose.detach().clone()
            if self._reads_cameras:
                rows = (pose != self._seen_pose).any(dim=1).nonzero().flatten()
                features = self._seen_features
                if fit:
                    features = self._encode(pose, True, self._scene_image(state))
                elif rows.numel():
                    # One render covers every environment; only the changed
                    # ones are encoded again.
                    images = self._scene_image(state).index_select(0, rows)
                    features = features.index_copy(
                        0, rows, self._encode(pose.index_select(0, rows), False, images)
                    )
                self._seen_pose, self._seen_features = pose, features
                return features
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
        fit = self.train_encoder and self._fit_next
        self._fit_next = False
        features = self._image_features(
            torch.cat((x[:, self._hand_q], position, quat), dim=1), fit, state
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
