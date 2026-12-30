# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Sagittal augmentation and weight tying for the tracking networks."""

from __future__ import annotations
from typing import Any
import torch
from torch import nn

from ..._task import history_fields, preview_fields

__all__: list[str] = []


class Mirror:
    """Signed permutation for canonical states, setpoints and physical context."""

    def __init__(
        self, mapping: tuple[list[int], list[float]], device: torch.device
    ) -> None:
        self.index = torch.tensor(mapping[0], device=device)
        self.sign = torch.tensor(mapping[1], device=device)
        self.vector = self.sign.new_tensor([1, -1, 1])
        rotation = (self.vector[:, None] * self.vector[None, :]).flatten()
        self.root = torch.cat((self.vector, rotation, self.vector, -self.vector))

    def joints(self, values: torch.Tensor) -> torch.Tensor:
        return values.index_select(-1, self.index) * self.sign

    def augment(self, windows: dict[str, torch.Tensor], count: int) -> None:
        """Reflect the same owned rows for every time step and target."""
        if not count:
            return
        for key in ("state", "next_state"):
            s = windows[key][:count]
            s[..., :18].mul_(self.root)
            joints = s[..., 18:].unflatten(-1, (2, self.index.numel()))
            joints.copy_(self.joints(joints))
        actions = windows["action"][:count]
        actions.copy_(self.joints(actions))
        context = windows["context"][:count]
        if context.shape[-1] == 0:
            return
        context[..., 1:-3].copy_(self.joints(context[..., 1:-3]))
        context[..., -3:].mul_(self.vector)


Map = tuple[torch.Tensor, torch.Tensor]


def _join(*maps: Map) -> Map:
    indices, signs = [], []
    offset = 0
    for index, sign in maps:
        indices.append(index + offset)
        signs.append(sign)
        offset += sign.numel()
    return torch.cat(indices), torch.cat(signs)


def _diagonal(sign: torch.Tensor) -> Map:
    return torch.arange(sign.numel(), device=sign.device), sign


def _actor_maps(mirror: Mirror, task: Any) -> tuple[Map, Map, Map]:
    weight = task.reference_weight
    if not torch.equal(weight, weight.index_select(-1, mirror.index)):
        raise ValueError(
            "Actor reflection requires matching control modes for mirrored joints"
        )

    v = mirror.vector
    vector, angular = _diagonal(v), _diagonal(-v)
    rotation = _diagonal(torch.cat((v, -v)))
    joint = mirror.index, mirror.sign
    obs = _join(
        *history_fields(
            position=joint,
            velocity=joint,
            gyro=angular,
            gravity=vector,
            action=joint,
            orientation=rotation if task.reference_orientation_history else None,
            xy=_diagonal(v[:2]) if task.xy_feedback else None,
        )
    )
    history = _join(*([obs] * task.cfg.history_steps))
    return history, _preview_map(mirror, task), joint


def _preview_map(mirror: Mirror, task: Any) -> Map:
    """Both actor and critic receive the same reference frame layout."""
    v = mirror.vector
    vector, angular = _diagonal(v), _diagonal(-v)
    rotation = _diagonal(torch.cat((v, -v)))
    joint = mirror.index, mirror.sign
    preview = _join(
        *preview_fields(
            vector,
            orientation=rotation,
            position=joint,
            velocity=joint,
            linear=vector,
            angular=angular,
        )
    )
    return _join(*([preview] * len(task.cfg.future_offsets)))


def actor_reflection(
    task: Any, mapping: tuple[list[int], list[float]]
) -> dict[str, list[int]]:
    """Encode a deployment's signed, one-based permutations for policy export."""
    mirror = Mirror(mapping, task.reference_weight.device)
    history, goal, joint = _actor_maps(mirror, task)

    def encode(pair: Map) -> list[int]:
        index, sign = pair
        return ((index + 1) * sign.long()).tolist()

    inputs = (history, goal)
    if getattr(task.cfg, "actor_body_errors", False):
        inputs += (_body_map(mirror, task),)
    return {"observation": encode(_join(*inputs)), "action": encode(joint)}


def moving_link_map(task: Any, mirror: Mirror) -> Map:
    """Conjugate the joint reflection by the URDF moving-link traversal."""
    order = mirror.index.new_tensor(task.kinematics.moving_joint_indices)
    link = order.argsort()[mirror.index[order]]
    xyz = 3 * link[:, None] + torch.arange(3, device=order.device)
    return xyz.flatten(), mirror.vector.repeat(link.numel())


def _body_map(mirror: Mirror, task: Any) -> Map:
    vectors = moving_link_map(task, mirror)
    points = vectors[0][::3] // 3, vectors[1][::3]
    frame = _join(vectors, vectors, points, points)
    return _join(frame, frame)


def _halves(width: int, like: torch.Tensor) -> Map:
    if width % 2:
        raise ValueError("Tied network widths must be even")
    ix, sign = _diagonal(like.new_ones(width))
    return ix.roll(width // 2), sign


class TiedNetwork:
    """Project gradients onto W = P_out W P_in and keep the moments symmetric."""

    def __init__(self) -> None:
        self.layers: list[tuple[nn.Linear, Map, Map]] = []
        self.norm_parameters: list[nn.Parameter] = []

    def add_layers(self, model: nn.Module, first: Map, last: Map) -> None:
        """Connect the input and output permutations through paired hidden units."""
        self.norm_parameters.extend(
            p
            for layer in model.modules()
            if isinstance(layer, (nn.RMSNorm, nn.LayerNorm))
            for p in layer.parameters()
        )
        linear = [m for m in model.modules() if isinstance(m, nn.Linear)]
        if (
            not linear
            or first[0].numel() != linear[0].in_features
            or last[0].numel() != linear[-1].out_features
        ):
            raise ValueError("Reflection does not match network dimensions")
        for i, layer in enumerate(linear):
            output = (
                last if i == len(linear) - 1 else _halves(layer.out_features, first[1])
            )
            self.layers.append((layer, first, output))
            first = output

    def bind(self, optimizer: torch.optim.Optimizer) -> None:
        """Apply the same projection during ordinary and captured updates."""
        optimizer.register_step_pre_hook(lambda *_: self.project(gradients=True))
        optimizer.register_step_post_hook(lambda *_: self.project())

    @torch.no_grad()
    def project(self, *, gradients: bool = False) -> None:
        """Tie the two hidden halves without a second forward pass."""
        for layer, (i, s), (j, t) in self.layers:
            weight = layer.weight.grad if gradients else layer.weight
            bias = (
                layer.bias.grad if gradients and layer.bias is not None else layer.bias
            )
            if weight is not None:
                twin = weight.index_select(0, j).index_select(1, i)
                weight.lerp_(twin.mul_(s).mul_(t[:, None]), 0.5)
            if bias is not None:
                bias.lerp_(bias.index_select(0, j) * t, 0.5)

        for parameter in self.norm_parameters:
            value = parameter.grad if gradients else parameter
            if value is not None:
                left, right = value.chunk(2)
                left.lerp_(right, 0.5)
                right.copy_(left)

    @staticmethod
    @torch.no_grad()
    def normalize_stats(stats: nn.Module, mapping: Map) -> None:
        """Pool reflected observations using the parallel variance formula."""
        idx, sign = mapping
        twin = stats.mean.index_select(1, idx) * sign
        delta = (stats.mean - twin) * 0.5
        stats.mean.lerp_(twin, 0.5)
        stats.variance.lerp_(stats.variance.index_select(1, idx), 0.5).addcmul_(
            delta, delta
        )
        stats.standard_deviation.copy_(stats.variance.sqrt())


class TiedActor(TiedNetwork):
    """Tie the encoder and decoder, including optional direct goal features."""

    def __init__(self, actor: nn.Module, mirror: Mirror, task: Any) -> None:
        super().__init__()
        self.history, self.goal, joint = _actor_maps(mirror, task)
        latent = _halves(actor.cfg.latent_dim, mirror.sign)
        decoder = (latent, self.history)
        if actor.near_dim:
            decoder += (
                (self.goal[0][: actor.near_dim], self.goal[1][: actor.near_dim]),
            )
        if actor.cfg.body_dim:
            decoder += (_body_map(mirror, task),)
        self.add_layers(actor.encoder, self.goal, latent)
        self.add_layers(actor.decoder, _join(*decoder), joint)
        self.project()

    def normalize(self, actor: nn.Module) -> None:
        """Tie the two running normalizers after a measured update."""
        self.normalize_stats(actor.obs_norm, self.history)
        self.normalize_stats(actor.goal_norm, self.goal)


class TiedWorldModel(TiedNetwork):
    """Tie the structured model in the same basis used by its inputs and increments."""

    def __init__(self, model: nn.Module, mirror: Mirror, task: Any) -> None:
        super().__init__()
        v = mirror.vector
        scalar, vector, angular = _diagonal(v.new_ones(1)), _diagonal(v), _diagonal(-v)
        joint = mirror.index, mirror.sign
        orientation = vector if model.body_frame else _diagonal(torch.cat((v, -v)))
        fields = [scalar, orientation, vector, angular, joint, joint]
        if model.cfg.drive_features:
            vectors = moving_link_map(task, mirror)
            heights = vectors[0][::3] // 3, vectors[1][::3]
            fields.extend((heights, vectors, vectors, heights, vectors, joint))
        fields.append(joint)
        if model.cfg.context_dim:
            fields.extend((scalar, joint, vector))
        self.inputs = _join(*fields)
        self.outputs = _join(vector, angular, vector, angular, joint, joint)
        self.add_layers(model.net, self.inputs, self.outputs)
        self.project()

    def normalize(self, model: nn.Module) -> None:
        """Pool all running moments immediately before fitting on measured windows."""
        self.normalize_stats(model.input_normalizer, self.inputs)
        self.normalize_stats(model.output_normalizer, self.outputs)
        self.normalize_stats(model.increment_normalizer, self.outputs)


class TiedCritic(TiedNetwork):
    """Keep the scalar value or every distribution bin invariant to reflection."""

    def __init__(self, policy: nn.Module, mirror: Mirror, task: Any) -> None:
        super().__init__()
        v = mirror.vector
        scalar = _diagonal(v.new_ones(1))
        vector = _diagonal(v)
        rotation = _diagonal(torch.cat((v, -v)))
        joints = mirror.index, mirror.sign
        links = moving_link_map(task, mirror)
        fields = [scalar, rotation, vector, _diagonal(-v), joints, joints, links, links]
        if task.cfg.critic_tracking_errors:
            # Match each tracked link by its driving joint, retaining the root.
            index = torch.arange(len(task.kinematics.link_names), device=v.device)
            index[task.moving] = task.moving[links[0][::3] // 3]
            partners = index[task.tracked]
            match = partners[:, None] == task.tracked[None, :]
            if not bool((match.sum(1) == 1).all()):
                raise ValueError("Tracked links must include their mirror partners")
            xyz = 3 * match.long().argmax(1)[:, None] + torch.arange(3, device=v.device)
            fields += [joints, (xyz.flatten(), v.repeat(len(partners))), rotation]
        fields.append(_preview_map(mirror, task))
        if task.cfg.critic_root_error:
            fields.append(vector)
        # Physical parameters (friction, bias, COM), then remaining time.
        fields.extend((scalar, joints, vector, scalar))
        self.inputs = _join(*fields)
        outputs = _diagonal(v.new_ones(policy.cfg.critic_bins or 1))
        heads = policy.critic if policy.cfg.twin_critic else (policy.critic,)
        for head in heads:
            self.add_layers(head, self.inputs, outputs)
        self.project()

    def normalize(self, stats: nn.Module) -> None:
        """Apply the input map to running moments before computing lambda targets."""
        self.normalize_stats(stats, self.inputs)
