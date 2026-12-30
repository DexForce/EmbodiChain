# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
"""Rigid image fitting with separate, explicitly selected visual application."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import TYPE_CHECKING, Any

from .protocols import StateFrame
from .gaussian_types import (
    GaussianImages,
    GaussianRenderState,
    GaussianTarget,
    GaussianViews,
)

if TYPE_CHECKING:
    import torch
    from .gaussian import GaussianRenderer

__all__ = [
    "PoseEstimate",
    "VisualPoseReceipt",
    "VisualPoseApplicationError",
    "fit_object_pose",
    "apply_visual_poses",
]


@dataclass(frozen=True, slots=True)
class VisualPoseReceipt:
    """Selected visual roots and per-element outcomes of an explicit write."""

    targets: tuple[GaussianTarget, ...]
    status: str
    elements: tuple[Mapping[str, Any], ...]
    managed_reconciled: bool
    native_receipt: Any = field(repr=False)


class VisualPoseApplicationError(RuntimeError):
    """A partial/native or managed publication failure, with explicit outcomes."""

    def __init__(self, receipt: VisualPoseReceipt) -> None:
        self.receipt = receipt
        super().__init__(
            f"Visual pose application failed; inspect receipt: {receipt.elements}"
        )


@dataclass(frozen=True, slots=True, eq=False)
class PoseEstimate:
    """Detached rigid estimates and diagnostics at the observed source frame.

    A standalone point-table fit has no binding and cannot be applied to a
    managed scene. Serialization is diagnostic; it does not transfer write access.
    """

    object_to_world: torch.Tensor
    initial_object_to_world: torch.Tensor
    stream: str
    step: int
    time_s: float
    targets: tuple[GaussianTarget, ...]
    diagnostics: Mapping[str, Any]
    _binding: GaussianRenderer | None = field(default=None, repr=False)

    def to_dict(self) -> dict[str, Any]:
        """Return diagnostic values without serializing native binding access."""
        return {
            "object_to_world": self.object_to_world.detach().cpu().tolist(),
            "initial_object_to_world": self.initial_object_to_world.detach()
            .cpu()
            .tolist(),
            "source_frame": {
                "stream": self.stream,
                "step": self.step,
                "time_s": self.time_s,
            },
            "targets": [
                {"object_uid": target.object_uid, "env_id": target.env_id}
                for target in self.targets
            ],
            "diagnostics": dict(self.diagnostics),
        }


def apply_visual_poses(
    sim: Any, estimate: PoseEstimate, *, targets: Sequence[GaussianTarget]
) -> VisualPoseReceipt:
    """Apply explicitly selected logical roots through current managed bindings.

    Args:
        sim: The same SimulationManager that owns the estimate's binding.
        estimate: A bound, detached pose estimate with unchanged target identities.
        targets: Nonempty unique logical roots to write. Element-offset selection
            is deliberately separate from this root-pose API.

    Returns:
        Native publication and managed reconciliation outcomes for selected rows.

    Raises:
        ValueError: Invalid/unbound estimates or mismatched target selection.
        RuntimeError: Stale scene, target or visual relationships.
        VisualPoseApplicationError: Partial publication, with a receipt. Rebind
            after reconciliation before attempting a new update.
    """
    import torch

    from embodichain.compute.geometry.pose_checks import as_rigid_matrix

    origin = estimate._binding
    if origin is None or getattr(origin, "_manager", None) is not sim:
        raise ValueError("Estimate has no current binding to this SimulationManager")
    targets = tuple(targets)
    if (
        not targets
        or any(not isinstance(target, GaussianTarget) for target in targets)
        or len(set(targets)) != len(targets)
    ):
        raise ValueError("Explicitly select distinct logical Gaussian roots")
    if estimate.targets != origin.layout.roots or set(targets) - set(estimate.targets):
        raise ValueError("Estimate target identities do not match the current binding")
    if (
        estimate.object_to_world.shape != (len(estimate.targets), 4, 4)
        or estimate.object_to_world.requires_grad
    ):
        raise ValueError("Supply detached world poses matching the estimate's roots")
    for target in targets:
        as_rigid_matrix(estimate.object_to_world[estimate.targets.index(target)])
    origin.validate()
    records, matrices, root_poses = [], [], {}
    for record, (row, local) in zip(
        origin._managed_records, origin._root_transforms, strict=True
    ):
        target = origin.layout.roots[row]
        if target not in targets:
            continue
        matrix = estimate.object_to_world[row]
        root_poses[(target.object_uid, target.env_id)] = matrix
        records.append(record)
        matrices.append(matrix if local is None else matrix @ matrix.new_tensor(local))
    binding = sim.bind_gaussian_poses([record.handle for record in records])

    def receipt(native, status, reconciled):
        accepted = set(getattr(native, "accepted_paths", ()))
        uncertain = set(getattr(native, "uncertain_paths", ()))
        entries = []
        for path, record in zip(binding.layout.paths, records, strict=True):
            state = (
                "published"
                if status == "published"
                else (
                    "uncertain"
                    if path in uncertain
                    else "accepted" if path in accepted else "unapplied"
                )
            )
            element = (
                None
                if record.element_index is None
                else record.visual._visual_binding.elements[
                    record.element_index
                ].config.id
            )
            entries.append(
                {
                    "object_uid": record.visual.uid,
                    "env_id": record.env_id,
                    "element_id": element,
                    "native_path": path,
                    "status": state,
                }
            )
        return VisualPoseReceipt(targets, status, tuple(entries), reconciled, native)

    try:
        native = binding.apply_object_poses(
            torch.stack(matrices).detach(), root_poses=root_poses
        )
    except Exception as error:
        native = getattr(error, "receipt", None)
        if native is None:
            raise
        raise VisualPoseApplicationError(
            receipt(native, "failed", bool(getattr(error, "managed_reconciled", False)))
        ) from error
    return receipt(native, "published", True)


def fit_object_pose(
    renderer: Any,
    frame: StateFrame[GaussianRenderState],
    cameras: GaussianViews,
    reference: StateFrame[GaussianImages],
    *,
    make_state: Callable[[torch.Tensor], StateFrame[Any]] | None = None,
    binding: GaussianRenderer | None = None,
    fit_rows: Sequence[int] | None = None,
    steps: int = 120,
    learning_rate: float = 0.02,
    loss_tolerance: float = 1e-8,
) -> PoseEstimate:
    """Fit rigid poses to fixed premultiplied RGB/alpha observations.

    Args:
        renderer: Read-only Scene or Tensor renderer.
        frame: Initial world poses and the source stream/step/time identity.
        cameras: Fixed calibrated camera rows.
        reference: Observed images, in exactly the requested row order.
        make_state: Optional pure differentiable conversion from root poses to
            an explicit render frame, e.g. SceneToPointConverter.to_points.
            External point-table builders may omit a managed binding.
        binding: Originating managed Scene renderer, if applicable. It only
            records the estimate's identity; fitting never applies it.
        fit_rows: Optional root rows to optimize; other contributors remain fixed.
        steps: Maximum Adam updates.
        learning_rate: Adam step size for local-frame SE(3) increments.
        loss_tolerance: Stop when the RGB/alpha mean-square loss is this small.

    Returns:
        Detached initial/fitted poses, source identity and per-view residuals.
        Ground-truth poses are deliberately not an optimizer input.
    """
    import math
    import torch
    from embodichain.compute.geometry.lie import se3_exp
    from embodichain.compute.geometry.pose_checks import as_rigid_matrix
    from .gaussian import GaussianRenderer

    setup_started = perf_counter()
    if (
        type(steps) is not int
        or steps < 1
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
        or not math.isfinite(loss_tolerance)
        or loss_tolerance < 0
    ):
        raise ValueError(
            "Require positive update budget/learning rate and nonnegative finite tolerance"
        )
    initial = frame.value.object_to_world
    if (
        initial is None
        or initial.ndim != 3
        or initial.shape[1:] != (4, 4)
        or len(initial) == 0
    ):
        raise ValueError("Supply nonempty initial rigid world poses [M,4,4]")
    for pose in initial:
        as_rigid_matrix(pose)
    if (reference.stream, reference.step, reference.time_s) != (
        frame.stream,
        frame.step,
        frame.time_s,
    ):
        raise ValueError("Reference and candidate must describe the same source frame")
    ids = cameras.cameras.view_ids or tuple(range(len(cameras.env_ids)))
    if reference.value.view_ids != ids or reference.value.env_ids != cameras.env_ids:
        raise ValueError("Reference camera/environment rows do not match calibration")
    if set(reference.value) != {"rgb", "alpha"}:
        raise ValueError(
            "Provide exactly the premultiplied rgb and alpha reference channels"
        )
    truth = {key: reference.value[key].detach().clone() for key in ("rgb", "alpha")}
    if any(not torch.isfinite(value).all() for value in truth.values()):
        raise ValueError("Reference images must be finite")
    if binding is None and isinstance(renderer, GaussianRenderer):
        binding = renderer
    if binding is not None and len(binding.layout.roots) != len(initial):
        raise ValueError("Initial poses do not match the originating binding")
    initial = initial.detach().clone()
    active = tuple(range(len(initial))) if fit_rows is None else tuple(fit_rows)
    if (
        not active
        or len(set(active)) != len(active)
        or any(type(row) is not int or not 0 <= row < len(initial) for row in active)
    ):
        raise ValueError("fit_rows must select distinct valid root rows")
    mask = initial.new_zeros((len(initial), 1))
    mask[list(active)] = 1
    delta = initial.new_zeros((len(initial), 6), requires_grad=True)
    optimizer = torch.optim.Adam([delta], lr=learning_rate)
    history = []
    forward_seconds = backward_seconds = 0.0
    reason = "update_budget"
    started = perf_counter()
    setup_seconds = started - setup_started

    def evaluate(poses):
        candidate = (
            frame.with_value(replace(frame.value, object_to_world=poses))
            if make_state is None
            else make_state(poses)
        )
        if (candidate.stream, candidate.step, candidate.time_s) != (
            frame.stream,
            frame.step,
            frame.time_s,
        ):
            raise ValueError("Pose conversion changed source identity")
        image = renderer.render(candidate, cameras, ("rgb", "alpha"))
        if (
            binding is not None
            and image.value.binding_identity is not binding._identity
        ):
            raise ValueError(
                "Rendered frame does not belong to the originating binding"
            )
        if image.value.view_ids != ids or image.value.env_ids != cameras.env_ids:
            raise ValueError("Renderer changed requested row identities")
        residuals = {}
        for key in truth:
            value = image.value[key]
            if value.shape != truth[key].shape:
                raise ValueError("Reference and candidate image shapes differ")
            residuals[key] = (value - truth[key]).square().flatten(1).mean(1)
        return residuals["rgb"].mean() + residuals["alpha"].mean(), residuals

    updates = 0
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        mark = perf_counter()
        poses = initial @ se3_exp(delta * mask)
        loss, _ = evaluate(poses)
        scalar = float(loss.detach())
        forward_seconds += perf_counter() - mark
        if not math.isfinite(scalar):
            raise FloatingPointError("Nonfinite pose-fit loss")
        history.append(scalar)
        if scalar <= loss_tolerance:
            reason = "loss_tolerance"
            break
        mark = perf_counter()
        gradient = torch.autograd.grad(loss, delta, allow_unused=True)[0]
        if gradient is None or not torch.isfinite(gradient).all():
            raise FloatingPointError("Missing or nonfinite pose gradient")
        delta.grad = gradient
        optimizer.step()
        if delta.is_cuda:
            torch.cuda.synchronize(delta.device)
        backward_seconds += perf_counter() - mark
        updates += 1
    mark = perf_counter()
    with torch.no_grad():
        final = initial @ se3_exp(delta * mask)
        final_loss, residuals = evaluate(final)
        final_scalar = float(final_loss)
    forward_seconds += perf_counter() - mark
    if final_scalar <= loss_tolerance:
        reason = "loss_tolerance"
    if not math.isfinite(final_scalar) or not torch.isfinite(final).all():
        raise FloatingPointError("Nonfinite final pose-fit result")
    return PoseEstimate(
        final.detach().clone(),
        initial,
        frame.stream,
        frame.step,
        frame.time_s,
        () if binding is None else binding.layout.roots,
        {
            "initial_loss": history[0],
            "final_loss": final_scalar,
            "loss_history": tuple(history),
            "updates": updates,
            "converged": final_scalar <= loss_tolerance,
            "fitted_rows": active,
            "reason": reason,
            "per_view_mse": {
                key: value.cpu().tolist() for key, value in residuals.items()
            },
            "elapsed_seconds": perf_counter() - started,
            "setup_seconds": setup_seconds,
            "forward_seconds": forward_seconds,
            "backward_optimizer_seconds": backward_seconds,
        },
        binding,
    )
