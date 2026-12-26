# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""DexSim admission and lifecycle adapter for upstream Newton Neural solvers."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

from dexsim.engine.newton_physics.solver_extensions import (
    NewtonSolverCapabilities,
    NewtonSolverExtension,
)

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import NewtonSolverContext

__all__ = ["NewtonNeuralProvider"]

_OPTIONS = frozenset(
    {"checkpoint", "articulation", "precision", "compile", "use_cuda_graph"}
)


def _check_uniform_worlds(name: str, values: Any) -> Any:
    """Verify every world matches world 0 bitwise and return world 0's slice."""
    import numpy as np

    contiguous = np.ascontiguousarray(values)
    if contiguous.shape[0] > 1:
        raw = contiguous.view(np.uint8).reshape(contiguous.shape[0], -1)
        if not bool(np.all(raw == raw[:1])):
            raise ValueError(
                f"newton_neural batch contains differing {name} across worlds"
            )
    return contiguous[0]


def _physics_fingerprint(model: Any, binding: Any) -> str:
    """Validate batch homogeneity and hash world-0 dynamics, independent of batch size."""
    import numpy as np

    body_ids = np.asarray(binding.body_ids.numpy(), dtype=np.int64)
    dof_ids = np.asarray(binding.joint_dof_ids, dtype=np.int64)
    num_worlds = int(body_ids.shape[0])
    if num_worlds < 1:
        raise ValueError("newton_neural requires at least one bound world")

    body_world = np.asarray(model.body_world.numpy(), dtype=np.int64)
    world_ids = body_world[body_ids[:, 0]]
    shape_world = np.asarray(model.shape_world.numpy(), dtype=np.int64)
    shared_shapes = np.flatnonzero(shape_world < 0)
    per_world_shapes = [np.flatnonzero(shape_world == int(w)) for w in world_ids]
    shape_counts = {len(ids) for ids in per_world_shapes}
    if len(shape_counts) != 1:
        raise ValueError(
            "newton_neural batch contains differing shape counts across worlds"
        )
    if per_world_shapes[0].size:
        world_shape_ids = np.stack(per_world_shapes, axis=0)
    else:
        world_shape_ids = np.empty((num_worlds, 0), dtype=np.int64)

    body_fields = ("body_mass", "body_inertia", "body_com")
    dof_fields = (
        "joint_damping",
        "joint_limit_ke",
        "joint_limit_kd",
        "joint_target_ke",
        "joint_target_kd",
        "joint_effort_limit",
        "joint_velocity_limit",
        "joint_armature",
        "joint_friction",
        "joint_limit_lower",
        "joint_limit_upper",
        "joint_target_mode",
        "joint_axis",
    )
    shape_fields = (
        "shape_type",
        "shape_scale",
        "shape_transform",
        "shape_margin",
        "shape_gap",
        "shape_material_mu",
        "shape_material_ke",
        "shape_material_kd",
        "shape_material_kf",
        "shape_material_ka",
        "shape_material_kh",
        "shape_material_restitution",
        "shape_material_mu_torsional",
        "shape_material_mu_rolling",
        "shape_flags",
    )

    digest = hashlib.sha256()

    def _update(name: str, values: Any) -> None:
        arr = np.ascontiguousarray(values)
        digest.update(f"{name} {arr.dtype} {arr.shape}\n".encode())
        digest.update(arr.tobytes())

    for fields, ids in ((body_fields, body_ids), (dof_fields, dof_ids)):
        for name in fields:
            attr = getattr(model, name, None)
            if attr is None:
                continue
            arr = attr.numpy()
            world0 = _check_uniform_worlds(name, arr[ids])
            _update(name, world0)

    for name in shape_fields:
        attr = getattr(model, name, None)
        if attr is None:
            continue
        arr = attr.numpy()
        world0_shapes = _check_uniform_worlds(name, arr[world_shape_ids])
        if shared_shapes.size:
            combined = np.concatenate((arr[shared_shapes], world0_shapes), axis=0)
        else:
            combined = world0_shapes
        _update(name, combined)

    gravity = model.gravity.numpy()
    if len(gravity) > 1 and np.all((world_ids >= 0) & (world_ids < len(gravity))):
        world0_gravity = _check_uniform_worlds("gravity", gravity[world_ids])
        _update("gravity", world0_gravity[None, ...])
    else:
        _update("gravity", gravity[0:1])
    return digest.hexdigest()


class NewtonNeuralProvider:
    """Entry-point provider binding upstream ``newton-neural`` state-increment checkpoints.

    Options:
        ``checkpoint`` (required): Path to a ``.pt`` checkpoint saved by
        ``newton-neural`` (``PredictionStateIncrement`` + ``SystemArticulation``).
        ``articulation`` (default ``"*"``): Articulation label pattern matching
        one robot per arena.
        ``precision`` (default ``"fp32"``): Inference precision accepted by
        ``newton_neural.models.Precision`` (``"fp32"``, ``"tf32"``, ``"fp16"``,
        or ``"bf16"``).
        ``compile`` (default ``False``): Enable ``torch.compile`` inside
        ``SolverNeRD``.
        ``use_cuda_graph`` (default ``False``): Enable ``SolverNeRD``'s
        internal CUDA graph cache when outer DexSim graph capture is disabled.

    Supports both contact-free / ``ContactInputProbes`` checkpoints (no
    external collision pipeline required) and ``ContactInputSet`` checkpoints
    (requiring an external Newton collision pipeline without body-pair contact
    reduction). Declares CUDA Graph support with in-place history preservation
    for DexSim's outer graph capture and releases cached graphs deterministically
    on scene teardown.
    """

    capabilities = NewtonSolverCapabilities(
        devices=("cpu", "cuda"),
        contact_reports=False,
        reset=True,
        cuda_graph=True,
        reduced_coordinates=True,
        functional_contacts=False,
        external_wrenches=False,
        supported_control_fields=None,
        runtime_controls=False,
        native_body_accelerations=False,
        supported_particle_kinds=(),
    )

    def __init__(self) -> None:
        self._articulation: str = "*"
        self._compile: bool = False
        self._use_cuda_graph: bool = False
        self._precision: Any = None
        self._nerd: Any = None

    def register_custom_attributes(
        self, builder: Any, options: Mapping[str, Any]
    ) -> None:
        """Load the checkpoint on CPU and declare its exact control channels.

        Args:
            builder: Newton ``ModelBuilder`` (unused; standard attributes suffice).
            options: Provider option mapping from ``NewtonPhysicsCfg.solver_cfg``.

        Raises:
            ImportError: If the optional ``newton-neural`` package is not installed.
            TypeError: If Boolean options are passed non-Boolean values.
            ValueError: If options are unknown, malformed, or incompatible.
        """
        del builder
        unknown = set(options) - _OPTIONS
        if unknown:
            raise ValueError(f"Unknown newton_neural options: {sorted(unknown)}")
        checkpoint = options.get("checkpoint")
        if not isinstance(checkpoint, str) or not checkpoint:
            raise ValueError("newton_neural requires a checkpoint file path")
        self._articulation = options.get("articulation", "*")
        if not isinstance(self._articulation, str) or not self._articulation:
            raise ValueError("newton_neural articulation must be a nonempty pattern")
        self._compile = options.get("compile", False)
        self._use_cuda_graph = options.get("use_cuda_graph", False)
        if type(self._compile) is not bool or type(self._use_cuda_graph) is not bool:
            raise TypeError("newton_neural compile and use_cuda_graph must be Boolean")

        try:
            from newton_neural.models import NeRDBase, Precision
            from newton_neural.predictions import PredictionStateIncrement
            from newton_neural.systems import SystemArticulation
        except ModuleNotFoundError as exc:
            if exc.name != "newton_neural":
                raise
            raise ImportError(
                "The newton_neural solver requires the optional newton-neural "
                "package (Python 3.12+, torch>=2.11). Install it with "
                "`pip install newton-neural` (see examples/learning/newton_neural/README.md)."
            ) from exc

        self._precision = Precision(options.get("precision", "fp32"))
        self._nerd = NeRDBase.load(Path(checkpoint).expanduser(), device="cpu").eval()
        if not isinstance(self._nerd.prediction, PredictionStateIncrement):
            raise ValueError("newton_neural requires a state-increment checkpoint")
        if not isinstance(self._nerd.system, SystemArticulation):
            raise ValueError("newton_neural requires a SystemArticulation checkpoint")
        self.capabilities = replace(
            type(self).capabilities,
            supported_control_fields=self._nerd.system.spec.control,
        )

    def create(
        self, context: NewtonSolverContext, options: Mapping[str, Any]
    ) -> NewtonSolverExtension:
        """Admit the finalized scene and construct ``SolverNeRD``.

        Args:
            context: Finalized model, control, contact, device, and substep dt.
            options: Provider option mapping (validated during registration).

        Returns:
            ``NewtonSolverExtension`` wrapping ``SolverNeRD`` with deterministic
            graph cleanup and in-place warmup history preservation.

        Raises:
            ValueError: If timestep, scene mode, contacts, physics fingerprint,
                or dynamic-body ownership is incompatible with the checkpoint.
        """
        del options
        import newton
        import numpy as np
        from newton_neural.solvers import SolverNeRD, same_duration

        frame_dt = self._nerd.frame_dt
        if (
            frame_dt is None
            or not math.isfinite(frame_dt)
            or frame_dt <= 0
            or not same_duration(context.dt, frame_dt)
        ):
            raise ValueError(
                f"newton_neural checkpoint frame_dt={frame_dt} must match "
                f"the Newton solver substep dt={context.dt}"
            )
        model = context.model
        if model.requires_grad or model.particle_count:
            raise ValueError("newton_neural requires a rigid scene in inference mode")
        contact_input = self._nerd.contact_input
        if contact_input is not None and contact_input.reads_contacts:
            if (
                context.contacts is None
                or context.contacts.rigid_contact_max <= 0
                or context.contacts.rigid_contact_body_pair_reduced
            ):
                raise ValueError(
                    "newton_neural ContactInputSet requires an external Newton collision "
                    "pipeline without body-pair contact reduction"
                )
        solver = SolverNeRD(
            model,
            self._nerd,
            articulation=self._articulation,
            precision=self._precision,
            compile=self._compile,
            use_cuda_graph=self._use_cuda_graph,
        )
        scene_fingerprint = _physics_fingerprint(model, solver.binding)
        fingerprint = self._nerd.metadata.get("embodichain_physics_sha256")
        if fingerprint is not None and fingerprint != scene_fingerprint:
            raise ValueError(
                "newton_neural checkpoint dynamics parameters differ from the scene"
            )
        # Standalone SolverNeRD only advances the selected articulation. Check
        # this once at construction so ordinary dynamic objects cannot freeze.
        dynamic = (model.body_flags.numpy() & int(newton.BodyFlags.DYNAMIC)) != 0
        dynamic[solver.binding.body_ids.numpy().ravel()] = False
        if dynamic.any():
            others = [model.body_label[i] for i in np.flatnonzero(dynamic)[:4]]
            raise ValueError(
                f"newton_neural cannot advance bodies outside its selected robots: {others}"
            )

        @contextmanager
        def _preserve_state() -> Iterator[None]:
            snapshot = solver.stepper.export_history()
            try:
                yield
            finally:
                solver.stepper.import_history(snapshot)

        def _close() -> None:
            work = getattr(solver, "_work", None)
            if work is not None:
                clear = getattr(work, "clear", None)
                if callable(clear):
                    clear()
                else:
                    graphs = getattr(work, "_graphs", None)
                    if isinstance(graphs, dict):
                        graphs.clear()
            self._nerd = None

        return NewtonSolverExtension(
            native_solver=solver,
            capabilities=self.capabilities,
            close=_close,
            preserve_state=_preserve_state,
        )
