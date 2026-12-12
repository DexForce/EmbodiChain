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

"""DexSim admission and configuration for the optional upstream Newton solver."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import math
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import NewtonSolverContext, NewtonSolverExtension

__all__: list[str] = []

_OPTIONS = {"checkpoint", "articulation", "precision", "compile", "use_cuda_graph"}


def _physics_fingerprint(model: Any, binding: Any) -> str:
    """Hash nominal dynamics parameters in one world, independent of batch size."""
    import numpy as np

    body_ids = binding.body_ids.numpy()[0]
    dof_ids = binding.joint_dof_ids[0]
    shape_ids = np.flatnonzero(model.shape_world.numpy() <= 0)
    groups = (
        (("body_mass", "body_inertia", "body_com"), body_ids),
        (
            (
                "joint_target_ke",
                "joint_target_kd",
                "joint_effort_limit",
                "joint_armature",
                "joint_friction",
                "joint_limit_lower",
                "joint_limit_upper",
                "joint_target_mode",
            ),
            dof_ids,
        ),
        (
            (
                "shape_type",
                "shape_scale",
                "shape_transform",
                "shape_margin",
                "shape_gap",
                "shape_material_mu",
                "shape_material_ke",
                "shape_material_kd",
                "shape_material_kf",
                "shape_material_restitution",
                "shape_material_mu_torsional",
                "shape_material_mu_rolling",
                "shape_flags",
            ),
            shape_ids,
        ),
        (("gravity",), slice(0, 1)),
    )
    digest = hashlib.sha256()
    for fields, ids in groups:
        for name in fields:
            values = getattr(model, name).numpy()[ids]
            digest.update(f"{name} {values.dtype} {values.shape}\n".encode())
            digest.update(values.tobytes())
    return digest.hexdigest()


class _NewtonNeuralProvider:
    """Bind an upstream state-increment checkpoint to one finalized Newton model."""

    def register_custom_attributes(
        self, builder: Any, options: Mapping[str, Any]
    ) -> None:
        """Load the checkpoint on CPU and declare its exact control channels."""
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
                "package. Install it using examples/learning/newton_neural/README.md."
            ) from exc

        from dexsim.engine.newton_physics import NewtonSolverCapabilities

        self._precision = Precision(options.get("precision", "fp32"))
        self._nerd = NeRDBase.load(Path(checkpoint).expanduser(), device="cpu").eval()
        if not isinstance(self._nerd.prediction, PredictionStateIncrement):
            raise ValueError("newton_neural requires a state-increment checkpoint")
        if not isinstance(self._nerd.system, SystemArticulation):
            raise ValueError("newton_neural requires a SystemArticulation checkpoint")
        self.capabilities = NewtonSolverCapabilities(
            reset=True,
            external_wrenches=False,
            supported_control_fields=self._nerd.system.spec.control,
            runtime_controls=False,
        )

    def create(
        self, context: NewtonSolverContext, options: Mapping[str, Any]
    ) -> NewtonSolverExtension:
        """Admit the scene and use the upstream solver for step and reset."""
        del options
        from dexsim.engine.newton_physics import NewtonSolverExtension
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
        fingerprint = self._nerd.metadata.get("embodichain_physics_sha256")
        if fingerprint is not None and fingerprint != _physics_fingerprint(
            model, solver.binding
        ):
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
        return NewtonSolverExtension(solver, self.capabilities)
