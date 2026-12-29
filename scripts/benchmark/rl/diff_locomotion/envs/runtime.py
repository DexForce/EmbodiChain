# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
# ----------------------------------------------------------------------------
"""Runtime checks for the solver settings used by the benchmark."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dexsim.engine.newton_physics import MuJoCoAdjointCfg

__all__ = ["build_adjoint", "is_cuda_oom", "runtime_versions"]


def build_adjoint(
    *,
    precision: str = "fp32_refined",
    trainable_params: tuple[str, ...] = (),
    mesh_contact_mode: str = "manifold",
    unsupported_pair_policy: str = "warn",
    use_forward_cuda_graph: bool = True,
    hfield_contact_mode: str = "manifold",
    deterministic: bool = False,
    check_residual: bool = False,
) -> MuJoCoAdjointCfg:
    """Create the actual solver configuration, including keyword overrides.

    Args:
        precision: Arithmetic used by the forward and backward solves.
        trainable_params: Batched model parameters used for perturbations.
        mesh_contact_mode: Contact model for meshes.
        unsupported_pair_policy: Handling of unsupported contact pairs.
        use_forward_cuda_graph: Capture the forward solve.
        hfield_contact_mode: Requested heightfield contact model.
        deterministic: Request deterministic contact ordering.
        check_residual: Enable solver residual diagnostics.

    Returns:
        A configuration with the requested ordering and heightfield behavior.
    """
    from dexsim.engine.newton_physics import MuJoCoAdjointCfg

    try:
        cfg = MuJoCoAdjointCfg.for_rl(
            precision=precision,
            trainable_params=trainable_params,
            params_batched=True,
            mesh_contact_mode=mesh_contact_mode,
            unsupported_pair_policy=unsupported_pair_policy,
            use_forward_cuda_graph=use_forward_cuda_graph,
            deterministic=deterministic,
            hfield_contact_mode=hfield_contact_mode,
            check_residual=check_residual,
        )
    except TypeError as error:
        raise RuntimeError(
            "The locomotion benchmark needs a DexSim build supporting deterministic "
            f"and hfield_contact_mode in MuJoCoAdjointCfg.for_rl. Backend error: {error}"
        ) from error
    if (
        getattr(cfg, "deterministic", None) != deterministic
        or getattr(cfg, "hfield_contact_mode", None) != hfield_contact_mode
    ):
        raise RuntimeError(
            "The installed solver ignored ordering or heightfield settings."
        )
    return cfg


def runtime_versions() -> dict[str, str]:
    """Record the engine build and package versions.

    Returns:
        Version strings reported by the loaded modules.
    """
    import dexsim
    import mujoco
    import torch

    import embodichain

    try:
        from dexsim._build_config import _build_config
    except ImportError:
        _build_config = {}
    return {
        "dexsim": str(
            _build_config.get("VERSION", getattr(dexsim, "__version__", "unknown"))
        ),
        "dexsim_build": str(_build_config.get("DEVHASH", "unknown")),
        "embodichain": str(getattr(embodichain, "__version__", "unknown")),
        "mujoco": str(mujoco.__version__),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
    }


def is_cuda_oom(error: BaseException | str) -> bool:
    """Recognize CUDA allocation failures in a runner or a probe subprocess.

    Args:
        error: Exception or captured error output.

    Returns:
        Whether PyTorch or Warp reported a device allocation failure.
    """
    import torch

    if isinstance(error, torch.cuda.OutOfMemoryError):
        return True
    if not isinstance(error, (RuntimeError, str)):
        return False
    # Warp can put the CUDA error code on stderr and only the allocator
    # request in the Python exception. Keep the CUDA device in the match.
    message = str(error).lower()
    return (
        message.strip() in {"out of memory", "runtimeerror: out of memory"}
        or "outofmemoryerror:" in message
        or "cuda out of memory" in message
        or "cuda error: out of memory" in message
        or "warp cuda error 2: out of memory" in message
        or re.search(r"failed to allocate \d+ bytes on device 'cuda:\d+'", message)
        is not None
    )
