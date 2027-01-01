# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Shared optimizer and LR-scheduler construction across RL and supervised learners."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import torch
from torch import nn

from .config import LRSchedulerCfg, OptimizerCfg
from .muon import HiddenMuon, enable_muon_graph

__all__ = [
    "bind_scheduler_horizon",
    "build_lr_scheduler",
    "build_optimizer",
    "coerce_lr_scheduler_cfg",
    "coerce_optimizer_cfg",
    "get_registered_lr_scheduler_names",
    "get_registered_optimizer_names",
    "scheduler_needs_horizon",
]

_OPTIMIZER_REGISTRY: dict[str, type[torch.optim.Optimizer]] = {
    "adam": torch.optim.Adam,
    "adamw": torch.optim.AdamW,
    "sgd": torch.optim.SGD,
    "rmsprop": torch.optim.RMSprop,
}

_MUON_BASE_OPTIMIZERS: dict[str, type[torch.optim.Adam | torch.optim.AdamW]] = {
    "adam": torch.optim.Adam,
    "adamw": torch.optim.AdamW,
}

_HORIZON_KEYS: dict[str, str] = {
    "linear": "total_iters",
    "cosine": "T_max",
}


def _build_linear(
    optimizer: torch.optim.Optimizer, kwargs: dict[str, Any]
) -> torch.optim.lr_scheduler.LRScheduler:
    if "total_iters" not in kwargs:
        raise ValueError(
            "linear scheduler requires kwargs['total_iters'] "
            "(or bind it via BaseAlgorithm.bind_schedule)."
        )
    kwargs.setdefault("start_factor", 1.0)
    kwargs.setdefault("end_factor", 0.0)
    return torch.optim.lr_scheduler.LinearLR(optimizer, **kwargs)


def _build_cosine(
    optimizer: torch.optim.Optimizer, kwargs: dict[str, Any]
) -> torch.optim.lr_scheduler.LRScheduler:
    if "T_max" not in kwargs:
        raise ValueError(
            "cosine scheduler requires kwargs['T_max'] "
            "(or bind it via BaseAlgorithm.bind_schedule)."
        )
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, **kwargs)


def _build_step(
    optimizer: torch.optim.Optimizer, kwargs: dict[str, Any]
) -> torch.optim.lr_scheduler.LRScheduler:
    if "step_size" not in kwargs:
        raise ValueError("step scheduler requires kwargs['step_size'].")
    return torch.optim.lr_scheduler.StepLR(optimizer, **kwargs)


def _build_exponential(
    optimizer: torch.optim.Optimizer, kwargs: dict[str, Any]
) -> torch.optim.lr_scheduler.LRScheduler:
    if "gamma" not in kwargs:
        raise ValueError("exponential scheduler requires kwargs['gamma'].")
    return torch.optim.lr_scheduler.ExponentialLR(optimizer, **kwargs)


_SCHEDULER_BUILDERS: dict[
    str,
    Callable[
        [torch.optim.Optimizer, dict[str, Any]], torch.optim.lr_scheduler.LRScheduler
    ],
] = {
    "linear": _build_linear,
    "cosine": _build_cosine,
    "step": _build_step,
    "exponential": _build_exponential,
}


def get_registered_optimizer_names() -> list[str]:
    """Return all supported optimizer names in sorted order."""
    return sorted((*_OPTIMIZER_REGISTRY, "muon"))


def get_registered_lr_scheduler_names() -> list[str]:
    """Return all supported learning-rate scheduler names in sorted order."""
    return sorted(_SCHEDULER_BUILDERS)


def coerce_optimizer_cfg(
    value: OptimizerCfg | Mapping[str, Any] | None,
) -> OptimizerCfg:
    """Normalize a config object, mapping, or ``None`` to :class:`OptimizerCfg`."""
    if value is None:
        return OptimizerCfg()
    if isinstance(value, OptimizerCfg):
        return value
    if isinstance(value, Mapping):
        return OptimizerCfg(**dict(value))
    raise TypeError(f"Expected OptimizerCfg or mapping, got {type(value)!r}.")


def coerce_lr_scheduler_cfg(
    value: LRSchedulerCfg | Mapping[str, Any] | None,
) -> LRSchedulerCfg:
    """Normalize a config object, mapping, or ``None`` to :class:`LRSchedulerCfg`."""
    if value is None:
        return LRSchedulerCfg()
    if isinstance(value, LRSchedulerCfg):
        return value
    if isinstance(value, Mapping):
        return LRSchedulerCfg(**dict(value))
    raise TypeError(f"Expected LRSchedulerCfg or mapping, got {type(value)!r}.")


def scheduler_needs_horizon(cfg: LRSchedulerCfg | Mapping[str, Any] | None) -> bool:
    """Return whether ``cfg`` requires binding a total-update horizon."""
    cfg = coerce_lr_scheduler_cfg(cfg)
    if cfg.name is None:
        return False
    horizon_key = _HORIZON_KEYS.get(cfg.name.lower())
    return horizon_key is not None and horizon_key not in dict(cfg.kwargs)


def bind_scheduler_horizon(
    cfg: LRSchedulerCfg | Mapping[str, Any] | None,
    total_updates: int,
) -> LRSchedulerCfg:
    """Fill ``total_iters`` / ``T_max`` from the training update budget."""
    cfg = coerce_lr_scheduler_cfg(cfg)
    if cfg.name is None:
        return cfg
    horizon_key = _HORIZON_KEYS.get(cfg.name.lower())
    if horizon_key is None:
        return cfg
    kwargs = dict(cfg.kwargs)
    kwargs.setdefault(horizon_key, total_updates)
    return LRSchedulerCfg(name=cfg.name, kwargs=kwargs)


def _maybe_enable_fused_adam(
    params_list: Sequence[nn.Parameter], opt_kwargs: dict[str, Any]
) -> None:
    if (
        params_list
        and "fused" not in opt_kwargs
        and "foreach" not in opt_kwargs
        and "differentiable" not in opt_kwargs
        and all(p.is_cuda and p.is_floating_point() for p in params_list)
        and len({p.device for p in params_list}) == 1
    ):
        opt_kwargs["fused"] = True


def _unwrap_module(module: nn.Module) -> nn.Module:
    while isinstance(
        module,
        (torch.nn.parallel.DistributedDataParallel, nn.DataParallel),
    ):
        module = module.module
    return module


def _normalize_root_modules(
    modules: nn.Module | Iterable[nn.Module] | None,
) -> tuple[nn.Module, ...]:
    if modules is None:
        raise ValueError(
            "Optimizer 'muon' requires 'modules' to identify nn.Linear weights."
        )
    if isinstance(modules, nn.Module):
        raw: tuple[nn.Module, ...] = (modules,)
    elif isinstance(modules, Iterable) and not isinstance(modules, (str, bytes)):
        raw = tuple(modules)
    else:
        raise TypeError(
            "Expected nn.Module or iterable of nn.Module for 'modules', "
            f"got {type(modules)!r}."
        )
    if not raw or not all(isinstance(module, nn.Module) for module in raw):
        raise ValueError(
            "Optimizer 'muon' requires a non-empty sequence of nn.Module instances."
        )
    return tuple(_unwrap_module(module) for module in raw)


def _expand_optimization_modules(
    module: nn.Module, *, _seen: set[int] | None = None
) -> list[nn.Module]:
    seen = set() if _seen is None else _seen
    module = _unwrap_module(module)
    if id(module) in seen:
        return []
    seen.add(id(module))
    hook = getattr(module, "_optimization_modules", None)
    if callable(hook):
        expanded: list[nn.Module] = []
        for child in hook():
            if not isinstance(child, nn.Module):
                raise TypeError(
                    f"{type(module).__name__}._optimization_modules() must yield "
                    f"nn.Module instances, got {type(child)!r}."
                )
            expanded.extend(_expand_optimization_modules(child, _seen=seen))
        return expanded
    return [module]


def _select_muon_linear_weights(
    net: nn.Module, *, include_input_layer: bool = False
) -> list[nn.Parameter]:
    linear_weights = [m.weight for m in net.modules() if isinstance(m, nn.Linear)]
    selected = linear_weights[:-1] if include_input_layer else linear_weights[1:-1]
    return [weight for weight in selected if weight.requires_grad]


def _resolve_muon_networks(
    modules: nn.Module | Iterable[nn.Module] | None,
    params_list: Sequence[nn.Parameter],
    targets: Sequence[str] | None,
    *,
    include_input_layer: bool = False,
) -> list[nn.Module]:
    roots = _normalize_root_modules(modules)
    param_ids = {id(parameter) for parameter in params_list}
    min_layers = 2 if include_input_layer else 3
    scope_desc = "input/hidden" if include_input_layer else "interior"

    if targets is not None:
        if (
            isinstance(targets, (str, bytes))
            or not isinstance(targets, Sequence)
            or not targets
            or not all(isinstance(item, str) and item for item in targets)
        ):
            raise ValueError(
                "muon kwargs['targets'] must be a non-empty sequence of "
                "submodule paths."
            )
        resolved: list[nn.Module] = []
        seen_ids: set[int] = set()
        for target in targets:
            matches: list[nn.Module] = []
            for root in roots:
                try:
                    matches.append(root.get_submodule(target))
                except AttributeError:
                    continue
            if not matches:
                raise ValueError(f"Unknown muon target submodule '{target}'.")
            if len(matches) > 1:
                raise ValueError(f"Ambiguous muon target submodule '{target}'.")
            expanded = _expand_optimization_modules(matches[0])
            if not any(
                _select_muon_linear_weights(
                    net, include_input_layer=include_input_layer
                )
                for net in expanded
            ):
                raise ValueError(
                    f"muon target '{target}' has no {scope_desc} nn.Linear "
                    f"weights (requires at least {min_layers} nn.Linear layers)."
                )
            for net in expanded:
                if id(net) not in seen_ids:
                    seen_ids.add(id(net))
                    resolved.append(net)
        return resolved

    expanded_all: list[nn.Module] = []
    seen_expand: set[int] = set()
    for root in roots:
        expanded_all.extend(_expand_optimization_modules(root, _seen=seen_expand))

    owned = [
        net
        for net in expanded_all
        if any(id(parameter) in param_ids for parameter in net.parameters())
    ]
    if not any(
        _select_muon_linear_weights(net, include_input_layer=include_input_layer)
        for net in owned
    ):
        raise ValueError(
            f"Optimizer 'muon' found no {scope_desc} nn.Linear weights in the "
            f"supplied modules (each target network requires at least {min_layers} "
            "nn.Linear layers)."
        )
    return owned


def _build_muon(
    params_list: list[nn.Parameter],
    opt_cfg: OptimizerCfg,
    opt_kwargs: dict[str, Any],
    modules: nn.Module | Iterable[nn.Module] | None,
) -> HiddenMuon:
    if not params_list:
        raise ValueError("Optimizer 'muon' received an empty parameter list.")

    base_optimizer = opt_kwargs.pop("base_optimizer", "adam")
    if (
        not isinstance(base_optimizer, str)
        or base_optimizer.lower() not in _MUON_BASE_OPTIMIZERS
    ):
        available = ", ".join(sorted(_MUON_BASE_OPTIMIZERS))
        raise ValueError(
            f"Unsupported muon base_optimizer {base_optimizer!r}. "
            f"Available: {available}"
        )
    base_cls = _MUON_BASE_OPTIMIZERS[base_optimizer.lower()]

    adam_lr = opt_kwargs.pop("adam_lr", None)
    if adam_lr is None:
        base_lr = opt_cfg.learning_rate
    else:
        if (
            isinstance(adam_lr, bool)
            or not isinstance(adam_lr, (int, float))
            or not math.isfinite(adam_lr)
            or adam_lr < 0.0
        ):
            raise ValueError(
                "muon kwargs['adam_lr'] must be a finite non-negative number."
            )
        base_lr = float(adam_lr)

    momentum = opt_kwargs.pop("momentum", 0.95)
    nesterov = opt_kwargs.pop("nesterov", True)
    if not isinstance(nesterov, bool):
        raise TypeError("muon kwargs['nesterov'] must be a boolean.")

    ns_coefficients_raw = opt_kwargs.pop("ns_coefficients", (3.4445, -4.775, 2.0315))
    if (
        isinstance(ns_coefficients_raw, (str, bytes))
        or not isinstance(ns_coefficients_raw, Sequence)
        or len(ns_coefficients_raw) != 3
        or any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            for v in ns_coefficients_raw
        )
    ):
        raise ValueError(
            "muon kwargs['ns_coefficients'] must be a 3-element sequence "
            "of finite numbers."
        )
    ns_coefficients = (
        float(ns_coefficients_raw[0]),
        float(ns_coefficients_raw[1]),
        float(ns_coefficients_raw[2]),
    )

    ns_steps = opt_kwargs.pop("ns_steps", 5)
    if isinstance(ns_steps, bool) or not isinstance(ns_steps, int) or ns_steps < 1:
        raise ValueError("muon kwargs['ns_steps'] must be a positive integer.")

    muon_weight_decay = opt_kwargs.pop("muon_weight_decay", 0.0)
    muon_eps = opt_kwargs.pop("muon_eps", 1e-7)
    adjust_lr_fn = opt_kwargs.pop("adjust_lr_fn", "match_rms_adamw")
    targets = opt_kwargs.pop("targets", None)

    include_input_layer = opt_kwargs.pop("include_input_layer", False)
    if not isinstance(include_input_layer, bool):
        raise TypeError("muon kwargs['include_input_layer'] must be a boolean.")

    cuda_graph = opt_kwargs.pop("cuda_graph", False)
    if not isinstance(cuda_graph, bool):
        raise TypeError("muon kwargs['cuda_graph'] must be a boolean.")

    networks = _resolve_muon_networks(
        modules,
        params_list,
        targets,
        include_input_layer=include_input_layer,
    )
    _maybe_enable_fused_adam(params_list, opt_kwargs)
    base_opt = base_cls(params_list, lr=base_lr, **opt_kwargs)
    optimizer = HiddenMuon(
        networks,
        base_opt,
        muon_lr=opt_cfg.learning_rate,
        weight_decay=muon_weight_decay,
        momentum=momentum,
        nesterov=nesterov,
        ns_coefficients=ns_coefficients,
        eps=muon_eps,
        ns_steps=ns_steps,
        adjust_lr_fn=adjust_lr_fn,
        include_input_layer=include_input_layer,
    )
    if cuda_graph:
        enable_muon_graph(optimizer)
    return optimizer


def build_optimizer(
    parameters: Iterable[torch.nn.Parameter],
    cfg: OptimizerCfg | Mapping[str, Any] | None = None,
    *,
    modules: nn.Module | Iterable[nn.Module] | None = None,
) -> torch.optim.Optimizer:
    """Build a registered optimizer from ``cfg``.

    Args:
        parameters: Trainable parameters owned by the optimizer.
        cfg: Optimizer configuration object, mapping, or ``None`` for defaults.
        modules: Owning module or sequence of modules. Required when
            ``cfg.name == "muon"`` so interior ``nn.Linear`` weights can
            be separated from input/output layers and non-linear parameters.
            Ignored by flat optimizers.

    Returns:
        Instantiated PyTorch optimizer (or :class:`HiddenMuon`).
    """
    opt_cfg = coerce_optimizer_cfg(cfg)
    key = opt_cfg.name.lower()
    if key not in _OPTIMIZER_REGISTRY and key != "muon":
        available = ", ".join(get_registered_optimizer_names())
        raise ValueError(
            f"Unsupported optimizer '{opt_cfg.name}'. Available: {available}"
        )
    params_list = list(parameters)
    opt_kwargs = dict(opt_cfg.kwargs)
    if "lr" in opt_kwargs:
        raise ValueError(
            "Pass learning rate via OptimizerCfg.learning_rate, not kwargs['lr']."
        )
    if key == "muon":
        return _build_muon(params_list, opt_cfg, opt_kwargs, modules)
    if key in {"adam", "adamw"}:
        _maybe_enable_fused_adam(params_list, opt_kwargs)
    return _OPTIMIZER_REGISTRY[key](params_list, lr=opt_cfg.learning_rate, **opt_kwargs)


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: LRSchedulerCfg | Mapping[str, Any] | None,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """Build a scheduler, or ``None`` when ``name`` is unset."""
    cfg = coerce_lr_scheduler_cfg(cfg)
    if cfg.name is None:
        return None
    key = cfg.name.lower()
    builder = _SCHEDULER_BUILDERS.get(key)
    if builder is None:
        available = ", ".join(get_registered_lr_scheduler_names())
        raise ValueError(
            f"Unsupported lr_scheduler '{cfg.name}'. Available: {available}"
        )
    return builder(optimizer, dict(cfg.kwargs))
