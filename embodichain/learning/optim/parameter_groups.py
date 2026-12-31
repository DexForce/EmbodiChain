# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Bind optimizer parameters to stable names and validate their saved ordering."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

from .muon import HiddenMuon

__all__ = ["bind_parameters", "validate_parameter_groups"]


def bind_parameters(module: nn.Module, optimizer: torch.optim.Optimizer) -> None:
    """Require exact ownership and persist names in optimizer update order.

    Args:
        module: Module owning all trainable parameters of this optimizer.
        optimizer: Optimizer to annotate before training or restoring state.
    """
    names = {
        param: name for name, param in module.named_parameters() if param.requires_grad
    }
    params = [p for group in optimizer.param_groups for p in group["params"]]
    if len(params) != len(names) or set(params) != names.keys():
        raise ValueError("Optimizer must own each trainable parameter exactly once")
    for group in optimizer.param_groups:
        group["param_names"] = [names[p] for p in group["params"]]


def _validate_step(step: Any) -> None:
    # Native optimizers accept legacy numeric steps and current scalar tensors.
    if isinstance(step, torch.Tensor):
        if step.ndim != 0 or step.layout != torch.strided or step.is_meta:
            raise ValueError("Optimizer step must be a scalar")
        step = step.item()
    if (
        type(step) not in (int, float)
        or step < 0
        or (isinstance(step, float) and not step.is_integer())
    ):
        raise ValueError("Optimizer step must be a finite nonnegative integer")


def _validate_options(saved: Mapping[str, Any], actual: Mapping[str, Any]) -> None:
    if "lr" not in saved:
        raise ValueError("Missing optimizer parameter lr")
    # OneCycleLR and CyclicLR install these bounds on the live groups when
    # cycling momentum. Only beta1 (or SGD momentum) is scheduled.
    cycling = {"base_momentum", "max_momentum"} <= actual.keys()
    for key in (saved.keys() | actual.keys()) - {
        "params",
        "param_names",
        "lr",
        "initial_lr",
    }:
        if key not in saved or key not in actual:
            raise ValueError(f"Incompatible optimizer parameter {key}")
        value, expected = saved[key], actual[key]
        if cycling and key == "betas":
            compatible = (
                isinstance(value, tuple)
                and len(value) == 2
                and isinstance(value[0], (int, float))
                and 0 <= value[0] < 1
                and value[1] == expected[1]
            )
        elif cycling and key == "momentum":
            compatible = isinstance(value, (int, float)) and 0 <= value < float("inf")
        else:
            compatible = value == expected
        if not compatible:
            raise ValueError(f"Incompatible optimizer parameter {key}")


def validate_parameter_groups(
    optimizer: torch.optim.Optimizer, state: Mapping[str, Any]
) -> None:
    """Check ordered IDs, names and the static options of bound parameter groups.

    Args:
        optimizer: Live optimizer before applying any saved values.
        state: Candidate optimizer state. Schedules own the learning rate and
            optionally the cycling momentum.
    """
    kind = type(optimizer)
    groups = state.get("param_groups", ())
    current = optimizer.state_dict()["param_groups"]
    if len(groups) != len(current) or not isinstance(state.get("state"), Mapping):
        raise ValueError("Incompatible optimizer parameter groups or state")
    for saved, actual, live in zip(
        groups, current, optimizer.param_groups, strict=True
    ):
        if any(saved.get(key) != actual.get(key) for key in ("params", "param_names")):
            raise ValueError("Incompatible optimizer parameter layout")
        # HiddenMuon owns one native Muon group and one native Adam/AdamW group.
        # Other optimizers can have their own slot layouts, even with betas.
        if kind is HiddenMuon:
            if ("betas" in saved) != ("betas" in actual):
                raise ValueError("Incompatible HiddenMuon parameter group layout")
            if "betas" in actual and bool(
                saved.get("decoupled_weight_decay", False)
            ) != bool(actual.get("decoupled_weight_decay", False)):
                raise ValueError(
                    "Incompatible HiddenMuon base optimizer (Adam vs AdamW)"
                )
        adam = kind in (torch.optim.Adam, torch.optim.AdamW) or (
            kind is HiddenMuon and "betas" in actual
        )
        if (
            not adam
            and "param_names" not in actual
            and kind not in (HiddenMuon, torch.optim.SGD, torch.optim.RMSprop)
        ):
            continue
        required = {"step", "exp_avg", "exp_avg_sq"}
        if type(optimizer) is torch.optim.RMSprop:
            required = {"step", "square_avg"}
            if actual["momentum"]:
                required.add("momentum_buffer")
            if actual["centered"]:
                required.add("grad_avg")
        if actual.get("amsgrad"):
            required.add("max_exp_avg_sq")
        for index, parameter in zip(actual["params"], live["params"], strict=True):
            slots = state["state"].get(index, {})
            if not isinstance(slots, Mapping):
                raise ValueError("Incompatible optimizer parameter state")
            # Adam allocates moments lazily when a parameter first gets a gradient.
            if slots and (adam or type(optimizer) is torch.optim.RMSprop):
                if missing := required - slots.keys():
                    label = "Adam" if adam else "RMSprop"
                    raise ValueError(
                        f"Missing {label} optimizer state: {sorted(missing)}"
                    )
                _validate_step(slots["step"])
            for name in (
                "exp_avg",
                "exp_avg_sq",
                "max_exp_avg_sq",
                "momentum_buffer",
                "square_avg",
                "grad_avg",
            ):
                if name in slots and (
                    not isinstance(slots[name], torch.Tensor)
                    or slots[name].shape != parameter.shape
                ):
                    raise ValueError(f"Incompatible optimizer state shape for {name}")
        if "param_names" in actual:
            _validate_options(saved, actual)
