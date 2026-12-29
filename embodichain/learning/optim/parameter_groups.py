# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Bind optimizer parameters to stable names and validate their saved ordering."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
from torch import nn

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


def validate_parameter_groups(
    optimizer: torch.optim.Optimizer, state: Mapping[str, Any]
) -> None:
    """Check ordered IDs, names and the static options of bound parameter groups.

    Args:
        optimizer: Live optimizer before applying any saved values.
        state: Candidate optimizer state. Schedules own the learning rate.
    """
    groups = state.get("param_groups", ())
    current = optimizer.state_dict()["param_groups"]
    if len(groups) != len(current) or not isinstance(state.get("state"), Mapping):
        raise ValueError("Incompatible optimizer parameter groups or state")
    for saved, actual, live in zip(
        groups, current, optimizer.param_groups, strict=True
    ):
        if any(saved.get(key) != actual.get(key) for key in ("params", "param_names")):
            raise ValueError("Incompatible optimizer parameter layout")
        if "param_names" not in actual:
            continue
        if "lr" not in saved:
            raise ValueError("Missing optimizer parameter lr")
        for index, parameter in zip(actual["params"], live["params"], strict=True):
            slots = state["state"].get(index, {})
            for name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer"):
                if name in slots and (
                    not isinstance(slots[name], torch.Tensor)
                    or slots[name].shape != parameter.shape
                ):
                    raise ValueError(f"Incompatible optimizer state shape for {name}")
        for key in (saved.keys() | actual.keys()) - {
            "params",
            "param_names",
            "lr",
            "initial_lr",
        }:
            if key not in saved or key not in actual or saved[key] != actual[key]:
                raise ValueError(f"Incompatible optimizer parameter {key}")
