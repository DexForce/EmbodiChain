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
"""Holdout protocols shared by training reports and frozen policy evaluation."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

__all__: list[str] = []

_COUNT = 256
_SEED = 11
# Original reset stream, control horizon, training variant and digest of the
# 256 initial states (also the goals for cube). The replay generates its own
# states. No archived trajectory or score is an input to the simulation.
_PROTOCOLS = {
    "gear": (
        810036,
        150,
        "original",
        "1fb594d0af26dc589aa032b8a5e42d5131176396dadc547e42550798c4d1c7bd",
    ),
    "forge_gear": (
        1400127,
        150,
        "r14",
        "f3c1ab0c0e759c14e56f5eb048184df18e7dda7a9d8ebdd88221ec72375457e4",
    ),
    "ur10e_140": (
        810036,
        200,
        "original",
        "74f4f85ca8e959e760a300147296d932790d6284541091c355690a3a70e22d00",
    ),
    "ur10e_85": (
        810036,
        200,
        "original",
        "5bc13ca40608cdbc4a29fe991e70efc82db35258b559589d4f547efd48ecb11d",
    ),
    "rizon4s": (
        810036,
        200,
        "original",
        "5872b98e24ac1e5eec7f9872e14653ecb0da8d2edffb1b8c1f98151ef9e6a932",
    ),
    "pin": (
        2600122,
        150,
        "coordinated_assembly",
        "58d2132fbfb5bafc5df273e5123760dc10d4300e4821ea821cb552261063b953",
    ),
    "forge_pin": (
        810036,
        150,
        "original",
        "622715bdb67bfb14ef3d18c9ca8ab081658fdbe7254e1f89659ac10f42d47702",
    ),
    "nut": (
        2100122,
        450,
        "refined_assembly",
        "1b105fc455ea214eb475f41d4a901bf9cb06451cdc17e60417955e6cd6ee1c3e",
    ),
    "forge_nut": (
        2600122,
        600,
        "coordinated_assembly",
        "6f6907d9cd4ec32a8dab9f010d1d5fbbdcf32383154e216def1433e97f8547cf",
    ),
    "automate": (
        2100122,
        150,
        "refined_assembly",
        "fc0c570a36761d63a3ddb65b64d1d025634a4c4c7e58bd1b2377676a258fe30e",
    ),
    "disassemble": (
        2100122,
        150,
        "refined_assembly",
        "191a6eb2662fba96027b2f72a372d9a336ace2708a2553fab58b305fb680bd3d",
    ),
    "nist": (
        810036,
        350,
        "r13",
        "d8d3d96a088f09120d60176499e57a92bad0999fe28ad32da0cde1c21457ccda",
    ),
    "cube": (
        1500128,
        250,
        "legacy_resolve",
        "1ea0a43aa7785757f87f73e9f97a4b7ddbc2a2757dc35f748edf803a6b29c416",
    ),
    "openarm": (
        810036,
        250,
        "original",
        "ddbb239e3a63eafd1c41f7b61706e4d7285d7d5a8e8ee78c8237d9ca9092af34",
    ),
    "sheet": (
        810036,
        150,
        "original",
        "660bd605e60185c0a8dede1c650179730c9aa5fd67f433ca0425096da33bbaca",
    ),
}


def _verify_holdout(task: str, archive: Any, recorded: str) -> str:
    """Compare the sampled initial state and, for the cube, its requested goal."""
    fields = ("initial_state", "initial_goal") if task == "cube" else ("initial",)
    sha = hashlib.sha256()
    for key in fields:
        sha.update(archive[key].tobytes())
    digest = sha.hexdigest()
    if digest != _PROTOCOLS[task][3] or recorded != digest:
        raise ValueError(f"Initial-state digest mismatch for {task}: {digest}")
    return digest


def _shared_parts(part: np.ndarray) -> np.ndarray:
    """Require the exact per-scene assignment before selecting nine NIST presets."""
    names = [
        f"{shape}{d}"
        for shape in ("round", "rectangular", "nut")
        for d in (4, 8, 12, 16)
    ]
    if not np.array_equal(part, np.resize(names, _COUNT)):
        raise ValueError("Unexpected NIST part mix")
    return np.isin(part, ["nut4", "nut8", "nut12"], invert=True)


def _release_mask(folder: Path, initial: np.ndarray) -> np.ndarray:
    with np.load(folder / "seat.npz", allow_pickle=False) as seat:
        if not np.array_equal(initial, seat["initial"]) or seat["valid"].shape != (
            250,
            _COUNT,
        ):
            raise ValueError(
                "Opening and policy evaluation must have the same state and horizon"
            )
        held = seat["valid"][142:].all(0) & (seat["peak"] <= seat["limit"])
        passed = (
            held
            & seat["safe"]
            & seat["clear"]
            & seat["aligned"]
            & seat["supported"]
            & seat["stable"]
        )
        if not np.array_equal(held, seat["held"]) or not np.array_equal(
            passed, seat["passed"]
        ):
            raise ValueError("Release gate disagreement")
        return passed
