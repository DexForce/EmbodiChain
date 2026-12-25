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

"""Versioned multi-arm calibration data and deterministic episode draws."""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence, Mapping

from ._binding import CalibrationBinding

import numpy as np
import torch

from embodichain.compute.calibration import (
    factor_covariance,
    fixed_distance_bases,
    pose_delta,
)

__all__ = ["CalibrationProfile"]


def _array(value: Any, shape: tuple[int, ...], field: str) -> torch.Tensor:
    result = torch.tensor(value, dtype=torch.float64)
    if result.shape != shape or not torch.isfinite(result).all():
        raise ValueError(f"{field} requires finite values with shape {shape}")
    return result


def _pose(value: Any, field: str) -> torch.Tensor:
    matrix = _array(value, (4, 4), field)
    r = matrix[:3, :3]
    if (
        not torch.allclose(r.T @ r, torch.eye(3, dtype=r.dtype), atol=1e-7, rtol=1e-6)
        or torch.linalg.det(r) < 0
        or matrix[3].tolist() != [0, 0, 0, 1]
    ):
        raise ValueError(f"{field} must be a rigid transform")
    return matrix


def _name(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Expected a nonempty {field}")
    return value


@dataclass(frozen=True)
class _Arm:
    arm_id: str
    base_link: str
    base: torch.Tensor
    joints: tuple[str, ...]
    nominal_zero: torch.Tensor
    camera_link: str | None
    mount_cv: torch.Tensor | None
    zero: slice
    wrist: slice
    residual: slice


@dataclass(frozen=True)
class _Installation:
    kind: str
    ids: tuple[str, ...]
    block: slice
    distance: float | None = None


class CalibrationProfile:
    """A calibration/1 geometry posterior in metres and radians.

    The ordered arm list defines command and parameter order. Each free arm
    contributes base rotvec/translation, named joint zeros and an optional
    wrist rotvec/translation. An installation's base block occurs only at its
    first arm. Independent camera residuals follow all geometry parameters.
    An optional eef binding adds a separate command group immediately after
    its parent arm, with no extra geometry parameters or encoder correction.
    """

    def __init__(
        self, data: dict[str, Any], *, device: torch.device | str = "cpu"
    ) -> None:
        if data.get("schema") != "embodichain.calibration/1" or data.get("units") != [
            "m",
            "rad",
        ]:
            raise ValueError("Expected embodichain.calibration/1 with units [m, rad]")
        if set(data) - {
            "schema",
            "units",
            "source",
            "arms",
            "constraints",
            "posterior",
            "to_world",
        }:
            raise ValueError(
                "Unsupported calibration fields; supply rigid baselines and constant zeros only"
            )
        self.device = torch.device(device)
        # Accept legacy inline routes, but keep the versioned document free
        # of simulator UIDs, control parts and gripper endpoint names.
        self._legacy_json = json.dumps(
            data, sort_keys=True, allow_nan=False, separators=(",", ":")
        )
        data = json.loads(self._legacy_json)
        arms = data["arms"]
        inline = {}
        for arm in arms:
            row = {k: arm.pop(k) for k in ("robot_uid", "part", "eef") if k in arm}
            camera = arm.get("camera")
            if isinstance(camera, dict) and "uid" in camera:
                row["camera_uid"] = camera.pop("uid")
            if row:
                inline[arm["arm_id"]] = row
        self._json = json.dumps(
            data, sort_keys=True, allow_nan=False, separators=(",", ":")
        )
        self.digest = hashlib.sha256(self._json.encode()).hexdigest()
        self._legacy_digest = hashlib.sha256(self._legacy_json.encode()).hexdigest()
        ids = [_name(a["arm_id"], "arm_id") for a in arms]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError("arm_id values must be unique and nonempty")
        self.to_world = _pose(data.get("to_world", np.eye(4)), "to_world").to(
            self.device
        )
        bases = {a["arm_id"]: _pose(a["base"], "base") for a in arms}
        groups = {}
        for constraint in data.get("constraints", []):
            kind = constraint["type"]
            fields = (
                {"type", "arms", "meters"} if kind == "distance" else {"type", "arms"}
            )
            if set(constraint) != fields or not isinstance(constraint["arms"], list):
                raise ValueError("Unexpected installation constraint fields")
            members = tuple(constraint["arms"])
            if (
                not members
                or len(set(members)) != len(members)
                or not set(members).issubset(ids)
                or set(members).intersection(groups)
            ):
                raise ValueError(
                    "Installation constraints require disjoint, known arm IDs"
                )
            distance = None
            if kind == "distance":
                if len(members) != 2:
                    raise ValueError("A distance needs exactly two arms")
                distance = float(constraint["meters"])
                a, b = (bases[m][:3, 3] for m in members)
                if not (
                    math.isfinite(distance)
                    and distance > 0
                    and math.isclose(
                        float(torch.linalg.vector_norm(a - b)),
                        distance,
                        rel_tol=1e-6,
                        abs_tol=1e-9,
                    )
                ):
                    raise ValueError("Nominal base separation must match distance")
            elif kind not in ("fixed", "anchored"):
                raise ValueError(f"Unsupported installation constraint: {kind}")
            for m in members:
                groups[m] = (kind, members, distance)

        cursor = 0

        def reserve(n: int) -> slice:
            nonlocal cursor
            cursor += n
            return slice(cursor - n, cursor)

        cameras = {}
        layout = {}
        self.installations: list[_Installation] = []
        seen = set()
        for arm in arms:
            if set(arm) - {
                "arm_id",
                "base_link",
                "base",
                "joint_names",
                "zero",
                "camera",
            }:
                raise ValueError(f"Unsupported arm parameters for {arm['arm_id']}")
            key = arm["arm_id"]
            if key not in seen:
                kind, members, distance = groups.get(key, ("free", (key,), None))
                width = {"anchored": 0, "free": 6, "distance": 11, "fixed": 6}[kind]
                self.installations.append(
                    _Installation(kind, members, reserve(width), distance)
                )
                seen.update(members)
            joints = tuple(_name(j, "joint") for j in arm.get("joint_names", []))
            if len(set(joints)) != len(joints):
                raise ValueError(f"Duplicate calibrated joint for {key}")
            zeros = _array(arm.get("zero", [0.0] * len(joints)), (len(joints),), "zero")
            camera = arm.get("camera")
            if camera is not None:
                if set(camera) != {"parent", "mount_cv", "cov_b"}:
                    raise ValueError(
                        "A wrist camera requires parent, mount_cv and cov_b"
                    )
                cameras[key] = factor_covariance(
                    _array(camera["cov_b"], (6, 6), "cov_b"), 6
                )
            layout[key] = (
                joints,
                zeros,
                reserve(len(joints)),
                reserve(6 if camera is not None else 0),
            )

        self.width = cursor
        posterior = data.get("posterior")
        self.factor = None
        self.distribution = None
        if posterior is not None:
            self.shift = _array(posterior["shift"], (cursor,), "shift").to(self.device)
            if posterior.get("kind") == "gaussian":
                cov = _array(posterior["cov_theta"], (cursor, cursor), "cov_theta")
                self.factor = factor_covariance(cov, cursor).to(self.device)
                self.distribution = "joint_gaussian"
            elif posterior.get("kind") == "uniform":
                self.factor = _array(
                    posterior["half_width"], (cursor,), "half_width"
                ).to(self.device)
                if (self.factor < 0).any():
                    raise ValueError("Uniform half widths cannot be negative")
                self.distribution = "joint_uniform"
            else:
                raise ValueError(
                    "Only Gaussian and uniform geometry posteriors are supported"
                )
        self.arms: dict[str, _Arm] = {}
        self.residual_factors = {k: v.to(self.device) for k, v in cameras.items()}
        for a in arms:
            k = a["arm_id"]
            joints, zeros, zero, wrist = layout[k]
            camera = a.get("camera")
            self.arms[k] = _Arm(
                k,
                _name(a["base_link"], "base_link"),
                bases[k].to(self.device),
                joints,
                zeros.to(self.device),
                _name(camera["parent"], "camera parent") if camera else None,
                (
                    _pose(camera["mount_cv"], "mount_cv").to(self.device)
                    if camera
                    else None
                ),
                zero,
                wrist,
                reserve(6 if camera else 0),
            )
        self.sample_width = cursor
        self.default_binding = CalibrationBinding(self, inline) if inline else None

    def bind(self, mapping: Mapping[str, Any] | None = None) -> CalibrationBinding:
        """Resolve scene routes without changing the profile or its identity.

        Supply one row per logical arm. A row names its robot_uid, part,
        optional camera_uid and optional eef with id and part. Omission is
        supported only for declarations with complete legacy inline bindings.
        """
        if mapping is not None:
            return CalibrationBinding(self, mapping)
        if self.default_binding is None:
            raise ValueError(
                "Supply a scene binding for a portable calibration profile"
            )
        return self.default_binding

    @property
    def routes(self) -> Mapping[str, tuple[str, str]]:
        """Legacy inline routes. Live integrations use the session binding."""
        return self.bind().routes

    @property
    def end_effectors(self) -> Mapping[str, str]:
        """Legacy inline grippers keyed by logical endpoint."""
        return self.bind().end_effectors

    def to_dict(self, *, include_binding: bool = True) -> dict[str, Any]:
        """Return a detached document, optionally stripping legacy scene defaults."""
        return json.loads(self._legacy_json if include_binding else self._json)

    @classmethod
    def load(
        cls, fpath: str | Path, *, device: torch.device | str = "cpu"
    ) -> CalibrationProfile:
        """Load a JSON profile, rejecting incompatible units or layout."""
        path = Path(fpath)
        profile = cls(json.loads(path.read_text(encoding="utf-8")), device=device)
        version = path.parent.name
        if (
            path.name == "profile.json"
            and len(version) == 64
            and all(ch in "0123456789abcdef" for ch in version)
            and version not in (profile.digest, profile._legacy_digest)
        ):
            raise ValueError("Profile does not match its version directory")
        return profile

    @classmethod
    def from_roboras(
        cls,
        nominal: dict[str, Any],
        config: dict[str, Any],
        *,
        group: str = "G5",
        device: torch.device | str = "cpu",
    ) -> CalibrationProfile:
        """Attach a public main5 ablation group to explicitly aligned Piper baselines.

        The caller supplies the asset-specific rigid nominal transforms and
        offsets. No hardware model, fitted chain or dynamic terms are inferred.
        """
        if config.get("schema") != "c2_dr/main5/1" or nominal.get("constraints"):
            raise ValueError("main5 requires free bases and schema c2_dr/main5/1")
        order = "[base rotvec(3) rad, base trans(3) m, zero J2..J5 (4) rad, cam rotvec(3) rad, cam trans(3) m]"
        if config.get("order") != order:
            raise ValueError("Unexpected main5 parameter order")
        data = copy.deepcopy(nominal)
        shifts = []
        blocks = []
        widths = []
        kind = {
            "G1": "none",
            "G2": "gaussian",
            "G3": "uniform",
            "G4": "gaussian",
            "G5": "gaussian",
        }.get(group)
        if kind is None or group not in config["groups"]:
            raise ValueError("Expected an available main5 group G1 through G5")
        for a in data["arms"]:
            row = config["groups"][group][a["arm_id"]]
            if row["kind"] != kind or len(a["joint_names"]) != 4 or not a.get("camera"):
                raise ValueError(
                    f"Piper {group} needs matching group, J2 through J5 and a wrist camera"
                )
            shifts.extend(_array(row["shift"], (16,), "main5 shift").tolist())
            if kind == "gaussian":
                blocks.append(_array(row["cov_theta"], (16, 16), "main5 cov_theta"))
            elif kind == "uniform":
                widths.extend(
                    _array(row["half_width"], (16,), "main5 half_width").tolist()
                )
            else:
                blocks.append(torch.zeros((16, 16), dtype=torch.float64))
            a["camera"]["cov_b"] = (
                row["cov_b"]
                if row.get("cov_b") is not None
                else np.zeros((6, 6)).tolist()
            )
        if kind == "uniform":
            data["posterior"] = dict(kind=kind, shift=shifts, half_width=widths)
        else:
            data["posterior"] = dict(
                kind="gaussian",
                shift=shifts,
                cov_theta=torch.block_diag(*blocks).tolist(),
            )
        return cls(data, device=device)

    def transform(self, noise: torch.Tensor, *, gamma: float = 1.0) -> torch.Tensor:
        """Transform a batch of supplied standard normals, scaling geometry only."""
        if (
            noise.ndim != 2
            or noise.shape[1] != self.sample_width
            or not math.isfinite(gamma)
            or gamma <= 0
        ):
            raise ValueError("Invalid noise layout or gamma")
        if self.factor is None:
            raise ValueError("joint_gaussian requires a posterior")
        result = noise.to(device=self.device, dtype=torch.float64).clone()
        z = result[:, : self.width]
        delta = (
            self.factor * torch.erf(z / math.sqrt(2.0))
            if self.distribution == "joint_uniform"
            else z @ self.factor.T
        )
        result[:, : self.width] = self.shift + gamma * delta
        for a in self.arms.values():
            if a.camera_link:
                result[:, a.residual] = (
                    result[:, a.residual] @ self.residual_factors[a.arm_id].T
                )
        return result

    def sample(
        self,
        keys: Sequence[tuple[int, int]],
        *,
        seed: int,
        worker: int = 0,
        gamma: float = 1.0,
        distribution: str = "joint_gaussian",
    ) -> torch.Tensor:
        """Draw by (logical environment, draw index) independently of batch order."""
        if gamma <= 0 or not math.isfinite(gamma):
            raise ValueError("Expected finite positive gamma")
        if distribution in ("off", "nominal"):
            return torch.zeros(
                (len(keys), self.sample_width), dtype=torch.float64, device=self.device
            )
        if distribution == "calibrated":
            # The deployed center includes the projected geometry correction.
            # Residual camera noise and geometry noise are both exactly zero.
            draws = self.to_world.new_zeros((len(keys), self.sample_width))
            if self.factor is not None:
                draws[:, : self.width] = self.shift
            return draws
        if self.distribution is None or distribution != self.distribution:
            raise ValueError(f"Unknown calibration distribution {distribution}")
        noise = np.empty((len(keys), self.sample_width))
        for i, (env_id, index) in enumerate(keys):
            # Per-row streams make subset resets independent of invocation order.
            streams = np.random.SeedSequence([seed, worker, env_id, index]).spawn(
                1 + len(self.residual_factors)
            )
            noise[i, : self.width] = np.random.default_rng(streams[0]).standard_normal(
                self.width
            )
            for stream, a in zip(
                streams[1:],
                (a for a in self.arms.values() if a.camera_link),
                strict=True,
            ):
                noise[i, a.residual] = np.random.default_rng(stream).standard_normal(6)
        return self.transform(torch.from_numpy(noise), gamma=gamma)

    def bases(self, draws: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compose arena-frame base matrices for every logical arm."""
        if draws.ndim != 2 or draws.shape[1] != self.sample_width:
            raise ValueError("Invalid calibration sample width")
        draws = draws.to(device=self.device, dtype=torch.float64)
        result = {}
        for group in self.installations:
            d = draws[:, group.block]
            nominal = torch.stack([self.arms[k].base for k in group.ids])
            if group.kind == "distance":
                poses = fixed_distance_bases(nominal, d, group.distance)
            elif group.kind == "anchored":
                poses = nominal.expand(len(draws), -1, -1, -1)
            else:
                poses = pose_delta(d)[:, None] @ nominal
            for i, k in enumerate(group.ids):
                result[k] = self.to_world @ poses[:, i]
        return result
