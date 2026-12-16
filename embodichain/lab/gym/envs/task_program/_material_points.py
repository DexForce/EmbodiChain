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

"""Live scalar evidence for material-point Task Program validators."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from embodichain.lab.gym.envs.managers.observation_types import (
    ObservationDescriptor,
    ObservationSample,
)

if TYPE_CHECKING:
    from embodichain.lab.gym.envs.embodied_env import EmbodiedEnv

__all__: list[str] = []


_FIELDS = {
    "region_fraction": ({"regions"}, {"outside"}),
    "thickness": ({"floor", "quantile"}, set()),
    "footprint_overlap": ({"center", "radii", "cell_size"}, set()),
    "fragment_count": (set(), set()),
    "minimum_fragment_fraction": (set(), set()),
    "mass": (set(), set()),
    "joint_span": ({"joint"}, set()),
}

_UNITS = {"thickness": "m", "mass": "kg", "joint_span": "rad"}


def _check_fields(value, required, optional, path):
    if (
        not isinstance(value, Mapping)
        or not required <= set(value)
        or set(value) - required - optional
    ):
        raise ValueError(
            f"{path} requires {sorted(required)} and accepts {sorted(optional)}."
        )


def _finite(value, shape, path):
    array = np.asarray(value, dtype=np.float64)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"{path} requires finite values of shape {shape}.")
    return array


def _decode_metrics(value, *, uids: set[str]) -> dict:
    if not isinstance(value, Mapping):
        raise ValueError("mpm_metrics must map volume UIDs to named measurements.")
    output = {}
    for uid, specs in value.items():
        if uid not in uids or not isinstance(specs, Mapping) or not specs:
            raise ValueError(
                f"mpm_metrics requires a declared particle volume, got {uid!r}."
            )
        for name, item in specs.items():
            path = f"mpm_metrics.{uid}.{name}"
            if not isinstance(name, str) or not name.strip() or "/" in name:
                raise ValueError(f"Invalid metric name {name!r}.")
            kind = item.get("kind") if isinstance(item, Mapping) else None
            if kind not in _FIELDS:
                raise ValueError(
                    f"{path} has an unsupported measurement kind {kind!r}."
                )
            required, optional = _FIELDS[kind]
            _check_fields(item, {"kind"} | required, optional, path)
            spec = dict(item)
            if kind == "region_fraction":
                output_regions = []
                if not isinstance(spec["regions"], (list, tuple)):
                    raise ValueError(f"{path}.regions must be a sequence.")
                for region in spec["regions"]:
                    region_kind = (
                        region.get("kind") if isinstance(region, Mapping) else None
                    )
                    if region_kind == "box":
                        _check_fields(
                            region, {"kind", "lower", "upper"}, {"reference"}, path
                        )
                        lower, upper = (
                            _finite(region[key], (3,), path)
                            for key in ("lower", "upper")
                        )
                        if (upper <= lower).any():
                            raise ValueError(f"{path} region has inverted bounds.")
                        result = (region_kind, region.get("reference"), lower, upper)
                    elif region_kind == "cylinder":
                        _check_fields(
                            region,
                            {"kind", "center", "radius", "z"},
                            {"reference"},
                            path,
                        )
                        radius = _finite(region["radius"], (), path).item()
                        center = _finite(region["center"], (2,), path)
                        z = _finite(region["z"], (2,), path)
                        if radius <= 0 or z[1] <= z[0]:
                            raise ValueError(f"{path} cylinder has invalid bounds.")
                        result = (
                            region_kind,
                            region.get("reference"),
                            center,
                            radius,
                            z,
                        )
                    else:
                        raise ValueError(f"{path} region must be box or cylinder.")
                    reference = result[1]
                    if reference is not None and (
                        not isinstance(reference, str)
                        or not reference
                        or "/" in reference
                    ):
                        raise ValueError(
                            f"{path} region reference must be a rigid object UID."
                        )
                    output_regions.append(result)
                if not output_regions or type(spec.get("outside", False)) is not bool:
                    raise ValueError(
                        f"{path} requires a nonempty region union and boolean outside."
                    )
                spec["regions"] = tuple(output_regions)
            elif kind == "thickness":
                quantile = _finite(spec["quantile"], (), path).item()
                if not 0 <= quantile <= 1:
                    raise ValueError(f"{path} quantile must be in [0, 1].")
                spec["quantile"] = quantile
                spec["floor"] = _finite(spec["floor"], (), path).item()
            elif kind == "footprint_overlap":
                center = _finite(spec.pop("center"), (2,), path)
                radii = _finite(spec.pop("radii"), (2,), path)
                cell = _finite(spec["cell_size"], (), path).item()
                if cell <= 0 or (radii <= 0).any() or (radii / cell > 256).any():
                    raise ValueError(
                        f"{path} requires positive radii and a bounded grid."
                    )
                extent = np.ceil(radii / cell).astype(int)
                cells = np.indices(tuple(2 * extent)).reshape(2, -1).T - extent
                spec["cells"] = {
                    tuple(index)
                    for index in cells
                    if np.sum(((index + 0.5) * cell / radii) ** 2) <= 1
                }
                spec["center"] = center
                spec["cell_size"] = cell
            elif kind == "joint_span":
                if not isinstance(spec["joint"], str) or not spec["joint"]:
                    raise ValueError(f"{path} requires a joint name.")
            output[(uid, name)] = spec
    return output


class _MaterialPointEvidence:
    def __init__(self, env: EmbodiedEnv) -> None:
        self._specs = env.cfg.mpm_metrics
        self._samples = {}
        self._episode_ids = None
        self._history_fields = tuple(
            (uid, name)
            for (uid, name), spec in self._specs.items()
            if spec["kind"] == "joint_span"
        )

    def advance(self, env: EmbodiedEnv) -> None:
        """Sample history-dependent metrics on the control clock."""
        for uid, name in self._history_fields:
            self.sample(env, uid, name)

    def _joint_span(self, env: EmbodiedEnv, uid: str, joint: str) -> list[float]:
        column = env.robot.joint_names.index(joint)
        positions = env.robot.get_qpos()[:, column].detach().cpu().numpy()
        result = []
        for index, current in enumerate(positions.tolist()):
            key = (uid, joint, index)
            previous, angle, low, high = self._samples.get(
                key, (current, 0.0, 0.0, 0.0)
            )
            angle += (current - previous + np.pi) % (2 * np.pi) - np.pi
            low, high = min(low, angle), max(high, angle)
            self._samples[key] = (current, angle, low, high)
            result.append(high - low if np.isfinite(current) else float("nan"))
        return result

    def _region(
        self, env: EmbodiedEnv, q: np.ndarray, index: int, spec: tuple
    ) -> np.ndarray:
        kind, reference, *bounds = spec
        if reference is not None:
            asset = env.sim.get_rigid_object(reference)
            pose = asset.get_local_pose(to_matrix=False)[index].detach().cpu().numpy()
            q = Rotation.from_quat(pose[3:]).inv().apply(q - pose[:3])
        if kind == "box":
            lo, hi = bounds
            return ((q >= lo) & (q < hi)).all(axis=-1)
        center, radius, z = bounds
        return (
            (((q[:, :2] - center) ** 2).sum(axis=-1) < radius**2)
            & (q[:, 2] >= z[0])
            & (q[:, 2] < z[1])
        )

    def sample(self, env: EmbodiedEnv, uid: str, name: str) -> ObservationSample:
        if env.episode_context.episode_ids != self._episode_ids:
            if self._episode_ids is not None:
                self._samples = {
                    key: value
                    for key, value in self._samples.items()
                    if self._episode_ids[key[-1]]
                    == env.episode_context.episode_ids[key[-1]]
                }
            self._episode_ids = env.episode_context.episode_ids
        spec = self._specs[uid, name]
        kind = spec["kind"]
        values = (
            self._joint_span(env, uid, spec["joint"])
            if kind == "joint_span"
            else self._sample_material(env, uid, spec)
        )
        result = torch.as_tensor(
            values, device=env.device, dtype=torch.float32
        ).unsqueeze(-1)
        valid = torch.isfinite(result[:, 0])
        descriptor = ObservationDescriptor(
            uid, name, "world", "scalar", (_UNITS.get(kind, "1"),), (1,), result.dtype
        )
        return ObservationSample(
            descriptor,
            result,
            valid,
            tuple(None if ok else "Invalid MPM evidence" for ok in valid.tolist()),
        )

    def _sample_material(self, env: EmbodiedEnv, uid: str, spec: dict) -> list[float]:
        asset = env.sim.get_deformable_object(uid)
        kind = spec["kind"]
        values = []
        for index, entity in enumerate(asset.data.entities):
            points = entity.get_particle_positions().numpy()
            points = points - env.sim.arena_offsets[index].cpu().numpy()
            masses = 1.0 / entity.get_inverse_masses().numpy()
            if (
                not np.isfinite(points).all()
                or not np.isfinite(masses).all()
                or (masses <= 0).any()
            ):
                values.append(float("nan"))
                continue
            total = masses.sum()
            if kind == "mass":
                value = total
            elif kind == "region_fraction":
                inside = np.logical_or.reduce(
                    [
                        self._region(env, points, index, region)
                        for region in spec["regions"]
                    ]
                )
                value = masses[~inside if spec.get("outside") else inside].sum() / total
            elif kind == "thickness":
                value = (
                    np.quantile(points[:, 2], spec["quantile"])
                    + asset.cfg.particle_radius
                    - spec["floor"]
                )
            elif kind == "footprint_overlap":
                occupied = set(
                    map(
                        tuple,
                        np.floor(
                            (points[:, :2] - spec["center"]) / spec["cell_size"]
                        ).astype(int),
                    )
                )
                target = spec["cells"]
                value = len(occupied & target) / len(occupied | target)
            else:
                cut = env.sim._material_point_cuts[uid][index]
                _, counts = cut.components()
                value = (
                    len(counts)
                    if kind == "fragment_count"
                    else counts.min() / len(points)
                )
            values.append(value)
        return values


def _evidence(env: EmbodiedEnv) -> _MaterialPointEvidence:
    evidence = getattr(env, "_mpm_evidence", None)
    if evidence is None:
        evidence = env._mpm_evidence = _MaterialPointEvidence(env)
    return evidence
