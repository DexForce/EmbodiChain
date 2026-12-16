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

"""Stream the raw observation channels of a trajectory without a simulator."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from os import PathLike
from typing import TYPE_CHECKING, Any

from ._cable_checks import RJ45_CHECKS, WRAP_CHECKS
from ._graph import CompiledEvaluation
from ._session import EvaluationSnapshot, RuleSession

if TYPE_CHECKING:
    import torch

__all__: list[str] = []


def _is_segment_start_field(field: str) -> bool:
    return field.startswith("rigid_objects/") and field.endswith("/segment_start_frame")


def evaluate_recorded_rules(
    compiled: CompiledEvaluation,
    recording: str | PathLike[str] | Mapping[str, Any],
    *,
    env_ids: Sequence[int],
    episode_ids: Sequence[int],
    scope: str,
    start_step: int = 0,
    end_step: int | None = None,
    segment_id: int | None = None,
    chunk_steps: int = 64,
    device: str | torch.device = "cpu",
) -> EvaluationSnapshot:
    """Evaluate named rules from a trusted trajectory path or its loaded payload.

    Read only required fields in bounded chunks. Original acquisition revisions
    and expected episode IDs qualify evidence; absent fields and rows stay
    unavailable. For an explicit segment occurrence, use its recorded start
    and end boundaries, including the post-action frame of its last control step.
    Selected rows must share the segment start. Rows may finish at different slots.

    Args:
        compiled: Rules bound to recorded observation field IDs.
        recording: Trusted `.pt` trajectory or equivalent loaded mapping.
        env_ids: Original environment rows in result order.
        episode_ids: Expected source episode IDs in that order.
        scope: Occurrence identity included in the result.
        start_step: First source state slot for an explicit interval.
        end_step: Inclusive last source slot, or the available recorded extent.
        segment_id: Optional recorded occurrence in per-episode segment metadata.
        chunk_steps: Upper bound on copied state slots per read.
        device: Evaluation device.
    """
    import torch

    if (
        type(chunk_steps) is not int
        or chunk_steps < 1
        or type(start_step) is not int
        or start_step < 0
        or (
            end_step is not None
            and (type(end_step) is not int or end_step < start_step - 1)
        )
        or (
            segment_id is not None
            and (
                type(segment_id) is not int
                or segment_id < 0
                or start_step != 0
                or end_step is not None
            )
        )
    ):
        raise ValueError("Invalid replay interval, segment selection or chunk size.")
    payload = (
        recording
        if isinstance(recording, Mapping)
        else torch.load(recording, map_location="cpu", mmap=True, weights_only=False)
    )
    ids, expected = tuple(env_ids), tuple(episode_ids)
    history = payload.get("raw_observations")
    segment_ends = None
    if segment_id is not None:
        bounds = _segment_bounds(payload, ids, expected, segment_id)
        if bounds is not None:
            start_step, segment_ends = bounds
            end_step = max(segment_ends)

    session = RuleSession(
        compiled,
        env_ids=ids,
        episode_ids=expected,
        scope=scope,
        start_step=start_step,
        device=device,
    )
    if history is None or (segment_id is not None and segment_ends is None):
        session.advance(
            start_step,
            {},
            revisions=torch.full((len(ids),), -1, device=session.device),
            episode_ids=expected,
        )
        return session.snapshot(closed=True)

    if not isinstance(history, Mapping) or history.get("schema_version") != 1:
        raise ValueError("Unsupported raw observation recording schema.")
    source_ids, source_episodes = tuple(history["env_ids"]), tuple(
        history["episode_ids"]
    )
    revisions, lengths = history["revisions"], history["lengths"]
    size = len(source_ids)
    if (
        not size
        or len(set(source_ids)) != size
        or len(source_episodes) != size
        or revisions.ndim != 2
        or revisions.shape[0] != size
        or revisions.dtype != torch.long
        or lengths.shape != (size,)
        or lengths.dtype != torch.long
        or bool(((lengths < 0) | (lengths >= revisions.shape[1])).any())
    ):
        raise ValueError("Invalid recorded row identities or history lengths.")
    row_map = {env_id: row for row, env_id in enumerate(source_ids)}
    rows = [row_map.get(env_id, -1) for env_id in ids]
    source_episode_ids = tuple(source_episodes[row] if row >= 0 else -1 for row in rows)
    index = torch.tensor([max(row, 0) for row in rows], device=revisions.device)
    row_lengths = lengths.index_select(0, index.to(lengths.device))
    row_lengths.masked_fill_(
        torch.tensor([row < 0 for row in rows], device=row_lengths.device), -1
    )
    available_ends = tuple(row_lengths.tolist())
    ends = (
        segment_ends
        if segment_ends is not None
        else available_ends if end_step is None else (end_step,) * len(ids)
    )
    stop = max(ends)
    if stop < start_step:
        session.advance(
            start_step,
            {},
            revisions=torch.full((len(ids),), -1, device=session.device),
            episode_ids=expected,
        )
        return session.snapshot(closed=True)
    row_ends = None if min(ends) == stop else torch.tensor(ends, device=session.device)
    row_lengths = row_lengths.to(session.device)
    shortest = min(available_ends)
    fields = {}
    descriptors = {}
    expected_names = compiled._preset_joint_names()
    for field in compiled.required_fields:
        sample = history["fields"].get(field)
        if (
            sample is None
            and field.startswith("rigid_objects/")
            and field.endswith("/frame")
        ):
            sample = history["fields"].get(field.rsplit("/", 1)[0] + "/pose")
        if sample is None:
            continue
        values, valid = sample["values"], sample["valid"]
        descriptor = sample["descriptor"]
        projection = _field_projection(field, descriptor, expected_names)
        if projection is None:
            continue
        if (
            values.shape[:2] != revisions.shape
            or valid.shape != revisions.shape
            or valid.dtype != torch.bool
            or tuple(descriptor["shape"]) != tuple(values.shape[2:])
            or descriptor["dtype"] != str(values.dtype)
        ):
            raise ValueError(f"Invalid recorded observation field {field!r}.")
        fields[field] = (values, valid, projection)
        descriptors[field] = descriptor
    for field in _foreign_layouts(descriptors):
        fields.pop(field)

    initial = {}
    initial_step = start_step
    for field in tuple(fields):
        if not _is_segment_start_field(field):
            continue
        values, valid, projection = fields.pop(field)
        if 0 <= initial_step < revisions.shape[1]:
            initial[field] = (
                values[:, initial_step][..., projection]
                .index_select(0, index.to(values.device))
                .to(session.device),
                valid[:, initial_step]
                .index_select(0, index.to(valid.device))
                .to(session.device),
            )
    if initial:
        initial_revisions = (
            revisions[:, initial_step].index_select(0, index).to(session.device)
        )
        initial_available = (initial_revisions >= 0) & (initial_step <= row_lengths)

    recorded_stop = min(stop, max(available_ends))
    for start in range(start_step, recorded_stop + 1, chunk_steps):
        end = min(start + chunk_steps, recorded_stop + 1)
        chunk = {
            field: (
                values[:, start:end][..., projection]
                .index_select(0, index.to(values.device))
                .to(session.device),
                valid[:, start:end]
                .index_select(0, index.to(valid.device))
                .to(session.device),
            )
            for field, (values, valid, projection) in fields.items()
        }
        revision_chunk = (
            revisions[:, start:end].index_select(0, index).to(session.device)
        )
        for offset, step in enumerate(range(start, end)):
            revisions_at_step = revision_chunk[:, offset]
            if step > shortest:
                revisions_at_step = revisions_at_step.masked_fill(
                    step > row_lengths, -1
                )
            values_at_step = {
                field: values[:, offset] for field, (values, _) in chunk.items()
            }
            valid_at_step = {
                field: valid[:, offset] for field, (_, valid) in chunk.items()
            }
            if initial:
                qualified = initial_available & (initial_revisions <= revisions_at_step)
                values_at_step.update(
                    {field: values for field, (values, _) in initial.items()}
                )
                valid_at_step.update(
                    {field: valid & qualified for field, (_, valid) in initial.items()}
                )
            session._advance(
                step,
                values_at_step,
                revisions_at_step,
                source_episode_ids,
                valid_at_step,
                active=None if row_ends is None else step <= row_ends,
            )
    if stop > recorded_stop:
        # Process missing segment endpoints as gaps, without scanning empty slots.
        missing_ends = (
            sorted(
                {
                    end
                    for end in segment_ends
                    if end >= start_step and end > recorded_stop
                }
            )
            if segment_ends is not None
            else (stop,)
        )
        for step in missing_ends:
            session._advance(
                step,
                {},
                torch.full_like(row_lengths, -1),
                source_episode_ids,
                None,
                active=None if row_ends is None else step <= row_ends,
            )
    return session.snapshot(closed=True)


def _matches_field(field, uid, quantity):
    if field.startswith("fluids/"):
        return quantity == "received_volume" and field == f"fluids/{uid}/{quantity}"
    if field.startswith("measurements/"):
        return field == f"measurements/{uid}/{quantity}"
    if field.startswith("material_points/"):
        return field == f"material_points/{uid}/{quantity}"
    if field.startswith("cables/"):
        return field == f"cables/{uid}/{quantity}"
    if field.startswith("deformables/"):
        from ._deformable import _centroid_selection

        try:
            _centroid_selection(field)
        except ValueError:
            return False
        return quantity == "centroid" and field == f"deformables/{uid}/centroid"
    if field.startswith("rigid_objects/"):
        if _is_segment_start_field(field):
            return (
                quantity == "segment_start_pose"
                and field == f"rigid_objects/{uid}/segment_start_frame"
            )
        return field == f"rigid_objects/{uid}/{quantity}" or (
            quantity == "pose" and field == f"rigid_objects/{uid}/frame"
        )
    if field.startswith("articulations/"):
        source = f"articulations/{uid}/{quantity}"
        return field == source or (
            quantity == "qpos" and field.startswith(f"{source}/")
        )
    if field.startswith("links/"):
        return quantity == "pose" and field in (
            f"links/{uid}/position",
            f"links/{uid}/frame",
        )
    if field.startswith("robot_links/"):
        return quantity == "pose" and field == f"robot_links/{uid}/position"
    if field.startswith("robot/"):
        return field == f"robot/{uid}/{quantity}"
    return True


def _descriptor_value(descriptor, name, default=None):
    if isinstance(descriptor, Mapping):
        return descriptor.get(name, default)
    return getattr(descriptor, name, default)


def _joint_layout_pairs(fields):
    for command in fields:
        if command.startswith("robot/") and command.endswith("/command"):
            position = command.removesuffix("/command") + "/qpos"
            if position in fields:
                yield command, position


def _foreign_layouts(descriptors):
    invalid = set()
    for command, position in _joint_layout_pairs(descriptors):
        if tuple(_descriptor_value(descriptors[command], "joint_names", ())) != tuple(
            _descriptor_value(descriptors[position], "joint_names", ())
        ):
            invalid.update((command, position))
    return invalid


def _field_projection(field, descriptor, expected_names=None):
    """Return a projection for qualified channels, or None for foreign evidence."""

    def get(name, default=None):
        return _descriptor_value(descriptor, name, default)

    quantity = get("quantity")
    if not _matches_field(field, get("entity_uid"), quantity):
        return None
    shape, names, units = (get(name, ()) for name in ("shape", "joint_names", "units"))
    if not all(isinstance(value, (tuple, list)) for value in (shape, names, units)):
        return None
    if expected_names is not None and field in expected_names:
        expected = expected_names[field]
        if expected is None or tuple(names) != tuple(expected):
            return None
    if field.startswith("fluids/"):
        contract = ("receiver", "scalar", ("m3",), (1,))
    elif field.startswith("material_points/"):
        if tuple(units) not in (("1",), ("m",), ("kg",), ("rad",)):
            return None
        contract = ("world", "scalar", tuple(units), (1,))
    elif field.startswith("measurements/"):
        from ._episode_reduction import _UNITS

        if len(units) != 1 or units[0] not in _UNITS:
            return None
        contract = ("episode", "scalar", tuple(units), (1,))
    elif field.startswith("cables/"):
        from embodichain.compute.geometry._cable_route import (
            _CABLE_METRICS as _METRICS,
            _CABLE_METRIC_UNITS,
        )

        if quantity.startswith("rj45_"):
            if quantity.removeprefix("rj45_") not in RJ45_CHECKS:
                return None
            contract = ("arena", "scalar", ("1",), (1,))
        elif quantity.startswith("wrap_"):
            if quantity.removeprefix("wrap_") not in WRAP_CHECKS:
                return None
            contract = ("arena", "scalar", ("1",), (1,))
        elif quantity not in _METRICS:
            return None
        elif quantity == "end_position":
            contract = ("arena", "xyz", ("m",), (3,))
        else:
            contract = ("arena", "scalar", (_CABLE_METRIC_UNITS[quantity],), (1,))
    elif quantity == "centroid" and field.startswith("deformables/"):
        contract = ("world", "xyz", ("m",), (3,))
    elif quantity in ("pose", "segment_start_pose"):
        contract = ("arena", "xyz_xyzw", ("m", "unitless"), (7,))
    elif quantity in ("lin_vel", "ang_vel"):
        unit = "m/s" if quantity == "lin_vel" else "rad/s"
        contract = ("arena", "xyz", (unit,), (3,))
    elif quantity in ("qpos", "command"):
        if (
            not names
            or any(type(name) is not str for name in names)
            or len(set(names)) != len(names)
        ):
            return None
        contract = ("joint", "joint_order", ("joint_units",), (len(names),))
    else:
        return (
            slice(None)
            if not field.startswith(
                ("rigid_objects/", "articulations/", "links/", "robot/", "robot_links/")
            )
            else None
        )

    if (
        get("coordinate_frame"),
        get("representation"),
        tuple(units),
        tuple(shape),
    ) != contract:
        return None
    if str(get("dtype")) not in (
        "torch.float16",
        "torch.bfloat16",
        "torch.float32",
        "torch.float64",
    ):
        return None
    if quantity == "pose" and not field.endswith(("/frame", "/segment_start_frame")):
        return slice(0, 3)
    if quantity == "qpos" and field.startswith("articulations/") and "/qpos/" in field:
        joint = field.rsplit("/", 1)[1]
        return names.index(joint) if joint in names else None
    return slice(None)


def _segment_bounds(payload, env_ids, episode_ids, segment_id):
    episodes = {
        item["env_id"]: item
        for item in payload.get("meta", {}).get("demo_episodes", ())
    }
    boundaries = []
    for env_id, episode_id in zip(env_ids, episode_ids, strict=True):
        episode = episodes.get(env_id, {})
        if episode.get("episode_context", {}).get("episode") != episode_id:
            boundaries.append(None)
            continue
        matches = [
            segment
            for segment in episode.get("segments", ())
            if segment["segment_id"] == segment_id
        ]
        if len(matches) != 1:
            boundaries.append(None)
            continue
        segment = matches[0]
        start, end = segment["start_step"], segment["end_step"]
        if type(start) is not int or type(end) is not int or not 0 <= start <= end:
            raise ValueError("Invalid recorded segment boundaries.")
        boundaries.append((start + 1, end))
    starts = {bound[0] for bound in boundaries if bound is not None}
    if not starts:
        return None
    if len(starts) != 1:
        raise ValueError("Selected segment occurrences must share one start slot.")
    return starts.pop(), tuple(
        -1 if bound is None else bound[1] for bound in boundaries
    )
