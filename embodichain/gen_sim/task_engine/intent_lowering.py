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
"""Lower an authoring-only hybrid plan to registered Task Program calls.

The hybrid route publishes ordered intent steps (``task_engine.intent.<verb>``)
that say what each step achieves but name no executable call. This module maps
each step to the closest call of the Task Program planning catalog that the
GenSim deployment binder can bind from a generated scene, so the binder can
treat the result like a template-route graph.

The mapping reads verbs and typed effects only, never a task ID, an object name
or a scene. Every step gets a report row: the calls it became, the details
those calls only approximate, and, for a step that no bindable call comes close
to, which call is missing. The binder stops before execution when a step is
unsupported, so a run never executes a plan whose requested steps were dropped.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

# Used by the deployment binder only; not part of the public API.
__all__: list[str] = []

_INTENT_PREFIX = "task_engine.intent."
# Relations that set an object down on or in a reference.
_SUPPORT_RELATIONS = frozenset(
    {
        "inside",
        "on",
        "on_top_faces",
        "centered_on",
        "supported_by",
        "seated_on",
        "at",
        "touching",
    }
)
# Relations by which a role rests on a scene object, making it a physical thing.
_RESTING_RELATIONS = frozenset(
    {"on", "on_top_faces", "supported_by", "seated_on", "inside"}
)
# Side relations, in the spelling of simulation.place_relative.
_SIDE_RELATIONS = {
    "left_of": "left_of",
    "right_of": "right_of",
    "behind": "behind",
    "in_front_of": "front_of",
}
# A side of the support itself is a region of its top in the view.
_SUPPORT_SIDES = {
    "left_of": ("lateral", "left"),
    "right_of": ("lateral", "right"),
    "behind": ("depth", "far"),
    "in_front_of": ("depth", "near"),
}
# Relations a held object is moved to against another object.
_HELD_CONTACT_RELATIONS = {
    "above": "above",
    "centered_above": "above",
    "on": "on",
    "on_top_faces": "on",
    "centered_on": "on",
    "supported_by": "on",
    "seated_on": "on",
    "touching": "on",
    "inside": "inside",
    "at": "on",
}
_UPRIGHT = frozenset({"upright", "vertical", "pointing_up"})
_LEVEL = frozenset({"level", "flat", "lying_on_side"})
# Placement postures an object takes by standing up: leaning on a support
# starts from standing.
_STANDING_POSTURES = frozenset({"upright", "vertical", "tilted"})
# Directions a part can be pointed in; pointing up is an upright alignment.
_POINTING = frozenset(
    {
        "pointing_toward",
        "pointing_away_from",
        "pointing_left",
        "pointing_right",
        "pointing_down",
        "pointing_forward",
        "pointing_backward",
    }
)
_REFERENCED_POINTING = frozenset({"pointing_toward", "pointing_away_from"})
# A target role located by a view selector names a direction of the view.
_VIEW_DIRECTIONS = {
    ("depth", "far"): "pointing_forward",
    ("depth", "near"): "pointing_backward",
    ("lateral", "left"): "pointing_left",
    ("lateral", "far_left"): "pointing_left",
    ("lateral", "right"): "pointing_right",
    ("lateral", "far_right"): "pointing_right",
}
_OPPOSITE_DIRECTIONS = {
    "pointing_forward": "pointing_backward",
    "pointing_backward": "pointing_forward",
    "pointing_left": "pointing_right",
    "pointing_right": "pointing_left",
}
# Directions an image observation of a part's starting direction can name.
_OBSERVED_DIRECTIONS = {
    "toward_robot": {"value": "pointing_toward", "reference_robot": True},
    "away_from_robot": {"value": "pointing_away_from", "reference_robot": True},
    "left": {"value": "pointing_left"},
    "right": {"value": "pointing_right"},
    "up": {"value": "pointing_up"},
    "down": {"value": "pointing_down"},
}
# A step's stated direction, as the pointing value of the same direction.
_STEP_DIRECTIONS = {
    "toward": _OBSERVED_DIRECTIONS["toward_robot"],
    "away": _OBSERVED_DIRECTIONS["away_from_robot"],
    **{name: _OBSERVED_DIRECTIONS[name] for name in ("left", "right", "up", "down")},
}
# Verbs whose motion the neighbouring call already makes: moving a free
# gripper is the approach or retreat of the call before or after it.
_ABSORBED_VERBS = frozenset({"move_gripper"})
_ABSORBED = "no separate call: the neighbouring skill owns this motion"
# Steps that leave a hand open or closed as they found it.
_HAND_KEEPING_VERBS = frozenset({"move_gripper", "open_grippers", "return_arms"})
# Returning the arms parks each one; the parked posture is the embodiment's.
_PARKED_RETURN = (
    "the arms return to the embodiment's parked posture, which need not be "
    "the posture they started in"
)
# The only two-arm call releases the object at its target.
_TWO_ARM_RELEASE = (
    "keeping it held by both arms is approximated by a two-arm carry that sets "
    "it back down where it started; the two-arm call releases at its target"
)


@dataclass(frozen=True)
class LoweredPlan:
    """Executable projection of an authoring-only hybrid plan.

    Attributes:
        graph: Semantic task graph whose nodes are Task Program calls.
        annotations: Per node object, reference, relation and intent, in the
            form the deployment binder reads from a template-route plan.
        grounding: Logical scene objects to match against the generated scene.
        hints: Per node details for the geometric binding, such as the part
            a joint call operates. A grip site named by the source is kept here
            for the record; binding does not use it.
        report: One row per source step: its status (``lowered``,
            ``approximated``, ``absorbed`` or ``unsupported``), the calls it
            became, what those calls only approximate, notes, and for an
            unsupported step the missing call.
        referenced: Scene objects the calls use besides their object and
            reference, such as an object a held move approaches.
    """

    graph: dict[str, Any]
    annotations: dict[str, dict[str, Any]]
    grounding: dict[str, Any]
    hints: dict[str, dict[str, Any]] = field(default_factory=dict)
    report: list[dict[str, Any]] = field(default_factory=list)
    referenced: tuple[str, ...] = ()

    @property
    def unsupported(self) -> tuple[dict[str, Any], ...]:
        """Report rows of the steps that no bindable call comes close to."""
        return tuple(row for row in self.report if row["status"] == "unsupported")


class _Unsupported(Exception):
    """A step that no bindable call expresses; the message names what is missing."""


def _scene_objects(document: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    for row in document["configuration"]["requirements"]:
        if row.get("consumer") == "scene" and row.get("key") == "scene_objects":
            return {item["id"]: dict(item) for item in row["value"]}
    return {}


def lower_authoring_plan(
    document: Mapping[str, Any],
    graph: Mapping[str, Any],
    *,
    observations: Sequence[Mapping[str, Any]] = (),
    park_arms: Collection[str] | None = None,
) -> LoweredPlan:
    """Map the intent steps of an authoring-only graph to registered calls.

    Each step becomes the closest call the binder can bind. Where the call only
    approximates the step, such as standing a phone up so that it leans on its
    stand once released, the report row says so.

    Args:
        document: Decoded task document of the plan (roles, requirements and
            initial conditions).
        graph: The published authoring graph (``task_engine.intent.*`` nodes).
        observations: Starting directions of parts observed in the source
            image during planning, rows ``{part, direction}``. A direction the
            instruction states takes precedence.
        park_arms: Arms whose embodiment defines a parked posture, which a
            step returning the arms parks. ``None`` leaves it to the binder; an
            arm without one stays where the last call left it.

    Returns:
        The executable graph with the annotations, grounding, hints and report
        the deployment binder needs. Check :attr:`LoweredPlan.unsupported`
        before binding.

    Raises:
        ValueError: If the graph is not an authoring graph.
    """
    configuration = document["configuration"]
    roles = {role["id"]: role for role in configuration["roles"]}
    descriptions = configuration.get("descriptions", {})
    scene = _scene_objects(document)
    objectives = document.get("objectives", {})
    standing_facts = [
        row["arguments"]
        for name in ("init", "invariants")
        for row in objectives.get(name, [])
        if row.get("predicate") == "semantic_goal"
        and isinstance(row.get("arguments"), Mapping)
    ]
    initial_facts = [
        row["arguments"]
        for row in objectives.get("init", [])
        if row.get("predicate") == "semantic_goal"
        and isinstance(row.get("arguments"), Mapping)
    ]

    def owner(role_id: str) -> str:
        seen = set()
        while role_id in roles and role_id not in seen:
            seen.add(role_id)
            parent = roles[role_id].get("properties", {}).get("part_of")
            if not parent:
                break
            role_id = parent
        return role_id

    def is_target(role_id: str | None) -> bool:
        return roles.get(role_id, {}).get("kind") == "target"

    def facts_about(role_id: str, kind: str) -> list[Mapping[str, Any]]:
        return [
            fact
            for fact in standing_facts
            if fact.get("kind") == kind and role_id in fact.get("subjects", [])
        ]

    def target_center(role_id: str) -> str | None:
        """Scene object a target role is stated to be centred on."""
        for fact in facts_about(role_id, "relation"):
            if fact.get("value") == "centered_on":
                for reference in fact.get("references", []):
                    root = owner(reference)
                    if root in scene:
                        return root
        return None

    def view_selectors(role_id: str) -> dict[str, str]:
        """The view-frame side and depth stated for a role."""
        selectors: dict[str, str] = {}
        for fact in facts_about(role_id, "view_location"):
            for axis in ("lateral", "depth"):
                if fact.get(axis):
                    selectors.setdefault(axis, fact[axis])
        return selectors

    # A target role that rests on a scene object is a physical thing the
    # plan names by description, such as a stand: find it in the scene.
    physical_targets = {
        role_id
        for role_id in roles
        if is_target(role_id)
        and role_id not in scene
        and not roles[role_id].get("properties", {}).get("part_of")
        and target_center(role_id) is None
        and any(
            fact.get("value") in _RESTING_RELATIONS
            and any(owner(item) in scene for item in fact.get("references", []))
            for fact in facts_about(role_id, "relation")
        )
    }
    objects = {*scene, *physical_targets}

    def scene_entity(role_id: str | None) -> str | None:
        """The scene object a role is, or is a part of."""
        if role_id is None:
            return None
        root = owner(role_id)
        return root if root in objects else None

    def articulated(role_id: str) -> bool:
        root = owner(role_id)
        return root in scene and scene[root].get("asset_kind") == "articulated"

    surfaces = [
        role_id
        for role_id, role in roles.items()
        if role["kind"] == "surface" and role_id in scene
    ]

    def point_of(role_id: str | None) -> dict[str, str] | None:
        """Where a role is: a scene object, or the centre of one."""
        if role_id is None:
            return None
        entity = scene_entity(role_id)
        if entity is not None:
            return {"entity": entity}
        center = target_center(role_id) if is_target(role_id) else None
        return None if center is None else {"center_of": center}

    def view_spot(role_id: str | None) -> bool:
        """Whether a target is a spot named by its side or depth of the view."""
        return (
            is_target(role_id)
            and role_id not in physical_targets
            and target_center(role_id) is None
            and bool(view_selectors(role_id))
        )

    def view_direction(role_id: str | None) -> str | None:
        """The view direction a target located by one view selector names."""
        if not view_spot(role_id):
            return None
        found = {
            _VIEW_DIRECTIONS[(axis, value)]
            for axis, value in view_selectors(role_id).items()
            if (axis, value) in _VIEW_DIRECTIONS
        }
        return next(iter(found)) if len(found) == 1 else None

    def direction(fact: Mapping[str, Any]) -> dict[str, Any] | None:
        """One pointing value with its reference resolved, or None."""
        value = fact.get("value")
        if value not in _POINTING and value != "pointing_up":
            return None
        if value not in _REFERENCED_POINTING:
            return {"value": value}
        reference = (fact.get("references") or [None])[0]
        if reference in roles and roles[reference]["kind"] == "robot":
            return {"value": value, "reference_robot": True}
        view = view_direction(reference)
        if view is not None:
            return {
                "value": (
                    view if value == "pointing_toward" else _OPPOSITE_DIRECTIONS[view]
                )
            }
        point = point_of(reference)
        return None if point is None else {"value": value, "point": point}

    observed = {}
    for row in observations:
        value = _OBSERVED_DIRECTIONS.get(str(row.get("direction")))
        if value is not None and row.get("part") in roles:
            observed.setdefault(row["part"], dict(value))

    def starting_direction(part: str) -> tuple[dict[str, Any] | None, str | None]:
        """The stated, else observed, starting direction of a part."""
        for fact in initial_facts:
            if (
                fact.get("kind") == "orientation"
                and part in fact.get("subjects", [])
                and direction(fact) is not None
            ):
                return direction(fact), "instruction"
        if part in observed:
            return observed[part], "image_observation"
        return None, None

    def pointing_goal(
        arguments: Mapping[str, Any],
    ) -> tuple[dict[str, Any] | None, str | None]:
        """The part an orient step points, where to, and where it starts.

        A direction only fixes where the part should point. Which axis of the
        object the part lies along comes from the part's starting direction,
        stated in the instruction or observed in the source image. Without one
        the reason is returned instead.
        """
        reason = None
        for effect in arguments.get("effects", []):
            if effect.get("kind") != "orientation" or effect.get("value") not in (
                _POINTING
            ):
                continue
            part = (effect.get("subjects") or [None])[0]
            goal = direction(effect)
            if part is None or goal is None:
                reason = reason or (
                    f"the direction {effect.get('value')!r} has no locatable reference"
                )
                continue
            initial, source = starting_direction(part)
            if initial is None:
                reason = reason or (
                    f"the starting direction of {part!r} is neither stated in the "
                    "instruction nor observed in the image, so the axis to turn "
                    "is unknown"
                )
                continue
            return {
                "part": part,
                "goal": goal,
                "initial": initial,
                "source": source,
            }, None
        return None, reason

    def orientation(arguments: Mapping[str, Any]) -> str | None:
        for effect in arguments.get("effects", []):
            if effect.get("kind") == "orientation":
                return effect["value"]
        return None

    def starts_standing(subject: str) -> bool | None:
        """Whether the instruction states the object starts standing or lying."""
        for fact in facts_about(subject, "orientation"):
            if fact.get("value") in _UPRIGHT:
                return True
            if fact.get("value") in _LEVEL:
                return False
        return None

    steps = []
    for node in graph["nodes"]:
        call = node["call"]
        if call.get("kind") != "registered" or not str(
            call.get("call_id", "")
        ).startswith(_INTENT_PREFIX):
            raise ValueError("Intent lowering requires an authoring-only hybrid graph")
        steps.append((node["id"], call["call_id"][len(_INTENT_PREFIX) :], call))

    def next_step_of(index: int, subject: str) -> tuple[str, Mapping[str, Any]] | None:
        for _, verb, call in steps[index + 1 :]:
            if subject in {
                owner(item) for item in call["arguments"].get("subjects", [])
            }:
                return verb, call["arguments"]
        return None

    def placed_standing(index: int, subject: str) -> str | None:
        """The standing posture the subject's next placement asks for.

        Returned only when the object does not already start that way, so
        that its pick stands it up first.
        """
        follow = next_step_of(index, subject)
        if follow is None or follow[0] not in {"place", "release"}:
            return None
        value = orientation(follow[1])
        start = starts_standing(subject)
        if value == "tilted" and start is not True:
            return value
        if value in _STANDING_POSTURES and start is False:
            return value
        return None

    nodes: list[dict[str, Any]] = []
    groups: list[dict[str, Any]] = []
    annotations: dict[str, dict[str, Any]] = {}
    hints: dict[str, dict[str, Any]] = {}
    report: list[dict[str, Any]] = []
    holder: dict[str, tuple[str, ...]] = {}
    coordinated: set[str] = set()
    # Objects whose pick also made the following orientation.
    aligned_by_pick: set[str] = set()
    # Objects an earlier step turned; a later placement keeps the turn.
    turned: set[str] = set()
    last_contact: dict[str, tuple[str, str]] = {}
    # Moving parts of articulated objects a grasp step took, by its arms.
    part_grasp: dict[str, tuple[str, ...]] = {}
    # Parts a joint call moved; the call also let go of them.
    moved_parts: set[str] = set()
    # The state the slides of the plan move their parts to: the binder gives
    # every slide call one pull or push direction.
    slide_state: str | None = None
    # The turn the axis alignment of each object makes. A deployment
    # configures one alignment direction per object.
    aligned_turns: dict[str, Any] = {}
    targets = 0

    def lets_go(verb: str, call: Mapping[str, Any]) -> bool:
        return verb in {"release", "place"} or any(
            effect.get("kind") == "released"
            for effect in call["arguments"].get("effects", [])
        )

    def released_later(index: int, part: str) -> bool:
        """Whether a later step lets go of a grasped part."""
        return any(
            part in call["arguments"].get("subjects", []) and lets_go(verb, call)
            for _, verb, call in steps[index + 1 :]
        )

    def moved_later(index: int, part: str) -> bool:
        """Whether a later joint step moves a grasped part before letting go."""
        for _, verb, call in steps[index + 1 :]:
            if part not in call["arguments"].get("subjects", []):
                continue
            if verb in {"articulate", "turn"}:
                return True
            if lets_go(verb, call):
                return False
        return False

    def opens_hand(index: int, arm: str) -> bool:
        """Whether a call next to a step leaves ``arm``'s hand open.

        No call only opens a hand. The last earlier step that sets the hand
        leaves it open when it lets go: a placement or release, the giving
        side of a hand-over, or a joint call, which lets go of its part.
        Otherwise the arm's next grasp opens the hand before closing it. A
        press closes the hand and keeps it closed.
        """

        def uses(call: Mapping[str, Any]) -> bool:
            # A step without arms takes the arm of an earlier grasp.
            named = call["arguments"].get("arms") or ["auto"]
            return arm == "auto" or "auto" in named or arm in named

        for _, verb, call in reversed(steps[:index]):
            if verb in _HAND_KEEPING_VERBS or not uses(call):
                continue
            if verb == "handover":
                if arm == "auto" or arm in call["arguments"].get("arms", [])[:1]:
                    return True
            elif lets_go(verb, call) or verb in {"articulate", "turn"}:
                return True
            break
        for _, verb, call in steps[index + 1 :]:
            if verb in _HAND_KEEPING_VERBS or not uses(call):
                continue
            if verb == "handover":
                return arm == "auto" or arm in call["arguments"].get("arms", [])[1:2]
            return verb in {"pick", "grasp"}
        return False

    def resources(arms: Sequence[str]) -> dict[str, str]:
        return {} if not arms or arms[0] == "auto" else {"primary": arms[0]}

    def relations(arguments: Mapping[str, Any], subject: str) -> list[tuple[str, str]]:
        """(relation value, reference role) pairs stated for the subject."""
        rows = []
        for effect in arguments.get("effects", []):
            if not any(owner(item) == subject for item in effect.get("subjects", [])):
                continue
            if effect.get("kind") == "relation":
                rows.extend(
                    (effect["value"], reference)
                    for reference in effect.get("references", [])
                )
            elif effect.get("kind") == "hung_by":
                rows.extend(
                    ("hung_by", reference) for reference in effect["references"]
                )
        return rows

    def initial_support(subject: str) -> str | None:
        for fact in facts_about(subject, "relation"):
            if fact.get("value") in _SUPPORT_RELATIONS:
                entity = scene_entity((fact.get("references") or [None])[0])
                if entity is not None and entity != subject:
                    return entity
        return None

    def region_of(
        arguments: Mapping[str, Any],
        subject: str,
        support: str,
        rows: list[tuple[str, str]],
        approximations: list[str],
        used: set[tuple[str, str]] | None = None,
    ) -> list[dict[str, Any]]:
        """Where on its support a placement lands, as typed constraints.

        Centering, proximity to a centre or to another object, a view-frame
        side or depth, a side of a located point and a distance change from a
        located point each select a region of the support top. A constraint
        that names nothing locatable is reported as approximated. ``used``
        collects the relation rows that became a constraint.
        """
        region: list[dict[str, Any]] = []
        for effect in arguments.get("effects", []):
            if not any(owner(item) == subject for item in effect.get("subjects", [])):
                continue
            kind = effect.get("kind")
            if kind == "view_location":
                reference = (effect.get("references") or [None])[0]
                selectors = {
                    axis: effect[axis]
                    for axis in ("lateral", "depth")
                    if effect.get(axis)
                }
                if effect.get("frame") == "reference" and (
                    scene_entity(reference) != support
                ):
                    approximations.append(
                        f"the view location relative to {reference!r} is taken on "
                        f"the support {support!r}"
                    )
                region.append({"kind": "view_location", **selectors})
            elif kind == "distance_change":
                point = point_of((effect.get("references") or [None])[0])
                if point is None:
                    approximations.append(
                        "the distance change from "
                        f"{effect.get('references')!r} is not located"
                    )
                    continue
                region.append(
                    {
                        "kind": "distance_change",
                        "comparison": effect["comparison"],
                        "point": point,
                    }
                )
        for value, reference in rows:
            entity = scene_entity(reference)
            point = point_of(reference)
            constraints = len(region)
            if view_spot(reference):
                # A spot such as the far side of the table is its region.
                if value in _SUPPORT_RELATIONS or value in ("near", "next_to"):
                    region.append(
                        {"kind": "view_location", **view_selectors(reference)}
                    )
                    if used is not None:
                        used.add((value, reference))
                continue
            if value in ("centered_on", "at") and point in (
                {"entity": support},
                {"center_of": support},
            ):
                region.append({"kind": "centered"})
            elif value == "near_center_of" and entity == support:
                region.append({"kind": "near_center"})
            elif value in _SUPPORT_SIDES and entity == support:
                axis, side = _SUPPORT_SIDES[value]
                region.append({"kind": "view_location", axis: side})
            elif value in _SIDE_RELATIONS and point is not None:
                region.append(
                    {
                        "kind": "side",
                        "relation": _SIDE_RELATIONS[value],
                        "point": point,
                    }
                )
            elif value in ("near_center_of", "near", "next_to") and point is not None:
                region.append({"kind": "near", "point": point})
            if used is not None and len(region) > constraints:
                used.add((value, reference))
        kinds = {item["kind"] for item in region}
        if {"centered", "near_center"} <= kinds:
            region = [item for item in region if item["kind"] != "near_center"]
        return region

    def destination(
        arguments: Mapping[str, Any], subject: str, approximations: list[str]
    ) -> dict[str, Any]:
        """Choose the closest call kind, reference, relation and region.

        A relation the chosen call cannot express is reported as approximated.
        Only a placement with no locatable destination at all is unsupported.
        """
        rows = relations(arguments, subject)
        result = None
        honored: set[tuple[str, str]] = set()
        for value, reference in rows:
            entity = scene_entity(reference)
            if value == "hung_by" and entity not in (None, subject):
                approximations.append(
                    f"hanging on {reference!r} is approximated by setting it down "
                    f"on {entity!r}"
                )
                honored.add((value, reference))
                result = {"kind": "place", "reference": entity, "relation": "on"}
                break
            if value == "inside" and entity not in (None, subject):
                if reference != entity and articulated(reference):
                    # Inside a moving part, such as a drawer: the binder lands
                    # the object on that part's link, where no region applies.
                    honored.add((value, reference))
                    result = {
                        "kind": "place",
                        "reference": entity,
                        "relation": "inside",
                        "part": reference,
                    }
                    rest = sorted(
                        {
                            effect["kind"]
                            for effect in arguments.get("effects", [])
                            if effect.get("kind")
                            in ("view_location", "distance_change")
                            and any(
                                owner(item) == subject
                                for item in effect.get("subjects", [])
                            )
                        }
                    )
                    if rest:
                        approximations.append(
                            f"the placement inside {reference!r} does not also "
                            f"enforce {rest!r}"
                        )
                    break
                if reference != entity:
                    approximations.append(
                        f"inside {reference!r} is approximated by inside its owner "
                        f"{entity!r}"
                    )
                honored.add((value, reference))
                result = {"kind": "place", "reference": entity, "relation": "inside"}
                # Where in the container it lands, as on a support.
                region = region_of(
                    arguments, subject, entity, rows, approximations, honored
                )
                if region:
                    result["region"] = region
                break
        if result is None:
            sides = [
                (value, reference)
                for value, reference in rows
                if value in _SIDE_RELATIONS
                and not is_target(reference)
                and scene_entity(reference) not in (None, subject)
                and scene_entity(reference) not in surfaces
            ]
            if sides:
                value, reference = sides[0]
                entity = scene_entity(reference)
                # Placed beside the reference, level with it on its support.
                honored |= {
                    (value, reference),
                    ("next_to", reference),
                    ("near", reference),
                } | {
                    (item, other)
                    for item, other in rows
                    if item in _SUPPORT_RELATIONS and scene_entity(other) in surfaces
                }
                rest = sorted(
                    {
                        effect["kind"]
                        for effect in arguments.get("effects", [])
                        if effect.get("kind") in ("view_location", "distance_change")
                    }
                )
                if rest:
                    approximations.append(
                        f"the placement beside {entity!r} does not also enforce "
                        f"{rest!r}"
                    )
                result = {
                    "kind": "place_relative",
                    "reference": entity,
                    "relation": _SIDE_RELATIONS[value],
                }
        if result is None:
            support = None
            for value, reference in rows:
                if value not in _SUPPORT_RELATIONS:
                    continue
                if view_spot(reference):
                    # A spot named by its side of the view lies on the
                    # support it belongs to, or on the subject's own.
                    entity = scene_entity(reference) or initial_support(subject)
                elif is_target(reference) and target_center(reference):
                    entity = target_center(reference)
                else:
                    entity = scene_entity(reference)
                if entity not in (None, subject):
                    support = entity
                    break
            if support is None and subject in last_contact:
                reference, relation = last_contact[subject]
                result = {
                    "kind": "place",
                    "reference": reference,
                    "relation": "inside" if relation == "inside" else "on",
                }
            else:
                if support is None:
                    support = initial_support(subject) or (
                        surfaces[0] if surfaces else None
                    )
                    if support is None:
                        raise _Unsupported(
                            "the placement names no locatable destination and the "
                            "scene declares no supporting surface"
                        )
                    named = [reference for _, reference in rows]
                    if named:
                        approximations.append(
                            f"the destination {named[0]!r} is not located; the "
                            f"object is set down on {support!r}"
                        )
                region = region_of(arguments, subject, support, rows, approximations)
                honored |= {
                    (value, reference)
                    for value, reference in rows
                    if value in _SUPPORT_RELATIONS
                    or value in ("near_center_of", "near", "next_to")
                    or value in _SIDE_RELATIONS
                }
                result = {"kind": "place", "reference": support, "relation": "on"}
                if region:
                    result["region"] = region
        unhandled = sorted({value for value, _ in rows if (value, _) not in honored})
        if unhandled:
            approximations.append(
                f"the placement does not enforce {unhandled!r}; the chosen "
                f"{result['kind']!r} call is the closest"
            )
        return result

    def placement_posture(
        arguments: Mapping[str, Any],
        subject: str,
        approximations: list[str],
        notes: list[str],
    ) -> None:
        """Report how the placement's requested posture is reached.

        A placement keeps the orientation its object is held in: the posture
        an earlier step turned it to, or else its starting posture.
        """
        value = orientation(arguments)
        if value is None:
            return
        if subject in turned:
            if value == "tilted":
                approximations.append(
                    "leaning is approximated by standing the object up before "
                    "placing it; its support decides the final lean"
                )
            else:
                notes.append(f"the placement keeps the turn that makes it {value!r}")
            return
        start = starts_standing(subject)
        if value in _LEVEL and start is True:
            approximations.append(
                f"the object starts upright; no call lays it {value!r} here, so it "
                "keeps its posture"
            )
        elif value not in _UPRIGHT | _LEVEL | {"opening_up"}:
            approximations.append(
                f"no call places an object {value!r}; it keeps its posture"
            )
        else:
            notes.append(f"the object keeps its starting posture, {value!r}")

    for index, (step_id, verb, call) in enumerate(steps):
        arguments = call["arguments"]
        arms = list(arguments.get("arms", []))
        raw_subject = (arguments.get("subjects") or [None])[0]
        subject = None if raw_subject is None else owner(raw_subject)
        if verb in {"pick", "grasp"} and subject is not None and arms == ["auto"]:
            # Preserve the arm required later in this hold. A handover
            # constrains the giver and ends the original hold.
            for _, later_verb, later in steps[index + 1 :]:
                args = later["arguments"]
                if subject not in {owner(item) for item in args.get("subjects", [])}:
                    continue
                assigned = args.get("arms", [])
                if assigned and assigned[0] != "auto":
                    arms = assigned[:1]
                    break
                if later_verb == "handover" or lets_go(later_verb, later):
                    break
        emitted: list[dict[str, Any]] = []
        approximations: list[str] = []
        notes: list[str] = []
        missing = None

        def emit(
            payload: dict[str, Any],
            *,
            reference: str | None = None,
            relation: str | None = None,
            intent: dict[str, Any] | None = None,
            hint: dict[str, Any] | None = None,
        ) -> None:
            node_id = f"{step_id}_{len(emitted) + 1}" if emitted else step_id
            emitted.append({"id": node_id, "call": payload})
            annotations[node_id] = {
                "object": subject,
                "reference": reference,
                "relation": relation,
                "intent": {"verb": verb, **(intent or {})},
            }
            if hint:
                hints[node_id] = hint

        def target(prefix: str) -> str:
            nonlocal targets
            targets += 1
            return f"{prefix}_{targets:02d}"

        grip_sites = {
            effect["arms"][0]: effect["part"]
            for effect in arguments.get("effects", [])
            if effect.get("kind") == "grasped_at" and effect.get("arms")
        }
        try:
            if verb == "open_grippers":
                for arm in arms or ["auto"]:
                    if not opens_hand(index, arm):
                        hand = "the hand" if arm == "auto" else f"the {arm!r} hand"
                        approximations.append(
                            f"no call opens {hand} here; it stays as the last "
                            "call left it"
                        )
                if not approximations:
                    notes.append(_ABSORBED)
            elif verb in _ABSORBED_VERBS:
                notes.append(_ABSORBED)
            elif verb == "return_arms":
                named = [arm for arm in arms if arm != "auto"]
                parked = named or (
                    sorted(park_arms) if park_arms is not None else [None]
                )
                for arm in parked:
                    if park_arms is not None and arm not in park_arms:
                        approximations.append(
                            f"the {arm!r} arm has no parked posture; it stays "
                            "where the last call left it"
                        )
                        continue
                    emit(
                        {
                            "kind": "registered",
                            "call_id": "simulation.park",
                            "arguments": {},
                            "resources": {} if arm is None else {"primary": arm},
                        }
                    )
                if emitted:
                    approximations.append(_PARKED_RETURN)
                elif not parked:
                    approximations.append(
                        "no arm has a parked posture; the arms stay where the "
                        "last call left them"
                    )
            elif subject is None:
                raise _Unsupported(f"the {verb!r} step names no subject")
            elif verb in {"pick", "grasp"}:
                if articulated(raw_subject) and raw_subject != subject:
                    part_grasp[raw_subject] = tuple(arms)
                    if moved_later(index, raw_subject):
                        notes.append("the following joint call grasps this part")
                    else:
                        approximations.append(
                            f"no call only grasps {raw_subject!r}: a joint call "
                            "grasps a part to move it, and no step moves this one"
                        )
                elif subject not in objects:
                    raise _Unsupported(f"{subject!r} is not a scene object")
                elif len(arms) >= 2 and "auto" not in arms:
                    # Both arms carry the object with the one two-arm call. It
                    # releases the object at its target: the object's next
                    # placement, else where it started.
                    coordinated.add(subject)
                    later = next(
                        (
                            later_call["arguments"]
                            for _, later_verb, later_call in steps[index + 1 :]
                            if later_verb in {"place", "release"}
                            and subject
                            in {
                                owner(item)
                                for item in later_call["arguments"].get("subjects", [])
                            }
                        ),
                        None,
                    )
                    chosen = (
                        None
                        if later is None
                        else destination(later, subject, approximations)
                    )
                    if chosen is not None and (
                        chosen["kind"] != "place" or "part" in chosen
                    ):
                        approximations.append(
                            "the two-arm carry sets it down where it started; it "
                            f"cannot place it {chosen['relation']!r} "
                            f"{chosen['reference']!r}"
                        )
                        chosen = None
                    if chosen is None:
                        support = initial_support(subject)
                        if support is None:
                            raise _Unsupported(
                                f"a two-arm carry of {subject!r} needs the support "
                                "it starts on"
                            )
                        chosen = {"reference": support, "relation": "on"}
                        intent = {"return_to_start": True}
                        if later is None:
                            approximations.append(_TWO_ARM_RELEASE)
                    else:
                        intent = (
                            {"region": chosen["region"]} if "region" in chosen else {}
                        )
                    pair = (
                        {"left": "left", "right": "right"}
                        if set(arms[:2]) == {"left", "right"}
                        else {"left": arms[0], "right": arms[1]}
                    )
                    emit(
                        {
                            "kind": "registered",
                            "call_id": "simulation.coordinated_transport",
                            "arguments": {
                                "object": subject,
                                "target": target("carried"),
                            },
                            "resources": pair,
                        },
                        reference=chosen["reference"],
                        relation=chosen["relation"],
                        intent=intent,
                    )
                elif subject in holder:
                    notes.append("already held")
                else:
                    follow = next_step_of(index, subject)
                    follows_orient = follow is not None and follow[0] == "orient"
                    upright = follows_orient and orientation(follow[1]) in _UPRIGHT
                    pointing = (
                        pointing_goal(follow[1])[0]
                        if follows_orient and not upright
                        else None
                    )
                    standing = (
                        None if follows_orient else placed_standing(index, subject)
                    )
                    hint = (
                        {"grip_site": next(iter(grip_sites.values()))}
                        if grip_sites
                        else None
                    )
                    if grip_sites:
                        approximations.append(
                            "the grip site is recorded but not used; the grasp is "
                            "chosen from the object's validated grasps"
                        )
                    if arguments.get("parallel_group"):
                        approximations.append(
                            "simultaneous picks run one after the other"
                        )
                    turn = (
                        None
                        if pointing is None
                        else {"part": pointing.get("part"), "goal": pointing["goal"]}
                    )
                    turning = pointing is not None or upright or standing is not None
                    if turning and aligned_turns.get(subject, turn) != turn:
                        # The deployment configures one alignment direction
                        # per object: this turn is made while it is held.
                        approximations.append(
                            f"an earlier axis alignment already fixes how {subject!r} "
                            "is aligned; it is picked plainly and turned while held"
                        )
                        turning = False
                    if turning:
                        # Grasp, lift and turn in one call, which chooses a
                        # grasp that can make the turn.
                        aligned_turns[subject] = turn
                        if standing is not None:
                            notes.append(f"stood up for its {standing!r} placement")
                        emit(
                            {
                                "kind": "registered",
                                "call_id": "simulation.axis_align",
                                "arguments": {"object": subject},
                                "resources": resources(arms),
                            },
                            intent=(
                                {
                                    "orientation_goal": pointing["goal"]["value"],
                                    "pointing": pointing,
                                }
                                if pointing is not None
                                else {"orientation_goal": "upright"}
                            ),
                            hint=hint,
                        )
                        if pointing is not None or upright:
                            aligned_by_pick.add(subject)
                        turned.add(subject)
                    else:
                        emit(
                            {
                                "kind": "pick",
                                "object": subject,
                                "resources": resources(arms),
                            },
                            hint=hint,
                        )
                    holder[subject] = tuple(arms)
            elif verb == "orient" and subject in coordinated:
                value = orientation(arguments)
                if value in _LEVEL:
                    notes.append("the two-arm carry keeps the object level")
                else:
                    approximations.append(
                        f"the two-arm carry keeps its orientation, not {value!r}"
                    )
            elif verb == "orient":
                value = orientation(arguments)
                follow = next_step_of(index, subject)
                if subject in aligned_by_pick and (
                    value in _UPRIGHT or value in _POINTING
                ):
                    aligned_by_pick.discard(subject)
                    notes.append("done by the preceding axis alignment")
                elif subject not in holder:
                    raise _Unsupported(
                        "orienting an object that is not held has no call"
                    )
                elif value in _UPRIGHT or value in _LEVEL:
                    emit(
                        {
                            "kind": "registered",
                            "call_id": "simulation.move_held_object",
                            "arguments": {"object": subject, "target": target("held")},
                            "resources": resources(list(holder[subject])),
                        },
                        intent={
                            "orientation_goal": (
                                "upright" if value in _UPRIGHT else "horizontal"
                            ),
                            "in_place": True,
                        },
                    )
                    turned.add(subject)
                elif value in _POINTING:
                    pointing, unknown = pointing_goal(arguments)
                    if pointing is None:
                        approximations.append(
                            f"{unknown or 'the pointed part is unknown'}; the "
                            "object keeps the orientation it starts in"
                        )
                    else:
                        emit(
                            {
                                "kind": "registered",
                                "call_id": "simulation.move_held_object",
                                "arguments": {
                                    "object": subject,
                                    "target": target("held"),
                                },
                                "resources": resources(list(holder[subject])),
                            },
                            intent={
                                "orientation_goal": pointing["goal"]["value"],
                                "in_place": True,
                                "pointing": pointing,
                            },
                        )
                        turned.add(subject)
                elif follow is not None and follow[0] == "transfer_contents":
                    notes.append("the following pour makes this tilt")
                else:
                    approximations.append(
                        f"turning a held object {value!r} has no measured target; "
                        "it keeps its orientation"
                    )
            elif verb == "move_held" and subject in coordinated:
                notes.append("the two-arm carry makes this move")
            elif verb in {"place", "release"} and subject in coordinated:
                coordinated.discard(subject)
                notes.append("the two-arm carry sets it down")
            elif verb == "move_held":
                if subject not in holder:
                    raise _Unsupported(f"{subject!r} is not held")
                rows, centers, ignored = [], [], []
                for value, reference in relations(arguments, subject):
                    entity = scene_entity(reference)
                    if entity is None and is_target(reference):
                        center = target_center(reference)
                        if center is not None and value in (
                            "near_center_of",
                            "centered_on",
                            "centered_above",
                            "at",
                        ):
                            centers.append(("centered_on", center))
                            continue
                    if entity in (None, subject):
                        ignored.append(value)
                    elif value in ("near_center_of", "centered_on") and (
                        entity == owner(reference) and not is_target(reference)
                    ):
                        centers.append((value, entity))
                    elif value == "hung_by":
                        approximations.append(
                            f"hanging on {reference!r} is approximated by holding "
                            f"it above {entity!r} and setting it down there"
                        )
                        rows.append(("above", entity))
                    elif value in _HELD_CONTACT_RELATIONS:
                        if reference != entity:
                            approximations.append(
                                f"{value!r} {reference!r} is approximated by the "
                                f"same relation to its owner {entity!r}"
                            )
                        rows.append((value, entity))
                    else:
                        ignored.append(value)
                if ignored:
                    approximations.append(
                        f"the held move does not enforce {sorted(set(ignored))!r}"
                    )
                intent: dict[str, Any] = {}
                if arguments.get("direction"):
                    intent["direction"] = arguments["direction"]
                if arguments.get("extent"):
                    intent["extent"] = arguments["extent"]
                value = orientation(arguments)
                if value in _UPRIGHT:
                    intent["orientation_goal"] = "upright"
                    turned.add(subject)
                elif value is not None:
                    approximations.append(
                        f"the held move keeps the orientation, not {value!r}"
                    )
                change = next(
                    (
                        effect
                        for effect in arguments.get("effects", [])
                        if effect.get("kind") == "distance_change"
                    ),
                    None,
                )
                reference = relation = None
                if rows:
                    relation = _HELD_CONTACT_RELATIONS.get(rows[0][0], rows[0][0])
                    reference = rows[0][1]
                    last_contact[subject] = (
                        reference,
                        "inside" if relation == "inside" else "on",
                    )
                    # The binder decides whether this is a lift over the
                    # surface the object already rests on.
                    intent.pop("direction", None)
                elif centers:
                    # Carried over the centre of a surface at the held height;
                    # the destination replaces a bare direction.
                    value, entity = centers[0]
                    intent["over_center"] = {
                        "of": entity,
                        "exact": value == "centered_on",
                    }
                    intent.pop("direction", None)
                elif change is not None:
                    point = point_of((change.get("references") or [None])[0])
                    if point is None or "entity" not in point:
                        approximations.append(
                            "the held move ignores the distance change from "
                            f"{change.get('references')!r}, which is not an object"
                        )
                    else:
                        intent["approach"] = {
                            "reference": point["entity"],
                            "closer": change["comparison"] == "lt",
                        }
                for fact in arguments.get("effects", []):
                    if fact.get("kind") != "vertical_rise":
                        continue
                    if (
                        intent.get("direction") == "up"
                        and reference is None
                        and fact["comparison"] in ("ge", "gt")
                        and subject in fact["subjects"]
                    ):
                        intent["lift_height_m"] = max(
                            intent.get("lift_height_m", 0.0), fact["meters"]
                        )
                    else:
                        approximations.append(
                            "the held move cannot enforce this vertical rise constraint"
                        )
                emit(
                    {
                        "kind": "registered",
                        "call_id": "simulation.move_held_object",
                        "arguments": {"object": subject, "target": target("held")},
                        "resources": resources(list(holder[subject])),
                    },
                    reference=reference,
                    relation=relation,
                    intent=intent,
                )
            elif verb == "release" and raw_subject in part_grasp:
                del part_grasp[raw_subject]
                if raw_subject in moved_parts:
                    # The joint call that moved the part already let go of it.
                    notes.append("the joint call already lets go of this part")
                else:
                    approximations.append(
                        f"no call grasped {raw_subject!r} without moving it, so "
                        "there is nothing to let go of"
                    )
            elif verb in {"place", "release"}:
                if subject not in holder:
                    raise _Unsupported(f"{subject!r} is not held")
                chosen = destination(arguments, subject, approximations)
                placement_posture(arguments, subject, approximations, notes)
                arm = resources(list(holder[subject]))
                if chosen["kind"] == "place_relative":
                    emit(
                        {
                            "kind": "registered",
                            "call_id": "simulation.place_relative",
                            "arguments": {
                                "object": subject,
                                "reference": chosen["reference"],
                                "relation": chosen["relation"],
                            },
                            "resources": arm,
                        },
                        reference=chosen["reference"],
                        relation=chosen["relation"],
                    )
                else:
                    emit(
                        {
                            "kind": "place",
                            "object": subject,
                            chosen["relation"]: chosen["reference"],
                            "resources": arm,
                        },
                        reference=chosen["reference"],
                        relation=chosen["relation"],
                        intent=(
                            {"region": chosen["region"]} if "region" in chosen else None
                        ),
                        hint={"part": chosen["part"]} if "part" in chosen else None,
                    )
                holder.pop(subject, None)
                last_contact.pop(subject, None)
            elif verb == "handover":
                if len(arms) != 2 or "auto" in arms:
                    raise _Unsupported("a handover step must name its two arms")
                if subject not in objects:
                    raise _Unsupported(f"{subject!r} is not a scene object")
                if subject not in holder:
                    emit(
                        {
                            "kind": "pick",
                            "object": subject,
                            "resources": {"primary": arms[0]},
                        }
                    )
                emit(
                    {
                        "kind": "hand_over",
                        "object": subject,
                        "resources": {"source": arms[0], "destination": arms[1]},
                    }
                )
                holder[subject] = (arms[1],)
            elif verb == "transfer_contents":
                transferred = next(
                    (
                        effect
                        for effect in arguments.get("effects", [])
                        if effect.get("kind") == "transferred"
                    ),
                    None,
                )
                recipient = (
                    scene_entity(transferred["references"][-1])
                    if transferred and transferred.get("references")
                    else None
                )
                if subject not in holder:
                    raise _Unsupported(f"{subject!r} is not held")
                if recipient in (None, subject):
                    raise _Unsupported("the pour names no receiving scene object")
                arm = resources(list(holder[subject]))
                if last_contact.get(subject, (None,))[0] != recipient:
                    emit(
                        {
                            "kind": "registered",
                            "call_id": "simulation.move_held_object",
                            "arguments": {"object": subject, "target": target("held")},
                            "resources": arm,
                        },
                        reference=recipient,
                        relation="above",
                    )
                    last_contact[subject] = (recipient, "on")
                emit(
                    {
                        "kind": "registered",
                        "call_id": "simulation.pour",
                        "arguments": {"object": subject},
                        "resources": arm,
                    },
                    reference=recipient,
                    relation="above",
                )
            elif verb in {"press", "push", "actuate"}:
                # The binder measures where the part gives way along the stated
                # direction, or presses the top of an owner without joints.
                if any(
                    fact.get("kind") == "actuated"
                    and fact.get("value") == "other_from_initial"
                    for fact in arguments.get("effects", [])
                ):
                    approximations.append(
                        "a press cannot verify a persistent change from the initial switch state"
                    )
                hint = {"control": "press", "part": raw_subject, "owner": subject}
                if arguments.get("direction") in _STEP_DIRECTIONS:
                    hint["direction"] = dict(_STEP_DIRECTIONS[arguments["direction"]])
                emit(
                    {
                        "kind": "registered",
                        "call_id": "simulation.press",
                        "arguments": {"object": raw_subject},
                        "resources": resources(arms),
                    },
                    hint=hint,
                )
            elif verb in {"articulate", "turn"}:
                effect = next(
                    (
                        item
                        for item in arguments.get("effects", [])
                        if item.get("kind") == "articulated"
                    ),
                    None,
                )
                if effect is None or not articulated(raw_subject):
                    raise _Unsupported(
                        f"{raw_subject!r} is not a moving part of an articulated "
                        "scene object"
                    )
                mechanism, state = effect.get("mechanism"), effect.get("value")
                if mechanism not in ("hinge", "slide") or state not in (
                    "open",
                    "closed",
                ):
                    raise _Unsupported(
                        f"turning {raw_subject!r} {state!r} about a {mechanism!r} "
                        "has no joint call"
                    )
                if mechanism == "slide" and slide_state not in (None, state):
                    raise _Unsupported(
                        f"sliding {raw_subject!r} {state} after a slide made a "
                        f"part {slide_state} has no call: every slide of one plan "
                        "shares one pull or push direction"
                    )
                hint = {"control": mechanism, "part": raw_subject, "owner": subject}
                arm = resources(arms or list(part_grasp.get(raw_subject, ())))
                if mechanism == "hinge":
                    emit(
                        {
                            "kind": "registered",
                            "call_id": "simulation.open_door",
                            "arguments": {"object": raw_subject, "state": state},
                            "resources": arm,
                        },
                        hint=hint,
                    )
                else:
                    emit(
                        {
                            "kind": "registered",
                            "call_id": "simulation.articulation_link_slide",
                            "arguments": {"handle": raw_subject},
                            "resources": arm,
                        },
                        intent={"state": state},
                        hint=hint,
                    )
                    slide_state = state
                if raw_subject in part_grasp and not released_later(index, raw_subject):
                    approximations.append(
                        f"the joint call lets go of {raw_subject!r} after moving it; "
                        "the plan keeps holding it"
                    )
                moved_parts.add(raw_subject)
            else:
                raise _Unsupported(f"the verb {verb!r} has no executable call")
        except _Unsupported as error:
            missing = str(error)
            for item in emitted:
                annotations.pop(item["id"], None)
                hints.pop(item["id"], None)
            emitted = []

        if emitted:
            for item in emitted:
                nodes.append(
                    {
                        "id": item["id"],
                        "call": item["call"],
                        "depends_on": [nodes[-1]["id"]] if nodes else [],
                        "task_instance_id": step_id,
                        "task_type": verb,
                        "role": "primary",
                    }
                )
            groups.append(
                {
                    "id": step_id,
                    "task_type": verb,
                    "depends_on": [groups[-1]["id"]] if groups else [],
                    "node_ids": [item["id"] for item in emitted],
                    "success": {},
                }
            )
        row: dict[str, Any] = {
            "step": step_id,
            "verb": verb,
            "status": (
                "unsupported"
                if missing is not None
                else (
                    "approximated"
                    if approximations
                    else "absorbed" if not emitted else "lowered"
                )
            ),
            "calls": [
                item["call"].get("call_id", item["call"]["kind"]) for item in emitted
            ],
            "approximations": approximations,
            "notes": notes,
        }
        if missing is not None:
            row["missing"] = missing
        report.append(row)

    # The relative-place lowerer selects a route by object, reference and
    # relation; placements that repeat all three also name their stage.
    relative = [
        node
        for node in nodes
        if node["call"].get("call_id") == "simulation.place_relative"
    ]

    def selector(node: Mapping[str, Any]) -> tuple[str, str, str]:
        arguments = node["call"]["arguments"]
        return arguments["object"], arguments["reference"], arguments["relation"]

    repeated = Counter(map(selector, relative))
    for node in relative:
        if repeated[selector(node)] > 1:
            node["call"]["arguments"]["stage_id"] = node["task_instance_id"]

    used = {
        value[name]
        for value in annotations.values()
        for name in ("object", "reference")
        if value.get(name)
    }
    referenced = set()
    for value in annotations.values():
        intent = value["intent"]
        if "approach" in intent:
            referenced.add(intent["approach"]["reference"])
        if "over_center" in intent:
            referenced.add(intent["over_center"]["of"])
        for item in intent.get("region", []):
            referenced.update(item.get("point", {}).values())
        pointing = intent.get("pointing")
        if pointing is not None:
            for name in ("initial", "goal"):
                referenced.update(pointing[name].get("point", {}).values())
    referenced -= used
    used |= referenced
    grounding = {
        "objects": [
            {
                "id": role_id,
                "description": descriptions.get(role_id, role_id),
                "category": roles.get(role_id, {}).get("kind", "object"),
                "asset_kind": scene.get(role_id, {}).get("asset_kind", "rigid"),
                "provenance": "observed",
                "parent": None,
            }
            for role_id in sorted(objects)
        ],
        "bindings": {role_id: [role_id] for role_id in sorted(used)},
    }
    lowered = {
        "schema_version": graph["schema_version"],
        "task_id": graph["task_id"],
        "instruction": graph["instruction"],
        "planner_route": "hybrid_lowered",
        "integration_fingerprint": "0" * 64,
        "targets": {},
        "nodes": nodes,
        "task_groups": groups,
        "success": {"kind": "all_task_groups"},
    }
    return LoweredPlan(
        lowered, annotations, grounding, hints, report, tuple(sorted(referenced))
    )
