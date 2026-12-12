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

"""Lowering of authoring-only hybrid intent steps to registered calls."""

from __future__ import annotations

from typing import Any

import pytest

from embodichain.gen_sim.task_engine.intent_lowering import lower_authoring_plan

pytestmark = pytest.mark.no_sim


def _plan(
    roles: dict[str, tuple[str, str | None]],
    scene: list[str],
    steps: list[tuple[str, list[str], list[str], list[dict[str, Any]]]],
    initial: list[dict[str, Any]] = (),
    articulated: tuple[str, ...] = (),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a task document and an authoring graph of intent steps.

    ``roles`` maps a role ID to its kind and owning role; ``steps`` lists
    (verb, subjects, arms, effects) in order, optionally followed by further
    step arguments.
    """
    document = {
        "configuration": {
            "roles": [
                {
                    "id": role_id,
                    "kind": kind,
                    "properties": {} if owner is None else {"part_of": owner},
                }
                for role_id, (kind, owner) in roles.items()
            ],
            "descriptions": {role_id: f"the {role_id}" for role_id in roles},
            "requirements": [
                {
                    "consumer": "scene",
                    "key": "scene_objects",
                    "value": [
                        {
                            "id": role_id,
                            "asset_kind": (
                                "articulated" if role_id in articulated else "rigid"
                            ),
                        }
                        for role_id in scene
                    ],
                }
            ],
        },
        "objectives": {
            "init": [
                {"predicate": "semantic_goal", "arguments": fact} for fact in initial
            ]
        },
    }
    graph = {
        "schema_version": "semantic_task_graph/v1",
        "task_id": "task",
        "instruction": "instruction",
        "nodes": [
            {
                "id": f"step_{index:02d}",
                "call": {
                    "kind": "registered",
                    "call_id": f"task_engine.intent.{verb}",
                    "arguments": {
                        "subjects": subjects,
                        "arms": arms,
                        "effects": effects,
                        **(extra[0] if extra else {}),
                    },
                    "resources": {},
                },
            }
            for index, (verb, subjects, arms, effects, *extra) in enumerate(steps, 1)
        ],
    }
    return document, graph


def _relation(subject: str, value: str, reference: str) -> dict[str, Any]:
    return {
        "kind": "relation",
        "subjects": [subject],
        "references": [reference],
        "value": value,
    }


def _orientation(subject: str, value: str, reference: str | None = None) -> dict:
    fact = {"kind": "orientation", "subjects": [subject], "value": value}
    if reference is not None:
        fact["references"] = [reference]
    return fact


def test_automatic_pick_preserves_later_arm_and_metric_lift() -> None:
    document, graph = _plan(
        {"cup": ("object", None), "table": ("surface", None)},
        ["cup", "table"],
        [
            ("pick", ["cup"], ["auto"], []),
            (
                "move_held",
                ["cup"],
                ["auto"],
                [
                    {
                        "kind": "vertical_rise",
                        "subjects": ["cup"],
                        "comparison": "ge",
                        "meters": 0.25,
                    }
                ],
                {"direction": "up"},
            ),
            ("place", ["cup"], ["left"], [_relation("cup", "on", "table")]),
        ],
    )
    lowered = lower_authoring_plan(document, graph)
    pick, lift, place = lowered.graph["nodes"]
    assert all(
        node["call"]["resources"] == {"primary": "left"} for node in (pick, lift, place)
    )
    assert lowered.annotations[lift["id"]]["intent"]["lift_height_m"] == 0.25


def test_placement_region_keeps_side_centre_distance_and_view_location() -> None:
    """'On the left side of the table, farther from the middle' is a region."""
    document, graph = _plan(
        {
            "card": ("object", None),
            "table": ("surface", None),
            "middle": ("target", None),
        },
        ["card", "table"],
        [
            ("pick", ["card"], ["left"], []),
            (
                "place",
                ["card"],
                ["left"],
                [
                    _relation("card", "on", "table"),
                    _relation("card", "left_of", "middle"),
                    {
                        "kind": "distance_change",
                        "subjects": ["card"],
                        "references": ["middle"],
                        "comparison": "gt",
                        "epoch": "initial",
                    },
                    {
                        "kind": "view_location",
                        "subjects": ["card"],
                        "frame": "table",
                        "lateral": "left",
                    },
                    {"kind": "released", "subjects": ["card"]},
                ],
            ),
        ],
        initial=[_relation("middle", "centered_on", "table")],
    )

    lowered = lower_authoring_plan(document, graph)

    place = lowered.graph["nodes"][1]
    assert place["call"] == {
        "kind": "place",
        "object": "card",
        "on": "table",
        "resources": {"primary": "left"},
    }
    region = lowered.annotations[place["id"]]["intent"]["region"]
    assert {"kind": "view_location", "lateral": "left"} in region
    assert {
        "kind": "side",
        "relation": "left_of",
        "point": {"center_of": "table"},
    } in region
    assert {
        "kind": "distance_change",
        "comparison": "gt",
        "point": {"center_of": "table"},
    } in region
    assert [row["status"] for row in lowered.report] == ["lowered", "lowered"]


@pytest.mark.parametrize("source", ["instruction", "image_observation"])
def test_pick_then_point_a_part_becomes_one_axis_alignment(source: str) -> None:
    """The starting direction comes from the instruction, else the image."""
    initial = (
        [_orientation("front", "pointing_away_from", "robot")]
        if source == "instruction"
        else []
    )
    document, graph = _plan(
        {
            "fan": ("object", None),
            "front": ("object", "fan"),
            "robot": ("robot", None),
            "mat": ("surface", None),
        },
        ["fan", "mat"],
        [
            ("pick", ["fan"], ["left"], []),
            (
                "orient",
                ["fan"],
                ["left"],
                [_orientation("front", "pointing_toward", "robot")],
            ),
            ("place", ["fan"], ["left"], [_relation("fan", "on", "mat")]),
        ],
        initial=initial,
    )
    observations = (
        [{"part": "front", "direction": "away_from_robot"}]
        if source == "image_observation"
        else []
    )

    lowered = lower_authoring_plan(document, graph, observations=observations)

    align, place = lowered.graph["nodes"]
    assert align["call"]["call_id"] == "simulation.axis_align"
    assert lowered.annotations[align["id"]]["intent"]["pointing"] == {
        "part": "front",
        "goal": {"value": "pointing_toward", "reference_robot": True},
        "initial": {"value": "pointing_away_from", "reference_robot": True},
        "source": source,
    }
    assert place["call"]["on"] == "mat"
    assert lowered.report[1]["status"] == "absorbed"


def test_pointing_without_a_starting_direction_keeps_the_posture() -> None:
    document, graph = _plan(
        {
            "fan": ("object", None),
            "front": ("object", "fan"),
            "robot": ("robot", None),
        },
        ["fan"],
        [
            ("pick", ["fan"], ["left"], []),
            (
                "orient",
                ["fan"],
                ["left"],
                [_orientation("front", "pointing_toward", "robot")],
            ),
        ],
    )

    lowered = lower_authoring_plan(document, graph)

    # Without a known start the turn is left out and reported, not refused.
    (pick,) = lowered.graph["nodes"]
    assert pick["call"]["kind"] == "pick"
    assert not lowered.unsupported
    row = lowered.report[1]
    assert row["status"] == "approximated"
    assert "starting direction of 'front'" in row["approximations"][0]
    assert "keeps the orientation it starts in" in row["approximations"][0]


def test_a_leaning_placement_stands_the_object_up_on_a_named_stand() -> None:
    """A stand the plan names as a target is still an object to find."""
    document, graph = _plan(
        {
            "phone": ("object", None),
            "stand": ("target", None),
            "table": ("surface", None),
        },
        ["phone", "table"],
        [
            ("pick", ["phone"], ["left"], []),
            (
                "place",
                ["phone"],
                ["left"],
                [
                    _relation("phone", "on", "stand"),
                    _relation("phone", "touching", "stand"),
                    _orientation("phone", "tilted"),
                ],
            ),
        ],
        initial=[
            _relation("stand", "on", "table"),
            _orientation("phone", "flat"),
        ],
    )

    lowered = lower_authoring_plan(document, graph)

    align, place = lowered.graph["nodes"]
    assert align["call"]["call_id"] == "simulation.axis_align"
    assert lowered.annotations[align["id"]]["intent"] == {
        "verb": "pick",
        "orientation_goal": "upright",
    }
    assert place["call"]["on"] == "stand"
    assert "stand" in lowered.grounding["bindings"]
    assert lowered.report[1]["status"] == "approximated"
    assert "standing the object up" in lowered.report[1]["approximations"][0]


def test_hanging_is_approximated_by_setting_down_on_the_hook_owner() -> None:
    document, graph = _plan(
        {
            "mug": ("object", None),
            "rack": ("object", None),
            "branch": ("target", "rack"),
        },
        ["mug", "rack"],
        [
            ("pick", ["mug"], ["right"], []),
            (
                "move_held",
                ["mug"],
                ["right"],
                [
                    {
                        "kind": "hung_by",
                        "subjects": ["mug"],
                        "references": ["branch"],
                    }
                ],
            ),
            (
                "release",
                ["mug"],
                ["right"],
                [{"kind": "released", "subjects": ["mug"]}],
            ),
        ],
    )

    lowered = lower_authoring_plan(document, graph)

    _, carry, place = lowered.graph["nodes"]
    assert lowered.annotations[carry["id"]]["reference"] == "rack"
    assert lowered.annotations[carry["id"]]["relation"] == "above"
    assert place["call"]["on"] == "rack"
    assert lowered.report[1]["status"] == "approximated"


def test_a_step_with_an_unknown_verb_names_what_is_missing() -> None:
    document, graph = _plan(
        {"box": ("object", None)}, ["box"], [("juggle", ["box"], ["left"], [])]
    )

    lowered = lower_authoring_plan(document, graph)

    (row,) = lowered.unsupported
    assert "'juggle' has no executable call" in row["missing"]
    assert lowered.graph["nodes"] == []


def test_a_two_arm_hold_is_carried_back_to_where_it_started() -> None:
    """Both arms lift a pot and keep holding it: the two-arm call releases."""
    document, graph = _plan(
        {
            "pot": ("container", None),
            "left_handle": ("object", "pot"),
            "table": ("surface", None),
        },
        ["pot", "table"],
        [
            (
                "pick",
                ["pot"],
                ["left", "right"],
                [{"kind": "held", "arms": ["left", "right"]}],
            ),
            (
                "move_held",
                ["pot"],
                ["left", "right"],
                [_relation("pot", "above", "table")],
                {"direction": "up"},
            ),
        ],
        initial=[_relation("pot", "on", "table")],
    )

    lowered = lower_authoring_plan(document, graph)

    (carry,) = lowered.graph["nodes"]
    assert carry["call"]["call_id"] == "simulation.coordinated_transport"
    assert carry["call"]["resources"] == {"left": "left", "right": "right"}
    annotation = lowered.annotations[carry["id"]]
    assert (annotation["reference"], annotation["relation"]) == ("table", "on")
    assert annotation["intent"]["return_to_start"] is True
    assert "two-arm carry that sets it back down" in (
        lowered.report[0]["approximations"][0]
    )
    assert lowered.report[1]["status"] == "absorbed"
    assert not lowered.unsupported


def test_a_two_arm_carry_lands_where_its_placement_says() -> None:
    document, graph = _plan(
        {
            "tray": ("object", None),
            "shelf": ("object", None),
            "table": ("surface", None),
        },
        ["tray", "shelf", "table"],
        [
            ("pick", ["tray"], ["left", "right"], []),
            ("place", ["tray"], ["left", "right"], [_relation("tray", "on", "shelf")]),
        ],
        initial=[_relation("tray", "on", "table")],
    )

    lowered = lower_authoring_plan(document, graph)

    (carry,) = lowered.graph["nodes"]
    annotation = lowered.annotations[carry["id"]]
    assert annotation["reference"] == "shelf"
    assert "return_to_start" not in annotation["intent"]
    # The carry releases where the plan does: nothing is approximated.
    assert [row["status"] for row in lowered.report] == ["lowered", "absorbed"]


def test_a_pour_tilts_the_held_source_over_its_receiver() -> None:
    """Tilt the small bin over the big one so the balls fall in."""
    document, graph = _plan(
        {
            "small_bin": ("container", None),
            "big_bin": ("container", None),
            "balls": ("object", None),
            "table": ("surface", None),
        },
        ["small_bin", "big_bin", "table"],
        [
            ("pick", ["small_bin"], ["left"], []),
            ("orient", ["small_bin"], ["left"], [_orientation("small_bin", "tilted")]),
            (
                "transfer_contents",
                ["small_bin"],
                ["left"],
                [
                    {
                        "kind": "transferred",
                        "subjects": ["balls"],
                        "references": ["small_bin", "big_bin"],
                    }
                ],
            ),
        ],
    )

    lowered = lower_authoring_plan(document, graph)

    pick, carry, pour = lowered.graph["nodes"]
    assert carry["call"]["call_id"] == "simulation.move_held_object"
    assert lowered.annotations[carry["id"]]["reference"] == "big_bin"
    assert pour["call"]["call_id"] == "simulation.pour"
    assert pour["call"]["resources"] == {"primary": "left"}
    assert lowered.annotations[pour["id"]]["reference"] == "big_bin"
    # The pour makes the tilt the plan states before it.
    assert lowered.report[1]["notes"] == ["the following pour makes this tilt"]
    assert not lowered.unsupported


def test_operated_parts_lower_to_joint_calls_on_the_part() -> None:
    """Pull a drawer open, put a toy inside it, then press a button."""
    document, graph = _plan(
        {
            "cabinet": ("object", None),
            "drawer": ("object", "cabinet"),
            "button": ("object", "cabinet"),
            "toy": ("object", None),
        },
        ["cabinet", "toy"],
        [
            ("grasp", ["drawer"], ["right"], [{"kind": "held", "arms": ["right"]}]),
            (
                "articulate",
                ["drawer"],
                [],
                [
                    {
                        "kind": "articulated",
                        "subjects": ["drawer"],
                        "mechanism": "slide",
                        "value": "open",
                    }
                ],
            ),
            ("pick", ["toy"], ["left"], []),
            ("place", ["toy"], ["left"], [_relation("toy", "inside", "drawer")]),
            (
                "press",
                ["button"],
                ["left"],
                [{"kind": "actuated", "subjects": ["button"], "value": "pressed"}],
                {"direction": "down"},
            ),
        ],
        articulated=("cabinet",),
    )

    lowered = lower_authoring_plan(document, graph)

    slide, _, place, press = lowered.graph["nodes"]
    # The slide takes the arm that grasped the drawer, and its hint names the
    # part the binder measures.
    assert slide["call"]["call_id"] == "simulation.articulation_link_slide"
    assert slide["call"]["arguments"] == {"handle": "drawer"}
    assert slide["call"]["resources"] == {"primary": "right"}
    assert lowered.annotations[slide["id"]]["intent"]["state"] == "open"
    assert lowered.hints[slide["id"]] == {
        "control": "slide",
        "part": "drawer",
        "owner": "cabinet",
    }
    # Nothing lets go of the drawer later, but the slide does.
    assert "lets go of 'drawer'" in lowered.report[1]["approximations"][0]
    assert place["call"]["inside"] == "cabinet"
    assert lowered.hints[place["id"]] == {"part": "drawer"}
    assert press["call"]["arguments"] == {"object": "button"}
    assert lowered.hints[press["id"]]["owner"] == "cabinet"
    # The binder presses only along the stated direction.
    assert lowered.hints[press["id"]]["direction"] == {"value": "pointing_down"}
    assert not lowered.unsupported


def test_opening_then_closing_a_drawer_is_reported_unsupported() -> None:
    """Open a drawer, put a toy in it, close it: the close has no call.

    The binder gives every slide of a plan one pull or push direction, so the
    plan stops at lowering rather than lowering both slides and failing to
    bind them.
    """

    def slide(value: str) -> tuple:
        return (
            "articulate",
            ["drawer"],
            [],
            [
                {
                    "kind": "articulated",
                    "subjects": ["drawer"],
                    "mechanism": "slide",
                    "value": value,
                }
            ],
        )

    document, graph = _plan(
        {
            "cabinet": ("object", None),
            "drawer": ("object", "cabinet"),
            "toy": ("object", None),
        },
        ["cabinet", "toy"],
        [
            ("grasp", ["drawer"], ["right"], [{"kind": "held", "arms": ["right"]}]),
            slide("open"),
            ("pick", ["toy"], ["left"], []),
            ("place", ["toy"], ["left"], [_relation("toy", "inside", "drawer")]),
            ("grasp", ["drawer"], ["right"], [{"kind": "held", "arms": ["right"]}]),
            slide("closed"),
        ],
        articulated=("cabinet",),
    )

    lowered = lower_authoring_plan(document, graph)

    assert lowered.report[1]["status"] != "unsupported"
    (close,) = lowered.unsupported
    assert close["step"] == lowered.report[-1]["step"]
    assert "sliding 'drawer' closed after a slide made a part open" in close["missing"]


def test_releasing_a_part_after_its_joint_call_is_absorbed() -> None:
    door = {"kind": "articulated", "subjects": ["door"], "mechanism": "hinge"}
    document, graph = _plan(
        {"oven": ("object", None), "door": ("object", "oven")},
        ["oven"],
        [
            ("grasp", ["door"], ["left"], [{"kind": "held", "arms": ["left"]}]),
            ("articulate", ["door"], [], [{**door, "value": "open"}]),
            ("release", ["door"], ["left"], [{"kind": "released"}]),
        ],
        articulated=("oven",),
    )

    lowered = lower_authoring_plan(document, graph)

    (node,) = lowered.graph["nodes"]
    assert node["call"]["call_id"] == "simulation.open_door"
    assert node["call"]["resources"] == {"primary": "left"}
    # The plan lets go as the door call does: nothing is approximated.
    assert [row["status"] for row in lowered.report] == [
        "absorbed",
        "lowered",
        "absorbed",
    ]


def test_turning_a_part_of_a_rigid_object_names_what_is_missing() -> None:
    document, graph = _plan(
        {"box": ("object", None), "lid": ("object", "box")},
        ["box"],
        [
            (
                "articulate",
                ["lid"],
                ["left"],
                [
                    {
                        "kind": "articulated",
                        "subjects": ["lid"],
                        "mechanism": "hinge",
                        "value": "open",
                    }
                ],
            )
        ],
    )

    (row,) = lower_authoring_plan(document, graph).unsupported
    assert "not a moving part of an articulated scene object" in row["missing"]


def test_a_held_move_toward_a_surface_centre_carries_it_there() -> None:
    document, graph = _plan(
        {"pan": ("object", None), "table": ("surface", None)},
        ["pan", "table"],
        [
            ("pick", ["pan"], ["left"], []),
            (
                "move_held",
                ["pan"],
                ["left"],
                [_relation("pan", "near_center_of", "table")],
            ),
        ],
    )

    lowered = lower_authoring_plan(document, graph)

    carry = lowered.graph["nodes"][1]
    assert lowered.annotations[carry["id"]]["intent"]["over_center"] == {
        "of": "table",
        "exact": False,
    }
    assert lowered.referenced == ("table",)


def test_an_inside_placement_keeps_where_in_the_container_it_lands() -> None:
    """'Put the toy in the left side of the basket' keeps the left side."""
    document, graph = _plan(
        {"toy": ("object", None), "basket": ("object", None)},
        ["toy", "basket"],
        [
            ("pick", ["toy"], ["left"], []),
            (
                "place",
                ["toy"],
                ["left"],
                [
                    _relation("toy", "inside", "basket"),
                    {
                        "kind": "view_location",
                        "subjects": ["toy"],
                        "frame": "basket",
                        "lateral": "left",
                    },
                ],
            ),
        ],
    )

    lowered = lower_authoring_plan(document, graph)

    place = lowered.graph["nodes"][1]
    assert place["call"]["inside"] == "basket"
    assert lowered.annotations[place["id"]]["intent"]["region"] == [
        {"kind": "view_location", "lateral": "left"}
    ]
    assert lowered.report[1]["status"] == "lowered"


def test_a_second_turn_toward_another_direction_is_made_while_held() -> None:
    """One alignment direction is configured per object: turn it again held."""
    document, graph = _plan(
        {
            "shoe": ("object", None),
            "toe": ("object", "shoe"),
            "robot": ("robot", None),
            "mat": ("surface", None),
        },
        ["shoe", "mat"],
        [
            ("pick", ["shoe"], ["left"], []),
            ("orient", ["shoe"], ["left"], [_orientation("toe", "pointing_left")]),
            ("place", ["shoe"], ["left"], [_relation("shoe", "on", "mat")]),
            ("pick", ["shoe"], ["left"], []),
            ("orient", ["shoe"], ["left"], [_orientation("toe", "pointing_right")]),
        ],
        initial=[_orientation("toe", "pointing_away_from", "robot")],
    )

    lowered = lower_authoring_plan(document, graph)

    calls = [
        node["call"].get("call_id", node["call"]["kind"])
        for node in lowered.graph["nodes"]
    ]
    assert calls == [
        "simulation.axis_align",
        "place",
        "pick",
        "simulation.move_held_object",
    ]
    turn = lowered.graph["nodes"][3]
    assert lowered.annotations[turn["id"]]["intent"]["pointing"]["goal"] == {
        "value": "pointing_right"
    }
    assert "turned while held" in lowered.report[3]["approximations"][0]


def test_grasping_and_releasing_a_part_without_moving_it_is_reported() -> None:
    document, graph = _plan(
        {"oven": ("object", None), "door": ("object", "oven")},
        ["oven"],
        [
            ("grasp", ["door"], ["left"], [{"kind": "held", "arms": ["left"]}]),
            ("release", ["door"], ["left"], [{"kind": "released"}]),
        ],
        articulated=("oven",),
    )

    lowered = lower_authoring_plan(document, graph)

    # No call holds a part without moving it: both steps say so.
    assert not lowered.graph["nodes"]
    assert [row["status"] for row in lowered.report] == [
        "approximated",
        "approximated",
    ]
    assert "no step moves this one" in lowered.report[0]["approximations"][0]
    assert "nothing to let go of" in lowered.report[1]["approximations"][0]


@pytest.mark.parametrize("park_arms", [None, {"left"}])
def test_returning_the_arms_parks_each_arm_with_a_parked_posture(
    park_arms: set[str] | None,
) -> None:
    document, graph = _plan(
        {"cup": ("object", None), "table": ("surface", None)},
        ["cup", "table"],
        [
            ("pick", ["cup"], ["left"], []),
            ("place", ["cup"], ["left"], [_relation("cup", "on", "table")]),
            ("return_arms", [], ["left", "right"], []),
        ],
    )

    lowered = lower_authoring_plan(document, graph, park_arms=park_arms)

    parks = [
        node["call"]
        for node in lowered.graph["nodes"]
        if node["call"].get("call_id") == "simulation.park"
    ]
    arms = ["left"] if park_arms else ["left", "right"]
    assert parks == [
        {
            "kind": "registered",
            "call_id": "simulation.park",
            "arguments": {},
            "resources": {"primary": arm},
        }
        for arm in arms
    ]
    row = lowered.report[2]
    assert row["status"] == "approximated"
    assert "parked posture" in row["approximations"][-1]
    if park_arms:
        assert "'right' arm has no parked posture" in row["approximations"][0]


def test_opening_a_hand_is_absorbed_only_where_a_neighbouring_call_opens_it() -> None:
    """A press closes the hand; a placement or the next grasp opens it."""
    pressed = {"kind": "actuated", "subjects": ["button"], "value": "pressed"}
    document, graph = _plan(
        {
            "bell": ("object", None),
            "button": ("object", "bell"),
            "cup": ("object", None),
            "table": ("surface", None),
        },
        ["bell", "cup", "table"],
        [
            ("press", ["button"], ["right"], [pressed], {"direction": "down"}),
            ("open_grippers", [], ["right"], []),
            ("open_grippers", [], ["left"], []),
            ("pick", ["cup"], ["left"], []),
            ("place", ["cup"], ["left"], [_relation("cup", "on", "table")]),
            ("move_gripper", [], ["left"], []),
            ("open_grippers", [], ["left"], []),
        ],
        articulated=("bell",),
    )

    lowered = lower_authoring_plan(document, graph)

    after_press, before_pick, after_place = (lowered.report[i] for i in (1, 2, 6))
    # Nothing opens the hand the press closed, and the report says so.
    assert after_press["status"] == "approximated"
    assert after_press["approximations"] == [
        "no call opens the 'right' hand here; it stays as the last call left it"
    ]
    # The pick opens the hand before it grasps; the placement lets go.
    assert before_pick["status"] == after_place["status"] == "absorbed"
