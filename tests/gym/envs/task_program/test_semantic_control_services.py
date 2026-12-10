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

"""Configured control declarations produce typed goals without a World."""

from __future__ import annotations
from types import SimpleNamespace
import pytest
import torch
from embodichain.lab.sim.atomic_skills import (
    ObjectSemantics,
    PressGoal,
    PressOptions,
    TwistGoal,
    TwistOptions,
    OpenDoorGoal,
    OpenDoorOptions,
    SceneEntityPose,
)
from embodichain.lab.sim.atomic_skills.affordance import (
    PressAffordance,
    TwistAffordance,
    OpenDoorAffordance,
)
from embodichain.lab.task_program.semantics import RegisteredSemanticCall
from embodichain.lab.task_program.integrations.configured import (
    _decode_registered_lowerer,
    _decode_skill_options,
)


def _affordance(kind):
    if kind == "press":
        return PressAffordance()
    if kind == "twist":
        return TwistAffordance(grasp_position=(0.0, 0.0, 0.0))
    return OpenDoorAffordance(
        mesh_vertices=torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        mesh_triangles=torch.tensor([[0, 1, 2]]),
        rotation_axis=torch.tensor([0.0, 0.0, 1.0]),
        axis_origin=(0.0, 0.0, 0.0),
        joint_name="hinge",
    )


@pytest.mark.parametrize(
    "kind,goal_type,options_type",
    [
        ("press", PressGoal, PressOptions),
        ("twist", TwistGoal, TwistOptions),
        ("open_door", OpenDoorGoal, OpenDoorOptions),
    ],
)
def test_configured_controls_have_unique_declarations_and_fresh_typed_lowerers(
    kind, goal_type, options_type
):
    factory = _decode_registered_lowerer(
        dict(kind=kind, object_affordances=[dict(object="control", affordance="aff")]),
        path="lowerer",
    )
    semantics = ObjectSemantics(
        affordance=_affordance(kind), geometry={}, entity_id="control"
    )
    registry = SimpleNamespace(object_semantics=lambda obj, affordance: semantics)
    robot = object()
    engine = SimpleNamespace(robot=robot)
    first = factory.create(
        simulation=None, robot=robot, scene_registry=registry, engine=engine
    )
    second = factory.create(
        simulation=None, robot=robot, scene_registry=registry, engine=engine
    )
    assert first is not second
    assert factory.call_id == first.call_id == f"simulation.{kind}"
    assert first.target_descriptor == factory.target_descriptor
    args = dict(object="control")
    if kind == "open_door":
        args["state"] = "open"
    call = RegisteredSemanticCall(call_id=factory.call_id, arguments=args)
    bound = SimpleNamespace(
        binding=SimpleNamespace(
            resources={
                "primary": SimpleNamespace(
                    endpoints={"motion": SimpleNamespace(task_state_key="arm")}
                )
            }
        )
    )
    context = SimpleNamespace(task=SimpleNamespace(get_held_object=lambda _: None))
    options = _decode_skill_options(dict(kind=kind), path="options")
    assert type(options) is options_type
    result = first.lower(call, context=context, bound=bound, option_template=options)
    assert type(result.goal) is goal_type
    assert isinstance(result.goal.target_pose, SceneEntityPose)
    assert result.goal.semantics is semantics
    if kind == "open_door":
        assert result.goal.open_fraction == 1.0
    context.task.get_held_object = lambda _: object()
    with pytest.raises(ValueError, match="free"):
        first.lower(call, context=context, bound=bound, option_template=options)


def test_pick_options_decode_the_grasp_selection_extensions():
    pick = _decode_skill_options(
        dict(
            kind="pick_up",
            approach_waypoint_spacing=0.01,
            release_clearance=0.005,
            least_motion_tolerance=1.5707963,
            least_motion_through_transport=True,
            max_screened_labels=100,
        ),
        path="options",
    )
    assert pick.approach_waypoint_spacing == 0.01
    assert pick.release_clearance == 0.005
    assert pick.least_motion_tolerance == 1.5707963
    assert pick.least_motion_through_transport is True
    assert pick.max_screened_labels == 100
    with pytest.raises(ValueError, match="max_screened_labels"):
        _decode_skill_options(
            dict(kind="pick_up", max_screened_labels=0), path="options"
        )
    hold = _decode_skill_options(
        dict(
            kind="coordinated_pickment",
            release_clearance=0.005,
            partition_order="outermost",
        ),
        path="options",
    )
    assert hold.release_clearance == 0.005
    assert hold.partition_order == "outermost"
    handover = _decode_skill_options(
        dict(
            kind="hand_over",
            screen_downstream_targets=True,
            exchange_toward_arm_roots=True,
        ),
        path="options",
    )
    assert handover.screen_downstream_targets is True
    assert handover.exchange_toward_arm_roots is True
    place = _decode_skill_options(
        dict(kind="place", approach_waypoint_spacing=0.01), path="options"
    )
    assert place.approach_waypoint_spacing == 0.01


@pytest.mark.parametrize("kind", ["press", "twist", "open_door"])
def test_control_bindings_reject_unknown_fields_and_duplicate_objects(kind):
    with pytest.raises(ValueError):
        _decode_registered_lowerer(
            dict(kind=kind, object_affordances=[], class_type="unsafe"), path="lowerer"
        )
    with pytest.raises(ValueError):
        _decode_registered_lowerer(
            dict(
                kind=kind,
                object_affordances=[
                    dict(object="a", affordance="x"),
                    dict(object="a", affordance="y"),
                ],
            ),
            path="lowerer",
        )


def test_press_lowerer_builds_an_explicit_press_point_without_a_joint():
    factory = _decode_registered_lowerer(
        dict(
            kind="press",
            press_points=[
                dict(object="bell", press_axis=[0, 0, -1], press_position=[0, 0, 0.05]),
                dict(
                    object="key",
                    press_axis=[0, 0, -1],
                    press_position=[0, 0, 0.01],
                    press_distance=0.013,
                ),
            ],
        ),
        path="lowerer",
    )
    # Affordance-only configs keep their revision; press points get their own.
    assert factory.revision == "2"
    assert (
        _decode_registered_lowerer(
            dict(
                kind="press",
                object_affordances=[dict(object="control", affordance="aff")],
            ),
            path="lowerer",
        ).revision
        == "1"
    )
    robot = object()
    lowerer = factory.create(
        simulation=None,
        robot=robot,
        scene_registry=SimpleNamespace(
            lookup=lambda entity_id: SimpleNamespace(
                ref=SimpleNamespace(entity_id=entity_id)
            )
        ),
        engine=SimpleNamespace(robot=robot, device="cpu"),
    )
    bound = SimpleNamespace(
        binding=SimpleNamespace(
            resources={
                "primary": SimpleNamespace(
                    endpoints={"motion": SimpleNamespace(task_state_key="arm")}
                )
            }
        )
    )
    template = _decode_skill_options(dict(kind="press"), path="options")

    def lower(object_id: str):
        return lowerer.lower(
            RegisteredSemanticCall(
                call_id="simulation.press", arguments=dict(object=object_id)
            ),
            context=SimpleNamespace(
                task=SimpleNamespace(get_held_object=lambda _: None)
            ),
            bound=bound,
            option_template=template,
        )

    bell = lower("bell")
    key = lower("key")
    # The preset owns the options; a point's own stroke rides on its target.
    assert bell.skill_options is None and key.skill_options is None
    assert bell.goal.semantics.affordance.press_distance is None
    assert key.goal.semantics.affordance.press_distance == pytest.approx(0.013)
    goal = bell.goal
    assert type(goal) is PressGoal
    affordance = goal.semantics.affordance
    assert type(affordance) is PressAffordance
    assert affordance.press_axis.tolist() == [0.0, 0.0, -1.0]
    assert affordance.press_position == pytest.approx((0.0, 0.0, 0.05))
    with pytest.raises(ValueError):
        _decode_registered_lowerer(dict(kind="press"), path="lowerer")
    with pytest.raises(ValueError, match="non-zero"):
        _decode_registered_lowerer(
            dict(
                kind="press",
                press_points=[
                    dict(object="bell", press_axis=[0, 0, 0], press_position=[0, 0, 0])
                ],
            ),
            path="lowerer",
        )
    with pytest.raises(ValueError):
        _decode_registered_lowerer(
            dict(
                kind="press",
                press_points=[
                    dict(
                        object="bell",
                        press_axis=[0, 0, -1],
                        press_position=[0, 0, 0],
                        press_distance=0.0,
                    )
                ],
            ),
            path="lowerer",
        )
    with pytest.raises(ValueError, match="unsupported fields"):
        _decode_registered_lowerer(dict(kind="twist", press_points=[]), path="lowerer")


def test_open_door_lowerer_builds_the_affordance_from_a_declared_link(monkeypatch):
    factory = _decode_registered_lowerer(
        dict(
            kind="open_door",
            articulation_links=[
                dict(
                    object="door_handle",
                    articulation_id="microwave",
                    articulation_simulation_uid="microwave_uid",
                    opening_direction=-1,
                )
            ],
        ),
        path="lowerer",
    )
    # Affordance-only configs keep their revision; handle links get their own.
    assert factory.revision == "2"
    assert (
        _decode_registered_lowerer(
            dict(
                kind="open_door",
                object_affordances=[dict(object="control", affordance="aff")],
            ),
            path="lowerer",
        ).revision
        == "1"
    )
    calls = []

    def from_articulation(articulation, link_name, **kwargs):
        calls.append((articulation, link_name, kwargs))
        return _affordance("open_door")

    monkeypatch.setattr(
        OpenDoorAffordance, "from_articulation", staticmethod(from_articulation)
    )
    from embodichain.lab.task_program.semantics import (
        SceneArticulationRef,
        SceneLinkRef,
    )

    def lookup(entity_id, expected_type):
        assert expected_type is SceneLinkRef
        return SimpleNamespace(
            ref=SimpleNamespace(entity_id=entity_id),
            parent=SceneArticulationRef("microwave"),
            native_name="handle_link",
        )

    robot, articulation = object(), object()
    lowerer = factory.create(
        simulation=SimpleNamespace(
            get_articulation=lambda uid: (
                articulation if uid == "microwave_uid" else None
            )
        ),
        robot=robot,
        scene_registry=SimpleNamespace(lookup=lookup),
        engine=SimpleNamespace(robot=robot),
    )
    assert calls == [
        (articulation, "handle_link", dict(hinge_joint_name=None, opening_direction=-1))
    ]
    bound = SimpleNamespace(
        binding=SimpleNamespace(
            resources={
                "primary": SimpleNamespace(
                    endpoints={"motion": SimpleNamespace(task_state_key="arm")}
                )
            }
        )
    )
    goal = lowerer.lower(
        RegisteredSemanticCall(
            call_id="simulation.open_door",
            arguments=dict(object="door_handle", state="open"),
        ),
        context=SimpleNamespace(task=SimpleNamespace(get_held_object=lambda _: None)),
        bound=bound,
        option_template=_decode_skill_options(dict(kind="open_door"), path="options"),
    ).goal
    assert type(goal) is OpenDoorGoal
    assert goal.open_fraction == 1.0
    assert goal.semantics.entity_id == "door_handle"
    with pytest.raises(ValueError, match="opening_direction"):
        _decode_registered_lowerer(
            dict(
                kind="open_door",
                articulation_links=[
                    dict(
                        object="door_handle",
                        articulation_id="microwave",
                        articulation_simulation_uid="microwave_uid",
                        opening_direction=0,
                    )
                ],
            ),
            path="lowerer",
        )
