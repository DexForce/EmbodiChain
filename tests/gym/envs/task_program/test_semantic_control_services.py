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


def test_home_uses_deployment_joint_order() -> None:
    """Interleaved robot joints must keep their side when returning home."""
    from embodichain.lab.gym.utils._component_composition import _bind_initial_park

    simulation = dict(
        init_qpos_joint_names=["a", "b", "c"],
        init_qpos=[0.2, 0.3, 0.5],
        control_parts={"arm": ["c", "a"]},
    )
    profile = {
        "command_presets": [dict(control_part="arm", commands=dict(park="init_qpos"))]
    }
    _bind_initial_park(simulation, profile)
    assert profile["command_presets"][0]["commands"]["park"] == [0.5, 0.2]
    profile["command_presets"][0]["commands"]["park"] = "init_qpos"
    simulation["init_qpos_joint_names"] = ["a", "b", "a"]
    with pytest.raises(ValueError, match="unique"):
        _bind_initial_park(simulation, profile)


def test_contact_and_pour_routes_reject_ambiguous_targets() -> None:
    """A repeated source or an invalid contact cannot choose a physical target."""
    press = dict(
        kind="press",
        contacts=[dict(link="button", point=[0.0, 0.0, 0.01], axis=[0.0, 0.0, 0.0])],
    )
    with pytest.raises(ValueError, match="nonzero"):
        _decode_registered_lowerer(press, path="service")
    pose = torch.eye(4).flatten().tolist()
    route = dict(
        object_id="bottle",
        target=dict(
            receiver_id="cup",
            source_mouth_pose=pose,
            receiver_mouth_pose=pose,
            mouth_radius=0.01,
            receiver_radius=0.04,
        ),
    )
    with pytest.raises(ValueError, match="unique"):
        _decode_registered_lowerer(
            dict(kind="pour", routes=[route, route]), path="service"
        )
    with pytest.raises(ValueError, match="direction"):
        _decode_registered_lowerer(
            dict(
                kind="open_door",
                link="lid",
                articulation_id="box",
                articulation_simulation_uid="box",
                opening_direction=0,
            ),
            path="service",
        )
    with pytest.raises(ValueError, match="landmark"):
        _decode_registered_lowerer(
            dict(
                kind="pick_fabric",
                material_uid="cloth",
                regions=[dict(name="hem", operation="pinch")],
            ),
            path="service",
        )


def test_presentation_is_reserved_for_continuation_handover() -> None:
    """A destination-release pose cannot double as a presentation frame."""
    with pytest.raises(ValueError, match="release_at_target"):
        _decode_skill_options(
            dict(kind="hand_over", use_target_as_exchange=True), path="options"
        )
    option = _decode_skill_options(
        dict(kind="hand_over", use_target_as_exchange=True, release_at_target=False),
        path="options",
    )
    assert option.use_target_as_exchange
    with pytest.raises(ValueError, match="approach_fraction"):
        _decode_skill_options(
            dict(kind="coordinated_pickment", approach_fraction=1.0), path="options"
        )


def test_press_decodes_side_contact() -> None:
    """A side contact must still have a usable local tool axis."""
    option = _decode_skill_options(
        dict(kind="press", tool_axis=[0.0, 0.0, -1.0]), path="options"
    )
    assert option.tool_axis == (0.0, 0.0, -1.0)
    with pytest.raises(ValueError, match="tool_axis"):
        _decode_skill_options(
            dict(kind="press", tool_axis=[0.0, 0.0, 0.0]), path="options"
        )


def test_place_decodes_axial_retreat() -> None:
    options = _decode_skill_options(
        dict(kind="place", retract_along_grasp_axis=True), path="options"
    )
    assert options.retract_along_grasp_axis


def test_pour_decodes_stream_offset() -> None:
    """A calibrated stream offset survives declarative option decoding."""
    option = _decode_skill_options(
        dict(kind="pour", stream_offset=0.034), path="options"
    )
    assert option.stream_offset == pytest.approx(0.034)


def test_twist_contact_uses_object_local_axis_and_observed_pose() -> None:
    """A rigid fastener can be reseated and twisted at its observed pose."""
    from embodichain.lab.task_program.semantics import SceneObjectRef

    contact = dict(
        object="nut", axis=[0, 0, -1], origin=[0, 0, 0], point=[0, 0, 0.01], roll=0.3
    )
    factory = _decode_registered_lowerer(
        dict(kind="twist", contacts=[contact]), path="service"
    )
    robot = object()
    lowerer = factory.create(
        simulation=None,
        robot=robot,
        engine=SimpleNamespace(robot=robot),
        scene_registry=SimpleNamespace(resolve=SceneObjectRef),
    )
    endpoint = SimpleNamespace(task_state_key="arm")
    bound = SimpleNamespace(
        binding=SimpleNamespace(
            resources={"primary": SimpleNamespace(endpoints={"motion": endpoint})}
        )
    )
    goal = lowerer.lower(
        RegisteredSemanticCall(
            call_id="simulation.twist", arguments=dict(object="nut")
        ),
        context=SimpleNamespace(task=SimpleNamespace(get_held_object=lambda _: None)),
        bound=bound,
        option_template=TwistOptions(),
    ).goal
    assert isinstance(goal, TwistGoal)
    assert isinstance(goal.target_pose, SceneEntityPose)
    assert goal.target_pose.entity_id == "nut"
    assert goal.semantics.affordance.grasp_position == pytest.approx((0, 0, 0.01))
    assert goal.semantics.affordance.grasp_roll == 0.3
    assert goal.semantics.affordance.twist_axis.tolist() == [0, 0, -1]
    with pytest.raises(ValueError, match="nonzero"):
        _decode_registered_lowerer(
            dict(kind="twist", contacts=[dict(contact, axis=[0, 0, 0])]), path="service"
        )


def test_pour_offset_is_local_to_one_vessel() -> None:
    """One stream calibration leaves the shared tilt policy and other sources untouched."""
    from embodichain.lab.task_program.integrations._configured_services import (
        _PourLowerer,
    )
    from embodichain.lab.task_program.integrations.configured import _decode_pour_route
    from embodichain.lab.sim.atomic_skills import PourOptions

    pose = torch.eye(4).flatten().tolist()
    route = _decode_pour_route(
        dict(
            object_id="bottle",
            target=dict(
                receiver_id="cup",
                source_mouth_pose=pose,
                receiver_mouth_pose=pose,
                mouth_radius=0.01,
                receiver_radius=0.05,
                stream_offset=0.035,
            ),
        ),
        path="route",
    )
    options = PourOptions(stream_offset=0.01)
    call = RegisteredSemanticCall(
        call_id="simulation.pour", arguments={"object": "bottle"}
    )
    result = _PourLowerer("bottle", target=route.target).lower(
        call, context=None, bound=None, option_template=options
    )
    assert result.skill_options is None
    assert result.goal.target.stream_offset == 0.035
    assert options.stream_offset == 0.01


def test_fabric_edge_withdrawal_uses_observed_region_in_selected_row_order() -> None:
    """Mirrored edge contacts clear opposite sides before lifting vertically."""
    from embodichain.lab.sim.atomic_skills.primitives.contact import ContactPhase
    from embodichain.lab.task_program.integrations._fabric_contact import _FabricSource

    region = dict(
        name="edge", operation="retract", nodes=[0], clearance=0.04, edge_clearance=0.05
    )
    config = dict(kind="place_fabric", material_uid="cloth", regions=[region])
    factory = _decode_registered_lowerer(config, path="service")
    points = torch.tensor(
        [[[3.0, 0.0, 0.0], [2.0, 0.0, 0.0]], [[4.0, 0.0, 0.0], [5.0, 0.0, 0.0]]]
    )
    cloth = SimpleNamespace(data=SimpleNamespace(nodal_pos_w=points.clone()))
    qpos = torch.zeros((2, 4))
    robot = SimpleNamespace(
        get_qpos=lambda **kw: qpos,
        compute_fk=lambda *args, **kw: torch.eye(4).repeat(2, 1, 1),
    )
    source = _FabricSource(
        factory, SimpleNamespace(arena_offsets=torch.zeros(2, 3)), robot, cloth
    )
    endpoint = SimpleNamespace(
        target=SimpleNamespace(joint_ids=(0,), control_part="arm")
    )
    request = SimpleNamespace(
        goal=None, binding=SimpleNamespace(endpoint=lambda *args: endpoint)
    )
    context = SimpleNamespace(
        env_ids=torch.tensor([1, 0]),
        batch_size=2,
        robot=SimpleNamespace(qpos=qpos),
        require_control_dt=lambda: 0.04,
    )
    poses = source.resolve(
        ContactPhase("pose", "edge"), request, context, torch.ones(2, dtype=torch.bool)
    ).values
    torch.testing.assert_close(
        poses[:, -1, :3, 3], torch.tensor([[-0.05, 0.0, 0.04], [0.05, 0.0, 0.04]])
    )
    assert (poses[:, 0, 0, 3].abs() > poses[:, 0, 2, 3]).all()
    assert (poses[:, :, 2, 3].diff(dim=1) > 0).all()
    torch.testing.assert_close(points, cloth.data.nodal_pos_w)
    # Oblique approach. Follow the pad faces toward the free edge, so
    # neither closing surface sweeps across the seam during withdrawal.
    oblique = torch.eye(4).repeat(2, 1, 1)
    oblique[:, :2, :2] = torch.tensor([[0.6, -0.8], [0.8, 0.6]])
    robot.compute_fk = lambda *args, **kw: oblique
    slide = source.resolve(
        ContactPhase("pose", "edge"), request, context, torch.ones(2, dtype=torch.bool)
    ).values
    torch.testing.assert_close(
        slide[:, -1, :2, 3], torch.tensor([[-0.04, 0.03], [0.04, -0.03]])
    )
    with pytest.raises(ValueError, match="retraction"):
        _decode_registered_lowerer(
            dict(config, regions=[dict(region, operation="place")]), path="service"
        )


def test_fabric_release_uses_measured_jaw_gap() -> None:
    """A blocked pinch must not restart opening at the nominal closed command."""
    from embodichain.lab.sim.atomic_skills.primitives.contact import ContactPhase
    from embodichain.lab.task_program.integrations._fabric_contact import _FabricSource

    factory = _decode_registered_lowerer(
        dict(
            kind="place_fabric",
            material_uid="cloth",
            release_steps=4,
            regions=[dict(name="open", operation="release")],
        ),
        path="service",
    )
    commanded = torch.zeros((2, 3))
    observed = torch.tensor([[0.0, 0.004, 0.008], [0.0, 0.008, 0.004]])
    grip = SimpleNamespace(
        target=SimpleNamespace(joint_ids=(1, 2)),
        joint_positions=lambda *args, **kw: torch.full((2, 2), 0.02),
    )
    request = SimpleNamespace(
        goal=None, binding=SimpleNamespace(endpoint=lambda *args: grip)
    )
    source = _FabricSource(
        factory, None, SimpleNamespace(get_qpos=lambda **kw: commanded), None
    )
    context = SimpleNamespace(
        env_ids=torch.tensor([1, 0]), batch_size=2, robot=SimpleNamespace(qpos=observed)
    )
    opening = source.resolve(
        ContactPhase("joint", "open"), request, context, torch.ones(2, dtype=torch.bool)
    ).values
    torch.testing.assert_close(
        opening[:, 0], torch.tensor([[0.008, 0.011], [0.011, 0.008]])
    )
    torch.testing.assert_close(opening[:, -1], torch.full((2, 2), 0.02))
    assert not commanded.any()


def test_paired_fabric_arc_tracks_span_and_lands_at_clearance() -> None:
    """The paired carry clears the folded layer without raising its release point."""
    from embodichain.lab.sim.atomic_skills.primitives.contact import ContactPhase
    from embodichain.lab.sim.atomic_skills.primitives.coordinated_placement import (
        CoordinatedPlacementGoal,
        _CoordinatedContactGoal,
    )
    from embodichain.lab.task_program.integrations._fabric_contact import _FabricSource

    factory = _decode_registered_lowerer(
        dict(
            kind="fold_fabric",
            material_uid="cloth",
            regions=[
                dict(name=side, operation="carry", nodes=[index], clearance=0.02)
                for index, side in enumerate(("near", "far"))
            ],
        ),
        path="service",
    )
    qpos = torch.zeros((1, 2))
    robot = SimpleNamespace(
        get_qpos=lambda **kw: qpos,
        cfg=SimpleNamespace(solver_cfg={"arm": SimpleNamespace(root_link_name="root")}),
        get_link_pose=lambda **kw: torch.eye(4)[None],
        compute_fk=lambda *args, **kw: torch.eye(4)[None],
    )
    cloth = SimpleNamespace(
        data=SimpleNamespace(
            nodal_pos_w=torch.tensor([[[0.12, 0.0, 0.0], [0.24, 0.0, 0.0]]])
        )
    )
    source = _FabricSource(
        factory, SimpleNamespace(arena_offsets=torch.zeros(1, 3)), robot, cloth
    )
    endpoint = SimpleNamespace(
        target=SimpleNamespace(joint_ids=(0,), control_part="arm")
    )
    request = SimpleNamespace(
        goal=CoordinatedPlacementGoal(
            None,
            None,
            contact=_CoordinatedContactGoal("simulation.fold_fabric", "near", "far"),
        ),
        binding=SimpleNamespace(endpoint=lambda *args: endpoint),
    )
    context = SimpleNamespace(
        env_ids=torch.tensor([0]),
        batch_size=1,
        robot=SimpleNamespace(qpos=qpos),
        require_control_dt=lambda: 0.04,
    )
    for name, span in (("near", 0.12), ("far", 0.24)):
        poses = source.resolve(
            ContactPhase("pose", name),
            request,
            context,
            torch.ones(1, dtype=torch.bool),
        ).values
        xyz = poses[0, :, :3, 3]
        torch.testing.assert_close(xyz[-1], torch.tensor([span, 0.0, 0.02]))
        assert xyz[:, 2].max() > span * 0.24
        assert (xyz[:, 0].diff() >= 0).all()
        assert xyz[0, 0] < span / len(xyz)
