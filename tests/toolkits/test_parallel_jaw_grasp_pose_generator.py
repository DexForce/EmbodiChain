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

"""Tests for the standalone parallel-jaw grasp-pose service."""

from __future__ import annotations


import ast
import gc
import importlib
from pathlib import Path
import subprocess
import sys
from typing import Any, ClassVar
from unittest.mock import Mock
import weakref

import pytest
import torch

from embodichain.toolkits.graspkit import pg_grasp
from embodichain.toolkits.graspkit import (
    GraspPoseGenerator,
    ParallelJawGraspPoseGenerator,
)
from embodichain.toolkits.graspkit.pg_grasp import (
    AntipodalGraspPoseGenerator,
    AntipodalGraspPoseGeneratorCfg,
    AntipodalSamplerCfg,
    GraspAnnotationCfg,
    FixedGripperCollisionGeometry,
    ParallelJawGraspCollisionCfg,
)
from embodichain.toolkits.graspkit.pg_grasp._antipodal_backend import (
    _AntipodalMeshBackend,
)
from embodichain.toolkits.graspkit.pg_grasp import pose_generator as module


def test_public_facade_preserves_canonical_export_identity() -> None:
    # These are the original star-import owners, including explicit-import names
    # outside the narrower package __all__ contract.
    for name in (
        "embodichain.toolkits.graspkit.pose_generator",
        "embodichain.toolkits.graspkit.pg_grasp.antipodal_sampler",
        "embodichain.toolkits.graspkit.pg_grasp.collision_checker",
        "embodichain.toolkits.graspkit.pg_grasp.gripper_collision_checker",
        "embodichain.toolkits.graspkit.pg_grasp.fixed_geometry",
        "embodichain.toolkits.graspkit.pg_grasp.pose_generator",
    ):
        owner = importlib.import_module(name)
        for exported in owner.__all__:
            assert getattr(pg_grasp, exported) is getattr(owner, exported)
    with pytest.raises(AttributeError, match="has no attribute"):
        getattr(pg_grasp, "unknown_grasp_backend")


def test_numeric_grasp_entries_do_not_import_runtime_backends() -> None:
    code = """
import importlib
import importlib.abc
import sys
class BlockRuntime(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        forbidden = (
            'embodichain.lab', 'embodichain.gen_sim', 'embodichain.extensions.robots',
            'embodichain.extensions.tasks', 'dexsim', 'fcl',
            'embodichain.toolkits.graspkit.pg_grasp._antipodal_backend',
            'embodichain.toolkits.graspkit.pg_grasp.collision_checker',
        )
        if any(fullname == p or fullname.startswith(p + '.') for p in forbidden):
            raise AssertionError('Unexpected runtime import: ' + fullname)
sys.meta_path.insert(0, BlockRuntime())
for suffix in (
    'hand_envelope', 'pg_grasp.constraints', 'pg_grasp.opening',
    'pg_grasp.contact_fit', 'pg_grasp.preshape', 'pg_grasp.proposals',
):
    module = importlib.import_module('embodichain.toolkits.graspkit.' + suffix)
    for exported in module.__all__:
        getattr(module, exported)
"""
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[2],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


class _Backend:
    """Small stand-in for the private single-mesh backend."""

    instances: ClassVar[list[_Backend]] = []

    def __init__(
        self,
        vertices: torch.Tensor,
        triangles: torch.Tensor,
        **options: Any,
    ) -> None:
        self.vertices = vertices
        self.triangles = triangles
        self.options = options
        self.device = vertices.device
        self.is_prepared = True
        self._antipodal_pairs = torch.ones(1, 2, 3)
        self.annotate_calls = 0
        self.best_directions: list[torch.Tensor] = []
        type(self).instances.append(self)

    @property
    def antipodal_pairs(self) -> torch.Tensor:
        return self._antipodal_pairs.clone()

    def annotate(self) -> None:
        self.annotate_calls += 1

    def get_grasp_poses(
        self,
        object_pose: torch.Tensor,
        approach_direction: torch.Tensor,
    ) -> tuple[bool, torch.Tensor, float]:
        self.best_directions.append(approach_direction)
        result = object_pose.clone()
        result[0, 3] += 0.1
        return True, result, 0.04

    def get_valid_grasp_poses(self, **_: object) -> tuple[object, ...]:
        return False, torch.eye(4), 0.0, torch.zeros(1)

    def get_dual_arm_valid_grasp_poses(self, **_: object) -> None:
        return None


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> type[_Backend]:
    """Replace the heavyweight antipodal backend for focused service tests."""
    _Backend.instances.clear()
    monkeypatch.setattr(module, "_AntipodalMeshBackend", _Backend)
    return _Backend


def _geometry() -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.tensor(
            [[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [0.0, 0.05, 0.0]],
            dtype=torch.float32,
        ),
        torch.tensor([[0, 1, 2]], dtype=torch.long),
    )


def _generator(
    *,
    force_refresh: bool = False,
    alignment_angle: float | None = None,
    weights: tuple[float, float] = (0.5, 0.5),
) -> AntipodalGraspPoseGenerator:
    return AntipodalGraspPoseGenerator(
        model_id="concrete_test_eef",
        min_opening_width=0.004,
        max_opening_width=0.12,
        collision_geometry=FixedGripperCollisionGeometry(
            torch.zeros((1, 3)), {"grasp_from_tcp": torch.eye(4).tolist()}
        ),
        algorithm_cfg=AntipodalGraspPoseGeneratorCfg(
            angle_weight=weights[0],
            center_weight=weights[1],
            sample_count=321,
            max_candidates=7,
            approach_alignment_angle=alignment_angle,
        ),
        collision_cfg=ParallelJawGraspCollisionCfg(
            max_decomposition_hulls=5,
            filter_ground_collision=False,
        ),
        annotation_cfg=GraspAnnotationCfg(force_refresh=force_refresh),
    )


def test_generic_hierarchy_contains_no_concrete_eef_name() -> None:
    generator = _generator()

    assert isinstance(generator, GraspPoseGenerator)
    assert isinstance(generator, ParallelJawGraspPoseGenerator)
    assert generator.gripper_data["model_id"] == "concrete_test_eef"
    assert "pgi" not in type(generator).__name__.lower()
    assert "pgi" not in type(generator.gripper_data).__name__.lower()


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("min_opening_width", -0.001, ValueError),
        ("min_opening_width", 0.08, ValueError),
        ("max_opening_width", float("nan"), ValueError),
    ],
)
def test_generator_rejects_invalid_opening_bounds(
    field: str, value: float | bool, error: type[Exception]
) -> None:
    data = {"model_id": "test", "min_opening_width": 0.001, "max_opening_width": 0.08}
    data[field] = value
    with pytest.raises(error, match=field):
        AntipodalGraspPoseGenerator(
            **data,
            collision_geometry=FixedGripperCollisionGeometry(
                torch.zeros(1, 3), {"grasp_from_tcp": torch.eye(4).tolist()}
            ),
        )


@pytest.mark.parametrize(
    "weights",
    [
        {"angle_weight": -1},
        {"center_weight": float("nan")},
        {"center_weight": float("inf")},
        {"angle_weight": True},
        {"angle_weight": "1"},
        {"angle_weight": 0, "center_weight": 0},
    ],
)
def test_ranking_configuration_rejects_invalid_weights(
    weights: dict[str, object],
) -> None:
    with pytest.raises((TypeError, ValueError), match="weight"):
        AntipodalGraspPoseGeneratorCfg(**weights)


def test_ranking_configuration_round_trip_retains_relative_weights() -> None:
    cfg = AntipodalGraspPoseGeneratorCfg(angle_weight=2.0, center_weight=3.0)
    restored = AntipodalGraspPoseGeneratorCfg(**cfg.to_dict())
    assert (restored.angle_weight, restored.center_weight) == (
        2.0,
        3.0,
    )


def test_package_exposes_only_the_unified_generator_api() -> None:
    assert "AntipodalGraspPoseGenerator" in pg_grasp.__all__
    assert "GraspPoseGenerator" in pg_grasp.__all__
    assert "ParallelJawGripperModelCfg" not in pg_grasp.__all__
    assert "GraspGenerator" not in pg_grasp.__all__
    assert "GraspGeneratorCfg" not in pg_grasp.__all__


def test_graspkit_does_not_import_lab() -> None:
    """The standalone toolkit must not import runtime or generated-task layers."""
    graspkit_root = (
        Path(__file__).resolve().parents[2] / "embodichain" / "toolkits" / "graspkit"
    )
    forbidden_imports: list[str] = []
    for source_path in graspkit_root.rglob("*.py"):
        tree = ast.parse(source_path.read_text(), filename=str(source_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                module_names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module is not None:
                module_names = [node.module]
            else:
                continue
            forbidden_imports.extend(
                f"{source_path.relative_to(graspkit_root)}:{module_name}"
                for module_name in module_names
                if any(
                    module_name == prefix or module_name.startswith(prefix + ".")
                    for prefix in ("embodichain.lab", "embodichain.gen_sim")
                )
            )

    assert forbidden_imports == []


def test_prepare_mesh_reuses_backend_and_returns_owned_pairs(
    backend: type[_Backend],
) -> None:
    vertices, triangles = _geometry()
    generator = _generator()

    first = generator.prepare_mesh(
        mesh_vertices=vertices,
        mesh_triangles=triangles,
    )
    first.zero_()
    second = generator.prepare_mesh(
        mesh_vertices=vertices,
        mesh_triangles=triangles,
    )

    assert len(backend.instances) == 1
    assert torch.equal(second, torch.ones(1, 2, 3))


def test_open_gripper_clearance_uses_calibrated_cached_surfaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from embodichain.toolkits.graspkit.pg_grasp import gripper_collision_checker

    class Plane:
        def query_batch_points(self, points, *, collision_threshold):
            distance = points[..., 0]
            return distance <= collision_threshold, distance

    checker = Mock(return_value=Plane())
    sample = Mock(return_value=torch.ones(1, 2, 3))
    monkeypatch.setattr(gripper_collision_checker, "ConvexCollisionChecker", checker)
    monkeypatch.setattr(_AntipodalMeshBackend, "_generate_hit_point_pairs", sample)
    calibration = torch.eye(4)
    calibration[0, 3] = 0.04
    generator = AntipodalGraspPoseGenerator(
        min_opening_width=0.004,
        max_opening_width=0.12,
        collision_geometry=FixedGripperCollisionGeometry(
            torch.tensor([[0.01, 0.0, 0.0]]), {"grasp_from_tcp": calibration.tolist()}
        ),
        collision_cfg=ParallelJawGraspCollisionCfg(collision_threshold=0.002),
        annotation_cfg=GraspAnnotationCfg(disk_cache=False),
    )
    vertices, triangles = _geometry()
    # The open hand point is 30 mm behind TCP X. Its negative local Z must
    # never be mistaken for penetration of a world support plane.
    poses = torch.eye(4).repeat(2, 2, 1, 1)
    poses[..., 2, 3] = -0.1
    poses[..., 0, 3] = torch.tensor([[0.029, 0.035], [0.031, torch.nan]])
    clear = generator.open_gripper_clearance(vertices, triangles, poses.transpose(0, 1))
    assert torch.equal(clear, torch.tensor([[False, False], [True, False]]))
    sample.assert_not_called()
    generator.prepare_mesh(mesh_vertices=vertices, mesh_triangles=triangles)
    assert generator.open_gripper_clearance(vertices, triangles, poses[0, 1]).item()
    checker.assert_called_once()
    sample.assert_called_once()


def test_candidate_metadata_keeps_pose_width_and_cost_aligned(
    backend: type[_Backend], monkeypatch: pytest.MonkeyPatch
) -> None:
    def candidates(self, **kwargs):
        poses = kwargs["object_pose"].repeat(2, 1, 1)
        poses[:, 0, 3] += torch.tensor([0.1, 0.2])
        return True, poses, torch.tensor([0.02, 0.06]), torch.tensor([4.0, 1.0])

    monkeypatch.setattr(backend, "get_valid_grasp_poses", candidates)
    vertices, triangles = _geometry()
    generator = _generator()
    kwargs = dict(
        mesh_vertices=vertices,
        mesh_triangles=triangles,
        obj_poses=torch.eye(4).repeat(2, 1, 1),
        approach_direction=torch.tensor([0.0, 0.0, -1.0]),
    )
    rows = generator.get_grasp_candidates(**kwargs)
    legacy_rows = generator.get_valid_grasp_poses(**kwargs)
    assert len(rows) == 2
    for (poses, widths, costs), (legacy_poses, legacy_costs) in zip(rows, legacy_rows):
        assert torch.allclose(poses[:, 0, 3], torch.tensor([0.1, 0.2]))
        assert torch.equal(widths, torch.tensor([0.02, 0.06]))
        assert torch.equal(costs, torch.tensor([4.0, 1.0]))
        assert torch.equal(poses, legacy_poses)
        assert torch.equal(costs, legacy_costs)


def test_candidate_metadata_preserves_failed_row_sentinel(
    backend: type[_Backend],
) -> None:
    vertices, triangles = _geometry()
    rows = _generator().get_grasp_candidates(
        mesh_vertices=vertices,
        mesh_triangles=triangles,
        obj_poses=torch.eye(4)[None],
        approach_direction=torch.tensor([0.0, 0.0, -1.0]),
    )
    poses, widths, costs = rows[0]
    assert poses.shape == (1, 4, 4)
    assert widths.shape == costs.shape == (1,)
    assert torch.isinf(costs).all()


@pytest.mark.parametrize("alignment_angle", [None, 0.1])
def test_direct_best_grasp_configures_and_reuses_private_mesh_backend(
    backend: type[_Backend],
    alignment_angle,
) -> None:
    vertices, triangles = _geometry()
    weights = (0.25, 0.5)
    generator = _generator(alignment_angle=alignment_angle, weights=weights)
    object_poses = torch.eye(4).repeat(2, 1, 1)

    success, grasp_poses, opening_widths = generator.get_best_grasp_poses(
        mesh_vertices=vertices,
        mesh_triangles=triangles,
        obj_poses=object_poses,
        approach_direction=torch.tensor([[0, 0, -2], [0, -3, 0]]),
    )
    generator.get_best_grasp_poses(
        mesh_vertices=vertices,
        mesh_triangles=triangles,
        obj_poses=object_poses,
        approach_direction=torch.tensor([0.0, 0.0, -1.0]),
    )

    assert success.tolist() == [True, True]
    assert torch.allclose(grasp_poses[:, 0, 3], torch.full((2,), 0.1))
    assert torch.allclose(opening_widths, torch.full((2,), 0.04))
    assert len(backend.instances) == 1
    configured = backend.instances[0]
    sampler_cfg = configured.options["sampler_cfg"]
    collision_cfg = configured.options["collision_cfg"]
    assert sampler_cfg.n_sample == 321
    assert sampler_cfg.min_length == 0.004
    assert sampler_cfg.max_length == 0.12
    assert sampler_cfg.center_mode == "bounds"
    assert configured.options["max_candidates"] == 7
    assert configured.options["ranking_weights"] == weights
    assert configured.options["approach_alignment_angle"] == alignment_angle
    assert configured.options["filter_ground_collision"] is False
    assert collision_cfg.max_decomposition_hulls == 5
    assert isinstance(
        configured.options["collision_geometry"], FixedGripperCollisionGeometry
    )
    assert torch.allclose(
        torch.stack(configured.best_directions[:2]),
        torch.tensor([[0.0, 0.0, -1.0], [0.0, -1.0, 0.0]]),
    )


def test_failed_candidates_receive_infinite_cost_and_refresh_is_service_owned(
    backend: type[_Backend],
) -> None:
    vertices, triangles = _geometry()
    generator = _generator(force_refresh=True)

    results = generator.get_valid_grasp_poses(
        mesh_vertices=vertices,
        mesh_triangles=triangles,
        obj_poses=torch.eye(4).unsqueeze(0),
        approach_direction=torch.tensor([0, 0, -1]),
    )

    poses, costs = results[0]
    assert poses.shape == (1, 4, 4)
    assert costs.shape == (1,)
    assert torch.isinf(costs).all()
    assert backend.instances[0].annotate_calls == 1


def test_rejects_missing_collision_geometry_instead_of_using_a_box() -> None:
    with pytest.raises(TypeError, match="collision_geometry"):
        AntipodalGraspPoseGenerator(
            model_id="parallel_jaw",
            min_opening_width=0.001,
            max_opening_width=0.1,
            collision_geometry=None,
        )
    with pytest.raises(TypeError, match="finger_length"):
        AntipodalGraspPoseGenerator(finger_length=0.05)


def test_backend_cache_key_includes_sampling_and_annotation_policy() -> None:
    vertices, triangles = _geometry()
    generator = object.__new__(_AntipodalMeshBackend)
    generator._sampler_cfg = AntipodalSamplerCfg()
    generator._center_mode = generator._sampler_cfg.center_mode
    generator._interactive_annotation = False
    generator._use_largest_connected_component = False
    baseline = generator._get_cache_dir(vertices, triangles)

    generator._sampler_cfg = generator._sampler_cfg.replace(n_sample=123)
    changed_sampler = generator._get_cache_dir(vertices, triangles)
    generator._interactive_annotation = True
    changed_selection = generator._get_cache_dir(vertices, triangles)
    generator._interactive_annotation = False
    generator._use_largest_connected_component = True
    changed_component_policy = generator._get_cache_dir(vertices, triangles)
    generator._sampler_cfg = generator._sampler_cfg.replace(center_mode="centroid")
    generator._center_mode = "centroid"
    changed_center_mode = generator._get_cache_dir(vertices, triangles)

    assert (
        len(
            {
                baseline,
                changed_sampler,
                changed_selection,
                changed_component_policy,
                changed_center_mode,
            }
        )
        == 5
    )


@pytest.mark.parametrize("angle", [True, float("nan"), 4.0])
def test_hard_approach_angle_rejects_non_angle_values(angle) -> None:
    with pytest.raises((TypeError, ValueError), match="approach_alignment_angle"):
        AntipodalGraspPoseGeneratorCfg(approach_alignment_angle=angle)


def test_box_side_region_projects_hint_onto_opposed_faces_without_oracle() -> None:
    from dataclasses import replace
    import numpy as np
    import pytest
    from scipy.spatial.transform import Rotation
    from embodichain.toolkits.graspkit.box_region import (
        BoxSideGraspRegionCfg,
        project_box_side_grasp,
    )

    hint = np.eye(4)
    canonical = np.array([[0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]])
    hint[:3, :3] = Rotation.from_euler("z", 12, degrees=True).as_matrix() @ canonical
    hint[:3, 3] = [0.06, 0.004, 0.008]
    before = hint.copy()
    cfg = BoxSideGraspRegionCfg(grasp_height_m=-0.005)
    result = project_box_side_grasp(hint, np.array([0.10, 0.05, 0.04]), cfg)
    np.testing.assert_allclose(result[:3, 3], [0.04, 0.0, -0.005], atol=1e-12)
    np.testing.assert_allclose(result[:3, :3], canonical, atol=1e-12)
    np.testing.assert_array_equal(hint, before)
    with pytest.raises(ValueError, match="empty or outside"):
        project_box_side_grasp(
            hint, np.array([0.10, 0.05, 0.04]), replace(cfg, grasp_height_m=0.03)
        )
    with pytest.raises(ValueError, match="dimensions"):
        project_box_side_grasp(hint, np.array([0.10, -0.05, 0.04]), cfg)


@pytest.mark.parametrize("checked_first", [False, True])
@pytest.mark.parametrize("force_refresh", [False, True])
def test_explicit_proposals_skip_fixed_checker_and_keep_validated_queries_isolated(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    checked_first: bool,
    force_refresh: bool,
) -> None:
    from embodichain.toolkits.graspkit.pg_grasp import (
        _antipodal_backend as implementation,
    )

    constructions = []
    annotation_count = 0

    class RejectAll:
        def __init__(self, **kwargs):
            constructions.append(kwargs)

        def query(self, obj_pose, poses, **kwargs):
            return torch.ones(len(poses), dtype=torch.bool), torch.zeros(len(poses))

    def annotate(backend):
        nonlocal annotation_count
        annotation_count += 1
        # Two independent 60 mm antipodal pairs on opposite object sides.
        backend._hit_point_pairs = torch.tensor(
            [
                [[0.0, -0.03, 0.0], [0.0, 0.03, 0.0]],
                [[0.05, -0.03, 0.0], [0.05, 0.03, 0.0]],
            ]
        )
        return backend._hit_point_pairs

    monkeypatch.setattr(implementation, "GripperCollisionChecker", RejectAll)
    monkeypatch.setattr(
        _AntipodalMeshBackend,
        "_get_cache_dir",
        lambda *args: str(tmp_path / "unprepared.npy"),
    )
    monkeypatch.setattr(_AntipodalMeshBackend, "annotate", annotate)
    generator = _generator(force_refresh=force_refresh)
    vertices, triangles = _geometry()
    query = dict(
        mesh_vertices=vertices,
        mesh_triangles=triangles,
        obj_poses=torch.eye(4)[None],
        left_to_right_arm_direction=torch.tensor([1.0, 0, 0]),
        approach_direction=torch.tensor([0.0, 0, -1]),
    )
    with torch.random.fork_rng(devices=[]):
        if checked_first:
            generator.get_dual_arm_valid_grasp_poses(**query)
        torch.manual_seed(741)
        raw = generator.get_dual_arm_grasp_proposals(**query)[0]
        rng = torch.random.get_rng_state().clone()
        assert len(constructions) == int(checked_first)
        assert all(item["is_success"] for item in raw.values())
        checked = generator.get_dual_arm_valid_grasp_poses(**query)[0]
        assert len(constructions) == 1
        assert all(not item["is_success"] for item in checked.values())
        torch.manual_seed(741)
        replay = generator.get_dual_arm_grasp_proposals(**query)[0]
        assert len(constructions) == 1
        assert torch.equal(torch.random.get_rng_state(), rng)
        for side in ("left", "right"):
            torch.manual_seed(741)
            selected = generator.get_dual_arm_grasp_proposals(**query, role=side)[0]
            assert set(selected) == {side}
            assert torch.equal(torch.random.get_rng_state(), rng)
            for key in ("grasp_poses", "open_lengths", "total_cost"):
                torch.testing.assert_close(
                    selected[side][key], raw[side][key], rtol=0, atol=0
                )
    for role in ("left", "right"):
        torch.testing.assert_close(
            raw[role]["open_lengths"], torch.full_like(raw[role]["open_lengths"], 0.06)
        )
        for key in ("grasp_poses", "open_lengths", "total_cost"):
            torch.testing.assert_close(
                raw[role][key], replay[role][key], atol=0, rtol=0
            )
    assert annotation_count == 1
    checked_backend = next(iter(generator._backends.values()))
    raw_backend = next(iter(generator._proposal_backends.values()))
    assert checked_backend is not raw_backend
    assert checked_backend.mesh is raw_backend.mesh
    assert checked_backend._hit_point_pairs is raw_backend._hit_point_pairs
    old_backends = [weakref.ref(checked_backend), weakref.ref(raw_backend)]
    del checked_backend, raw_backend

    # Replacing tensor storage also changes shape; logical mesh identity retires
    # every old mode's backend, not just the mode queried after the mutation.
    vertices.set_(torch.cat((vertices, vertices.new_zeros((1, 3)))))
    generator.get_dual_arm_grasp_proposals(**query)
    gc.collect()
    assert all(reference() is None for reference in old_backends)
    assert annotation_count == 2
    assert len(generator._proposal_backends) == 1 and not generator._backends
    generator.clear_cache()
    assert not generator._backends and not generator._proposal_backends
    generator.get_dual_arm_grasp_proposals(**query)
    assert annotation_count == 3


@pytest.mark.parametrize("missing_side", [None, "left", "right"])
def test_role_proposals_preserve_seeded_population_and_rng_with_partial_rows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, missing_side: str | None
) -> None:
    from embodichain.toolkits.graspkit.pg_grasp import (
        _antipodal_backend as implementation,
    )

    pairs = torch.tensor(
        [
            [[0.0, -0.03, 0.0], [0.0, 0.03, 0.0]],
            [[0.05, -0.03, 0.0], [0.05, 0.03, 0.0]],
        ]
    )
    if missing_side == "left":
        pairs = pairs[1:]
    elif missing_side == "right":
        pairs = pairs[:1]

    def annotate(instance):
        instance._hit_point_pairs = pairs
        return pairs

    monkeypatch.setattr(_AntipodalMeshBackend, "annotate", annotate)
    monkeypatch.setattr(
        _AntipodalMeshBackend,
        "_get_cache_dir",
        lambda *args: str(tmp_path / "absent.npy"),
    )
    nms = Mock(wraps=implementation.pose_nms)
    monkeypatch.setattr(implementation, "pose_nms", nms)
    generator = _generator()
    vertices, faces = _geometry()
    query = dict(
        mesh_vertices=vertices,
        mesh_triangles=faces,
        obj_poses=torch.eye(4).repeat(2, 1, 1),
        left_to_right_arm_direction=torch.tensor([1.0, 0, 0]),
        # The second row has no eligible grasp: it must consume no direction
        # draws for either side and must retain the original failure sentinel.
        approach_direction=torch.tensor([[0.0, 0, -1], [0.0, 1, 0]]),
    )
    with torch.random.fork_rng(devices=[]):
        for seed in (0, 1):
            torch.manual_seed(seed)
            full = generator.get_dual_arm_grasp_proposals(**query)
            expected_rng = torch.random.get_rng_state()
            for side in ("left", "right"):
                torch.manual_seed(seed)
                nms.reset_mock()
                selected = generator.get_dual_arm_grasp_proposals(**query, role=side)
                assert nms.call_count == int(side != missing_side)
                assert torch.equal(torch.random.get_rng_state(), expected_rng)
                for got, expected in zip(selected, full, strict=True):
                    assert set(got) == {side}
                    assert got[side]["is_success"] == expected[side]["is_success"]
                    for field in ("grasp_poses", "open_lengths", "total_cost"):
                        torch.testing.assert_close(
                            got[side][field], expected[side][field], rtol=0, atol=0
                        )
    with pytest.raises(ValueError, match="role"):
        generator.get_dual_arm_grasp_proposals(**query, role="both")
