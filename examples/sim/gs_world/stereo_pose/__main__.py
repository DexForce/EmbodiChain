# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0
"""Recover two visual poses with Scene/Scene, Tensor/Tensor and Scene/Tensor."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import importlib.metadata
import hashlib
import subprocess
from uuid import uuid4
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from embodichain.compute.geometry.lie import se3_exp
from embodichain.lab.gs_world import (
    StateFrame,
    PinholeViews,
    create_point_renderer,
)
from embodichain.lab.gs_world.gaussian_types import (
    GaussianTarget,
    GaussianViews,
    GaussianRenderState,
)
from embodichain.lab.gs_world.conversion import SceneToPointConverter
from embodichain.lab.gs_world.tensor import TensorGaussianRenderer
from embodichain.lab.gs_world.pose_fit import fit_object_pose, apply_visual_poses
from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
from embodichain.lab.sim.cfg import (
    RenderCfg,
    GaussianRenderCfg,
    GaussianSplatCfg,
    VisualObjectCfg,
    DenoisingCfg,
)
from embodichain.lab.sim.diff import GaussianCameras


def errors(poses, truth, local, cameras):
    poses, truth, local = [
        value.detach().double().cpu() for value in (poses, truth, local)
    ]
    output = []
    for env in range(2):
        relative = poses[env, :3, :3].T @ truth[env, :3, :3]
        skew = torch.stack(
            (
                relative[2, 1] - relative[1, 2],
                relative[0, 2] - relative[2, 0],
                relative[1, 0] - relative[0, 1],
            )
        )
        angle = torch.atan2(skew.norm() / 2, (relative.trace() - 1) / 2)
        predicted = local @ poses[env, :3, :3].T + poses[env, :3, 3]
        expected = local @ truth[env, :3, :3].T + truth[env, :3, 3]
        pixels = []
        for row in (2 * env, 2 * env + 1):
            w = cameras.cameras.world_to_optical[row].double().cpu()
            k = cameras.cameras.intrinsics[row].double().cpu()

            def project(points):
                optical = points @ w[:3, :3].T + w[:3, 3]
                image = optical @ k.T
                return image[:, :2] / image[:, 2:3]

            pixels.append(
                float((project(predicted) - project(expected)).norm(dim=-1).mean())
            )
        output.append(
            {
                "env_id": env,
                "translation_m": float((poses[env, :3, 3] - truth[env, :3, 3]).norm()),
                "rotation_deg": float(torch.rad2deg(angle)),
                "reprojection_px": pixels,
            }
        )
    return output


def save_images(directory, prefix, images):
    from PIL import Image

    for channel in images.value:
        array = images.value[channel].detach().cpu().numpy()
        np.save(directory / f"{prefix}_{channel}.npy", array)
        for row, value in enumerate(array):
            display = (np.clip(value, 0, 1) * 255).round().astype(np.uint8)
            if display.shape[-1] == 1:
                display = display[..., 0]
            Image.fromarray(display).save(
                directory / f"{prefix}_{channel}_view{row}.png"
            )


def save_curve(directory, name, diagnostics):
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    history = list(diagnostics["loss_history"])
    steps = list(range(len(history))) + [diagnostics["updates"]]
    values = history + [diagnostics["final_loss"]]
    figure, axis = plt.subplots(figsize=(5, 3))
    axis.semilogy(steps, np.maximum(values, 1e-14))
    axis.set(xlabel="Adam updates", ylabel="RGB + alpha MSE", title=name)
    figure.tight_layout()
    figure.savefig(directory / f"{name}_loss.png")
    plt.close(figure)


def _git_info(source_root: Path) -> tuple[str, bool]:
    try:
        revision = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=source_root,
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=source_root,
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
        )
        return revision or "unknown", dirty
    except (OSError, subprocess.SubprocessError):
        return "unknown", False


def _package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--learning-rate", type=float, default=0.02)
    parser.add_argument(
        "--tensor-backend",
        choices=("dexsim", "gsplat"),
        default="dexsim",
        help="Explicit point-table renderer backend (dexsim or gsplat).",
    )
    parser.add_argument("--no-apply", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    fixture = Path(__file__).with_name("fixture.ply")
    source_root = Path(__file__).resolve().parents[4]
    source_revision, source_dirty = _git_info(source_root)
    report = {
        "source_revision": source_revision,
        "source_dirty": source_dirty,
        "fixture_sha256": hashlib.sha256(fixture.read_bytes()).hexdigest(),
        "gpu_uuid": str(torch.cuda.get_device_properties(0).uuid),
        "acceptance": {
            "translation_m": 0.005,
            "rotation_deg": 1.0,
            "per_eye_reprojection_px": 0.5,
            "same_backend_only": True,
        },
        "seed": args.seed,
        "steps": args.steps,
        "learning_rate": args.learning_rate,
        "tensor_backend": args.tensor_backend,
        "sdk": _package_version("dexsim-engine"),
        "gs_world": _package_version("gs-world-core"),
        "torch": torch.__version__,
        "groups": {},
        "status": "running",
    }

    def save():
        (args.output / "metrics.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n"
        )

    save()
    sim = SimulationManager(
        SimulationManagerCfg(
            headless=True,
            num_envs=2,
            device="cpu",
            gpu_id=0,
            enable_ground_plane=False,
            enable_entity_gizmo=False,
            startup_summary="off",
            render_cfg=RenderCfg(
                renderer="fast-rt",
                gaussian=GaussianRenderCfg(enabled=True, approach="splatting"),
                denoising=DenoisingCfg(window="off", offscreen="off"),
            ),
        )
    )
    visual = scene = converter = frozen = None
    try:
        visual = sim.add_visual_object(
            VisualObjectCfg(
                uid="target",
                init_pos=(0, 0, 1),
                visuals=GaussianSplatCfg(file_path=str(fixture)),
            )
        )
        sim.prepare()
        base_local = visual.get_local_pose(to_matrix=True).clone()
        different = torch.tensor(
            [
                [0.02, -0.03, 0.01, 0.08, -0.04, 0.22],
                [-0.04, 0.02, 0.05, -0.17, 0.08, -0.12],
            ]
        )
        truth_local = base_local @ se3_exp(different)
        visual.set_local_pose(truth_local)
        sim.sync_render_state()
        scene = sim.create_gaussian_renderer(
            (GaussianTarget("target", 0), GaussianTarget("target", 1))
        )
        truth = scene.initial_object_to_world(device="cuda:0")
        centers = truth[:, :3, 3].repeat_interleave(2, dim=0)
        offset = centers.new_tensor([[-0.06, -0.9, 0.08], [0.06, -0.9, 0.08]]).repeat(
            2, 1
        )
        native = GaussianCameras.from_look_at(
            [[80, 0, 32], [0, 80, 32], [0, 0, 1]],
            centers + offset,
            centers,
            width=64,
            height=64,
            device="cuda:0",
        )
        views = GaussianViews(
            PinholeViews(
                native.K,
                native.world_to_optical,
                64,
                64,
                view_ids=("a-left", "a-right", "b-left", "b-right"),
            ),
            (0, 0, 1, 1),
        )
        frame = StateFrame(
            "stereo_pose/" + uuid4().hex, 0, 0.0, GaussianRenderState(truth)
        )
        report["source_frame"] = {
            "stream": frame.stream,
            "step": frame.step,
            "time_s": frame.time_s,
        }
        report["calibration"] = {
            "intrinsics": views.cameras.intrinsics.cpu().tolist(),
            "world_to_optical": views.cameras.world_to_optical.cpu().tolist(),
            "width": 64,
            "height": 64,
            "near": views.cameras.near,
            "far": views.cameras.far,
            "env_ids": views.env_ids,
            "view_ids": views.cameras.view_ids,
        }
        reference_scene = scene.render(frame, views, ["rgb", "alpha"])
        converter = SceneToPointConverter(scene)
        local = next(iter(converter.tables.values())).positions.detach()
        rng = np.random.default_rng(args.seed)
        signs = torch.tensor(
            rng.choice([-1.0, 1.0], size=(2, 6)), device="cuda:0", dtype=torch.float32
        )
        perturbation = signs * truth.new_tensor([0.025, 0.015, 0.012, 0.12, 0.08, 0.06])
        initial = truth @ se3_exp(perturbation)
        visual.set_local_pose((truth_local.cuda() @ se3_exp(perturbation)).cpu())
        sim.sync_render_state()
        frozen = scene.snapshot()
        untouched = frozen.render(
            frame.with_value(GaussianRenderState()), views, ["rgb", "alpha"]
        )
        before_local = visual.get_local_pose(to_matrix=True).clone()
        clock = (sim.physics_step_index, sim.simulation_time)
        estimates = {}
        tensor_ctx = (
            TensorGaussianRenderer(sim.get_world(), budget_bytes=64 * 1024 * 1024)
            if args.tensor_backend == "dexsim"
            else nullcontext(create_point_renderer("gsplat", device="cuda:0"))
        )
        with tensor_ctx as tensor:
            reference_tensor = tensor.render(
                converter.to_points(frame), views, ["rgb", "alpha"]
            )
            report["true_pose_image_discrepancy"] = {
                name: float(
                    (reference_scene.value[name] - reference_tensor.value[name])
                    .square()
                    .mean()
                )
                for name in ("rgb", "alpha")
            }
            report["initialization_seconds"] = perf_counter() - started
            for name, renderer, reference in (
                ("scene_scene", scene, reference_scene),
                ("tensor_tensor", tensor, reference_tensor),
                ("scene_tensor", tensor, reference_scene),
            ):
                initial_frame = frame.with_value(GaussianRenderState(initial))
                convert = (
                    None
                    if renderer is scene
                    else lambda poses: converter.to_points(
                        frame.with_value(GaussianRenderState(poses))
                    )
                )
                result = fit_object_pose(
                    renderer,
                    initial_frame,
                    views,
                    reference,
                    make_state=convert,
                    binding=scene,
                    steps=args.steps,
                    learning_rate=args.learning_rate,
                )
                estimates[name] = result
                initial_errors = errors(initial, truth, local, views)
                final_errors = errors(result.object_to_world, truth, local, views)
                geometry_passed = all(
                    final["translation_m"] < first["translation_m"]
                    and final["rotation_deg"] < first["rotation_deg"]
                    and all(
                        a < b
                        for a, b in zip(
                            final["reprojection_px"], first["reprojection_px"]
                        )
                    )
                    and final["translation_m"] <= 0.005
                    and final["rotation_deg"] <= 1.0
                    and max(final["reprojection_px"]) <= 0.5
                    for first, final in zip(initial_errors, final_errors)
                )
                report["groups"][name] = {
                    **result.to_dict(),
                    "acceptance_required": name != "scene_tensor",
                    "initial_errors": initial_errors,
                    "final_errors": final_errors,
                    "geometry_passed": geometry_passed,
                    "diagnostics": dict(result.diagnostics),
                    "object_to_world": result.object_to_world.cpu().tolist(),
                    "initial_object_to_world": initial.cpu().tolist(),
                }
                final_frame = initial_frame.with_value(
                    GaussianRenderState(result.object_to_world)
                )
                for label, state in (
                    ("initial", initial_frame),
                    ("recovered", final_frame),
                ):
                    images = renderer.render(
                        state if renderer is scene else converter.to_points(state),
                        views,
                        ["rgb", "alpha"],
                    )
                    save_images(args.output, f"{name}_{label}", images)
                save_images(args.output, f"{name}_reference", reference)
                save_curve(args.output, name, result.diagnostics)
                assert torch.equal(
                    visual.get_local_pose(to_matrix=True), before_local
                ), "Fitting changed managed visual state"
                assert clock == (sim.physics_step_index, sim.simulation_time)
                save()
            report["tensor_memory"] = (
                dict(tensor.memory()) if hasattr(tensor, "memory") else {}
            )
        if not args.no_apply:
            result = estimates["scene_scene"]
            mark = perf_counter()
            receipt = apply_visual_poses(
                sim, result, targets=[GaussianTarget("target", 0)]
            )
            after = scene.render(
                frame.with_value(GaussianRenderState()), views, ["rgb", "alpha"]
            )
            old = frozen.render(
                frame.with_value(GaussianRenderState()), views, ["rgb", "alpha"]
            )
            torch.testing.assert_close(
                visual.get_local_pose(to_matrix=True)[1], before_local[1]
            )
            torch.testing.assert_close(
                after.value["rgb"][2:], untouched.value["rgb"][2:]
            )
            torch.testing.assert_close(old.value["rgb"], untouched.value["rgb"])
            assert not torch.allclose(
                after.value["rgb"][:2], untouched.value["rgb"][:2]
            )
            assert clock == (sim.physics_step_index, sim.simulation_time)
            report["writeback"] = {
                "status": receipt.status,
                "targets": [
                    {"uid": t.object_uid, "env_id": t.env_id} for t in receipt.targets
                ],
                "elapsed_seconds": perf_counter() - mark,
                "b_unchanged": True,
                "snapshot_unchanged": True,
                "clock_unchanged": True,
            }
        report["torch_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(0)
        report["status"] = (
            "passed"
            if all(
                report["groups"][key]["geometry_passed"]
                for key in ("scene_scene", "tensor_tensor")
            )
            else "geometry_failed"
        )
        save()
    except Exception as error:
        report["status"] = "error"
        report["error"] = {"type": type(error).__name__, "message": str(error)}
        save()
        raise
    finally:
        converter = frozen = scene = visual = None
        sim.close()
    print(json.dumps({"status": report["status"], "output": str(args.output)}))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
