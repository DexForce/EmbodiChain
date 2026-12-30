# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Record bounded, asset-local Gaussian SDK qualification for issue #1489.

Run each GPU probe in a fresh process. This diagnostic uses existing production
APIs; it does not implement the proposed GS-World adapter or pose optimizer.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import asdict, is_dataclass, replace
from datetime import datetime, timezone
import hashlib
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import tomllib
import traceback
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT / "docs/architecture/gs-world-071/fixtures/asymmetric_v1.ply"
__all__ = ["main"]


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _write(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _command(*args: str) -> str:
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def _inventory() -> dict[str, Any]:
    lock = tomllib.loads((ROOT / "uv.lock").read_text())
    sdk = next(p for p in lock["package"] if p["name"] == "dexsim-engine")
    packages = {}
    for name in ("dexsim-engine", "torch", "numpy", "warp-lang", "pytest"):
        try:
            dist = metadata.distribution(name)
            packages[name] = {
                "version": dist.version,
                "root": str(dist.locate_file("")),
            }
        except metadata.PackageNotFoundError:
            packages[name] = None
    installed = metadata.distribution("dexsim-engine")
    selected = []
    for item in installed.files or ():
        name = str(item)
        if not item.hash or "__pycache__" in name:
            continue
        if name.startswith(
            ("dexsim/render/gaussian/", "dexsim/kit/gaussian/")
        ) or name in (
            "dexsim/__init__.pyi",
            "dexsim/version.txt",
        ):
            path = Path(installed.locate_file(item))
            actual = _sha(path)
            encoded = (
                base64.urlsafe_b64encode(bytes.fromhex(actual)).decode().rstrip("=")
            )
            selected.append(
                {
                    "path": name,
                    "sha256": actual,
                    "matches_record": encoded == item.hash.value,
                }
            )
    return {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "packages": packages,
        "locked_sdk": {"version": sdk["version"], "wheels": sdk["wheels"]},
        "installed_record_checks": selected,
        "record_check_scope": "Gaussian Python files and version metadata; not wheel authentication",
        "plugin_entry_points": {
            group: [
                {"name": e.name, "value": e.value}
                for e in metadata.entry_points(group=group)
            ]
            for group in ("dexsim.gs_recon.methods", "dexsim.gs_recon.extractors")
        },
    }


def _fixture_rows() -> Any:
    import numpy as np

    lines = FIXTURE.read_text().splitlines()
    start = lines.index("end_header") + 1
    return np.loadtxt(lines[start:], dtype=np.float32, ndmin=2)


def _cuda(report: dict[str, Any], output: Path, gpu_uuid: str | None) -> Any:
    import torch

    if not gpu_uuid or os.environ.get("CUDA_VISIBLE_DEVICES") != gpu_uuid:
        raise ValueError(
            "Set CUDA_VISIBLE_DEVICES to the explicitly selected --gpu-uuid."
        )
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Qualification requires exactly one visible CUDA device.")
    torch.cuda.set_device(0)
    prop = torch.cuda.get_device_properties(0)
    actual_uuid = str(prop.uuid)
    if (
        actual_uuid.removeprefix("GPU-").lower()
        != gpu_uuid.removeprefix("GPU-").lower()
    ):
        raise RuntimeError(f"Selected CUDA UUID differs: {actual_uuid}")
    import dexsim

    report["runtime"] = {
        "gpu_uuid": actual_uuid,
        "gpu_name": prop.name,
        "cuda_device": 0,
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "dexsim_version": dexsim.__version__,
        "dexsim_build_id": dexsim.__build_id__,
        "dexsim_commit_id": dexsim.__commit_id__,
    }
    _write(output / "progress.json", report)
    if metadata.version("dexsim-engine") != "0.7.1rc1":
        raise RuntimeError("This qualification is frozen to dexsim-engine==0.7.1rc1.")
    return torch


def _images(images: Any, output: Path, prefix: str) -> dict[str, Any]:
    import numpy as np
    import torch

    summary = {}
    for name in (
        "rgb",
        "alpha",
        "depth",
        "expected_depth",
        "feature",
        "surface_depth",
        "normal",
        "winner",
    ):
        value = getattr(images, name, None)
        if value is None:
            continue
        if not torch.isfinite(value).all():
            raise AssertionError(f"Nonfinite {name}")
        array = value.detach().cpu().numpy()
        np.save(output / f"{prefix}_{name}.npy", array)
        summary[name] = {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "min": float(array.min()),
            "max": float(array.max()),
        }
    return summary


def _scene(report: dict[str, Any], output: Path, gpu_uuid: str | None) -> None:
    torch = _cuda(report, output, gpu_uuid)
    from embodichain.lab.sim import SimulationManager, SimulationManagerCfg
    from embodichain.lab.sim.cfg import (
        DenoisingCfg,
        GaussianRenderCfg,
        GaussianSplatCfg,
        RenderCfg,
        VisualObjectCfg,
    )
    from embodichain.lab.sim.diff import GaussianCameras, se3_exp

    config = SimulationManagerCfg(
        headless=True,
        device="cpu",
        gpu_id=0,
        num_envs=1,
        enable_ground_plane=False,
        enable_entity_gizmo=False,
        startup_summary="off",
        render_cfg=RenderCfg(
            renderer="fast-rt",
            denoising=DenoisingCfg(window="off", offscreen="off"),
            gaussian=GaussianRenderCfg(enabled=True, approach="splatting"),
        ),
    )
    report["stage"] = "scene_creation"
    _write(output / "progress.json", report)
    sim = SimulationManager(config)
    binding = visual = images = cameras = None
    try:
        visual = sim.add_visual_object(
            VisualObjectCfg(
                uid="g0_fixture",
                init_pos=(0, 0, 1),
                visuals=GaussianSplatCfg(file_path=str(FIXTURE)),
            )
        )
        sim.prepare()
        clocks = (sim.physics_step_index, sim.simulation_time)
        binding = sim.bind_gaussian_capture([visual])
        caps = binding.capabilities
        report["scene_capabilities"] = (
            asdict(caps) if is_dataclass(caps) else repr(caps)
        )
        cameras = GaussianCameras.from_look_at(
            [[80, 0, 32], [0, 80, 32], [0, 0, 1]],
            [[-0.06, -0.9, 1.08], [0.06, -0.9, 1.08]],
            [0, 0, 1],
            width=64,
            height=64,
            env_ids=[0, 0],
            near=0.01,
            far=10,
            device="cuda:0",
        )
        delta = torch.zeros((1, 6), device="cuda:0", requires_grad=True)
        poses = se3_exp(delta) @ binding.initial_object_to_world(device="cuda:0")
        report["stage"] = "scene_capture"
        _write(output / "progress.json", report)
        images = binding.capture(cameras=cameras, object_to_world=poses)
        if tuple(images.rgb.shape) != (2, 64, 64, 3) or tuple(images.alpha.shape) != (
            2,
            64,
            64,
            1,
        ):
            raise AssertionError("Unexpected Scene output shape")
        ramp = torch.linspace(0.3, 1.3, 64, device="cuda:0")[None, None, :, None]
        loss = (images.rgb * ramp).mean() + 0.1 * images.alpha.square().mean()
        loss.backward()
        if (
            delta.grad is None
            or not torch.isfinite(delta.grad).all()
            or not delta.grad.abs().sum() > 0
        ):
            raise AssertionError("Scene pose gradient is absent, nonfinite or zero")
        if clocks != (sim.physics_step_index, sim.simulation_time):
            raise AssertionError("Capture advanced the simulation clock")
        report["checks"] = {
            "scene_rgb_alpha": _images(images, output, "scene"),
            "pose_gradient": delta.grad.cpu().tolist(),
            "clock_before_after": list(clocks),
            "pose_gradient_accuracy": "not assessed by G0",
        }
    finally:
        binding = visual = images = cameras = None
        sim.close()


def _world() -> Any:
    import dexsim

    config = dexsim.WorldConfig()
    config.open_windows = config.init_ground = config.show_axis = False
    config.use_default_physics = False
    config.renderer = dexsim.types.Renderer.HYBRID
    config.backend = dexsim.types.Backend.VULKAN
    config.gpu_id = 0
    world = dexsim.World(config)
    world.set_manual_update(True)
    return world


def _tensor_inputs(torch: Any) -> tuple[Any, Any, dict[str, Any]]:
    from dexsim.render import gaussian

    rows = _fixture_rows()
    values = {
        "positions": torch.tensor(rows[:, :3], device="cuda:0")
        + torch.tensor([0, 0, 1.3], device="cuda:0"),
        "scales": torch.tensor(rows[:, 7:10], device="cuda:0").exp(),
        "quaternions": torch.tensor(rows[:, 10:14], device="cuda:0"),
        "opacities": torch.tensor(rows[:, 6], device="cuda:0").sigmoid(),
        "rgb": torch.tensor(rows[:, 3:6], device="cuda:0") * 0.28209479177387814 + 0.5,
    }
    for value in values.values():
        value.requires_grad_()
    points = gaussian.PointTable(**values)
    k = torch.tensor([[80.0, 0, 32], [0, 80, 32], [0, 0, 1]], device="cuda:0").repeat(
        2, 1, 1
    )
    transforms = torch.eye(4, device="cuda:0").repeat(2, 1, 1)
    transforms[0, 0, 3] = 0.06
    transforms[1, 0, 3] = -0.06
    cameras = gaussian.Cameras(k, transforms, 64, 64, near=0.01, far=10)
    return points, cameras, values


def _tensor(report: dict[str, Any], output: Path, gpu_uuid: str | None) -> None:
    torch = _cuda(report, output, gpu_uuid)
    from dexsim.render import gaussian

    report["stage"] = "tensor_world_creation"
    _write(output / "progress.json", report)
    world = _world()
    points, cameras, values = _tensor_inputs(torch)
    report["stage"] = "tensor_session_creation"
    _write(output / "progress.json", report)
    with gaussian.Session(world, budget_bytes=64 * 1024 * 1024) as session:
        report["stage"] = "tensor_render"
        _write(output / "progress.json", report)
        images = session.render(points, cameras, outputs=("rgb", "alpha"))
        memory = session.memory()
    receipt = session.close()
    if receipt["status"] != "Success":
        raise AssertionError(f"Session close: {receipt}")
    # The public SDK permits backward after Session close while World is alive.
    loss = images.rgb.square().mean() + 0.1 * images.alpha.square().mean()
    loss.backward()
    gradients = {}
    for name, value in values.items():
        if value.grad is None or not torch.isfinite(value.grad).all():
            raise AssertionError(f"Missing or nonfinite {name} gradient")
        gradients[name] = float(value.grad.abs().sum())
    if not gradients["positions"] > 0 or not gradients["rgb"] > 0:
        raise AssertionError("Core Tensor gradients are zero")
    report["checks"] = {
        "tensor_rgb_alpha": _images(images, output, "tensor"),
        "gradient_l1": gradients,
        "close_receipt": receipt,
        "backward_after_close": True,
        "memory": memory,
        "gradient_accuracy": "not assessed by G0",
    }
    del images, session, points, cameras, values
    del world


def _kit(report: dict[str, Any], output: Path, gpu_uuid: str | None) -> None:
    from dexsim.kit import gaussian as gs

    report["checks"] = {
        "methods": gs.available_methods(),
        "extractors": gs.available_extractors(),
        "symbols": {
            name: callable(getattr(gs, name, None))
            for name in ("load_model", "evaluate", "export", "extract_mesh")
        },
        "camera_fitting": {
            name: callable(getattr(gs.camera_fitting, name, None))
            for name in ("fit_camera_poses", "fit_camera_mount")
        },
        "qualification_scope": "discovery and imports only; no fit, evaluation, export or extraction executed",
    }


def _tensor_extended(
    report: dict[str, Any], output: Path, gpu_uuid: str | None
) -> None:
    """Probe extension availability without claiming complete G7 validation."""
    torch = _cuda(report, output, gpu_uuid)
    from dexsim.render import gaussian

    world = _world()
    points, cameras, values = _tensor_inputs(torch)
    report["checks"] = {}

    def standard(session: Any) -> dict[str, Any]:
        image = session.render(
            replace(points, features=points.rgb),
            cameras,
            outputs=("rgb", "alpha", "feature", "depth", "expected_depth", "winner"),
            statistics=("signed_gradient", "total_abs"),
        )
        mask = image.alpha > 0.01
        if not mask.any():
            raise AssertionError("No covered pixels")
        torch.testing.assert_close(
            image.expected_depth[mask],
            (image.depth / image.alpha.clamp_min(1e-6))[mask],
            atol=3e-4,
            rtol=3e-4,
        )
        if not ((image.winner >= -1) & (image.winner < len(points.positions))).all():
            raise AssertionError("Winner is not a source point row")
        (
            image.rgb.square().mean()
            + image.feature.square().mean()
            + image.expected_depth.mean()
        ).backward()
        stats = image.stats
        if not torch.isfinite(stats.total_abs).all() or not stats.total_abs.sum() > 0:
            raise AssertionError("Invalid screen statistics")
        return {
            "images": _images(image, output, "standard_extended"),
            "statistics_shape": list(stats.total_abs.shape),
            "total_abs_sum": float(stats.total_abs.sum()),
            "depth_relation": "expected_depth = weighted_depth / alpha on alpha > 0.01",
        }

    def projection(session: Any) -> dict[str, Any]:
        with torch.no_grad():
            reference = session.render(points, cameras, outputs=("rgb", "alpha"))
        projected = session.project(points, cameras)
        image = session.composite(
            projected, features=points.rgb, outputs=("feature", "alpha")
        )
        torch.testing.assert_close(image.feature, reference.rgb, atol=3e-5, rtol=2e-4)
        torch.testing.assert_close(image.alpha, reference.alpha, atol=3e-5, rtol=2e-4)
        gradient = torch.autograd.grad(image.feature.square().mean(), points.positions)[
            0
        ]
        if not torch.isfinite(gradient).all() or not gradient.abs().sum() > 0:
            raise AssertionError("Projection/composite gradient is invalid")
        return {
            "rgb_max_abs_difference": float(
                (image.feature - reference.rgb).abs().max()
            ),
            "alpha_max_abs_difference": float(
                (image.alpha - reference.alpha).abs().max()
            ),
            "position_gradient_l1": float(gradient.abs().sum()),
        }

    def ray_surface(session: Any) -> dict[str, Any]:
        image = session.render(
            points,
            cameras,
            profile="ray_surface",
            outputs=("rgb", "alpha", "surface_depth", "normal"),
        )
        valid = image.surface_depth > 0
        if not valid.any():
            raise AssertionError("No ray surface hits")
        gradient = torch.autograd.grad(
            image.surface_depth[valid].mean() + image.rgb.square().mean(),
            points.positions,
        )[0]
        if not torch.isfinite(gradient).all():
            raise AssertionError("Nonfinite ray surrogate gradient")
        return {
            "images": _images(image, output, "ray_surface"),
            "hit_pixels": int(valid.sum()),
            "position_gradient_l1": float(gradient.abs().sum()),
            "gradient_scope": "finite surrogate only; not a finite-difference accuracy check",
        }

    def attribution(session: Any) -> dict[str, Any]:
        image = session.render(
            points, cameras, profile="ray_attribution", outputs=("winner", "alpha")
        )
        if image.alpha.requires_grad or not (image.winner >= 0).any():
            raise AssertionError(
                "Attribution must be forward-only with visible source rows"
            )
        if not ((image.winner >= -1) & (image.winner < len(points.positions))).all():
            raise AssertionError("Invalid attribution source row")
        return {
            "images": _images(image, output, "ray_attribution"),
            "forward_only": True,
        }

    def queries(session: Any) -> dict[str, Any]:
        query = torch.cat(
            (
                points.positions.detach(),
                points.positions.new_tensor([[10.0, 10.0, 1.3]]),
            )
        ).requires_grad_()
        surface = session.surface_query(points, cameras, query)
        field = session.field_query(points, cameras, query)
        if (
            not surface.inside.any()
            or surface.inside[:, -1].any()
            or field.inside[:, -1].any()
        ):
            raise AssertionError("Unexpected query hit/miss masks")
        if field.opacity.requires_grad:
            raise AssertionError("Field query must be forward-only")
        gradient = torch.autograd.grad(surface.points.sum(), query)[0]
        if (
            not torch.isfinite(gradient).all()
            or not torch.isfinite(field.opacity).all()
        ):
            raise AssertionError("Nonfinite query output or surrogate gradient")
        return {
            "surface_hits": surface.inside.cpu().tolist(),
            "field_visible": field.inside.cpu().tolist(),
            "field_opacity": field.opacity.cpu().tolist(),
            "query_gradient_l1": float(gradient.abs().sum()),
            "field_forward_only": True,
            "gradient_scope": "finite surrogate only",
        }

    probes = {
        "standard_outputs_statistics": standard,
        "project_composite": projection,
        "ray_surface": ray_surface,
        "ray_attribution": attribution,
        "surface_field_queries": queries,
    }
    failures = []
    for name, probe in probes.items():
        report["stage"] = name
        _write(output / "progress.json", report)
        try:
            with gaussian.Session(world, budget_bytes=64 * 1024 * 1024) as session:
                result = probe(session)
                result["memory"] = session.memory()
            receipt = session.close()
            if receipt["status"] != "Success":
                raise AssertionError(f"Session close: {receipt}")
            report["checks"][name] = {"status": "passed", **result}
        except Exception as error:
            failures.append(name)
            report["checks"][name] = {
                "status": "failed",
                "error_type": type(error).__name__,
                "error": str(error),
                "traceback": traceback.format_exc(),
            }
        for value in values.values():
            value.grad = None
    del session, points, cameras, values, world
    if failures:
        raise RuntimeError(f"Extension probes failed: {failures}")


def main() -> int:
    """Run one qualification probe and retain its provenance and outcome."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--probe",
        choices=("inventory", "scene", "tensor", "tensor-extended", "kit"),
        required=True,
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New evidence directory; never overwritten.",
    )
    parser.add_argument(
        "--gpu-uuid", help="Required for scene/tensor; must equal CUDA_VISIBLE_DEVICES."
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    report: dict[str, Any] = {
        "schema_version": 1,
        "probe": args.probe,
        "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "host": platform.node(),
        "pid": os.getpid(),
        "command": [sys.executable, *sys.argv],
        "source_revision": _command("git", "rev-parse", "HEAD"),
        "source_status": _command("git", "status", "--short"),
        "probe_sha256": _sha(Path(__file__)),
        "fixture_sha256": _sha(FIXTURE),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    _write(args.output / "start.json", report)
    try:
        report["inventory"] = _inventory()
        if args.probe != "inventory":
            {
                "scene": _scene,
                "tensor": _tensor,
                "tensor-extended": _tensor_extended,
                "kit": _kit,
            }[args.probe](report, args.output, args.gpu_uuid)
        report["status"] = "passed"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
    report["finished_utc"] = datetime.now(timezone.utc).isoformat()
    report["elapsed_seconds"] = time.monotonic() - started
    _write(args.output / "result.json", report)
    print(
        json.dumps(
            {
                "probe": args.probe,
                "status": report["status"],
                "result": str(args.output / "result.json"),
                "elapsed_seconds": report["elapsed_seconds"],
            }
        )
    )
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
