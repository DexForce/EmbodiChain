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

"""Run the same-state contact-gradient ablation for cloth over a round guide."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import torch

GEOMETRY_MODES = {
    "frozen": (False, False),
    "point": (True, False),
    "normal": (False, True),
    "native": (True, True),
    "stop-elastic": (True, True),
    "implicit-frozen": (False, False),
    "implicit-native": (True, True),
}
REPLAY_MODES = {"frozen", "native", "implicit-frozen", "implicit-native"}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


class ImageProcess:
    def __init__(self, args, runtime):
        inputs = args.output / "vision"
        inputs.mkdir()
        for name in ("camera.json", "background.png"):
            copyfile(args.seed_run / "input" / name, inputs / name)
        paths = [str(runtime)]
        if args.render_pythonpath:
            paths.insert(0, args.render_pythonpath)
        environment = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join(paths),
            CUDA_VISIBLE_DEVICES=args.render_gpu,
        )
        environment.pop("WP_VBD_NEWTON_ROOT", None)
        self.log = (args.output / "renderer.log").open("w")
        self.process = subprocess.Popen(
            [
                str(args.render_python),
                "-Bu",
                str(Path(__file__).with_name("_image.py")),
                str(inputs),
            ],
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
        )

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        self.process.stdin.close()
        try:
            if self.process.wait(timeout=15) and exc_type is None:
                raise RuntimeError(f"Cloth renderer failed. See {self.log.name}")
        finally:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait()
            self.log.close()

    def evaluate(self, operation, vertices, *, gradient=False, path=None):
        self.process.stdin.write(
            json.dumps(
                dict(
                    op=operation,
                    vertices=vertices.detach().cpu().tolist(),
                    gradients=gradient,
                    image=str(path) if path is not None else None,
                )
            )
            + "\n"
        )
        self.process.stdin.flush()
        for line in self.process.stdout:
            if line.startswith("RESULT "):
                return json.loads(line[7:])
            self.log.write(line)
            self.log.flush()
        raise RuntimeError(f"Cloth renderer returned no frame. See {self.log.name}")


def state_hash(value):
    return sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class Experiment:
    def __init__(self, args, renderer):
        from _rollout import DESIRED, DEVICE, REFERENCE, RodRollout

        self.model = RodRollout(args.seed_run / "arms.json")
        self.renderer = renderer
        self.origin = torch.tensor(REFERENCE, device=DEVICE, dtype=torch.float64)
        self.scale = self.origin.new_tensor((0.034, 0.016, 0.024))
        self.lower = self.origin.new_tensor((0.080, 0.000, -0.022))
        self.upper = self.origin.new_tensor((0.153, 0.027, 0.032))
        self.args = args
        with torch.no_grad():
            target, _, _ = self.model.replay(self.origin.new_tensor(DESIRED))
        self.target = self.vertices(target)
        renderer.evaluate("goal", self.target, path=args.output / "goal.png")

    def vertices(self, state):
        return state.x[0, : self.model.d.count]

    def theta(self, normalized):
        return self.origin + normalized * self.scale

    def mode(self, mode, *, axial=False):
        self.model.d.implicit_adjoint = mode.startswith("implicit-")
        self.model.d.transport_guide_axis = axial
        return GEOMETRY_MODES[mode]

    def gradient(self, mode):
        from wp_vbd import mixed_physics

        u = torch.zeros_like(self.origin, requires_grad=True)
        states = []
        geometry = self.mode(mode)
        elastic_nodes = mixed_physics.elastic_nodes

        def stopped_elastic(*args):
            force, stiffness = elastic_nodes(*args)
            return force.detach(), stiffness

        ablation = (
            patch.object(mixed_physics, "elastic_nodes", stopped_elastic)
            if mode == "stop-elastic"
            else nullcontext()
        )
        with ablation:
            state, _, _, controls, _ = self.model.run(
                self.theta(u), geometry=geometry, history=states
            )
        x = self.vertices(state)
        row = self.renderer.evaluate("loss", x, gradient=True)
        seed = x.new_tensor(row.pop("adjoint"))
        inputs = tuple(value for step in states for value in step)
        gradient, *adjoints = torch.autograd.grad(
            x, (u, *inputs, *controls), grad_outputs=seed, allow_unused=True
        )
        h = self.model.d.dt

        def norm(value):
            return 0.0 if value is None else float(value.norm())

        state_adjoints = adjoints[: len(inputs)]
        motion_adjoints = adjoints[len(inputs) :]
        steps = [
            float(np.hypot(norm(dx), norm(dv) / h))
            for dx, dv in zip(state_adjoints[::2], state_adjoints[1::2], strict=True)
        ]
        arms = (
            torch.stack(
                [
                    value if value is not None else torch.zeros_like(raw)
                    for raw, value in zip(controls, motion_adjoints, strict=True)
                ]
            )
            .square()
            .sum((0, 2))
            .sqrt()
        )
        return dict(
            **row,
            gradient_u=gradient.tolist(),
            terminal_sha256=state_hash(x),
            state_adjoint_by_step=steps,
            peak_state_adjoint=max(steps),
            nmg_output_adjoint_l2_left_right=arms.tolist(),
            bridged_geometry_rows=sum(self.model.d.bridge_calls),
        )

    @torch.no_grad()
    def prediction(self, theta):
        state, _, _, _, _ = self.model.run(theta)
        return self.renderer.evaluate("loss", self.vertices(state))

    @torch.no_grad()
    def released(self, theta, path=None):
        from _rollout import save

        state, joints, frames = self.model.release_rollout(
            theta, record=path is not None
        )
        x = self.vertices(state)
        row = self.renderer.evaluate("loss", x)
        dx = x[-self.model.d.ny - 1 :, :2] - self.target[-self.model.d.ny - 1 :, :2]
        row["trailing_edge_xy_rms_mm"] = float(
            1000.0 * dx.square().sum(1).mean().sqrt()
        )
        if path is not None:
            path.mkdir()
            save(path, self.model, state, joints, frames)
        return row

    def candidates(self, mode, gradient):
        direction = -self.origin.new_tensor(gradient)
        direction = direction / direction.norm()
        entries = []
        for radius in (-1.25, -0.55, 0.55, 1.25):
            theta = self.theta(radius * direction).clamp(self.lower, self.upper)
            entries.append(
                dict(radius=radius, theta_m=theta.tolist(), **self.prediction(theta))
            )
        entries.sort(key=lambda entry: entry["loss"])
        for i, candidate in enumerate(entries[:2], 1):
            theta = self.origin.new_tensor(candidate["theta_m"])
            candidate["released"] = self.released(
                theta, self.args.output / f"{mode}-release-{i}"
            )
        chosen = min(entries[:2], key=lambda row: row["released"]["loss"])
        return dict(candidates=entries, selected=chosen)

    def main_finite_differences(self, gradient):
        direction = self.origin.new_tensor(gradient)
        direction = direction / direction.norm()
        samples = []
        for radius in (0.006, 0.012, 0.024, 0.08):
            plus = self.prediction(self.theta(radius * direction))
            minus = self.prediction(self.theta(-radius * direction))
            samples.append(
                dict(
                    radius=radius,
                    derivative=(plus["loss"] - minus["loss"]) / (2 * radius),
                    plus_marker_rms_px=plus["marker_rms_px"],
                    minus_marker_rms_px=minus["marker_rms_px"],
                )
            )
        return dict(direction=direction.tolist(), samples=samples)

    def lateral_gradient(self, selected, mode, *, axial):
        delta = self.origin.new_zeros(1).requires_grad_(True)
        theta = torch.cat((self.origin.new_tensor(selected["theta_m"]), delta))
        geometry = self.mode(mode, axial=axial)
        state, _, _ = self.model.release_rollout(theta, geometry=geometry)
        x = self.vertices(state)
        image = self.renderer.evaluate("loss", x, gradient=True)
        seed = x.new_tensor(image.pop("adjoint"))
        (gradient,) = torch.autograd.grad(x, delta, grad_outputs=seed)
        return dict(
            gradient_per_m=gradient.item(), terminal_sha256=state_hash(x), image=image
        )

    def lateral_finite_differences(self, selected):
        samples = []
        for h in (0.003, 0.006):
            t = selected["theta_m"]
            plus = self.released(self.origin.new_tensor([*t, h]))
            minus = self.released(self.origin.new_tensor([*t, -h]))
            samples.append(
                dict(
                    radius_m=h,
                    derivative_per_m=(plus["loss"] - minus["loss"]) / (2 * h),
                )
            )
        return samples

    def lateral_candidates(self, mode, selected, sign):
        rows = []
        for h in (0.012, 0.018, 0.024):
            delta = h * sign
            theta = self.origin.new_tensor([*selected["theta_m"], delta])
            result = self.released(
                theta, self.args.output / f"{mode}-lateral-{1000*delta:+g}mm"
            )
            rows.append(dict(dy_m=delta, **result))
        return dict(candidates=rows, selected=min(rows, key=lambda row: row["loss"]))


def configure(args):
    runtime = args.ndm_demo / "scripts/gs_world_tabletop/runtime"
    sys.path[:0] = [str(args.ndm_core / "src"), str(runtime)]
    os.environ.update(
        TRI_NDM=str(args.ndm_demo),
        WP_VBD_NEWTON_ROOT=str(args.newton),
        GS_WORLD_TRIAD=str(runtime / "triad"),
        GSWORLD_NMG_PT2=str(args.nmg),
        GSWORLD_TABLE_LAYOUT=str(runtime.parent / "config/table-layout.json"),
        GSWORLD_CLOTH_GOAL_X=".175",
        SDL_VIDEODRIVER=os.environ.get("SDL_VIDEODRIVER", "offscreen"),
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
    )
    from wp_vbd.newton_source import activate_newton_source

    activate_newton_source()
    return runtime


def run(args):
    runtime = configure(args)
    args.output.mkdir(parents=True)
    with ImageProcess(args, runtime) as image:
        study = Experiment(args, image)
        report = dict(
            initial_sha256=state_hash(study.model.initial.x),
            goal_sha256=sha256((args.output / "goal.png").read_bytes()).hexdigest(),
            ablation={},
            releases={},
        )
        metrics = args.output / "metrics.json"
        if args.replay_theta is not None:
            theta = study.origin.new_tensor(args.replay_theta)
            report["replay"] = study.released(theta, args.output / "recorded-replay")
            write_json(metrics, report)
            return
        for mode in args.modes:
            row = study.gradient(mode)
            report["ablation"][mode] = row
            print(
                f"{mode:>15}: gradient {row['gradient_u']}, peak {row['peak_state_adjoint']:.4g}",
                flush=True,
            )
            write_json(metrics, report)
        if len({r["terminal_sha256"] for r in report["ablation"].values()}) != 1:
            raise RuntimeError("An adjoint ablation altered the shared forward state")
        if "native" in args.modes:
            report["finite_differences"] = study.main_finite_differences(
                report["ablation"]["native"]["gradient_u"]
            )
            write_json(metrics, report)
        if args.audit_only:
            return
        report["warm_start"] = study.released(study.origin, args.output / "warm-start")
        for mode in args.modes:
            if mode in REPLAY_MODES:
                report["releases"][mode] = study.candidates(
                    mode, report["ablation"][mode]["gradient_u"]
                )
                write_json(metrics, report)
        implicit_modes = [
            k for k in ("implicit-native", "implicit-frozen") if k in report["releases"]
        ]
        if implicit_modes:
            mode = implicit_modes[0]
            nominated = report["releases"][mode]["selected"]
            gradient = study.lateral_gradient(nominated, mode, axial=True)
            report["lateral_gradient"] = gradient
            report["lateral_finite_differences"] = study.lateral_finite_differences(
                nominated
            )
            sign = -1 if gradient["gradient_per_m"] > 0 else 1
            for key in implicit_modes:
                selected = report["releases"][key]["selected"]
                report["releases"][key]["lateral"] = study.lateral_candidates(
                    key, selected, sign
                )
                write_json(metrics, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "ndm-demo",
        "ndm-core",
        "newton",
        "seed-run",
        "nmg",
        "render-python",
        "output",
    ):
        parser.add_argument(
            f"--{name}", type=lambda s: Path(s).expanduser().absolute(), required=True
        )
    parser.add_argument(
        "--render-pythonpath",
        help="Optional DexSim wheel or source path for the rendering process",
    )
    parser.add_argument("--render-gpu", default="0")
    parser.add_argument(
        "--replay-theta",
        type=float,
        nargs=4,
        metavar=("PULL", "LIFT", "STAGGER", "LATERAL"),
        help="Replay a fixed four-parameter stroke in metres",
    )
    parser.add_argument(
        "--audit-only", action="store_true", help="Skip the placement replays"
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=tuple(GEOMETRY_MODES),
        default=list(GEOMETRY_MODES),
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
