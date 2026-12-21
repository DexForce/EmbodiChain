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

"""Run the RP1 carrying demos with live EmbodiChain physics."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
import os
from pathlib import Path

__all__ = ["main"]

_CACHE = Path.home() / ".cache/embodichain/partymimic"
_ROBOT_XML = _CACHE / "upstream/data/rp1_28dof_mjlab/rp1_28dof.xml"
_CONVERTER = _CACHE / "converter/bin/python"
_SCENARIOS = ("walk", "step-up")


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def main(argv: list[str] | None = None) -> None:
    """Run one or both reconstructed PartyMimic carrying scenarios."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--policy", required=True, type=Path, help="Official sparse5 ONNX"
    )
    parser.add_argument("--scenario", choices=(*_SCENARIOS, "all"), default="all")
    parser.add_argument(
        "--hand",
        choices=("proxy", "rp"),
        default="proxy",
        help="Use simplified visuals or the official RP Hands in a fixed carrying pose.",
    )
    parser.add_argument(
        "--step-reference",
        choices=("baseline", "video"),
        default="baseline",
        help="Use the baseline or the video-matched step motion.",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--robot-xml", type=Path, default=_ROBOT_XML)
    parser.add_argument("--converter-python", type=Path, default=_CONVERTER)
    parser.add_argument(
        "--solver", choices=("mujoco_warp", "dexuni"), default="mujoco_warp"
    )
    parser.add_argument(
        "--device", help="Physics device (MuJoCo defaults to cpu, DexUni to cuda:0)"
    )
    parser.add_argument(
        "--no-video", action="store_true", help="Run physics without a renderer"
    )
    parser.add_argument(
        "--unloaded", action="store_true", help="Run without the welded payload"
    )
    args = parser.parse_args(argv)
    if args.device is None:
        args.device = "cuda:0" if args.solver == "dexuni" else "cpu"
    if not args.robot_xml.is_file() or not args.converter_python.is_file():
        parser.error("Prepare the pinned RP1 and USD converter with prepare.py first.")
    if args.device != "cpu" and not args.device.startswith("cuda"):
        parser.error("Use cpu or a CUDA device for Newton/MuJoCo physics.")
    if args.solver == "dexuni" and args.device == "cpu":
        parser.error("This scene's DexUni USD collision masks require a CUDA device.")
    # Native headless rendering needs no display server on Linux.
    if not os.environ.get("DISPLAY"):
        os.environ.setdefault("SDL_VIDEODRIVER", "offscreen")
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    import onnxruntime as ort

    from embodichain.extensions.models.policy.partymimic import PartyMimicPolicy
    from embodichain.lab.sim import SimulationManager
    from embodichain.extensions.models.policy._partymimic._rollout import (
        run_scene,
        _VIDEO_FPS,
        _VIDEO_RESOLUTION,
    )

    provenance_path = args.policy.with_suffix(".provenance.json")
    provenance = (
        json.loads(provenance_path.read_text(encoding="utf-8"))
        if provenance_path.is_file()
        else {}
    )
    hashes = {
        "onnx": _sha256(args.policy),
        "yaml": _sha256(args.policy.with_suffix(".yaml")),
    }
    recorded = provenance.get("artifacts", {})
    if recorded and any(
        recorded.get(args.policy.with_suffix(f".{suffix}").name) != digest
        for suffix, digest in hashes.items()
    ):
        raise RuntimeError("The ONNX artifacts differ from their export provenance.")
    scenarios = _SCENARIOS if args.scenario == "all" else (args.scenario,)
    results = []
    policy = PartyMimicPolicy.from_onnx(args.policy)
    try:
        for scenario in scenarios:
            try:
                result = run_scene(
                    scenario,
                    policy,
                    output_dir=args.output_dir,
                    robot_xml=args.robot_xml,
                    converter_python=args.converter_python,
                    device=args.device,
                    solver=args.solver,
                    hand=args.hand,
                    step_reference=args.step_reference,
                    unloaded=args.unloaded,
                    video_capture=not args.no_video,
                )
            finally:
                SimulationManager.flush_cleanup_queue()
            results.append(result)
            print(json.dumps(result), flush=True)
    finally:
        policy.close()
    if args.solver == "dexuni":
        physics_backend = "Newton/DexUni"
    else:
        physics_backend = (
            "Newton/MuJoCo CPU" if args.device == "cpu" else "Newton/MuJoCo Warp"
        )
    hand_asset = None
    if args.hand == "rp":
        from embodichain.data import get_data_path
        from embodichain.extensions.robots.roboparty.rp1.assets import RoboPartyRP1

        from embodichain.extensions.models.policy._partymimic._rp_hand import (
            RP_HAND_ASSET,
        )

        hand_asset = {
            "source": RP_HAND_ASSET,
            "revision": RoboPartyRP1.revision,
            "mjcf_sha256": _sha256(Path(get_data_path(RP_HAND_ASSET))),
        }
    metrics = {
        "checkpoint_sha256": provenance.get("checkpoint_sha256"),
        "onnx_sha256": hashes["onnx"],
        "deployment_sha256": hashes["yaml"],
        "partymimic_revision": provenance.get("partymimic_revision"),
        "rp1_description_revision": provenance.get("rp1_description_revision"),
        "onnxruntime": ort.__version__,
        "execution_provider": "CPUExecutionProvider",
        "onnx_max_abs_error": provenance.get("onnx_max_abs_error"),
        "physics_backend": physics_backend,
        "physics_device": args.device,
        "hand_model": args.hand,
        "hand_asset": hand_asset,
        "reference_source": "Reconstructed RP1 sparse5 references with authored footholds",
        "scene_source": "Geometry and appearance reconstructed from Carrying loads footage",
        "video_resolution": _VIDEO_RESOLUTION,
        "video_fps": _VIDEO_FPS,
        "scenarios": results,
    }
    path = args.output_dir / "metrics.json"
    path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    if any(not result["passed"] for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
