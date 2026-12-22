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

"""Download a versioned G1 or DexForce H1 motion-tracking inference bundle."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re

from huggingface_hub import HfApi, snapshot_download

__all__: list[str] = []

_REPOSITORY = "DexForceAI/embodichain_model"
# The first H1 release predates the native policies layout.
_LEGACY_H1_REVISION = "283aab0997edfd0c6ccddaa137c4b623e7203160"
_H1_POLICY = "policies/dexforce-h1-motion-rwm-dexuni"
_FILES = (
    "manifest.json",
    "evaluation.json",
    "README.md",
    "NOTICE",
    "configs/env.yaml",
    "configs/train.yaml",
)


def main() -> None:
    """Save a robot-specific bundle and record the resolved paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robot",
        choices=("g1", "h1"),
        default="g1",
        help="G1 RWM or DexForce H1 policy.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--revision",
        default="main",
        help="Hub commit, tag or branch; resolved once to an immutable revision.",
    )
    args = parser.parse_args()
    revision = args.revision
    if re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        revision = (
            HfApi(endpoint="https://huggingface.co", token=False)
            .model_info(_REPOSITORY, revision=revision)
            .sha
        )
    if not isinstance(revision, str) or re.fullmatch(r"[0-9a-f]{40}", revision) is None:
        raise ValueError("The requested model revision did not resolve to a commit.")
    if args.robot == "h1" and revision != _LEGACY_H1_REVISION:
        # Keep the original native release usable by its pinned revision.
        folder = (
            "policies/dexforce-h1-motion-rwm-newton"
            if revision == "fa045f13d14835bc702b1866b139d0ba6f69d81e"
            else _H1_POLICY
        )
        checkpoint = "checkpoint.pt"
        files = (*_FILES, checkpoint, "policy.onnx", "run-manifest.json")
    else:
        folder = f"neural_dynamics/motion_tracking/{args.robot}/v1"
        checkpoint = "weights.pt"
        files = (
            *_FILES,
            checkpoint,
            "policy.onnx" if args.robot == "h1" else "robot-LICENSE.txt",
        )
    destination = args.output.expanduser().resolve() / revision
    snapshot_download(
        repo_id=_REPOSITORY,
        revision=revision,
        allow_patterns=[f"{folder}/{name}" for name in files],
        local_dir=destination,
        endpoint="https://huggingface.co",
        token=False,
    )
    bundle = destination / folder
    missing = [name for name in files if not (bundle / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete model bundle: {missing}")
    manifest = json.loads((bundle / "manifest.json").read_text())
    if manifest.get("format") != "embodichain-motion-inference-v1":
        raise ValueError("Unsupported motion-tracking inference bundle format.")
    task = "DexForceH1MotionRL-v1" if args.robot == "h1" else "UnitreeG1MotionRL-v1"
    if manifest.get("task") != task or manifest.get("checkpoint") != checkpoint:
        raise ValueError(f"Expected the {task} inference checkpoint.")
    if args.robot == "h1":
        for name in files:
            if name == "manifest.json":
                continue
            with (bundle / name).open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if actual != manifest["sha256"].get(name):
                raise ValueError(f"Invalid SHA-256 for {name}")
    source = {
        "repo_id": _REPOSITORY,
        "revision": revision,
        "bundle": folder,
        "checkpoint": str(bundle / checkpoint),
    }
    if args.robot == "h1":
        source["onnx"] = str(bundle / "policy.onnx")
    (args.output.expanduser() / "download.json").write_text(
        json.dumps(source, indent=2) + "\n"
    )
    print(json.dumps(source, indent=2))


if __name__ == "__main__":
    main()
