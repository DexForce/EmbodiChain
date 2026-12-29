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

"""Prepare the pinned RP1 assets, USD converter and PartyMimic ONNX."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from embodichain.extensions.playground.scenarios.partymimic._assets import (
    _CACHE,
    _ROBOT_DIR,
    _XML,
    _PARTYMIMIC,
    _RP1,
    _MODEL,
    _MODEL_FILES,
    _RECEIPT,
    _DEMO_SHA256,
    _HUB_REPO,
    _HUB_DIRECTORY,
    _HUB_REVISION,
    _sha256,
    _upstream,
    _robot,
    _repair_torso,
    _converter,
)

__all__ = ["main"]


def _publish_policy(
    temporary: Path, output: Path, provenance: Mapping[str, str | float]
) -> None:
    receipt = {
        **provenance,
        "artifacts": {name: _sha256(temporary / name) for name in _MODEL_FILES},
    }
    (temporary / _RECEIPT).write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    for name in (*_MODEL_FILES, _RECEIPT):
        (temporary / name).replace(output / name)


def _download_policy(output: Path, upstream: Path) -> None:
    from huggingface_hub import hf_hub_download

    provenance = {
        "hub_repo_id": _HUB_REPO,
        "hub_filename": f"{_HUB_DIRECTORY}/{_MODEL_FILES[0]}",
        "hub_revision": _HUB_REVISION,
        "partymimic_revision": _PARTYMIMIC,
        "rp1_description_revision": _RP1,
        "export_check_clips": "assets/motions/kneel_crawl/rp1",
        "robot_xml_sha256": _sha256(upstream / _ROBOT_DIR / _XML),
    }
    with TemporaryDirectory(dir=output) as directory:
        temporary = Path(directory)
        for name in _MODEL_FILES:
            source = Path(
                hf_hub_download(
                    repo_id=_HUB_REPO,
                    filename=f"{_HUB_DIRECTORY}/{name}",
                    revision=_HUB_REVISION,
                    endpoint="https://huggingface.co",
                    token=False,
                )
            )
            if _sha256(source) != _DEMO_SHA256[name]:
                raise RuntimeError(
                    f"The downloaded PartyMimic demo file {name} has an unexpected hash."
                )
            shutil.copyfile(source, temporary / name)
        _publish_policy(temporary, output, provenance)


def _check_export(path: Path) -> float | None:
    try:
        import onnxruntime as ort
    except ImportError:
        return None

    import numpy as np

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )
    with np.load(path.with_suffix(".check.npz"), allow_pickle=False) as vector:
        (actual,) = session.run(
            ["action"], {item.name: vector[item.name] for item in session.get_inputs()}
        )
        error = float(np.max(np.abs(actual - vector["action"])))
    if not np.isfinite(error) or error > 1e-4:
        raise RuntimeError(f"Official ONNX fixture error {error} exceeds 1e-4.")
    return error


def _export(checkpoint: Path, upstream: Path, output: Path) -> None:
    receipt = output / _RECEIPT
    provenance: dict[str, str | float] = {
        "checkpoint_sha256": _sha256(checkpoint),
        "partymimic_revision": _PARTYMIMIC,
        "rp1_description_revision": _RP1,
        "export_check_clips": "assets/motions/kneel_crawl/rp1",
        "robot_xml_sha256": _sha256(upstream / _ROBOT_DIR / _XML),
    }
    if receipt.is_file() and all((output / name).is_file() for name in _MODEL_FILES):
        previous = json.loads(receipt.read_text(encoding="utf-8"))
        if all(previous.get(key) == value for key, value in provenance.items()) and all(
            previous.get("artifacts", {}).get(name) == _sha256(output / name)
            for name in _MODEL_FILES
        ):
            return
    env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "TORCH_FORCE_WEIGHTS_ONLY_LOAD": "1",
        "PYTHONPATH": str(upstream / "src"),
        "MOTION_DIR": str(upstream / "assets/motions/kneel_crawl/rp1"),
    }
    with TemporaryDirectory(dir=output) as directory:
        temporary = Path(directory)
        subprocess.run(
            [
                "uv",
                "run",
                "--locked",
                "--with",
                "onnx",
                "--python",
                sys.executable,
                "python",
                "tools/export_deploy_onnx.py",
                str(checkpoint),
                str(temporary / _MODEL_FILES[0]),
            ],
            cwd=upstream,
            env=env,
            check=True,
        )
        if (error := _check_export(temporary / _MODEL_FILES[0])) is not None:
            provenance["onnx_max_abs_error"] = error
        _publish_policy(temporary, output, provenance)


def main() -> None:
    """Prepare the assets and a runnable RP1 sparse5 deployment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Export a local sparse5 checkpoint. Omit to download the demo ONNX.",
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True) if args.checkpoint else None
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    from embodichain.data.dataset import _dataset_download_lock

    _CACHE.mkdir(parents=True, exist_ok=True)
    upstream = _CACHE / "upstream"
    with _dataset_download_lock(str(_CACHE), "partymimic"):
        _upstream(upstream)
        _robot(upstream)
        _repair_torso(upstream / _ROBOT_DIR)
        _converter(_CACHE)
        if checkpoint is None:
            _download_policy(output, upstream)
        else:
            _export(checkpoint, upstream, output)
    print(output / f"{_MODEL}.onnx")


if __name__ == "__main__":
    main()
