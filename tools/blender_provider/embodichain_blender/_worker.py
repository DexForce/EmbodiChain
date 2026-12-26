# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Run one leased job. Only the completed scene can become visible."""

from __future__ import annotations

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import traceback

from ._recipe import digest, lock, read, write

__all__: list[str] = []


class _Cancelled(Exception):
    pass


def _execute(root: Path) -> None:
    status = root / "status.json"

    def checkpoint(stage: str) -> None:
        if (root / "cancel").exists():
            raise _Cancelled()
        write(status, {"status": "running", "stage": stage})

    try:
        checkpoint("resume")
        from ._build import build
        from embodichain.gen_sim.workflow import load_generated_scene

        if (
            digest(root / "request.json")
            != read(root / "snapshot.json")["request_sha256"]
        ):
            raise ValueError("Worker snapshot changed")
        spec = read(root / "request.json")
        for name, key in (
            (spec["image_name"], "image_sha256"),
            ("requirements.json", "requirements_sha256"),
            ("task_spec.json", "task_spec_sha256"),
        ):
            if key in spec and digest(root / name) != spec[key]:
                raise ValueError("Job input changed")
        scene = root / "scene"
        with TemporaryDirectory(dir=root) as tmp:
            if not scene.exists():
                build(root, spec, Path(tmp) / "candidate", checkpoint)
            with lock(root / "state.lock"):
                checkpoint("publish")
                if not scene.exists():
                    (Path(tmp) / "candidate").rename(scene)
                manifest = load_generated_scene(scene)
                if manifest["source"]["request_hash"] != spec["request_hash"]:
                    raise ValueError("Candidate belongs to a different request")
                write(
                    status,
                    {
                        "status": "succeeded",
                        "manifest_sha256": digest(scene / "generated_scene.json"),
                    },
                )
    except _Cancelled:
        write(status, {"status": "cancelled"})
    except Exception as error:
        traceback.print_exc()
        write(status, {"status": "failed", "reason": str(error)})


if __name__ == "__main__":
    _execute(Path(sys.argv[1]))
