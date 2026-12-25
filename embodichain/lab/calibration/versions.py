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

"""Immutable calibration versions."""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .profile import CalibrationProfile

__all__ = ["save_version"]


def _encode(data: dict[str, Any]) -> str:
    return json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"


def save_version(
    root: str | Path, profile: CalibrationProfile, report: dict[str, Any]
) -> Path:
    """Atomically publish a profile and report under the profile digest.

    Args:
        root: Parent of the version directories.
        profile: Fitted or imported profile. Failed fits are kept for diagnosis.
        report: Matching validation or import report.

    Returns:
        Resolved directory of the version. A conflicting version raises an error.
    """
    if profile.digest != report["profile_digest"]:
        raise ValueError("Calibration report does not match the profile")
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / report["profile_digest"]
    files = {
        "profile.json": _encode(profile.to_dict(include_binding=False)),
        "report.json": _encode(report),
    }
    with TemporaryDirectory(dir=root) as temp:
        bundle = Path(temp) / "version"
        bundle.mkdir()
        for name, content in files.items():
            (bundle / name).write_text(content, encoding="utf-8")
        try:
            bundle.rename(target)
        except OSError:
            if not target.is_dir():
                raise
            for name, content in files.items():
                if (target / name).read_text(encoding="utf-8") != content:
                    raise ValueError(
                        f"Refusing to overwrite an existing version in {target}"
                    ) from None
    return target.resolve()
