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

"""Publish complete individual assembly resources without truncating readers."""

from __future__ import annotations

import os
import stat
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from uuid import uuid4


@contextmanager
def staged_path(destination: str | Path) -> Iterator[Path]:
    """Replace one destination after its same-directory staging file is closed.

    The caller must close its writers before leaving the context. Existing
    permissions survive replacement; new files follow the process umask. This
    protects each file, not a transaction across different resource versions.
    """
    destination = Path(destination)
    staging = destination.with_name(f".urdf-{uuid4().hex}.tmp")
    descriptor = os.open(staging, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    try:
        os.close(descriptor)
        yield staging
        try:
            mode = stat.S_IMODE(destination.stat().st_mode)
        except FileNotFoundError:
            pass
        else:
            staging.chmod(mode)
        os.replace(staging, destination)
    except BaseException:
        # Cleanup must not hide the write/replace error that aborted publication.
        with suppress(OSError):
            staging.unlink(missing_ok=True)
        raise
