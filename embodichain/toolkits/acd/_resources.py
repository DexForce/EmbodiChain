# ----------------------------------------------------------------------------
# Copyright (c) 2026 The EmbodiChain Project Developers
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

"""Resolve URDF references against their owner and publish collision assets."""

from __future__ import annotations

import filecmp
import itertools
import os
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

__all__ = ["URDFResources"]


class URDFResources:
    """Track source and generated references separately, even for identical names."""

    def __init__(self, source: Path, output: Path, root: ET.Element) -> None:
        self.source = source.parent
        self.output = output
        self._resolved: dict[ET.Element, Path] = {}
        self._inputs = {source}
        for tag in ("mesh", "texture"):
            for node in root.iter(tag):
                path = self.resolve(node)
                if path is not None:
                    self._inputs.add(path)

    def resolve(self, node: ET.Element) -> Path | None:
        """Resolve local filenames without letting old outputs shadow input files."""
        if node in self._resolved:
            path = self._resolved[node]
            return path if path.is_file() else None
        filename = node.get("filename")
        if not filename or "://" in filename:
            return None
        path = (self.source / filename).resolve()
        return path if path.is_file() else None

    def output_path(self, name: str) -> Path:
        """Validate the destination before any meshes are written."""
        if not name or Path(name).name != str(name) or str(name) == "..":
            raise ValueError(
                f"Expected an output filename inside {self.output}, got {name!r}"
            )
        path = self.output / name
        if (
            path in self._inputs
            or path.is_symlink()
            or (path.exists() and not path.is_file())
        ):
            raise ValueError(f"Cannot overwrite input or non-regular file: {path}")
        return path

    def _directory(self, name: str) -> Path:
        path = self.output / name
        if path.is_symlink():
            raise ValueError(
                f"Cannot write through a symlinked output directory: {path}"
            )
        path.mkdir(parents=True, exist_ok=True)
        return path

    def bind(self, node: ET.Element, path: Path) -> None:
        """Record a new filename relative to the output URDF."""
        self._resolved[node] = path
        node.set("filename", path.relative_to(self.output).as_posix())

    def publish_mesh(
        self, directory: str, name: str, writer: Callable[[Path], None]
    ) -> Path:
        """Reuse identical meshes or allocate a free name without clobbering data."""
        folder = self._directory(directory)
        with TemporaryDirectory(dir=folder) as tmp:
            staged = Path(tmp) / name
            writer(staged)
            for index in itertools.count():
                suffix = f"_{index}" if index else ""
                dest = folder / f"{staged.stem}{suffix}{staged.suffix}"
                if dest in self._inputs or dest.is_symlink():
                    continue
                try:
                    os.link(staged, dest)
                except FileExistsError:
                    if not dest.is_file() or not filecmp.cmp(
                        staged, dest, shallow=False
                    ):
                        continue
                return dest
        raise RuntimeError("Cannot allocate collision mesh path")

    def scale_directory(self, name: str) -> Path:
        """Reserve a fresh directory for one OBJ and any exported materials."""
        folder = self._directory("Scale")
        for index in itertools.count():
            path = folder / (f"{name}_{index}" if index else name)
            try:
                path.mkdir()
            except FileExistsError:
                continue
            return path
        raise RuntimeError("Cannot allocate scaled mesh directory")

    def rebase_retained(self, root: ET.Element) -> None:
        """Point surviving local references at their sources from the new URDF."""
        if self.source == self.output:
            return
        for tag in ("mesh", "texture"):
            for node in root.iter(tag):
                filename = node.get("filename")
                if node in self._resolved or not filename or "://" in filename:
                    continue
                source = self.resolve(node)
                if source is None:
                    raise FileNotFoundError(
                        f"Missing URDF resource: {self.source / filename}"
                    )
                node.set("filename", os.path.relpath(source, self.output))
                self._resolved[node] = source
