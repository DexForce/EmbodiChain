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

from __future__ import annotations

__all__ = [
    "EmbodiChainDataset",
    "DEFAULT_DATA_MODULES",
    "get_data_class",
    "get_data_path",
]

import os
import sys
import shutil
import hashlib
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator
import open3d as o3d

from embodichain.data._asset_registry import _OFFLINE, _asset_directory, _asset_ready
from embodichain.utils import logger

_HF_ASSET_MIRROR = "https://hf-mirror.com/datasets/DexForceAI/embodichain_data/"
_HF_ASSET_ORIGIN = "https://huggingface.co/datasets/DexForceAI/embodichain_data/"
_VERIFIED_EXTRACT_DIRS_LOCK = threading.Lock()
_VERIFIED_EXTRACT_DIRS: dict[
    tuple[str, type, object], tuple[str, tuple[tuple[str, int, int], ...]]
] = {}
_MAX_VERIFIED_EXTRACT_DIRS = 256


def _snapshot_download_archives(
    download_dir: str | None,
) -> tuple[tuple[str, int, int], ...]:
    """Capture ``(path, mtime_ns, size)`` metadata for downloaded archives."""
    if not download_dir or not os.path.isdir(download_dir):
        return ()
    entries: list[tuple[str, int, int]] = []
    try:
        with os.scandir(download_dir) as it:
            for entry in it:
                if entry.is_file(follow_symlinks=False):
                    stat = entry.stat(follow_symlinks=False)
                    entries.append((entry.path, stat.st_mtime_ns, stat.st_size))
    except OSError:
        return ()
    entries.sort()
    return tuple(entries)


def _cached_extract_dir_valid(
    extract_dir: str, archives: tuple[tuple[str, int, int], ...]
) -> bool:
    """Confirm a cached extraction directory and its archive stat signature."""
    try:
        with os.scandir(extract_dir) as it:
            if next(it, None) is None:
                return False
        for archive_path, expected_mtime_ns, expected_size in archives:
            stat = os.stat(archive_path, follow_symlinks=False)
            if stat.st_mtime_ns != expected_mtime_ns or stat.st_size != expected_size:
                return False
    except OSError:
        return False
    return True


def _with_asset_origin_fallback(
    descriptor: o3d.data.DataDescriptor,
) -> o3d.data.DataDescriptor:
    """Append the official source for known mirrored asset URLs."""
    urls = list(descriptor.urls)
    for url in descriptor.urls:
        if url.startswith(_HF_ASSET_MIRROR):
            origin = _HF_ASSET_ORIGIN + url[len(_HF_ASSET_MIRROR) :]
            if origin not in urls:
                urls.append(origin)
    if urls == list(descriptor.urls):
        return descriptor
    return o3d.data.DataDescriptor(urls, descriptor.md5, descriptor.extract_in_subdir)


def _dataset_cache_paths(path: str, prefix: str) -> tuple[Path, Path]:
    """Resolve one cache entry and reject paths outside its configured root."""
    if not prefix or prefix in {".", "..", ".locks"} or "/" in prefix or "\\" in prefix:
        raise ValueError(f"Dataset prefix must name one cache entry: {prefix!r}")
    root = Path(path).resolve()
    entries = []
    for category in ("download", "extract"):
        parent = root / category
        entry = parent / prefix
        if parent.resolve() != parent or entry.resolve() != entry:
            raise ValueError(f"Dataset cache entry must stay within {parent}: {entry}")
        entries.append(entry)
    return entries[0], entries[1]


@contextmanager
def _dataset_download_lock(path: str, prefix: str) -> Iterator[None]:
    """Serialize download and extraction for one dataset cache entry.

    Pytest-xdist workers and separate user processes can request the same
    dataset simultaneously. The lock lives outside the per-dataset download
    directory because failed-download cleanup removes that directory.

    Args:
        path: Root of the EmbodiChain data cache.
        prefix: Dataset cache directory name.
    """
    download_path, _ = _dataset_cache_paths(path, prefix)
    lock_dir = download_path.parent / ".locks"
    if lock_dir.resolve() != lock_dir:
        raise ValueError(
            f"Dataset cache lock directory must not be a symlink: {lock_dir}"
        )
    os.makedirs(lock_dir, exist_ok=True)
    lock_path = os.path.join(lock_dir, f"{prefix}.lock")

    with open(lock_path, "a+") as lock_file:
        if os.name == "nt":
            import msvcrt

            lock_file.seek(0, os.SEEK_END)
            if lock_file.tell() == 0:
                lock_file.write("0")
                lock_file.flush()
            lock_file.seek(0)
            while True:
                try:
                    msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.1)
            try:
                yield
            finally:
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_UNLCK, 1)
            return

        import fcntl

        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


class EmbodiChainDataset(o3d.data.DownloadDataset):
    def __init__(self, prefix, data_descriptor, path):
        data_descriptor = _with_asset_origin_fallback(data_descriptor)
        with _dataset_download_lock(path, prefix):
            # Perform the zip file and extracted contents check. If the zip is
            # not valid, the parent class downloads and extracts it again.
            self.check_zip(prefix, data_descriptor, path)
            super().__init__(prefix, data_descriptor, path)

    def check_zip(self, prefix, data_descriptor, path):
        """Check the integrity of the zip file and its extracted contents."""
        # Validate both entries before removing an archive or extracted data.
        zip_dir_path, extracted_path = _dataset_cache_paths(path, prefix)
        zip_file_name = os.path.split(data_descriptor.urls[0])[1]
        zip_path = zip_dir_path / zip_file_name

        def safe_remove_directory(dir_path):
            """Remove an entry whose configured cache boundary was validated."""
            if os.path.exists(dir_path):
                try:
                    shutil.rmtree(dir_path)
                    logger.log_info(f"Successfully removed directory: {dir_path}")
                    return True
                except OSError as e:
                    logger.log_warning(f"Error while removing directory: {e}")
                    return False
            return True

        # Check if the file already exists
        if os.path.exists(zip_path):
            # Calculate MD5 checksum of the existing file
            md5_existing = self.calculate_md5(zip_path)
            # Compare with the expected MD5 checksum
            if md5_existing != data_descriptor.md5:
                # If checksums do not match, delete the existing file
                os.remove(zip_path)
                # Ensure the extracted directory is removed if it exists
                safe_remove_directory(extracted_path)
                logger.log_warning(
                    f"Invalid MD5 checksum detected:\n"
                    f"  - File: {zip_path}\n"
                    f"  - Expected MD5: {data_descriptor.md5}\n"
                    f"  - Actual MD5: {md5_existing}\n"
                    f"Cleaned up invalid files and directories for fresh download."
                )
                return
        else:
            safe_remove_directory(zip_dir_path)
            safe_remove_directory(extracted_path)
            logger.log_info(
                f"ZIP file not found at {zip_path}."
                f"Cleaning up related directories for fresh download."
            )
            return

        # Check if the extracted directory exists and is not empty
        if not os.path.exists(extracted_path) or not os.listdir(extracted_path):
            # Remove the zip file to trigger Open3D's automatic download mechanism
            # Open3D will re-download and extract when the zip file is missing
            if os.path.exists(zip_path):
                os.remove(zip_path)

            # Clean up any existing empty extraction directory
            # This ensures a clean state for the upcoming extraction process
            safe_remove_directory(extracted_path)
            logger.log_info(
                f"Removed zip file {zip_path} and extracted path {extracted_path} to trigger Open3D download and extract. "
                f"Reason: {'Missing extraction directory.' if not os.path.exists(extracted_path) else 'Empty extraction directory.'}"
            )
            return

    def calculate_md5(self, file_path, chunk_size=1024 * 1024):
        """Calculate the MD5 checksum of a file."""
        hash_md5 = hashlib.md5()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(chunk_size), b""):
                hash_md5.update(chunk)
        return hash_md5.hexdigest()


DEFAULT_DATA_MODULES = [
    "embodichain.data",
    "embodichain.data.assets",
]


def get_data_class(dataset_name: str, extra_modules: list[str] | None = None) -> type:
    """Resolve a dataset class from the shared asset catalog or extra modules.

    Args:
        dataset_name (str): The name of the dataset class.
        extra_modules (list[str] | None): Optional list of additional module names to search for the dataset class.

    Returns:
        type: The dataset class.

    Raises:
        AttributeError: If the dataset class is not found in any module.
    """
    from embodichain.data._asset_registry import _get_asset_class

    registered = _get_asset_class(dataset_name)
    if registered is not None:
        return registered
    for module_name in extra_modules or ():
        module = sys.modules.get(module_name)
        if module is not None and hasattr(module, dataset_name):
            return getattr(module, dataset_name)

    raise AttributeError(f"Dataset class '{dataset_name}' not found in any module.")


def get_data_path(data_path_in_config: str) -> str:
    """Get the absolute path of the data file.

    Resolution order:
        1. If ``data_path_in_config`` is an absolute path, return it directly.
        2. If a matching file/directory exists under ``EMBODICHAIN_DEFAULT_DATA_ROOT``
           (which can be overridden via the ``EMBODICHAIN_DATA_ROOT`` environment
           variable), return that path.
        3. Otherwise, resolve via the registered data-class download mechanism.

    Args:
        data_path_in_config (str): The dataset name, optionally followed by a
            subpath in the format ``"dataset_name/subpath"``.

    Returns:
        str: The absolute path of the data file.
    """
    if os.path.isabs(data_path_in_config):
        return data_path_in_config

    # Try resolving under the user-configurable data root first
    from embodichain.data.constants import EMBODICHAIN_DEFAULT_DATA_ROOT

    local_path = os.path.join(EMBODICHAIN_DEFAULT_DATA_ROOT, data_path_in_config)
    if os.path.exists(local_path):
        return local_path

    # Fall back to the data-class download mechanism
    dataset_name, *sub_path_parts = data_path_in_config.split("/")

    data_class = get_data_class(dataset_name)
    if _OFFLINE.get():
        # Even a complete extraction can trigger an Open3D download if its
        # original archive is absent. Never construct datasets in this scope.
        directory = _asset_directory(
            data_class, dataset_name, EMBODICHAIN_DEFAULT_DATA_ROOT
        )
        target = directory.joinpath(*sub_path_parts)
        if not target.exists() or not _asset_ready(data_class, directory):
            raise FileNotFoundError(
                f"Missing or incomplete offline asset {target}. Prepare it online with "
                f"'embodichain data download --name {dataset_name}'."
            )
        return str(target)

    cache_key = (
        EMBODICHAIN_DEFAULT_DATA_ROOT,
        data_class,
        EmbodiChainDataset.__init__,
    )
    with _VERIFIED_EXTRACT_DIRS_LOCK:
        cached = _VERIFIED_EXTRACT_DIRS.get(cache_key)
    if cached is not None:
        cached_dir, cached_archives = cached
        if _cached_extract_dir_valid(cached_dir, cached_archives):
            return os.path.join(cached_dir, *sub_path_parts)
        with _VERIFIED_EXTRACT_DIRS_LOCK:
            if _VERIFIED_EXTRACT_DIRS.get(cache_key) == cached:
                _VERIFIED_EXTRACT_DIRS.pop(cache_key, None)

    data_obj = data_class()
    data_dir = data_obj.extract_dir
    if isinstance(data_obj, o3d.data.DownloadDataset):
        archives = _snapshot_download_archives(getattr(data_obj, "download_dir", None))
        if archives and _cached_extract_dir_valid(data_dir, archives):
            with _VERIFIED_EXTRACT_DIRS_LOCK:
                if len(_VERIFIED_EXTRACT_DIRS) >= _MAX_VERIFIED_EXTRACT_DIRS:
                    _VERIFIED_EXTRACT_DIRS.clear()
                _VERIFIED_EXTRACT_DIRS[cache_key] = (data_dir, archives)
    return os.path.join(data_dir, *sub_path_parts)


def _resolve_data_subpath(
    subpath: str,
    *,
    data_root: str | os.PathLike[str] | None = None,
    download: bool = False,
) -> Path:
    """Resolve an asset subpath under ``data_root`` using shared cache rules.

    Unlike :func:`get_data_path`, callers may supply an explicit ``data_root``
    and opt into offline-only inspection (``download=False``).
    """
    from embodichain.data.constants import EMBODICHAIN_DEFAULT_DATA_ROOT

    root = (
        Path(data_root).expanduser().resolve()
        if data_root is not None
        else Path(EMBODICHAIN_DEFAULT_DATA_ROOT).expanduser().resolve()
    )
    candidate = Path(subpath).expanduser()
    if candidate.is_absolute():
        if candidate.exists():
            return candidate.resolve()
        raise FileNotFoundError(f"Data asset path does not exist: {candidate}")
    local_direct = root / candidate
    if local_direct.exists():
        return local_direct.resolve()
    parts = candidate.parts
    if not parts:
        raise ValueError("Data asset subpath cannot be empty.")
    asset_name = parts[0]
    rel = Path(*parts[1:]) if len(parts) > 1 else Path()
    try:
        asset_cls = get_data_class(asset_name)
    except AttributeError:
        asset_cls = None
    prefix = (
        str(getattr(asset_cls, "cache_prefix", asset_cls.__name__))
        if asset_cls is not None
        else asset_name
    )
    expected = root / "extract" / prefix / rel
    if expected.exists():
        return expected.resolve()
    if not download:
        raise FileNotFoundError(
            f"Scene asset {subpath!r} is not cached under {root}. "
            "Run 'embodichain playground scene prepare <scene_id>' or omit --offline."
        )
    if asset_cls is None:
        raise FileNotFoundError(
            f"Unknown data asset {asset_name!r} while resolving {subpath!r}."
        )
    dataset = asset_cls(data_root=str(root))
    resolved = Path(dataset.extract_dir) / rel
    if not resolved.exists():
        raise FileNotFoundError(
            f"Prepared data asset {asset_name!r} did not contain {rel.as_posix()!r} "
            f"(checked {resolved})."
        )
    return resolved.resolve()
