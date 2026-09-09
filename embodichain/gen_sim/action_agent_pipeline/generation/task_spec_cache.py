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

from collections.abc import Callable, Mapping
from copy import deepcopy
import hashlib
import json
import logging
import os
from pathlib import Path
import tempfile
from typing import Any, TypeVar

from embodichain.gen_sim.action_agent_pipeline.utils.llm_config import (
    get_openai_compatible_llm_config,
)

__all__ = ["TaskSpecCache"]

_SCHEMA_VERSION = "task_spec_v1"
_PARSER_FILES = (
    "task_router.py",
    "relative_spec.py",
    "arrangement_spec.py",
    "stacking_spec.py",
)
_LOG = logging.getLogger(__name__)
_T = TypeVar("_T")


def _digest(value: Any) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class TaskSpecCache:
    """Cache LLM responses while reapplying the current spec validation.

    Responses are staged until the caller validates the complete config bundle
    and calls :meth:`commit`. No simulator state or generated poses are cached.
    """

    def __init__(
        self,
        *,
        scene_dir: Path,
        source_config: Mapping[str, Any],
        provenance: Mapping[str, Any] | None = None,
    ) -> None:
        self.mode = os.environ.get("EMBODICHAIN_TASK_SPEC_CACHE", "on").lower()
        if self.mode not in {"on", "off", "refresh"}:
            raise ValueError("EMBODICHAIN_TASK_SPEC_CACHE must be on, off, or refresh.")
        self.directory = Path(
            os.environ.get(
                "EMBODICHAIN_TASK_SPEC_CACHE_DIR",
                "~/.cache/embodichain/task_specs",
            )
        ).expanduser()
        self.scene_dir = scene_dir.resolve()
        self.source_config = source_config
        self.provenance = deepcopy(dict(provenance)) if provenance else None
        self.pending: dict[str, dict[str, Any]] = {}
        self._file_hashes: dict[Path, str] = {}
        self._scene_hash: str | None = None

    def resolve(
        self,
        builder: Callable[..., _T],
        *,
        stage: str,
        caller_parameter: str,
        **kwargs: Any,
    ) -> _T:
        """Run a spec builder, retrying rejected cached responses once via LLM."""
        if self.mode == "off":
            return builder(**kwargs)
        caller = kwargs[caller_parameter]
        read_cache = self.mode == "on"
        hit_keys: list[str] = []
        request_keys: list[str] = []

        def cached_call(**request: Any) -> Mapping[str, Any]:
            try:
                key = self._key(stage, request)
            except (OSError, ValueError, TypeError) as exc:
                _LOG.warning("Task spec cache bypass (%s): %s", stage, exc)
                return caller(**request)
            request_keys.append(key)
            if read_cache:
                response = self._read(key)
                if response is not None:
                    hit_keys.append(key)
                    _LOG.info("Task spec cache hit: %s", stage)
                    return deepcopy(response)
            _LOG.info(
                "Task spec cache %s: %s",
                "refresh" if self.mode == "refresh" else "miss",
                stage,
            )
            response = caller(**request)
            self.pending[key] = {
                "schema_version": _SCHEMA_VERSION,
                "key": key,
                "stage": stage,
                "response": deepcopy(dict(response)),
            }
            if self.provenance is not None:
                self.pending[key]["provenance"] = self.provenance
            return response

        for attempt in range(2):
            try:
                return builder(**{**kwargs, caller_parameter: cached_call})
            except Exception as exc:
                for key in request_keys:
                    self.pending.pop(key, None)
                if (
                    attempt
                    or not hit_keys
                    or not isinstance(exc, (ValueError, TypeError, KeyError))
                ):
                    raise
                for key in hit_keys:
                    try:
                        (self.directory / f"{key}.json").unlink(missing_ok=True)
                    except OSError as removal_error:
                        _LOG.warning(
                            "Cannot remove rejected task spec cache: %s", removal_error
                        )
                _LOG.info("Task spec cache rejected; retrying API: %s", stage)
                # Do not read again if a concurrent process writes the same key.
                read_cache = False
        raise AssertionError("Unreachable cache retry state")

    def commit(self) -> None:
        """Atomically persist staged responses after config bundle validation."""
        for key, entry in self.pending.items():
            temp_path: Path | None = None
            try:
                self.directory.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=self.directory,
                    prefix=f"{key}.",
                    suffix=".tmp",
                    delete=False,
                ) as stream:
                    temp_path = Path(stream.name)
                    json.dump(entry, stream, ensure_ascii=False, allow_nan=False)
                os.replace(temp_path, self.directory / f"{key}.json")
            except (OSError, ValueError, TypeError) as exc:
                _LOG.warning("Task spec cache write skipped: %s", exc)
            finally:
                if temp_path is not None:
                    try:
                        temp_path.unlink(missing_ok=True)
                    except OSError:
                        pass
        self.pending.clear()

    def _read(self, key: str) -> dict[str, Any] | None:
        try:
            entry = json.loads(
                (self.directory / f"{key}.json").read_text(encoding="utf-8")
            )
            if (
                isinstance(entry, dict)
                and entry.get("schema_version") == _SCHEMA_VERSION
                and entry.get("key") == key
                and isinstance(entry.get("response"), dict)
            ):
                return entry["response"]
        except (OSError, ValueError):
            pass
        return None

    def _key(self, stage: str, request: Mapping[str, Any]) -> str:
        config = get_openai_compatible_llm_config(required=False)
        if self._scene_hash is None:
            self._scene_hash = _digest(self._normalize(self.source_config))
        parser_hashes = {
            name: self._file_hash(Path(__file__).parent / name)
            for name in _PARSER_FILES
        }
        return _digest(
            {
                "schema_version": _SCHEMA_VERSION,
                "stage": stage,
                "model": request.get("model") or config["model"],
                "base_url": config.get("base_url") or "https://api.openai.com/v1",
                "parsers": parser_hashes,
                "scene": self._scene_hash,
                "request": self._normalize(request),
            }
        )

    def _normalize(self, value: Any, field: str = "") -> Any:
        if isinstance(value, Mapping):
            return {key: self._normalize(item, key) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self._normalize(item, field) for item in value]
        if isinstance(value, str):
            if field in {"fpath", "mesh"} and value:
                path = Path(value).expanduser()
                path = (path if path.is_absolute() else self.scene_dir / path).resolve()
                try:
                    stable_path = path.relative_to(self.scene_dir).as_posix()
                except ValueError:
                    stable_path = path.as_posix()
                return {
                    "path": stable_path,
                    "sha256": self._file_hash(path) if path.is_file() else None,
                }
            # Only normalize project identity when it is the run directory name.
            if (
                field == "project_name"
                and value.startswith("_gradio_pending_")
                and value in {self.scene_dir.name, self.scene_dir.parent.name}
            ):
                return "source_scene"
        return value

    def _file_hash(self, path: Path) -> str:
        if path not in self._file_hashes:
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            self._file_hashes[path] = digest.hexdigest()
        return self._file_hashes[path]
