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
from .._telemetry import record_attempt, record_request_id

__all__: list[str] = []

from contextlib import ExitStack
import json
import os
from pathlib import Path
import time
from typing import Any

from threading import RLock
import requests
from ..errors import (
    ServiceError,
    SubmissionUnknown,
    ServiceTimeout,
    ServiceTransportError,
    ServiceResponseError,
)

from ..legacy import (
    _load_local_env,
    read_scene_engine_env_values,
)


class GeometryGenerationClient:
    """Manage the Geometry Generation Server connection."""

    def __init__(
        self,
        *,
        base_url: str,
        timeout_s: int,
        max_attempts: int,
        health_path: str,
        generate_objects_path: str,
        session: requests.Session | None = None,
        poll_timeout_s: float = 600,
        poll_interval_s: float = 1,
        pose_convention: str | None = None,
    ) -> None:
        if poll_timeout_s <= 0 or poll_interval_s <= 0:
            raise ValueError("Geometry polling budgets must be positive")
        self.pose_convention = _pose_convention(
            "glb_column" if pose_convention is None else pose_convention
        )
        self.pose_convention_source = (
            "default" if pose_convention is None else "configuration"
        )
        self._poll_timeout_s = poll_timeout_s
        self._poll_interval_s = poll_interval_s
        self._base_url = base_url.rstrip("/")
        self._timeout_s = timeout_s
        self._max_attempts = max_attempts
        self._health_path = health_path
        self._generate_objects_path = generate_objects_path
        self._session = session or requests.Session()
        self._call_lock = RLock()

    @classmethod
    def from_dotenv(cls) -> "GeometryGenerationClient":
        """Create a client from its required ``gen_sim/.env`` settings."""
        return cls(**_load_dotenv_config())

    def check_health(self) -> None:
        last_error: Exception | None = None
        for _ in range(self._max_attempts):
            try:
                record_attempt()
                response = self._session.get(
                    self._url(self._health_path),
                    timeout=10,  # Use a shorter timeout for avoiding long waits.
                )
                response.raise_for_status()
                response_data = response.json()
                if (
                    not isinstance(response_data, dict)
                    or response_data.get("ok") is not True
                ):
                    raise RuntimeError(
                        "Geometry Generation Server health response does not contain ok=true."
                    )
                return
            except (requests.RequestException, ValueError, RuntimeError) as exc:
                last_error = exc

        assert last_error is not None
        raise RuntimeError(
            "Geometry Generation Server health check failed after "
            f"{self._max_attempts} attempts."
        ) from last_error

    def close(self) -> None:
        self._session.close()

    def generate_objects(
        self,
        *,
        image_path: str | Path,
        object_masks: list[tuple[str, Path]],
        output_root: str | Path,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Generate objects through the geometry server's mask-list endpoint.

        The service represents both one-object and multi-object jobs as one
        image plus a multipart ``masks`` list. The number of list items is the
        only difference, so keeping one implementation prevents the client
        paths from drifting apart. The parsed response objects retain the
        server-native ``rotation_quaternion_wxyz`` field; callers entering an
        EmbodiChain pose API must convert that field exactly once to ``xyzw``.
        """

        # Check, validate then wrap each content of the request.
        resolved_image_path = Path(image_path).expanduser().resolve()
        if not resolved_image_path.is_file():
            raise FileNotFoundError(
                f"Geometry generation input not found: {resolved_image_path}"
            )
        if not object_masks:
            raise ValueError("Geometry generation object_masks must not be empty.")
        object_ids = [object_id for object_id, _ in object_masks]
        if len(set(object_ids)) != len(object_ids):
            raise ValueError("Geometry generation object_ids must be unique.")

        resolved_object_masks: list[tuple[str, Path]] = []
        for object_id, mask_path in object_masks:
            resolved_mask_path = Path(mask_path).expanduser().resolve()
            if not resolved_mask_path.is_file():
                raise FileNotFoundError(
                    f"Geometry generation mask not found: {resolved_mask_path}"
                )
            resolved_object_masks.append((object_id, resolved_mask_path))

        # Send one multipart image + masks request.
        response_data, response_objects = self._request_objects(
            image_path=resolved_image_path,
            object_masks=resolved_object_masks,
        )

        resolved_output_root = Path(output_root).expanduser().resolve()
        resolved_output_root.mkdir(parents=True, exist_ok=True)

        # This loop will iterate min(len(resolved_object_masks), len(response_objects)) times
        # , which is safe because we validated the lengths earlier.
        for (
            object_id,
            _,
        ), response_object in zip(  # Pair each object_id with its response_object for downloading the glb.
            resolved_object_masks,
            response_objects,
        ):
            safe_object_id = Path(object_id).name
            if (
                safe_object_id != object_id
                or "\\" in object_id
                or object_id in {"", ".", ".."}
            ):
                raise ValueError(
                    "Geometry generation object_id is not safe for a filename: "
                    f"{object_id!r}"
                )
            output_path = resolved_output_root / f"{safe_object_id}.glb"
            self._download_glb(response_object["mesh"], output_path)
        return response_data, response_objects

    def _request_objects(
        self,
        *,
        image_path: Path,
        object_masks: list[tuple[str, Path]],
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        try:
            # This stack manages the context of multiple open files, ensuring they are closed after the request.
            with ExitStack() as stack:
                image_file = stack.enter_context(image_path.open("rb"))
                mask_files = [
                    stack.enter_context(mask_path.open("rb"))
                    for _, mask_path in object_masks
                ]
                record_attempt()
                response = self._session.post(
                    self._url(self._generate_objects_path),
                    files=[
                        (
                            "image",
                            (
                                image_path.name,
                                image_file,
                                _image_content_type(image_path),
                            ),
                        ),
                        *[
                            (
                                "masks",
                                (f"{object_id}.png", mask_file, "image/png"),
                            )
                            for (object_id, _), mask_file in zip(
                                object_masks,
                                mask_files,
                            )
                        ],
                    ],
                    timeout=self._timeout_s,
                )
            response.raise_for_status()
            try:
                response_data = response.json()
            except ValueError as exc:
                raise RuntimeError(
                    "Geometry Generation Server response is not valid JSON."
                ) from exc
            if isinstance(response_data, dict):
                record_request_id(response_data.get("request_id"))
            response_data = self._wait_for_task_if_needed(response_data)
            response_objects = _parse_objects_response(
                response_data,
                object_ids=[object_id for object_id, _ in object_masks],
            )
            return response_data, response_objects
        except (requests.Timeout, requests.ConnectionError):
            raise SubmissionUnknown(
                "Generation submission result is unknown", attempts=1
            ) from None
        except ServiceError:
            raise
        except requests.RequestException:
            raise ServiceTransportError(
                "Generation submission failed", attempts=1
            ) from None
        except RuntimeError:
            raise ServiceResponseError(
                "Generation response is invalid", attempts=1
            ) from None

    def _wait_for_task_if_needed(self, response_data: object) -> dict[str, Any]:
        """Poll a queued geometry-generation job until it returns its result."""
        if not isinstance(response_data, dict):
            raise RuntimeError(
                "Geometry Generation Server response must be a JSON object."
            )

        if not _is_pending_task_status(response_data.get("status")):
            return response_data

        request_id = response_data.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise SubmissionUnknown(
                "Geometry server queued the request without returning a task ID."
            )

        deadline = time.monotonic() + self._poll_timeout_s
        while (remaining := deadline - time.monotonic()) > 0:
            try:
                record_attempt()
                response = self._session.get(
                    self._url(f"/tasks/{request_id}"),
                    timeout=min(10, remaining),
                )
                response.raise_for_status()
            except (requests.Timeout, requests.ConnectionError):
                # The existing task can still run. Retry only its status GET.
                pass
            except requests.HTTPError as exc:
                status_code = (
                    exc.response.status_code if exc.response is not None else 0
                )
                if status_code != 429 and not 500 <= status_code < 600:
                    raise SubmissionUnknown(
                        f"Could not verify geometry task {request_id}: HTTP {status_code}."
                    ) from None
            except requests.RequestException:
                raise SubmissionUnknown(
                    f"Could not verify geometry task {request_id}."
                ) from None
            else:
                task_data = _task_json(response, request_id)
                task_status = task_data.get("status")
                if task_status == "succeeded":
                    return task_data
                if task_status in ("failed", "cancelled"):
                    raise ServiceResponseError(
                        f"Geometry task {request_id} ended with status {task_status}."
                    )
                if not _is_pending_task_status(task_status):
                    raise SubmissionUnknown(
                        f"Geometry task {request_id} returned an unrecognized status."
                    )

            time.sleep(min(self._poll_interval_s, max(0, deadline - time.monotonic())))

        raise ServiceTimeout(
            "Geometry Generation Server task polling budget expired: " f"{request_id}."
        )

    def _download_glb(self, mesh_path: str, output_path: Path) -> None:
        last_error: Exception | None = None
        for _ in range(self._max_attempts):
            try:
                record_attempt()
                response = self._session.get(
                    self._mesh_url(mesh_path),
                    timeout=self._timeout_s,
                )
                response.raise_for_status()
                glb_bytes = response.content
                if not glb_bytes.startswith(b"glTF"):
                    raise RuntimeError(
                        "Geometry Generation Server returned invalid GLB content."
                    )
                output_path.write_bytes(glb_bytes)
                return
            except (requests.RequestException, RuntimeError) as exc:
                last_error = exc

        assert last_error is not None
        raise RuntimeError(
            "Geometry Generation Server GLB download failed after "
            f"{self._max_attempts} attempts: {mesh_path}"
        ) from last_error

    def _mesh_url(self, mesh_path: str) -> str:
        if mesh_path.startswith(("http://", "https://")):
            return mesh_path
        return self._url(mesh_path)

    def _url(self, path: str) -> str:
        return f"{self._base_url}/{path.lstrip('/')}"


def _is_pending_task_status(status: object) -> bool:
    return isinstance(status, str) and (
        status in {"queued", "running"} or "waiting" in status
    )


def _task_json(response: requests.Response, request_id: str) -> dict[str, Any]:
    try:
        task = response.json()
    except ValueError:
        task = None
    if not isinstance(task, dict):
        raise SubmissionUnknown(
            f"Geometry task {request_id} did not return a JSON object."
        )
    return task


def _parse_objects_response(
    response_data: object,
    *,
    object_ids: list[str],
) -> list[dict[str, Any]]:
    if not isinstance(response_data, dict):
        raise RuntimeError("Geometry Generation Server response must be a JSON object.")
    if response_data.get("ok") is not True:
        raise RuntimeError(
            "Geometry Generation Server request failed: "
            f"{response_data.get('error', 'ok is not true')}"
        )
    result = response_data.get("result")
    if not isinstance(result, dict):
        raise RuntimeError(
            "Geometry Generation Server response must contain a result object."
        )
    response_objects = result.get("objects")
    if not isinstance(response_objects, list) or len(response_objects) != len(
        object_ids
    ):
        raise RuntimeError(
            "Geometry Generation Server response object count does not match masks."
        )

    parsed_objects: list[dict[str, Any]] = []
    for index, (object_id, response_object) in enumerate(
        zip(object_ids, response_objects)
    ):
        if not isinstance(response_object, dict):
            raise RuntimeError(
                f"Geometry Generation Server object {index} must be a JSON object."
            )
        if response_object.get("name") != object_id:
            raise RuntimeError(
                "Geometry Generation Server object name does not match its "
                f"requested id: {object_id!r}."
            )
        mesh_path = response_object.get("mesh")
        if not isinstance(mesh_path, str) or not mesh_path:
            raise RuntimeError(
                f"Geometry Generation Server object {index} has no mesh path."
            )
        parsed_objects.append(
            {
                "mesh": mesh_path,
                "rotation_quaternion_wxyz": _parse_numeric_list(
                    response_object.get("rotation_quaternion_wxyz"),
                    expected_length=4,
                    field_name=f"objects[{index}].rotation_quaternion_wxyz",
                ),
                "translation": _parse_numeric_list(
                    response_object.get("translation"),
                    expected_length=3,
                    field_name=f"objects[{index}].translation",
                ),
                "scale": _parse_numeric_list(
                    response_object.get("scale"),
                    expected_length=3,
                    field_name=f"objects[{index}].scale",
                ),
            }
        )
    return parsed_objects


def _pose_convention(value: object) -> str:
    if not isinstance(value, str) or value not in (
        "glb_column",
        "sam3d_row_conjugated",
    ):
        raise ValueError(
            "Geometry generation pose_convention must be 'glb_column' or "
            "'sam3d_row_conjugated'."
        )
    return value


def _parse_numeric_list(
    value: object,
    *,
    expected_length: int,
    field_name: str,
) -> list[float]:
    if not isinstance(value, list) or len(value) != expected_length:
        raise RuntimeError(
            f"Geometry Generation Server response field {field_name} is invalid."
        )
    try:
        return [float(item) for item in value]
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            f"Geometry Generation Server response field {field_name} must be numeric."
        ) from exc


def _image_content_type(image_path: Path) -> str:
    if image_path.suffix.lower() in {".jpg", ".jpeg"}:
        return "image/jpeg"
    return "image/png"


def _load_dotenv_config() -> dict[str, Any]:
    values = read_scene_engine_env_values(
        "SCENE_ENGINE_GEOMETRY_GENERATION_BASE_URL",
        "SCENE_ENGINE_GEOMETRY_GENERATION_TIMEOUT_S",
        "SCENE_ENGINE_GEOMETRY_GENERATION_MAX_ATTEMPTS",
        "SCENE_ENGINE_GEOMETRY_GENERATION_HEALTH_PATH",
        "SCENE_ENGINE_GEOMETRY_GENERATION_OBJECTS_PATH",
    )
    try:
        timeout_s = int(values["SCENE_ENGINE_GEOMETRY_GENERATION_TIMEOUT_S"])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "SCENE_ENGINE_GEOMETRY_GENERATION_TIMEOUT_S must be an integer."
        ) from exc
    if timeout_s < 1:
        raise ValueError(
            "SCENE_ENGINE_GEOMETRY_GENERATION_TIMEOUT_S must be at least 1."
        )

    try:
        max_attempts = int(values["SCENE_ENGINE_GEOMETRY_GENERATION_MAX_ATTEMPTS"])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "SCENE_ENGINE_GEOMETRY_GENERATION_MAX_ATTEMPTS must be an integer."
        ) from exc
    if max_attempts < 1:
        raise ValueError(
            "SCENE_ENGINE_GEOMETRY_GENERATION_MAX_ATTEMPTS must be at least 1."
        )

    string_keys = (
        "SCENE_ENGINE_GEOMETRY_GENERATION_BASE_URL",
        "SCENE_ENGINE_GEOMETRY_GENERATION_HEALTH_PATH",
        "SCENE_ENGINE_GEOMETRY_GENERATION_OBJECTS_PATH",
    )
    for key in string_keys:
        if not values[key].strip():
            raise ValueError(f"Scene Engine .env key {key} must be a non-empty string.")

    return {
        "base_url": values["SCENE_ENGINE_GEOMETRY_GENERATION_BASE_URL"].strip(),
        "timeout_s": timeout_s,
        "max_attempts": max_attempts,
        "health_path": values["SCENE_ENGINE_GEOMETRY_GENERATION_HEALTH_PATH"].strip(),
        "generate_objects_path": values[
            "SCENE_ENGINE_GEOMETRY_GENERATION_OBJECTS_PATH"
        ].strip(),
        "pose_convention": os.environ.get(
            "SCENE_ENGINE_GEOMETRY_GENERATION_POSE_CONVENTION",
            _load_local_env().get("SCENE_ENGINE_GEOMETRY_GENERATION_POSE_CONVENTION"),
        ),
    }
