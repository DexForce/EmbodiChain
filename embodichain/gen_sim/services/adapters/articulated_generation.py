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

import hashlib
import json
import math
import mimetypes
import time
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlsplit

from threading import RLock
import requests
from ..errors import (
    SubmissionUnknown,
    ServiceTimeout,
    ServiceTransportError,
    ServiceResponseError,
)

from ..legacy import read_asset_engine_env_values


class ArticulatedGenerationClient:
    """Generate and validate one articulated SimReady asset."""

    def __init__(
        self,
        *,
        base_url: str,
        timeout_s: int,
        max_attempts: int,
        health_path: str,
        generate_path: str,
        session: requests.Session | None = None,
    ) -> None:
        self._base_url = _validate_base_url(base_url)
        self._timeout_s = timeout_s
        self._max_attempts = max_attempts
        self._health_path = _validate_relative_path(health_path, "health_path")
        self._generate_path = _validate_relative_path(generate_path, "generate_path")
        self._session = session or requests.Session()
        self._call_lock = RLock()

    @classmethod
    def from_dotenv(cls) -> ArticulatedGenerationClient:
        """Create a client from Asset Engine ``gen_sim/.env`` settings."""
        return cls(**_load_dotenv_config())

    def check_health(self) -> None:
        """Raise when the articulation asset service does not report ``ok=true``."""
        response_data = self._request_json("get", self._health_path)
        if response_data.get("ok") is not True:
            raise TypeError(
                "Articulated Generation Server health response does not contain ok=true."
            )

    def close(self) -> None:
        """Close the HTTP session owned by this client."""
        self._session.close()

    def generate_articulated_object(
        self,
        *,
        prompt: str,
        image_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Request one articulated asset and return the server JSON response.

        Args:
            prompt: Text description supplied to the articulation asset service.
            image_path: Optional image observation sent with the prompt.

        Returns:
            JSON object returned by ``/generate_articulation``.

        Raises:
            FileNotFoundError: If ``image_path`` does not identify a file.
            RuntimeError: If the server request or response is invalid.
            ValueError: If the prompt is invalid.
        """
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("Articulated generation prompt must not be empty.")

        resolved_image_path = _resolve_optional_image_path(image_path)
        return self._request_generation(
            prompt=prompt,
            image_path=resolved_image_path,
        )

    def generate_articulated_usdc(
        self,
        *,
        prompt: str,
        image_path: str | Path | None,
        output_path: str | Path,
    ) -> Path:
        """Generate one articulated USDC asset and write it to ``output_path``."""
        response_data = self.generate_articulated_object(
            prompt=prompt,
            image_path=image_path,
        )
        request_id = response_data.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            raise TypeError(
                "Articulated Generation Server response must contain a request_id."
            )
        record_request_id(request_id)

        resolved_output_path = Path(output_path).expanduser().resolve()
        resolved_output_path.parent.mkdir(parents=True, exist_ok=True)
        evidence_path = resolved_output_path.with_suffix(".request.json")
        evidence = {
            "request_id": request_id,
            "base_url": self._base_url,
            "image_sha256": (
                hashlib.sha256(
                    Path(image_path).expanduser().resolve().read_bytes()
                ).hexdigest()
                if image_path is not None
                else None
            ),
            "prompt": prompt,
            "submitted_at": time.time(),
            "response": response_data,
        }
        evidence_path.write_text(json.dumps(evidence, indent=2) + "\n")

        deadline = time.monotonic() + self._timeout_s
        while True:
            response_data = self._request_json("get", f"/tasks/{request_id}")
            status = response_data.get("status")
            if status not in {"queued", "running", "waiting"}:
                evidence["response"] = response_data
                evidence_path.write_text(json.dumps(evidence, indent=2) + "\n")
            if status == "succeeded":
                break
            if status in {"failed", "cancelled"}:
                raise RuntimeError(
                    "Articulated Generation Server generation failed: "
                    f"{response_data.get('error', 'unknown error')}"
                )
            if status not in {"queued", "running", "waiting"}:
                raise RuntimeError(
                    "Articulated Generation Server returned unknown generation status: "
                    f"{status!r}."
                )
            if time.monotonic() >= deadline:
                raise ServiceTimeout(
                    "Articulated Generation Server did not finish within "
                    f"{self._timeout_s} seconds."
                )
            time.sleep(1.0)

        result = response_data.get("result")
        artifacts = result.get("artifacts") if isinstance(result, dict) else None
        usdc_path = artifacts.get("usdc") if isinstance(artifacts, dict) else None
        if not isinstance(usdc_path, str) or not usdc_path:
            raise RuntimeError(
                "Articulated Generation Server completed without a usdc."
            )
        _validate_relative_path(usdc_path, "usdc artifact path")

        temporary_output_path = resolved_output_path.with_name(
            f".{resolved_output_path.stem}.part.usdc"
        )
        try:
            temporary_output_path.write_bytes(self._request_content("get", usdc_path))
            _validate_articulated_usdc(temporary_output_path)
            temporary_output_path.replace(resolved_output_path)
        except BaseException:
            temporary_output_path.unlink(missing_ok=True)
            raise
        return resolved_output_path

    def _request_generation(
        self,
        *,
        prompt: str,
        image_path: Path | None,
    ) -> dict[str, Any]:
        if image_path is None:
            return self._request_json(
                "post",
                self._generate_path,
                json={"prompt": prompt},
            )

        with image_path.open("rb") as image_file:
            return self._request_json(
                "post",
                self._generate_path,
                data={"prompt": prompt},
                files={
                    "image": (
                        image_path.name,
                        image_file,
                        mimetypes.guess_type(image_path.name)[0]
                        or "application/octet-stream",
                    )
                },
            )

    def _request_json(
        self,
        method: str,
        path: str,
        **request_kwargs: object,
    ) -> dict[str, Any]:
        content = self._request_content(method, path, **request_kwargs)
        try:
            response_data = json.loads(content.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise RuntimeError(
                "Articulated Generation Server response is not valid JSON."
            ) from exc
        if not isinstance(response_data, dict):
            raise TypeError(
                "Articulated Generation Server response must be a JSON object."
            )
        return response_data

    def _request_content(
        self,
        method: str,
        path: str,
        **request_kwargs: object,
    ) -> bytes:
        submitting = method.casefold() == "post"
        attempt_limit = 1 if submitting else self._max_attempts
        last_error: requests.RequestException | None = None
        for _ in range(attempt_limit):
            try:
                record_attempt()
                response = getattr(self._session, method)(
                    self._url(path),
                    timeout=self._timeout_s,
                    **request_kwargs,
                )
                response.raise_for_status()
                return response.content
            except requests.RequestException as exc:
                if submitting and isinstance(
                    exc, (requests.Timeout, requests.ConnectionError)
                ):
                    raise SubmissionUnknown(
                        "Articulation submission result is unknown", attempts=1
                    ) from None
                last_error = exc

        assert last_error is not None
        if isinstance(last_error, requests.Timeout):
            raise ServiceTimeout(
                f"Articulated Generation Server request timed out after {attempt_limit} attempts.",
                attempts=attempt_limit,
            ) from None
        raise ServiceTransportError(
            "Articulated Generation Server request failed after "
            f"{attempt_limit} attempts.",
            attempts=attempt_limit,
        ) from None

    def _url(self, path: str) -> str:
        return urljoin(self._base_url, path.lstrip("/"))


def _validate_articulated_usdc(path: str | Path) -> None:
    """Validate physics and optional endpoint metadata without inventing semantics."""
    from pxr import Usd, UsdPhysics

    try:
        path = Path(path)
        if not path.is_file() or not path.stat().st_size:
            raise ValueError("missing or empty file")
        stage = Usd.Stage.Open(str(path))
        if stage is None:
            raise ValueError("cannot open USD stage")
        prims = list(stage.Traverse())
        if not any(p.HasAPI(UsdPhysics.ArticulationRootAPI) for p in prims):
            raise ValueError("missing articulation root")
        movable = []
        for prim in prims:
            if not prim.IsA(UsdPhysics.Joint):
                continue
            joint = UsdPhysics.Joint(prim)
            if joint.GetJointEnabledAttr().Get() is False:
                continue
            bodies = []
            for relationship in (joint.GetBody0Rel(), joint.GetBody1Rel()):
                targets = relationship.GetTargets()
                if len(targets) > 1:
                    raise ValueError(f"multiple joint targets: {prim.GetPath()}")
                for target in targets:
                    body = stage.GetPrimAtPath(target)
                    if not body or not body.HasAPI(UsdPhysics.RigidBodyAPI):
                        raise ValueError(f"invalid rigid body target: {target}")
                    bodies.append(target)
            if not bodies or len(set(bodies)) != len(bodies):
                raise ValueError(f"invalid joint bodies: {prim.GetPath()}")
            if prim.IsA(UsdPhysics.FixedJoint):
                continue
            if prim.IsA(UsdPhysics.RevoluteJoint):
                typed = UsdPhysics.RevoluteJoint(prim)
            elif prim.IsA(UsdPhysics.PrismaticJoint):
                typed = UsdPhysics.PrismaticJoint(prim)
            else:
                raise ValueError(
                    f"unsupported movable joint type: {prim.GetTypeName()}"
                )
            lower = typed.GetLowerLimitAttr().Get()
            upper = typed.GetUpperLimitAttr().Get()
            if (
                typed.GetAxisAttr().Get() not in {"X", "Y", "Z"}
                or lower is None
                or upper is None
                or not math.isfinite(float(lower))
                or not math.isfinite(float(upper))
                or lower >= upper
            ):
                raise ValueError(f"invalid axis or motion range: {prim.GetPath()}")
            if prim.IsA(UsdPhysics.PrismaticJoint):
                closed_attr = prim.GetAttribute("gen_sim:closedPosition")
                if closed_attr:
                    closed = closed_attr.Get()
                    if (
                        closed is None
                        or isinstance(closed, bool)
                        or not isinstance(closed, (int, float))
                        or not math.isfinite(closed)
                        or not any(
                            math.isclose(closed, endpoint, abs_tol=1.0e-6)
                            for endpoint in (lower, upper)
                        )
                    ):
                        raise ValueError(
                            "declared gen_sim:closedPosition must be a finite closed endpoint "
                            f"at one joint limit: {prim.GetPath()}"
                        )
            movable.append(prim.GetPath())
        if not movable:
            raise ValueError("no enabled non-fixed joint")
    except Exception as exc:
        raise RuntimeError(f"Invalid articulation USDC {path}: {exc}") from exc


def _load_dotenv_config() -> dict[str, Any]:
    values = read_asset_engine_env_values(
        "ASSET_ENGINE_ARTICULATED_GENERATION_BASE_URL",
        "ASSET_ENGINE_ARTICULATED_GENERATION_TIMEOUT_S",
        "ASSET_ENGINE_ARTICULATED_GENERATION_MAX_ATTEMPTS",
        "ASSET_ENGINE_ARTICULATED_GENERATION_HEALTH_PATH",
        "ASSET_ENGINE_ARTICULATED_GENERATION_GENERATE_PATH",
    )
    timeout_s = _positive_int(
        values["ASSET_ENGINE_ARTICULATED_GENERATION_TIMEOUT_S"],
        "ASSET_ENGINE_ARTICULATED_GENERATION_TIMEOUT_S",
    )
    max_attempts = _positive_int(
        values["ASSET_ENGINE_ARTICULATED_GENERATION_MAX_ATTEMPTS"],
        "ASSET_ENGINE_ARTICULATED_GENERATION_MAX_ATTEMPTS",
    )
    return {
        "base_url": values["ASSET_ENGINE_ARTICULATED_GENERATION_BASE_URL"].strip(),
        "timeout_s": timeout_s,
        "max_attempts": max_attempts,
        "health_path": values[
            "ASSET_ENGINE_ARTICULATED_GENERATION_HEALTH_PATH"
        ].strip(),
        "generate_path": values[
            "ASSET_ENGINE_ARTICULATED_GENERATION_GENERATE_PATH"
        ].strip(),
    }


def _positive_int(value: str, key: str) -> int:
    try:
        parsed_value = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{key} must be an integer.") from exc
    if parsed_value < 1:
        raise ValueError(f"{key} must be at least 1.")
    return parsed_value


def _validate_base_url(base_url: str) -> str:
    parsed_url = urlsplit(base_url)
    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ValueError("base_url must be an absolute HTTP(S) URL.")
    if parsed_url.query or parsed_url.fragment:
        raise ValueError("base_url must not contain a query or fragment.")
    return base_url.rstrip("/") + "/"


def _validate_relative_path(path: str, field_name: str) -> str:
    if not path.strip():
        raise ValueError(f"{field_name} must be a non-empty relative URL path.")
    parsed_url = urlsplit(path)
    if (
        parsed_url.scheme
        or parsed_url.netloc
        or parsed_url.query
        or parsed_url.fragment
    ):
        raise ValueError(f"{field_name} must be a relative URL path.")
    return path


def _resolve_optional_image_path(image_path: str | Path | None) -> Path | None:
    if image_path is None:
        return None
    resolved_image_path = Path(image_path).expanduser().resolve()
    if not resolved_image_path.is_file():
        raise FileNotFoundError(
            f"Articulated generation input not found: {resolved_image_path}"
        )
    return resolved_image_path
