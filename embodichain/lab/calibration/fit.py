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

"""Joint camera/kinematic calibration and validation in the simulator's parameter chart."""

from __future__ import annotations

from pathlib import Path
import hashlib
import json
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from embodichain.compute.calibration.estimation import (
    godambe_covariance,
    linearize,
    pose_error,
    project_equivalent,
    select_poses,
)
from embodichain.compute.calibration.identification import (
    identify_drive,
    identify_contact,
)
from ._capture import _Capture, _positive
from ._observations import _Observations
from ._kinematics import _kinematics
from .profile import CalibrationProfile

__all__ = ["fit_calibration", "verify_calibration", "select_calibration_poses"]


def _digest(data: object) -> str:
    return hashlib.sha256(
        json.dumps(
            data, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _project(
    c: _Capture, center: np.ndarray, v: np.ndarray, workspace: _Observations
) -> tuple[dict, dict, np.ndarray]:
    width = c.profile.width
    end = c.hardware_end
    mu = center[width:end]
    origin = np.zeros(end)
    reference = c.predict(origin, workspace.q)

    def deviation(x: np.ndarray) -> np.ndarray:
        poses = c.predict(x, workspace.q)
        return np.concatenate(
            [
                pose_error(reference[k][kind], t).ravel()
                for k, items in poses.items()
                for kind, t in items.items()
            ]
        )

    jac = linearize(deviation, origin)
    weights = np.tile(1 / c.sigma**2, len(jac) // 6)
    shift, cov, k_matrix, unrepresented = project_equivalent(
        jac[:, :width], jac[:, width:], mu, v[:end, :end], weights
    )
    data = c.profile.to_dict()
    data["posterior"] = {
        "kind": "gaussian",
        "shift": shift.tolist(),
        "cov_theta": cov.tolist(),
    }
    moment = v[width:end, width:end] + np.outer(mu, mu)
    residuals = {}
    cursor = 0
    for item in data["arms"]:
        k = item["arm_id"]
        for kind, poses in reference[k].items():
            n = len(poses)
            section = unrepresented[cursor : cursor + n * 6].reshape(n, 6, -1)
            leftover = (
                np.einsum("nij,jk,nlk->il", section, moment, section, optimize=True) / n
            )
            cursor += n * 6
            residuals[k + "/" + kind] = leftover.tolist()
            if kind == "camera":
                original = np.asarray(item["camera"]["cov_b"])
                item["camera"]["cov_b"] = (
                    original + (leftover + leftover.T) / 2
                ).tolist()
    report = {
        "projection": k_matrix.tolist(),
        "residual_second_moments": residuals,
        "weighted_rms_before": float(
            np.sqrt(np.mean(weights * (jac[:, width:] @ mu) ** 2))
        ),
        "weighted_rms_after": float(
            np.sqrt(np.mean(weights * (unrepresented @ mu) ** 2))
        ),
    }
    return data, report, shift


def _qualify(metrics: dict[str, float], limits: dict[str, float]) -> dict[str, Any]:
    if not all(np.isfinite(t) for t in metrics.values()):
        raise ValueError("Non-finite validation metrics")
    if not limits or set(limits) - metrics.keys():
        raise ValueError("Acceptance limits must reference measured holdout metrics")
    if not all(np.isfinite(t) and t > 0 for t in limits.values()):
        raise ValueError("Use positive finite acceptance limits")
    failed = [name for name, limit in limits.items() if metrics[name] > limit]
    return {
        "metrics": metrics,
        "limits": limits,
        "violations": failed,
        "passed": not failed,
    }


def _experiments(c: _Capture, validation: dict[str, Any]) -> dict[str, Any]:
    results = {"drives": {}, "contact": {}}
    violations = validation["violations"]
    for k, spec in c.raw.get("drives", {}).items():
        names = spec["joints"]
        if (
            k not in c.chains
            or not names
            or len(set(names)) != len(names)
            or set(names) - set(c.chains[k].names)
        ):
            raise ValueError(f"Invalid drive joints for {k}")
        limit = _positive(spec["rmse_limit"], "drive RMSE limit")
        fit, test = spec["fit"], spec["holdout"]
        stages = [("drive", "command", "feedback")]
        if "filtered" in fit or "filtered" in test:
            stages = [
                ("prefilter", "command", "filtered"),
                ("servo", "filtered", "feedback"),
            ]
        result = results["drives"][k] = {
            "joints": names,
            "rmse_limit": limit,
            "dt": spec["dt"],
        }
        for stage, start, end in stages:
            drive = identify_drive(
                fit[start],
                fit[end],
                test[start],
                test[end],
                dt=spec["dt"],
                max_delay=spec["max_delay"],
            )
            if stage == "drive":
                result.update(drive)
            else:
                result[stage] = drive
            for joint, value in zip(names, drive["holdout_rmse"], strict=True):
                if value > limit:
                    violations.append(f"{k}/{joint}/{stage}_rmse")
    for kind, spec in c.raw.get("contact", {}).items():
        limit = _positive(spec["rmse_limit_n"], "contact RMSE limit")
        contact = identify_contact(kind, spec["fit"], spec["holdout"])
        results["contact"][kind] = {**contact, "rmse_limit_n": limit}
        if contact["holdout_rmse_n"] > limit:
            violations.append(f"{kind}/holdout_rmse_n")
    validation["passed"] = not violations
    return results


def _checkpoints(c: _Capture) -> dict[str, dict]:
    return {
        frame["id"]: {
            k: c.chains[k].encode(row["encoder"]).tolist()
            for k, row in frame["arms"].items()
        }
        for frame in c.frames
        if frame["split"] == "check"
    }


def _coverage(
    obs: _Observations, center: np.ndarray, covariance: np.ndarray
) -> dict[str, float]:
    jac = linearize(obs.residual, center)
    variance = 1 + np.einsum("ij,jk,ik->i", jac, covariance, jac, optimize=True)
    inside = np.abs(obs.residual(center)) <= 1.95996398454 * np.sqrt(variance)
    return {
        "/".join(key): float(inside[section].mean())
        for key, section in obs.slices.items()
    }


def _require_coverage(
    validation: dict, measured: dict[str, float], floors: dict[str, float]
) -> None:
    for key, minimum in floors.items():
        if key not in measured or not 0 < minimum <= 1:
            raise ValueError(f"Invalid deployed coverage requirement for {key}")
        if measured[key] < minimum:
            validation["violations"].append(f"{key}/coverage_95")
    validation["min_coverage_95"] = floors
    validation["passed"] = not validation["violations"]


def fit_calibration(
    capture: dict[str, Any], *, root: str | Path = "."
) -> tuple[CalibrationProfile, dict[str, Any]]:
    """Fit a calibrated baseline and its simulator-admissible joint posterior.

    Args:
        capture: Versioned synchronized observations, URDF bindings and acceptance limits.
        root: Directory resolving relative URDF paths.

    Returns:
        Candidate deployment profile and qualification report. Check the report's
        passed flag before deployment. Holdout rows never enter the optimizer.
    """
    c = _Capture(capture, Path(root))
    if any("~" in key for key in c.chains):
        raise ValueError("Arm names must not contain the pair metric separator '~'")
    train = _Observations(c, "fit")
    holdout = _Observations(c, "holdout")
    workspace = (
        _Observations(c, "workspace")
        if any(f["split"] == "workspace" for f in c.frames)
        else train
    )
    if c.profile.width == 0:
        raise ValueError("No free geometry parameters")
    if set(holdout.slices) != set(train.slices):
        raise ValueError("Holdout must cover each fitted tool and camera")
    start = np.zeros(c.width)
    before = holdout.metrics(start)
    fit = least_squares(
        train.residual, start, method="trf", x_scale="jac", max_nfev=150
    )
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError("Calibration failed to converge")
    # Recompute derivatives in the actual deployment chart. In particular the
    # tangent axes for a distance constraint can change after fitting.
    nominal = c.recenter(fit.x)
    c.profile = CalibrationProfile(nominal)
    center = fit.x.copy()
    center[: c.profile.width] = 0
    err = train.residual(center)
    if not np.allclose(err, fit.fun, rtol=1e-6, atol=1e-6):
        raise ValueError(
            "Recentered calibration does not reproduce the fitted geometry"
        )
    jac = linearize(train.residual, center)
    v, condition = godambe_covariance(jac, err, train.groups)
    data, projection, shift = _project(c, center, v, workspace)
    effective = center.copy()
    effective[: c.profile.width] = shift
    effective[c.profile.width : c.hardware_end] = 0
    validation = _qualify(holdout.metrics(effective), capture["limits"])
    for key in c.chains:
        if not any(name.rpartition("/")[0] == key for name in validation["limits"]):
            raise ValueError(f"Missing acceptance limit for arm {key}")
        if (
            key in holdout.corners
            and key + "/reprojection_px" not in validation["limits"]
        ):
            raise ValueError(
                f"Missing reprojection acceptance limit for camera on {key}"
            )
    experiments = _experiments(c, validation)
    # Retain correlations with the board for predictive intervals only.
    full_coverage = _coverage(holdout, center, v)
    transform = np.eye(c.width)
    transform[c.profile.width : c.hardware_end] = 0
    transform[: c.profile.width, c.profile.width : c.hardware_end] = np.asarray(
        projection["projection"]
    )
    deployed = transform @ v @ transform.T
    effective_state = effective
    for arm in data["arms"]:
        if "camera" in arm:
            b = np.asarray(arm["camera"]["cov_b"])
            n = len(deployed)
            deployed = np.pad(deployed, ((0, 6), (0, 6)))
            deployed[n:, n:] = b
            effective_state = np.r_[effective_state, np.zeros(6)]
    deployed_coverage = _coverage(holdout, effective_state, deployed)
    if "min_coverage_95" in capture:
        _require_coverage(validation, deployed_coverage, capture["min_coverage_95"])
    board = c.board_at(center)
    identity = {
        "schema": "embodichain.fitted/1",
        "experiments": experiments,
        "checkpoints": _checkpoints(c),
        "checkpoint_tolerance": _positive(
            capture.get("checkpoint_tolerance", 0.001), "checkpoint_tolerance"
        ),
        "joints": {k: _kinematics(chain.path) for k, chain in c.chains.items()},
        "cameras": {
            k: {
                name: spec[name]
                for name in ("intrinsics", "width", "height", "distortion")
                if name in spec
            }
            for k, spec in capture["chains"].items()
            if c.chains[k].camera is not None
        },
        "hardware_id": c.hardware_id,
        "capture_digest": _digest(
            {
                **capture,
                "profile": CalibrationProfile(capture["profile"]).to_dict(
                    include_binding=False
                ),
            }
        ),
        "chains": {k: chain.digest for k, chain in c.chains.items()},
        "kinematics": _kinematic_identity(c),
        "board_pose": None if board is None else board.tolist(),
        "limits": validation["limits"],
        "validated": validation["passed"],
    }
    if validation.get("min_coverage_95"):
        # Keep the original board chart and the cross-covariances used to
        # qualify the deployment. Checkpoint input cannot widen its intervals.
        identity["coverage"] = {
            "minimum": validation["min_coverage_95"],
            "noise": capture["noise"],
            "board": capture.get("board"),
            "state": effective_state.tolist(),
            "covariance": deployed.tolist(),
        }
    data["source"] = identity
    profile = CalibrationProfile(data)
    report = {
        "schema": "embodichain.calibration-report/1",
        "source": identity,
        "profile_digest": profile.digest,
        "intrinsic_fit_rmse_px": capture.get("intrinsic_fit_rmse_px", {}),
        "fit_frames": len(train.frames),
        "holdout_frames": len(holdout.frames),
        "condition": condition,
        "iterations": fit.nfev,
        "fit_parameters": fit.x.tolist(),
        "covariance": v.tolist(),
        "saep": projection,
        "before": before,
        "full_model": holdout.metrics(center),
        "full_model_coverage_95": full_coverage,
        "deployed_coverage_95": deployed_coverage,
        **validation,
    }
    return profile, report


def _kinematic_identity(c: _Capture) -> str:
    return _digest(
        {
            k: {**c.raw["chains"][k], "urdf": chain.digest}
            for k, chain in c.chains.items()
        }
    )


def verify_calibration(
    profile: CalibrationProfile, capture: dict[str, Any], *, root: str | Path = "."
) -> dict[str, Any]:
    """Evaluate a previously qualified calibration against fresh checkpoint measurements.

    Args:
        profile: Fitted calibration with immutable acceptance limits.
        capture: New measurements using the same hardware, intrinsics and kinematics.
        root: Directory for URDF paths.

    Returns:
        Per-arm drift metrics, threshold violations and pass status, without refitting.
    """
    data = profile.to_dict()
    source = data.get("source")
    if (
        not isinstance(source, dict)
        or source.get("schema") != "embodichain.fitted/1"
        or not source.get("validated")
    ):
        raise ValueError("Drift checks require a qualified fit")
    fitted = data.pop("posterior")
    raw = {**capture, "profile": data}
    coverage = source.get("coverage")
    raw.pop("board", None)
    if coverage:
        raw["noise"] = coverage["noise"]
        if coverage["board"] is not None:
            raw["board"] = coverage["board"]
    elif source["board_pose"] is not None:
        raw["board"] = {"pose": source["board_pose"]}
    c = _Capture(raw, Path(root))
    if source["hardware_id"] != c.hardware_id or source[
        "kinematics"
    ] != _kinematic_identity(c):
        raise ValueError("Hardware or kinematics mismatch during drift check")
    check = _Observations(c, "check")
    reference = source["checkpoints"]
    if reference:
        actual = _checkpoints(c)
        if actual.keys() != reference.keys() or any(
            actual[idx].keys() != arms.keys()
            or any(
                not np.allclose(
                    actual[idx][key],
                    values,
                    atol=source["checkpoint_tolerance"],
                    rtol=0,
                )
                for key, values in arms.items()
            )
            for idx, arms in reference.items()
        ):
            raise ValueError("Wrong checkpoint IDs, arm set or encoder poses")
    x = np.zeros(c.width)
    x[: c.profile.width] = fitted["shift"]
    if coverage:
        x = np.asarray(coverage["state"])
    result = _qualify(check.metrics(x), source["limits"])
    if coverage:
        measured = _coverage(check, x, np.asarray(coverage["covariance"]))
        _require_coverage(result, measured, coverage["minimum"])
        result["deployed_coverage_95"] = measured
    return {"profile_digest": profile.digest, **result}


def select_calibration_poses(
    capture: dict[str, Any], count: int, *, root: str | Path = "."
) -> list[str]:
    """Rank prequalified synchronized poses by Cartesian and orientation coverage.

    Args:
        capture: Candidate frames with encoders and explicit eligibility.
        count: Number of different poses required.
        root: Directory for URDF paths.

    Returns:
        Ordered frame IDs. Selection never commands hardware.
    """
    c = _Capture(capture, Path(root))
    obs = _Observations(c, "candidate")
    if any(len(q) != len(obs.frames) for q in obs.q.values()):
        raise ValueError("Pose candidates must cover all arms")
    blocks = []
    for items in c.predict(np.zeros(c.width), obs.q).values():
        for t in items.values():
            blocks.extend(
                (
                    t[:, :3, 3] / c.sigma[3],
                    t[:, :3, :3].reshape(len(t), 9) / (np.sqrt(2) * c.sigma[0]),
                )
            )
    eligible = np.array([f.get("eligible") is True for f in obs.frames])
    return [
        obs.frames[i]["id"]
        for i in select_poses(np.column_stack(blocks), count, eligible=eligible)
    ]
