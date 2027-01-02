# Copyright (c) 2026 The EmbodiChain Project Developers
# SPDX-License-Identifier: Apache-2.0

"""Exercise the outer controller independently of an installed worker or simulator."""

from __future__ import annotations

from pathlib import Path

import pytest

from embodichain.gen_sim import _feedback, _workflow
from embodichain.gen_sim._run_config import _RunCfg
from embodichain.gen_sim.task_engine.orchestration.workflow_artifacts import (
    write_run_json,
)


def _config(root: Path, **policy) -> _RunCfg:
    return _RunCfg(
        image=root / "source.png",
        instruction="Put the cube on the tray",
        output=root / "run",
        runtime=root / "runtime",
        execution_policy=root / "policy",
        scene_provider={"id": "blender", "profile": {}, "options": {"seed": 1}},
        feedback=policy,
    )


@pytest.mark.parametrize(
    "policy",
    [
        {"max_attempts": 0},
        {"stable_steps": 1},
        {"support_gap_m": float("nan")},
        {
            "alternatives": [
                dict(operation="set_mass", uid="cup", expected=1, value=0.1)
            ]
        },
        {"pick_poses": [[0.0] * 16]},
    ],
)
def test_feedback_rejects_unsafe_changes(tmp_path: Path, policy: dict) -> None:
    with pytest.raises(ValueError):
        _config(tmp_path, **policy)


def test_native_success_requires_physical_verification_and_immutable_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The driver consumes independently tested workflow and TaskSpec artifacts.
    monkeypatch.setattr(_feedback, "_inputs", lambda cfg: "same-inputs")
    monkeypatch.setattr(_feedback, "_verify", lambda folder, run: None)
    calls = []

    def execute(cfg, *, services, expected_bindings):
        options = cfg.scene_provider["options"]
        folder = cfg.output
        corrected = bool(calls)
        if corrected:
            assert cfg.task == calls[0] / "task"
            assert options["parent_candidate_id"] == "initial"
            assert options["corrections"] == [
                dict(
                    operation="set_static_collision",
                    uid="tray",
                    expected="convex_hull",
                    value="triangle_mesh",
                )
            ]
        calls.append(folder)
        run = dict(
            plan_digest="plan",
            spec_digest="spec",
            execution_ready=True,
            status="succeeded",
            runtime_evidence_status="succeeded",
            task_spec_verdict="satisfied" if corrected else "failed",
        )
        write_run_json(folder / "run_manifest.json", run)
        write_run_json(
            folder / "qualification/scene_qualification.json",
            dict(
                status="accepted",
                bindings={"objects": {"cube": "cube", "tray": "tray"}},
            ),
        )
        write_run_json(
            folder / "scene/generated_scene.json",
            dict(scene_id="fixed" if corrected else "initial"),
        )
        write_run_json(
            folder / "scene/provenance.json",
            dict(
                objects={
                    "tray": {"physics": {"body": "static", "collision": "convex_hull"}}
                }
            ),
        )
        write_run_json(folder / "execution_report.json", {})
        write_run_json(
            folder / "physical_report.json",
            dict(
                evaluation=dict(
                    certificate_ready=corrected, status=run["task_spec_verdict"]
                ),
                capture=dict(
                    reference="tray",
                    final={"support_gap_m": [0.002 if corrected else 0.012]},
                    checks=dict(
                        initial_rest=True,
                        initial_unsolved=True,
                        support_height=corrected,
                        contact=True,
                        footprint=True,
                        stable=True,
                    ),
                ),
            ),
        )
        return run

    monkeypatch.setattr(_workflow, "_run_once", execute)
    cfg = _config(tmp_path, max_attempts=2)
    result = _workflow._run(cfg)
    assert result["accepted"] == "attempt-02"
    assert result["attempts"][0]["issue"] == "support_height_mismatch"
    assert len(calls) == 2
    cfg.feedback["resume"] = True
    assert _workflow._run(cfg) == result
    assert len(calls) == 2
    (calls[0] / "physical_report.json").write_text("{}")
    with pytest.raises(ValueError, match="Archive"):
        _workflow._run(cfg)


def test_missing_evidence_and_grasp_failure_have_separate_retry_scopes(
    tmp_path: Path,
) -> None:
    run = {"status": "succeeded", "execution_ready": True}
    write_run_json(
        tmp_path / "execution_report.json", {"placement_error": "lost observation"}
    )
    assert _feedback._diagnose(tmp_path, run)[0] == "unavailable"
    run["status"] = "failed"
    trace = dict(calls=[{"semantic_id": "pick"}], events=[{"kind": "held_object_lost"}])
    write_run_json(
        tmp_path / "execution_report.json",
        dict(segments=[dict(success=False, metadata={"runtime": trace})]),
    )
    issue, _ = _feedback._diagnose(tmp_path, run)
    assert issue == "grip_failed"
    pose = [1, 0, 0, 0, 0, -1, 0, 0, 0, 0, -1, 0.007, 0, 0, 0, 1]
    policy = {"pick_poses": [pose]}
    assert _feedback._proposal(tmp_path, policy, "unavailable", {}, [], {}) is None
    patch = _feedback._proposal(tmp_path, policy, issue, {}, [], {})
    assert patch == dict(operation="select_grasp", expected=None, value=pose)
    assert _feedback._proposal(tmp_path, policy, issue, {}, [patch], {}) is None


def test_effective_candidate_deduplication_ignores_reverted_edits() -> None:
    move = dict(
        operation="set_position", uid="tray", expected=[0, 0, 0], value=[0, 0.1, 0]
    )
    undo = {**move, "expected": move["value"], "value": move["expected"]}
    key = _feedback._candidate_key
    assert key([move], {}) != key([], {})
    assert key([move, undo], {}) == key([], {})


def test_release_cannot_use_a_previous_native_sample() -> None:
    from embodichain.gen_sim._placement_capture import _receipt

    def segment(kind: str, slot: str, stamp: float, attached: bool) -> dict:
        channel = dict(valid_mask=[True], timestamp=stamp, env_ids=[0])
        effect = dict(
            timestamp=stamp,
            boundary={"kind": "terminal"},
            decision={"success_mask": [True]},
            effect_spec=dict(
                semantic_id=kind,
                env_ids=[0],
                invocation_id=kind,
                state_expectations=[
                    dict(
                        object_id="cup",
                        resource_id="arm",
                        relation="attached" if attached else "detached",
                    )
                ],
            ),
            evidence={
                slot + ".constraint": dict(channel, values=[attached]),
                slot + ".pose": dict(channel),
            },
        )
        return dict(success=True, metadata={"runtime": {"effects": [effect]}})

    report = {
        "segments": [
            segment("pick", "destination", 1.0, True),
            segment("place", "source", 2.0, False),
        ]
    }
    assert _receipt(report, "cup")["release"]["time"] == 2.0
    effect = report["segments"][1]["metadata"]["runtime"]["effects"][0]
    effect["evidence"]["source.constraint"]["timestamp"] = 1.0
    with pytest.raises(ValueError, match="receipt"):
        _receipt(report, "cup")
