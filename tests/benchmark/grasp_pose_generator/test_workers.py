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

"""CPU-only contracts for concurrent grasp benchmark processes."""

from __future__ import annotations

import multiprocessing
import os
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace

import pytest

from embodichain.extensions.benchmarks.grasp_pose_generator import cli


def _simulate_worker_exit(spec, method, source, root, out, args):
    name = spec["object"]
    assert os.getpid() != args.parent_pid
    args.events.append((name, args.resume, "start"))
    if name == "cup":
        if not args.resume:
            assert args.peer_started.wait(timeout=15)
            args.events.append((name, args.resume, "exit"))
            os._exit(1)  # Simulate an abrupt native solver failure.
        args.retry_started.set()
    elif name == "book":
        args.peer_started.set()
        assert args.retry_started.wait(timeout=15)
    args.events.append((name, args.resume, "exit"))
    return dict(spec, finished=True, trials=[], count=0)


def test_native_worker_exit_only_retries_its_own_case(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cli, "_run_case", _simulate_worker_exit)
    jobs = [
        (dict(object=name, category="test", gripper=hand), "antipodal", None)
        for name, hand in [("cup", "A"), ("book", "B"), ("spoon", "A")]
    ]
    with multiprocessing.get_context("spawn").Manager() as manager:
        args = SimpleNamespace(
            output=tmp_path,
            workers=2,
            resume=False,
            parent_pid=os.getpid(),
            events=manager.list(),
            peer_started=manager.Event(),
            retry_started=manager.Event(),
        )
        cases = list(cli._run_individual(jobs, tmp_path, args, None))
        events = list(args.events)
    assert max(accumulate(1 if event == "start" else -1 for _, _, event in events)) == 2
    assert sorted(
        (name, resume) for name, resume, event in events if event == "start"
    ) == [
        ("book", False),
        ("cup", False),
        ("cup", True),
        ("spoon", False),
    ]
    assert sorted((c["object"], c["gripper"], c["finished"]) for c in cases) == [
        ("book", "B", True),
        ("cup", "A", True),
        ("spoon", "A", True),
    ]
