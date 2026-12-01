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

"""StackCube labelled-group producer for grouped ODS."""

from __future__ import annotations
from pathlib import Path
from typing import Any
from collections.abc import Callable
import torch
from tensordict import TensorDict
from embodichain.data_pipeline.engine import LabelledGroup
from ._collector import collect, qualify
from ._placement import Policy
from ._nominal import run_expert, INSTRUCTION
from ._policy import CAMS, load, save
from embodichain.lab.gym.utils.gym_utils import register_manager_modules

register_manager_modules(["examples.learning.act.stack_cube._terms"])

RGB = tuple(("obs", "sensor", cam, "color") for cam in CAMS)
STATE = ("obs", "robot", "eef_state")
FIELDS = (*RGB, STATE, "ods_frame_index")


def fill(
    env: Any, *, buffer: TensorDict, generation: int, should_stop: Callable[[], bool]
) -> LabelledGroup | None:
    """Publish distinct request fragments in arrival order at absolute control indices."""
    obj = env.unwrapped
    spec = obj.cfg.extensions["stack_ods"]
    root = Path(spec["output"])
    if not hasattr(obj, "_dagger_stream"):
        obj._stack_ods_requests = load(Path(spec["manifest"]))["requests"]
        obj._stack_ods_cursor = 0
        obj._replay_no_auto_reset = True
        obj._dagger_stream = dict(
            cursor=0,
            pending=[],
            student=None,
            version=None,
            autonomous=False,
            switched=None,
            checked=None,
        )
    stream = obj._dagger_stream
    width = len(buffer)
    pending = stream["pending"]
    while len(pending) < width:
        if should_stop():
            return None
        start = stream["cursor"]
        rows = obj._stack_ods_requests[start : start + width]
        if len(rows) != width:
            raise ValueError("Training requests exhausted before the next publication")
        index = start // width
        snapshot = root / "collection_policy.json"
        if index and spec["mode"] != "nominal" and snapshot.exists():
            meta = load(snapshot)
            if stream["version"] != meta["checkpoint_sha256"]:
                with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
                    stream["student"] = Policy({**spec, **meta})
                stream["version"] = meta["checkpoint_sha256"]
            if spec["mode"] == "autonomous":
                stream["autonomous"] = True
            elif (
                meta["step"]
                and not stream["autonomous"]
                and stream["checked"] != stream["version"]
            ):
                check = load(Path(spec["calibration"]))["requests"]
                old_buffer, old_record = obj.rollout_buffer, obj._record_raw_actions
                try:
                    obj.rollout_buffer = None
                    obj._record_raw_actions = False
                    count = qualify(env, check, spec, stream["student"], should_stop)
                finally:
                    obj.rollout_buffer = old_buffer
                    obj._record_raw_actions = old_record
                stream["checked"] = stream["version"]
                stream["autonomous"] = count >= 15
                save(
                    root / f"gate_{meta['step']}.json",
                    dict(qualified=count, scenes=len(check), policy=stream["version"]),
                )
        if stream["autonomous"] and stream["switched"] is None:
            stream["switched"] = index
        phase = (index - stream["switched"]) % 4 if stream["autonomous"] else None
        correction = stream["student"] is not None and (
            phase in (0, 2) if stream["autonomous"] else index % 4 == 1
        )
        kind = (
            ("grasp" if phase == 0 else "hover") if stream["autonomous"] else "prefix"
        )
        if correction:
            old_buffer, old_record = obj.rollout_buffer, obj._record_raw_actions
            try:
                obj.rollout_buffer = None
                obj._record_raw_actions = False
                outcomes, clips = collect(
                    env, rows, spec, stream["student"], kind, should_stop
                )
            finally:
                obj.rollout_buffer = old_buffer
                obj._record_raw_actions = old_record
            for row, ok, clip in zip(rows, outcomes, clips, strict=True):
                if not clip:
                    continue
                ticks, *columns = zip(*clip)
                if ticks != tuple(range(ticks[0], ticks[-1] + 1)):
                    raise ValueError("Discontinuous expert segment")
                data = {
                    k: torch.stack(v)
                    for k, v in zip((*RGB, STATE, "actions"), columns, strict=True)
                }
                pending.append(
                    (
                        row["request_id"],
                        kind,
                        stream["version"],
                        ok,
                        ticks[0],
                        ticks[-1] + 1,
                        data,
                    )
                )
        else:
            obj.set_rollout_buffer(buffer)
            obj._stack_ods_cursor = start
            result = run_expert(
                env, episode_index=index, attempt_id=0, should_stop=should_stop
            )
            for i, (row, ok) in enumerate(zip(rows, result.success, strict=True)):
                if ok:
                    length = result.lengths[i]
                    if not buffer["valid"][i, :length].all():
                        raise ValueError("Missing nominal frame")
                    data = {
                        k: buffer[k][i, :length].clone()
                        for k in (*RGB, STATE, "actions")
                    }
                    pending.append(
                        (row["request_id"], "nominal", None, True, 0, length, data)
                    )
        stream["cursor"] += width
    accepted = pending[:width]
    del pending[:width]
    buffer.zero_()
    buffer["continuity_id"].fill_(-1)
    ledger = []
    for i, (key, kind, version, success, begin, end, data) in enumerate(accepted):
        for k, v in data.items():
            buffer[k][i, begin:end].copy_(v)
        buffer["valid"][i, begin:end] = True
        buffer["continuity_id"][i, begin:end] = i
        ledger.append(
            dict(
                request_id=key,
                source=kind,
                policy=version,
                success=success,
                begin=begin,
                end=end,
            )
        )
    save(root / f"group_{generation}.json", ledger)
    return LabelledGroup(
        tuple(x["end"] for x in ledger),
        tuple(bool(x["success"]) for x in ledger),
        INSTRUCTION,
    )
