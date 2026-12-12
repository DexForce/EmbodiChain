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

"""Bind frozen training scenes to the shared collector's native reset lifecycle."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
import copy
from functools import wraps
import time
from typing import Any

from embodichain.learning.il.collector import DaggerCollector
from embodichain.learning.il.types import CollectionRequest, ExpertPolicy, PolicyAdapter

__all__ = ["SceneRequestCollector"]


class SceneRequestCollector(DaggerCollector):
    """Select fixed scenes while reusing standard labelling and actual control.

    Args:
        task: StackCube ``stack`` or PushCube ``push``.
        environment: The TaskProgramExpert control environment passed to the
            ordinary DaggerCollector, preserving reset/discard and action receipts.
        native_env: That wrapper's underlying native one-environment deployment.
        request_rows: Frozen, ordered training-manifest rows, owned on construction.
        bootstrap_episodes: Prefix reserved for the shared expert bootstrap corpus.
        on_scene_reset: Optional observer of owned reset audit records.
        **kwargs: Ordinary DaggerCollector options, including auto_reset=False.

    Round zero consumes the bootstrap prefix. Subsequent rounds select
    ``bootstrap_episodes + (round_index - 1) * request.episodes``. Consequently
    one-episode A/B/E requests and larger C/D rounds traverse the same order.
    The seed used for control-source mixing stays owned by CollectionRequest;
    native scene reset seeds come exclusively from the selected manifest rows.

    The native reset binding is restored on completion, failure or generator
    close. The shared collector's final extra reset reuses the final selected
    scene and is explicitly audited as an unlabelled tail reset. It never
    consumes a scene from the next collection request.
    """

    def __init__(
        self,
        task: str,
        environment: Any,
        native_env: Any,
        request_rows: list[dict[str, Any]],
        bootstrap_episodes: int,
        *,
        on_scene_reset: Callable[[Mapping[str, Any]], None] | None = None,
        **kwargs: Any,
    ) -> None:
        if task not in ("stack", "push"):
            raise ValueError("Expected the frozen StackCube or PushCube task")
        if (
            getattr(environment, "num_envs", None) != 1
            or getattr(native_env, "num_envs", None) != 1
        ):
            raise ValueError("Frozen scene collection requires one native environment")
        if getattr(environment, "unwrapped", environment) is not getattr(
            native_env, "unwrapped", native_env
        ):
            raise ValueError("Control wrapper and native scene environment differ")
        if kwargs.get("auto_reset", True) is not False:
            raise ValueError("Frozen scene collection requires auto_reset=False")
        if type(bootstrap_episodes) is not int or not 1 <= bootstrap_episodes <= len(
            request_rows
        ):
            raise ValueError("The training manifest must contain the bootstrap prefix")
        ids = []
        for row in request_rows:
            if (
                not isinstance(row, Mapping)
                or not isinstance(row.get("request_id"), str)
                or not row["request_id"]
                or type(row.get("seed")) is not int
                or row["seed"] < 0
                or (task == "stack" and "objects" not in row)
            ):
                raise ValueError(
                    "Frozen training rows require scene identity, seed and task geometry"
                )
            ids.append(row["request_id"])
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate scene identities in the training manifest")
        super().__init__(environment, **kwargs)
        self.task, self.native_env = task, native_env
        self.bootstrap_episodes = bootstrap_episodes
        self._rows = copy.deepcopy(request_rows)
        self.on_scene_reset = on_scene_reset
        self.scene_audit: list[dict[str, Any]] = []
        self.last_collection_audit: dict[str, Any] | None = None
        self._collecting = False

    def collect(
        self, policy: PolicyAdapter, expert: ExpertPolicy, request: CollectionRequest
    ) -> Iterator[Mapping[str, Any]]:
        """Run the public collector with an episode-scoped frozen reset binding.

        Args:
            policy: Standard frozen collecting student adapter.
            expert: Standard TaskProgramExpert, unchanged by scene selection.
            request: Collection identity, episode quota and control-source RNG.

        Yields:
            The ordinary collector's owned labelled records without modification.
        """
        request.validate()
        if self._collecting:
            raise RuntimeError("The scene collector already has an active request")
        if request.stage_probabilities:
            raise ValueError(
                "Frozen scene ordering does not support stage-directed acquisition"
            )
        if request.round_index == 0:
            if request.episodes != self.bootstrap_episodes:
                raise ValueError(
                    "Round zero must collect the complete bootstrap prefix"
                )
            start = 0
        else:
            start = (
                self.bootstrap_episodes + (request.round_index - 1) * request.episodes
            )
        stop = start + request.episodes
        if stop > len(self._rows):
            raise RuntimeError("The frozen training scene manifest is exhausted")
        rows = self._rows[start:stop]
        native = self.native_env
        original_reset = native.reset
        if getattr(original_reset, "_frozen_scene_reset", False):
            raise RuntimeError(
                "The native environment already has an active scene binding"
            )
        instance_override = "reset" in vars(native)
        previous_override = vars(native).get("reset")
        cursor = 0
        audit = dict(
            round_index=request.round_index,
            policy_version=request.policy_version,
            start_index=start,
            episodes=request.episodes,
            complete=False,
            resets=[],
        )
        self.last_collection_audit = audit

        @wraps(original_reset)
        def frozen_reset(
            *, seed: int | None = None, options: dict | None = None
        ) -> Any:
            nonlocal cursor
            if cursor > len(rows):
                raise RuntimeError(
                    "Unexpected extra native reset after the unlabelled tail"
                )
            tail = cursor == len(rows)
            row_index = min(cursor, len(rows) - 1)
            row = rows[row_index]
            event = dict(
                round_index=request.round_index,
                policy_version=request.policy_version,
                manifest_index=start + row_index,
                request_id=row["request_id"],
                seed=row["seed"],
                caller_seed=seed,
                tail_unlabelled=tail,
                completed=False,
                monotonic_ns=time.monotonic_ns(),
            )
            audit["resets"].append(event)
            self.scene_audit.append(event)
            cursor += 1
            try:
                if self.task == "stack":
                    native.event_manager.get_functor_cfg("requests").func.set_requests(
                        [copy.deepcopy(row)]
                    )
                result = original_reset(seed=row["seed"], options=options)
            except BaseException as error:
                event["error"] = f"{type(error).__name__}: {error}"
                raise
            event["completed"] = True
            if self.on_scene_reset is not None:
                self.on_scene_reset(copy.deepcopy(event))
            return result

        frozen_reset._frozen_scene_reset = True
        self._collecting = True
        native.reset = frozen_reset
        try:
            yield from super().collect(policy, expert, request)
            if cursor not in (len(rows), len(rows) + 1):
                raise RuntimeError(
                    "The collector did not visit its complete frozen scene quota"
                )
            audit["complete"] = True
        except GeneratorExit:
            # ODS closes immediately after receiving the final terminal record;
            # the ordinary collector has already performed its unlabelled reset.
            if cursor == len(rows) + 1:
                audit["complete"] = True
                audit["closed_after_final_record"] = True
            else:
                audit["cancelled"] = True
            raise
        except BaseException as error:
            audit["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            if instance_override:
                native.reset = previous_override
            else:
                del native.reset
            self._collecting = False
