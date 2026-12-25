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

"""Single native Codex App Server session with local login, Fast mode, and sim_python."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
import json
import os
from pathlib import Path
import platform
import selectors
import shutil
import subprocess
import time

from ._isolate import child, sandbox

__all__: list[str] = []

DEFAULT_MODEL = "gpt-6.3-astra"
DEFAULT_EFFORT = "medium"
DEFAULT_SERVICE_TIER = "priority"  # Codex "Fast" speed tier
SKILL = "debug-task-program"
VALID_EFFORTS = frozenset({"none", "low", "medium", "high", "xhigh", "max"})
VALID_SERVICE_TIERS = frozenset({"default", "priority", "ultrafast"})

# Only read-only system/source/frozen mounts; agent writes only /job/editable, /job/scratch, /tmp.
_PROFILE = (
    'permissions.lab.filesystem={":minimal"="read", "/usr"="read", "/etc"="read", '
    '"/tools"="read", "/private/tmp/arg0-linux"="read", "/src"="read", "/runs"="read", '
    '"/tmp"="write", ":workspace_roots"={"."="write", ".agents"="read", '
    '"frozen"="read", "task.yaml"="read"}}'
)
_TOOL = {
    "type": "function",
    "name": "sim_python",
    "description": (
        "Run Python offline with GPU, simulator, assets, and the current workspace /job. "
        "Pass ['--diagnose'] (or ['--diagnose', '--seed', '<allowed_dev_seed>']) FIRST to run a "
        "built-in read-only physical diagnosis returning first failure layer, grasp cache/cone "
        "coverage, per-segment IK/joint jumps, inter-segment object displacements/disturbances, "
        "and final acceptance rule margins without writing a custom probe; "
        "pass ['--resume-from-segment', 'auto'] (or '<seg_idx>' with optional '--seed', '<seed>') "
        "for fast inner-loop diagnosis resuming directly from the cached passing prefix checkpoint "
        "(diagnostic only; never counts as qualification); "
        "pass [] to run the exact stock Task Program CLI on the primary dev seed; "
        "pass ['--verify-dev-seeds'] to verify the exact stock CLI across ALL declared "
        "development verification seeds before concluding; pass ['--stock-seed', '<seed>'] "
        "to run stock CLI on one specific allowed development seed; or pass custom Python "
        "arguments such as ['scratch/probe.py']. Read full logs from the returned /runs/... path."
    ),
    "inputSchema": {
        "type": "object",
        "properties": {
            "args": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["args"],
        "additionalProperties": False,
    },
}

# Advisory API-equivalent rates (micro-USD per token: input, output, cache_write)
# used solely for post-hoc telemetry; never treated as ChatGPT billing.
_TELEMETRY_RATES: dict[str, tuple[float, float, float]] = {
    "gpt-6.1-terra": (1.0, 5.0, 2.0),
    "gpt-6.1-sol": (2.5, 10.0, 5.0),
    "gpt-6.2-sol": (2.5, 10.0, 5.0),
    "gpt-6.3-astra": (5.0, 25.0, 10.0),
}


def find_codex_binary(explicit: Path | None = None) -> Path:
    """Locate the standalone native Codex binary suitable for bubblewrap mounting."""
    if explicit is not None:
        resolved = explicit.expanduser().resolve(strict=True)
        return resolved
    which = shutil.which("codex")
    if not which:
        raise FileNotFoundError("Could not find 'codex' on PATH; pass --codex-bin")
    entry = Path(which).resolve(strict=True)
    # If PATH points at the npm wrapper (codex.js), resolve the native vendor binary.
    if entry.suffix == ".js":
        pkg_root = entry.parent.parent
        arch = platform.machine().lower()
        if arch in {"x86_64", "amd64"}:
            plat_pkg, triple = "codex-linux-x64", "x86_64-unknown-linux-musl"
        elif arch in {"aarch64", "arm64"}:
            plat_pkg, triple = "codex-linux-arm64", "aarch64-unknown-linux-musl"
        else:
            raise RuntimeError(f"Unsupported architecture for native Codex: {arch}")
        candidates = (
            pkg_root
            / "node_modules"
            / "@openai"
            / plat_pkg
            / "vendor"
            / triple
            / "bin"
            / "codex",
            pkg_root.parent / plat_pkg / "vendor" / triple / "bin" / "codex",
        )
        for candidate in candidates:
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return candidate.resolve()
        raise FileNotFoundError(
            f"Found npm codex wrapper at {entry}, but native binary not found in {candidates}"
        )
    return entry


def normalize_service_tier(service_tier: str | None) -> str | None:
    """Normalize friendly tier aliases ('fast' -> 'priority') and validate."""
    if service_tier is None:
        return None
    normalized = service_tier.strip().lower()
    if normalized == "fast":
        normalized = "priority"
    if normalized not in VALID_SERVICE_TIERS:
        raise ValueError(
            f"Unsupported service_tier {service_tier!r}; expected one of "
            f"{sorted(VALID_SERVICE_TIERS | {'fast'})}"
        )
    return normalized


def estimate_micro_usd(usage: dict, *, model: str) -> int | None:
    """Return advisory API-equivalent micro-USD telemetry, or None if unknown."""
    rates = _TELEMETRY_RATES.get(model)
    if rates is None:
        return None
    values = [
        usage.get(name, 0)
        for name in ("inputTokens", "outputTokens", "cacheWriteInputTokens")
    ]
    if any(type(x) is not int or x < 0 for x in values) or not values[0]:
        return None
    r_in, r_out, r_cw = rates
    return int(round(r_in * values[0] + r_out * values[1] + r_cw * values[2]))


def _client(
    work: Path,
    source: Path,
    logs: Path,
    binary: Path,
    auth: Path,
    *,
    masked_paths: Sequence[str] = (),
) -> list[str]:
    """Build the bwrap argv for the Codex client process.

    Only the outer Codex client sees read-only ``/private/auth.json``. Its child
    command sandbox enforces ``permissions.lab`` with no network and no access
    to ``/private/auth.json``.
    """
    return sandbox(
        work,
        gpu=False,
        ro_binds=(
            (binary.parent, "/tools"),
            (source, "/src"),
            (logs, "/runs"),
        ),
        masked_paths=masked_paths,
    ) + [
        "--dir",
        "/private",
        "--ro-bind",
        str(auth),
        "/private/auth.json",
        "--setenv",
        "CODEX_HOME",
        "/private",
        "--",
        f"/tools/{binary.name}",
    ]


def _settings(*, model_context_window: int | None = None) -> list[str]:
    disabled_features = (
        "apps",
        "plugins",
        "multi_agent",
        "computer_use",
        "in_app_browser",
        "memories",
        "shell_snapshot",
    )
    args = [
        "-c",
        _PROFILE,
        "-c",
        "permissions.lab.network.enabled=false",
        "-c",
        'default_permissions="lab"',
        "-c",
        'web_search="disabled"',
        "-c",
        'approval_policy="never"',
    ]
    if model_context_window is not None:
        args += ["-c", f"model_context_window={int(model_context_window)}"]
    for flag in disabled_features:
        args += ["--disable", flag]
    return args


def _events(proc: subprocess.Popen, tick: Callable[[], None]) -> Iterator[dict]:
    pending = b""
    assert proc.stdout is not None
    with selectors.DefaultSelector() as poll:
        poll.register(proc.stdout, selectors.EVENT_READ)
        while True:
            tick()
            if not poll.select(0.1):
                continue
            chunk = os.read(proc.stdout.fileno(), 65536)
            if not chunk:
                raise RuntimeError("Native Codex exited without turn completion")
            *lines, pending = (pending + chunk).split(b"\n")
            for line in lines:
                if line:
                    yield json.loads(line)


def run_native(
    work: Path,
    source: Path,
    output: Path,
    binary: Path,
    auth: Path,
    prompt: str,
    simulate: Callable[[list[str]], str],
    tick: Callable[[], None],
    stats: dict,
    *,
    model: str = DEFAULT_MODEL,
    effort: str = DEFAULT_EFFORT,
    service_tier: str | None = DEFAULT_SERVICE_TIER,
    stop_usd: float | None = None,
    max_sim_calls: int | None = None,
    deadline: float | None = None,
    masked_paths: Sequence[str] = (),
    model_context_window: int | None = None,
    skill_name: str = SKILL,
) -> None:
    """Run one isolated native Codex debugging turn using local Codex login.

    When ``stop_usd`` is ``None`` (the default), no artificial spend cap is
    applied; token usage is still fully recorded in ``events.jsonl`` and
    ``stats``. Pass ``service_tier="priority"`` (or ``"fast"``) for Fast mode.
    """
    if effort not in VALID_EFFORTS:
        raise ValueError(
            f"Unsupported effort {effort!r}; must be one of {sorted(VALID_EFFORTS)}"
        )
    tier = normalize_service_tier(service_tier)
    if stop_usd is not None and stop_usd <= 0:
        raise ValueError("stop_usd must be positive when provided")
    if max_sim_calls is not None and max_sim_calls < 1:
        raise ValueError("max_sim_calls must be >= 1 when provided")

    logs = output / "runs"
    logs.mkdir(parents=True, exist_ok=True)
    base = _client(work, source, logs, binary, auth, masked_paths=masked_paths)
    settings = _settings(model_context_window=model_context_window)

    # Verify sandbox isolation before starting the model session.
    probe = (
        "import os; "
        "assert not os.access('/private/auth.json', os.R_OK); "
        "assert not os.path.exists('/data'); "
        "assert os.access('/job', os.W_OK); "
        "assert os.access('/src', os.R_OK) and not os.access('/src', os.W_OK)"
    )
    with child(
        base
        + ["sandbox", "-P", "lab", *settings, "--", "/usr/bin/python3", "-c", probe],
        output / "sandbox.log",
    ) as test:
        if test.wait(15):
            raise RuntimeError("Codex sandbox permission self-check failed")

    sim_calls = 0
    stats.setdefault("model", model)
    stats.setdefault("effort", effort)
    stats.setdefault("requested_service_tier", tier)
    stats.setdefault("sim_calls", 0)
    stats.setdefault("commands", 0)
    stats.setdefault("file_edits", 0)

    with (
        child(
            base + ["app-server", "--stdio", *settings],
            output / "client.log",
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        ) as proc,
        (output / "events.jsonl").open("x", encoding="utf-8") as events,
    ):
        assert proc.stdin is not None

        def send(message: dict) -> None:
            proc.stdin.write(json.dumps(message).encode() + b"\n")
            proc.stdin.flush()

        def record(kind: str, **payload: object) -> None:
            events.write(
                json.dumps(
                    {"time": time.time(), "event": kind, **payload},
                    ensure_ascii=False,
                )
                + "\n"
            )
            events.flush()

        send(
            {
                "id": 1,
                "method": "initialize",
                "params": {
                    "clientInfo": {"name": "tp-agent-lab", "version": "2"},
                    "capabilities": {"experimentalApi": True},
                },
            }
        )
        for packet in _events(proc, tick):
            method = packet.get("method")
            params = packet.get("params", {})
            if "id" in packet and method:
                if method != "item/tool/call" or params.get("tool") != "sim_python":
                    raise RuntimeError(f"Unexpected server request {method}")
                raw_args = (params.get("arguments") or {}).get("args")
                if not isinstance(raw_args, list) or not all(
                    isinstance(a, str) and "\0" not in a for a in raw_args
                ):
                    send(
                        {
                            "id": packet["id"],
                            "result": {
                                "success": False,
                                "contentItems": [
                                    {
                                        "type": "inputText",
                                        "text": "Invalid sim_python args: expected list of strings.",
                                    }
                                ],
                            },
                        }
                    )
                    continue
                if max_sim_calls is not None and sim_calls >= max_sim_calls:
                    send(
                        {
                            "id": packet["id"],
                            "result": {
                                "success": False,
                                "contentItems": [
                                    {
                                        "type": "inputText",
                                        "text": (
                                            f"sim_python call budget exhausted ({max_sim_calls} calls). "
                                            "Conclude with your final summary and best candidate."
                                        ),
                                    }
                                ],
                            },
                        }
                    )
                    continue
                try:
                    result = simulate(raw_args)
                    sim_calls += 1
                    stats["sim_calls"] = sim_calls
                    tool_ok = True
                except ValueError as err:
                    stats["rejected_calls"] = stats.get("rejected_calls", 0) + 1
                    result = f"Rejected before simulation (no call charged): {err}"
                    tool_ok = False
                budget = {
                    "remaining_calls": (
                        None if max_sim_calls is None else max_sim_calls - sim_calls
                    ),
                    "remaining_seconds": (
                        None
                        if deadline is None
                        else max(0, int(deadline - time.monotonic()))
                    ),
                    "total_tokens": stats.get("usage", {}).get("totalTokens"),
                    "sim_seconds": stats.get("sim_wall_s", 0),
                    "api_equivalent_micro_usd": stats.get("api_equivalent_micro_usd"),
                    "best_stock_run": stats.get("best_stock_run"),
                    "best_dev_gate_run": stats.get("best_dev_gate_run"),
                    "dev_gate_passed": bool(
                        (stats.get("best_dev_gate_score") or (False,))[0]
                    ),
                }
                receipt = result.splitlines()[0] if result else ""
                record(
                    "sim_python" if tool_ok else "rejected",
                    index=sim_calls if tool_ok else None,
                    args=raw_args,
                    ok=tool_ok,
                    receipt=receipt,
                    budget=budget,
                )
                result += "\nHost budget: " + json.dumps(budget)
                send(
                    {
                        "id": packet["id"],
                        "result": {
                            "success": tool_ok,
                            "contentItems": [{"type": "inputText", "text": result}],
                        },
                    }
                )
            elif "error" in packet:
                raise RuntimeError(str(packet["error"])[:500])
            elif packet.get("id") == 1:
                send({"method": "initialized", "params": {}})
                thread_params: dict[str, object] = {
                    "model": model,
                    "cwd": "/job",
                    "permissions": "lab",
                    "ephemeral": True,
                    "approvalPolicy": "never",
                    "approvalsReviewer": "user",
                    "dynamicTools": [_TOOL],
                }
                if tier is not None:
                    thread_params["serviceTier"] = tier
                send({"id": 2, "method": "thread/start", "params": thread_params})
            elif packet.get("id") == 2:
                thread = packet["result"]
                profile = thread.get("activePermissionProfile") or {}
                if (
                    profile.get("id") != "lab"
                    or thread.get("model") != model
                    or thread.get("approvalPolicy") != "never"
                ):
                    raise RuntimeError(f"Unexpected native session profile {profile}")
                active_tier = thread.get("serviceTier")
                stats["active_service_tier"] = active_tier
                record(
                    "session",
                    profile=profile,
                    model=model,
                    effort=effort,
                    service_tier=active_tier,
                )
                turn_input: list[dict[str, object]] = [{"type": "text", "text": prompt}]
                skill_file = work / ".agents" / "skills" / skill_name / "SKILL.md"
                if skill_file.is_file():
                    turn_input.append(
                        {
                            "type": "skill",
                            "name": skill_name,
                            "path": f"/job/.agents/skills/{skill_name}/SKILL.md",
                        }
                    )
                turn_params: dict[str, object] = {
                    "threadId": thread["thread"]["id"],
                    "effort": effort,
                    "input": turn_input,
                }
                if tier is not None:
                    turn_params["serviceTier"] = tier
                send({"id": 3, "method": "turn/start", "params": turn_params})
            elif method == "thread/tokenUsage/updated":
                usage = params["tokenUsage"]["total"]
                cost = estimate_micro_usd(usage, model=model)
                record("usage", total=usage, api_equivalent_micro_usd=cost)
                stats["usage"] = usage
                stats["api_equivalent_micro_usd"] = cost
                if stop_usd is not None and cost is not None and cost >= stop_usd * 1e6:
                    raise RuntimeError(
                        f"Per-job advisory spend threshold reached ({cost / 1e6:.4f} >= {stop_usd:.4f} USD)"
                    )
            elif method == "item/completed":
                item = params["item"]
                item_type = item.get("type")
                if item_type == "commandExecution":
                    stats["commands"] = stats.get("commands", 0) + 1
                    record(
                        "command", command=item.get("command"), rc=item.get("exitCode")
                    )
                elif item_type == "fileChange":
                    stats["file_edits"] = stats.get("file_edits", 0) + 1
                    record(
                        "edit", files=[c.get("path") for c in item.get("changes", [])]
                    )
                elif item_type == "agentMessage":
                    stats["last_message"] = item.get("text", "")
                    record("message", text=item.get("text"))
            elif method == "turn/completed":
                turn = params["turn"]
                if turn.get("status") != "completed" or not stats.get("usage"):
                    raise RuntimeError(f"Unsettled Codex turn: {turn.get('error')}")
                stats["completed"] = True
                return
