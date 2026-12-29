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

# Advisory API-equivalent rates (micro-USD per token: input, output, cache_write, cache_read)
# used solely for post-hoc telemetry; never treated as ChatGPT billing.
# Cached input reads are modeled at 10% of the uncached input rate as an advisory estimate.
_TELEMETRY_RATES: dict[str, tuple[float, float, float, float]] = {
    "gpt-6.1-terra": (1.0, 5.0, 2.0, 0.1),
    "gpt-6.1-sol": (2.5, 10.0, 5.0, 0.25),
    "gpt-6.2-sol": (2.5, 10.0, 5.0, 0.25),
    "gpt-6.3-astra": (5.0, 25.0, 10.0, 0.5),
}

STAGE_FAST_FIX = "fast_fix"
STAGE_DEEP_DIAGNOSIS = "deep_diagnosis"
STAGE_HARD_ESCALATION = "hard_escalation"
STAGE_FAST_FIX_CALLS = 6
STAGE_FAST_FIX_TOKENS = 500_000
STAGE_DEEP_DIAG_CALLS = 12
STAGE_DEEP_DIAG_TOKENS = 1_500_000

_STAGE_CHECKPOINTS: dict[str, str] = {
    STAGE_DEEP_DIAGNOSIS: (
        "Host stage checkpoint (entering deep_diagnosis): pause single-parameter sweeping. "
        "Review measured physical errors, confirm the owning primitive's exact frame/monitor "
        "code under /src, drop rejected hypotheses, and either batch 4-8 contrasting candidates "
        "in one /job/scratch/probe.py call or use --resume-from-segment <k> for late/final-acceptance "
        "failures instead of repeating full-episode single-parameter --diagnose loops."
    ),
    STAGE_HARD_ESCALATION: (
        "Host stage checkpoint (entering hard_escalation): high call/context budget reached. "
        "Do not repeat failing single-parameter tweaks; test one decisive root-cause hypothesis "
        "backed by geometry/trace/margin evidence or verify and conclude with your best compliant candidate."
    ),
}


def find_codex_binary(explicit: Path | None = None) -> Path:
    """Locate the standalone native Codex binary suitable for bubblewrap mounting.

    Args:
        explicit: Optional path to an already resolved native executable.

    Returns:
        Resolved path to the executable to mount.
    """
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
    """Normalize friendly tier aliases ('fast' -> 'priority') and validate.

    Args:
        service_tier: Requested service tier or supported alias.

    Returns:
        Canonical tier name, or None to leave selection to the client.
    """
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


def classify_debug_stage(sim_calls: int, total_tokens: int | None) -> str:
    """Classify current session spend into staged debugging budget phases.

    Args:
        sim_calls: Number of simulator calls already used.
        total_tokens: Cumulative token count, when available.

    Returns:
        Budget stage for the next debugging action.
    """
    toks = int(total_tokens or 0)
    if sim_calls <= STAGE_FAST_FIX_CALLS and toks <= STAGE_FAST_FIX_TOKENS:
        return STAGE_FAST_FIX
    if sim_calls <= STAGE_DEEP_DIAG_CALLS and toks <= STAGE_DEEP_DIAG_TOKENS:
        return STAGE_DEEP_DIAGNOSIS
    return STAGE_HARD_ESCALATION


def estimate_micro_usd(
    usage: dict,
    *,
    model: str,
    discount_cached_input: bool = True,
) -> int | None:
    """Return advisory API-equivalent micro-USD telemetry, or None if unknown.

    When ``discount_cached_input`` is True (default), ``cachedInputTokens`` is
    split out of ``inputTokens`` and priced at the model's ``cache_read`` rate
    rather than the full uncached input rate.

    Args:
        usage: Cumulative token counters from the Codex client.
        model: Codex model identifier.
        discount_cached_input: Price cached reads separately from uncached input.

    Returns:
        Estimated cost in millionths of a dollar, or None if unavailable.
    """
    rates = _TELEMETRY_RATES.get(model)
    if rates is None:
        return None
    values = [
        usage.get(name, 0)
        for name in (
            "inputTokens",
            "outputTokens",
            "cacheWriteInputTokens",
            "cachedInputTokens",
        )
    ]
    if any(type(x) is not int or x < 0 for x in values) or not values[0]:
        return None
    total_in, out_tok, cw_tok, cached_raw = values
    r_in, r_out, r_cw, r_cr = rates
    cached_in = min(cached_raw, total_in) if discount_cached_input else 0
    uncached_in = total_in - cached_in
    return int(
        round(r_in * uncached_in + r_cr * cached_in + r_out * out_tok + r_cw * cw_tok)
    )


def summarize_token_usage(usage: dict, *, model: str) -> dict[str, object]:
    """Return a transparent breakdown of cached, uncached, and output token usage.

    Args:
        usage: Cumulative token counters from the Codex client.
        model: Codex model identifier.

    Returns:
        Token counts, cache share and advisory cost estimates.
    """
    total_in = usage.get("inputTokens", 0)
    cached_raw = usage.get("cachedInputTokens", 0)
    out_tok = usage.get("outputTokens", 0)
    reasoning_tok = usage.get("reasoningOutputTokens", 0)
    total_tok = usage.get("totalTokens")
    if type(total_in) is not int or total_in < 0:
        total_in = 0
    if type(cached_raw) is not int or cached_raw < 0:
        cached_raw = 0
    if type(out_tok) is not int or out_tok < 0:
        out_tok = 0
    if type(reasoning_tok) is not int or reasoning_tok < 0:
        reasoning_tok = 0
    cached_in = min(cached_raw, total_in)
    uncached_in = total_in - cached_in
    if type(total_tok) is not int or total_tok < 0:
        total_tok = total_in + out_tok
    hit_rate = round(cached_in / total_in, 4) if total_in > 0 else 0.0
    discounted = estimate_micro_usd(usage, model=model, discount_cached_input=True)
    undiscounted = estimate_micro_usd(usage, model=model, discount_cached_input=False)
    return {
        "total_tokens": total_tok,
        "input_tokens": total_in,
        "cached_input_tokens": cached_in,
        "uncached_input_tokens": uncached_in,
        "output_tokens": out_tok,
        "reasoning_output_tokens": reasoning_tok,
        "cache_hit_rate": hit_rate,
        "api_equivalent_micro_usd": discounted,
        "api_equivalent_undiscounted_micro_usd": undiscounted,
        "cost_basis": (
            "advisory_cached_read_10pct" if model in _TELEMETRY_RATES else None
        ),
    }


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


def _settings(
    *, model_context_window: int | None = None, has_assets: bool = False
) -> list[str]:
    disabled_features = (
        "apps",
        "plugins",
        "multi_agent",
        "computer_use",
        "in_app_browser",
        "memories",
        "shell_snapshot",
    )
    profile = (
        _PROFILE.replace(
            '"task.yaml"="read"}}', '"task.yaml"="read", "assets"="read"}}'
        )
        if has_assets
        else _PROFILE
    )
    args = [
        "-c",
        profile,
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
    stop_tokens: int | None = None,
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

    Args:
        work: Staged job directory.
        source: Read-only SDK checkout.
        output: Host directory for logs and receipts.
        binary: Native Codex executable.
        auth: Local credential file for the model client only.
        prompt: Initial task and constraints for the model.
        simulate: Handler for the isolated simulator tool.
        tick: Budget and resource guard called during the turn.
        stats: Mutable execution counters and resource telemetry.
        model: Codex model identifier.
        effort: Requested model reasoning effort.
        service_tier: Requested service tier or supported alias.
        stop_usd: Optional limit on estimated API-equivalent spend.
        stop_tokens: Optional cumulative token ceiling.
        max_sim_calls: Maximum admitted simulation calls.
        deadline: Absolute monotonic deadline in seconds, if set.
        masked_paths: Sandbox source paths hidden from the model.
        model_context_window: Optional context window override in tokens.
        skill_name: Name of the skill staged for this turn.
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
    settings = _settings(
        model_context_window=model_context_window,
        has_assets=(work / "assets").is_dir(),
    )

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

        last_stage = STAGE_FAST_FIX
        stats["debug_stage"] = last_stage
        stats["stage_transitions"] = []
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
                usage_now = stats.get("usage") or {}
                tok_summary = stats.get("token_summary") or {}
                total_tok_now = tok_summary.get(
                    "total_tokens", usage_now.get("totalTokens")
                )
                stage = classify_debug_stage(sim_calls, total_tok_now)
                stats["debug_stage"] = stage
                checkpoint_note = ""
                if stage != last_stage:
                    stats.setdefault("stage_transitions", []).append(
                        {
                            "from": last_stage,
                            "to": stage,
                            "sim_calls": sim_calls,
                            "total_tokens": total_tok_now,
                        }
                    )
                    last_stage = stage
                    checkpoint_note = _STAGE_CHECKPOINTS.get(stage, "")

                budget = {
                    "stage": stage,
                    "sim_calls": sim_calls,
                    "remaining_calls": (
                        None if max_sim_calls is None else max_sim_calls - sim_calls
                    ),
                    "remaining_seconds": (
                        None
                        if deadline is None
                        else max(0, int(deadline - time.monotonic()))
                    ),
                    "total_tokens": total_tok_now,
                    "uncached_input_tokens": tok_summary.get("uncached_input_tokens"),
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
                if checkpoint_note:
                    result += "\n" + checkpoint_note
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
                token_summary = summarize_token_usage(usage, model=model)
                cost = token_summary["api_equivalent_micro_usd"]
                record(
                    "usage",
                    total=usage,
                    api_equivalent_micro_usd=cost,
                    api_equivalent_undiscounted_micro_usd=token_summary[
                        "api_equivalent_undiscounted_micro_usd"
                    ],
                    uncached_input_tokens=token_summary["uncached_input_tokens"],
                    cache_hit_rate=token_summary["cache_hit_rate"],
                )
                stats["usage"] = usage
                stats["token_summary"] = token_summary
                stats["api_equivalent_micro_usd"] = cost
                stats["api_equivalent_undiscounted_micro_usd"] = token_summary[
                    "api_equivalent_undiscounted_micro_usd"
                ]
                if stop_usd is not None and cost is not None and cost >= stop_usd * 1e6:
                    raise RuntimeError(
                        f"Per-job advisory spend threshold reached ({cost / 1e6:.4f} >= {stop_usd:.4f} USD)"
                    )
                total_tok = token_summary["total_tokens"]
                if (
                    stop_tokens is not None
                    and isinstance(total_tok, int)
                    and total_tok >= stop_tokens
                ):
                    raise RuntimeError(
                        f"Per-job cumulative token ceiling reached ({total_tok} >= {stop_tokens} tokens)"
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
