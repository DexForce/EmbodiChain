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

"""Unified Playground execution engine for EmbodiChain robot-policy bundles."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from embodichain.policy_registry import (
    PolicySpec,
    get_policy_spec,
    load_policy_manifest,
)

from .composition import ComposedRobotPolicy, compose_robot_policy
from .config import compose_from_yaml
from .provider import PlaygroundRunOptions

if TYPE_CHECKING:
    from embodichain.learning.rl.policy_evaluation.profile import MotionProfile

    from .controller import PolicyStepResult, RobotPolicyController

__all__ = [
    "MotionPolicyPlaygroundSession",
    "NativeGymPlaygroundSession",
    "PlaygroundResult",
    "PlaygroundSession",
    "SimulationPlaygroundSession",
    "run_playground",
]


@dataclass(frozen=True)
class PlaygroundResult:
    """Normalized execution summary returned by any Playground session."""

    policy_id: str
    robot_id: str
    variant: str | None
    mode: str
    reason: str
    physics_backend: str
    simulation_time: float | None = 0.0
    simulation_steps: int | None = 0
    control_steps: int | None = 0
    episodes: tuple[Mapping[str, Any], ...] = ()
    metrics: Mapping[str, float] = field(default_factory=dict)
    report_path: Path | None = None
    video_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize into JSON-compatible primitives."""
        return {
            "policy_id": self.policy_id,
            "robot_id": self.robot_id,
            "variant": self.variant,
            "mode": self.mode,
            "reason": self.reason,
            "physics_backend": self.physics_backend,
            "simulation_time": self.simulation_time,
            "simulation_steps": self.simulation_steps,
            "control_steps": self.control_steps,
            "episodes": [dict(ep) for ep in self.episodes],
            "metrics": {k: float(v) for k, v in self.metrics.items()},
            "report_path": None if self.report_path is None else str(self.report_path),
            "video_path": None if self.video_path is None else str(self.video_path),
        }


@runtime_checkable
class PlaygroundSession(Protocol):
    """Unified context-managed session interface across all policy backends."""

    def __enter__(self) -> PlaygroundSession: ...

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None: ...

    def reset(self, *, command: Any | None = None) -> None: ...

    def set_command(self, command: Any) -> None: ...

    def step(self) -> Any: ...

    def run(
        self,
        *,
        duration: float | None = None,
        control_steps: int | None = None,
        episodes: int | None = None,
        command: Sequence[float] | None = None,
    ) -> PlaygroundResult: ...

    def close(self) -> None: ...


def _mode_label(options: PlaygroundRunOptions) -> str:
    if options.web:
        return "web"
    if options.viewer and not options.headless:
        return "viewer"
    return "headless"


def _write_playground_report(
    output_dir: Path | None, result: PlaygroundResult
) -> PlaygroundResult:
    if output_dir is None:
        return result
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    report_path = out / f"{result.policy_id}_playground_report.json"
    written = replace(result, report_path=report_path)
    report_path.write_text(
        json.dumps(written.to_dict(), indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return written


def _flush_simulator_cleanup() -> None:
    try:
        from embodichain.lab.sim.sim_manager import SimulationManager

        SimulationManager.flush_cleanup_queue()
    except Exception:
        pass


class NativeGymPlaygroundSession:
    """Playground session wrapping EmbodiChain's native RL Gym evaluation runtime."""

    def __init__(
        self,
        *,
        policy_id: str,
        robot_id: str,
        variant: str | None,
        physics_backend: str,
        run_dir: Path,
        options: PlaygroundRunOptions,
        checkpoint: str | Path | None = None,
        pretrained_source: Mapping[str, str] | None = None,
    ) -> None:
        self._policy_id = policy_id
        self._robot_id = robot_id
        self._variant = variant
        self._physics_backend = physics_backend
        self._run_dir = Path(run_dir).expanduser().resolve()
        self._options = options
        self._checkpoint = checkpoint
        self._pretrained_source = pretrained_source
        self._command = options.command
        self._closed = False

    def __enter__(self) -> NativeGymPlaygroundSession:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def reset(self, *, command: Any | None = None) -> None:
        if command is not None:
            self.set_command(command)

    def set_command(self, command: Any) -> None:
        self._command = tuple(float(v) for v in command)

    def step(self) -> Any:
        raise NotImplementedError(
            "NativeGymPlaygroundSession executes through run(); use bundle.attach() "
            "for manual per-step loops."
        )

    def run(
        self,
        *,
        duration: float | None = None,
        control_steps: int | None = None,
        episodes: int | None = None,
        command: Sequence[float] | None = None,
    ) -> PlaygroundResult:
        from embodichain.learning.rl.policy_evaluation import cli as eval_cli

        opts = self._options
        effective_command = (
            tuple(float(v) for v in command) if command is not None else self._command
        )
        effective_duration = duration if duration is not None else opts.duration
        effective_steps = (
            control_steps if control_steps is not None else opts.control_steps
        )
        effective_episodes = episodes if episodes is not None else opts.episodes
        if (
            opts.web
            and effective_duration is None
            and effective_steps is None
            and effective_episodes is None
        ):
            effective_duration = 20.0

        is_viewer = (opts.viewer and not opts.headless) or opts.web
        if not is_viewer:
            unsupported = [
                flag
                for flag, val in (
                    ("--control-steps", effective_steps),
                    ("--duration", effective_duration),
                    ("--command", effective_command),
                    ("--termination-behavior", opts.termination_behavior),
                )
                if val is not None
            ]
            if unsupported:
                raise ValueError(
                    f"{', '.join(unsupported)} are not supported by headless native "
                    "Gym evaluation (which runs episode-based rollouts via --episodes). "
                    "Use --viewer / --web, or omit --episodes with --num-envs 1 on a "
                    "supported flat-velocity RL run."
                )

        term_behavior: str | None = None
        if is_viewer and opts.termination_behavior is not None:
            term_behavior = (
                "pause"
                if opts.termination_behavior == "stop"
                else opts.termination_behavior
            )

        eval_args = argparse.Namespace(
            run=str(self._run_dir),
            profile=None,
            pretrained=None,
            revision=None,
            checkpoint=(
                str(self._checkpoint)
                if self._checkpoint is not None
                else (
                    str(opts.checkpoint_override)
                    if opts.checkpoint_override is not None
                    else "latest"
                )
            ),
            config=None,
            gym_config=None,
            resource_root=None,
            episodes=effective_episodes,
            num_envs=opts.num_envs,
            episode_allocation="first_completed",
            control_steps=effective_steps,
            duration=effective_duration,
            command=(
                list(effective_command) if effective_command is not None else None
            ),
            keymap=opts.keymap if is_viewer else None,
            device=opts.device,
            sim_device=opts.sim_device,
            seed=opts.seed,
            physics_backend=None,
            renderer=opts.renderer,
            gpu_id=opts.gpu_id,
            scene_config=None,
            termination_behavior=term_behavior,
            viewer=is_viewer,
            web=opts.web,
            web_host=opts.web_host,
            web_port=opts.web_port,
            web_fps=opts.extra.get("web_fps"),
            cache_dir=None,
            offline=False,
            output=str(opts.output_dir) if opts.output_dir is not None else None,
        )
        report_path = eval_cli.run(eval_args)
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        res = payload.get("result", {})
        report_mode = payload.get("mode")
        metrics = {
            k: float(v)
            for k, v in (res.get("metrics") or {}).items()
            if isinstance(v, (int, float)) and not isinstance(v, bool)
        }
        if report_mode == "headless" or "episode_outcomes" in res:
            raw_outcomes = res.get("episode_outcomes")
            ep_tuple: tuple[Mapping[str, Any], ...] = (
                tuple(raw_outcomes) if isinstance(raw_outcomes, list) else ()
            )
            ep_count = res.get("episodes")
            default_reason = (
                f"{ep_count} episodes completed"
                if isinstance(ep_count, int)
                else "completed"
            )
            sim_time = (
                float(res["simulation_time"]) if "simulation_time" in res else None
            )
            sim_steps = (
                int(res["simulation_steps"]) if "simulation_steps" in res else None
            )
            ctrl_steps = int(res["control_steps"]) if "control_steps" in res else None
            return PlaygroundResult(
                policy_id=self._policy_id,
                robot_id=self._robot_id,
                variant=self._variant,
                mode=_mode_label(opts),
                reason=str(res.get("reason", default_reason)),
                physics_backend=self._physics_backend,
                simulation_time=sim_time,
                simulation_steps=sim_steps,
                control_steps=ctrl_steps,
                episodes=ep_tuple,
                metrics=metrics,
                report_path=report_path,
            )

        raw_episodes = res.get("episodes")
        ep_tuple = tuple(raw_episodes) if isinstance(raw_episodes, list) else ()
        return PlaygroundResult(
            policy_id=self._policy_id,
            robot_id=self._robot_id,
            variant=self._variant,
            mode=_mode_label(opts),
            reason=str(res.get("reason", "completed")),
            physics_backend=self._physics_backend,
            simulation_time=(
                float(res["simulation_time"]) if "simulation_time" in res else None
            ),
            simulation_steps=(
                int(res["simulation_steps"]) if "simulation_steps" in res else None
            ),
            control_steps=(
                int(res["control_steps"]) if "control_steps" in res else None
            ),
            episodes=ep_tuple,
            metrics=metrics,
            report_path=report_path,
        )

    def close(self) -> None:
        self._closed = True


class MotionPolicyPlaygroundSession:
    """Playground session delegating to DexSim Motion Policy Kit."""

    def __init__(
        self,
        *,
        composed: ComposedRobotPolicy,
        profile_factory: Callable[[], MotionProfile],
        options: PlaygroundRunOptions,
    ) -> None:
        self._composed = composed
        self._profile_factory = profile_factory
        self._options = options
        self._command = (
            options.command
            if options.command is not None
            else composed.policy_spec.interface.default_command
        )
        self._closed = False

    def __enter__(self) -> MotionPolicyPlaygroundSession:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def reset(self, *, command: Any | None = None) -> None:
        if command is not None:
            self.set_command(command)

    def set_command(self, command: Any) -> None:
        self._command = tuple(float(v) for v in command)

    def step(self) -> Any:
        raise NotImplementedError(
            "MotionPolicyPlaygroundSession executes through run(); use bundle.attach() "
            "for manual per-step loops."
        )

    def run(
        self,
        *,
        duration: float | None = None,
        control_steps: int | None = None,
        episodes: int | None = None,
        command: Sequence[float] | None = None,
    ) -> PlaygroundResult:
        from embodichain.learning.rl.policy_evaluation.bridge import (
            evaluate_motion_profile,
        )

        opts = self._options
        if opts.web:
            raise ValueError(
                f"Policy {self._composed.policy_spec.policy_id!r} uses Motion Policy Kit, "
                "which does not expose --web WebRTC streaming yet. Use native viewer or --headless."
            )
        profile = self._profile_factory()
        effective_command = (
            tuple(float(v) for v in command) if command is not None else self._command
        )
        effective_duration = duration if duration is not None else opts.duration
        effective_steps = (
            control_steps if control_steps is not None else opts.control_steps
        )
        effective_episodes = episodes if episodes is not None else (opts.episodes or 1)
        result = evaluate_motion_profile(
            profile,
            episodes=effective_episodes,
            viewer=opts.viewer and not opts.headless,
            control_steps=effective_steps,
            duration=effective_duration,
            command=effective_command,
            keymap=opts.keymap,
            physics_backend=self._composed.physics_backend,
            simulation_device=opts.sim_device or "cpu",
            renderer=opts.renderer or "hybrid",
            gpu_id=opts.gpu_id,
            termination_behavior=opts.termination_behavior,
            cache_dir=opts.cache_dir,
            offline=opts.offline,
        )
        first = result.episodes[0] if result.episodes else {}
        summary = PlaygroundResult(
            policy_id=self._composed.policy_spec.policy_id,
            robot_id=self._composed.robot_id,
            variant=self._composed.variant,
            mode=_mode_label(opts),
            reason=str(first.get("reason", "completed")),
            physics_backend=str(
                first.get("physics_backend", self._composed.physics_backend)
            ),
            simulation_time=float(result.summary.get("avg_simulation_time", 0.0)),
            simulation_steps=int(first.get("simulation_steps", 0)),
            control_steps=int(first.get("control_steps", 0)),
            episodes=result.episodes,
            metrics={
                k: float(v)
                for k, v in (result.summary.get("metrics") or {}).items()
                if isinstance(v, (int, float))
            },
        )
        return _write_playground_report(opts.output_dir, summary)

    def close(self) -> None:
        self._closed = True


class SimulationPlaygroundSession:
    """Generic EmbodiChain SimulationManager playground loop for any controller."""

    def __init__(
        self,
        *,
        composed: ComposedRobotPolicy,
        controller: RobotPolicyController,
        options: PlaygroundRunOptions,
        scene_setup: Callable[[Any, Any], None] | None = None,
        physics_config: Mapping[str, Any] | Any | None = None,
    ) -> None:
        self._composed = composed
        self._controller = controller
        self._options = options
        self._scene_setup = scene_setup
        self._physics_config = physics_config
        self._sim: Any | None = None
        self._robot: Any | None = None
        self._command = (
            options.command
            if options.command is not None
            else composed.policy_spec.interface.default_command
        )
        self._closed = False
        self._control_steps = 0

    def __enter__(self) -> SimulationPlaygroundSession:
        self._start()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def _start(self) -> None:
        if self._sim is not None:
            return
        from embodichain.lab.sim.sim_manager import SimulationManager

        opts = self._options
        visualization = None
        if opts.web:
            from embodichain.lab.visualization.cli import visualization_cfg_from_args

            if opts.web_host is not None:
                raise ValueError(
                    "WebRTC (--web) does not support overriding web_host; "
                    "configure --web-port and --web-fps instead."
                )
            vis_args = argparse.Namespace(
                web=True,
                viser=False,
                web_port=opts.web_port,
                web_fps=opts.extra.get("web_fps"),
            )
            visualization = visualization_cfg_from_args(vis_args)
        sim_device = (
            "cuda:0" if opts.sim_device == "gpu" else (opts.sim_device or "cpu")
        )
        if opts.sim_device == "gpu":
            sim_device = f"cuda:{opts.gpu_id}"
        sim_cfg = self._composed.build_sim_cfg(
            headless=opts.headless or not opts.viewer,
            renderer=opts.renderer or "hybrid",
            sim_device=sim_device,
            gpu_id=opts.gpu_id,
            visualization=visualization,
            physics_config=self._physics_config,
        )
        sim = SimulationManager(sim_cfg)
        try:
            robot = sim.add_robot(cfg=self._composed.robot_cfg)
            if robot is None:
                raise RuntimeError("Failed to add robot to SimulationManager.")
            if self._scene_setup is not None:
                self._scene_setup(sim, robot)
            sim.prepare()
            if (opts.viewer and not opts.headless) or opts.web:
                sim.open_viewer()
            self._controller.bind(robot, sim=sim)
            self._controller.reset(command=self._command)
        except Exception:
            try:
                sim.destroy(exit_process=False)
            finally:
                _flush_simulator_cleanup()
            raise
        self._sim = sim
        self._robot = robot

    def reset(self, *, command: Any | None = None) -> None:
        if self._sim is None:
            self._start()
        if command is not None:
            self.set_command(command)
        if self._robot is not None and hasattr(self._robot, "reset"):
            self._robot.reset()
        self._controller.reset(command=self._command)

    def set_command(self, command: Any) -> None:
        self._command = command
        self._controller.set_command(command)

    def step(self) -> PolicyStepResult:
        if self._sim is None:
            self._start()
        result = self._controller.step()
        self._sim.update(step=self._composed.control_timing.sim_steps_per_control)
        self._control_steps += 1
        return result

    def run(
        self,
        *,
        duration: float | None = None,
        control_steps: int | None = None,
        episodes: int | None = None,
        command: Sequence[float] | None = None,
    ) -> PlaygroundResult:
        del episodes
        if self._sim is None:
            self._start()
        if command is not None:
            self.set_command(tuple(float(v) for v in command))
        opts = self._options
        timing = self._composed.control_timing
        effective_steps = (
            control_steps if control_steps is not None else opts.control_steps
        )
        effective_duration = duration if duration is not None else opts.duration
        if effective_steps is None:
            if effective_duration is not None:
                effective_steps = max(1, math.ceil(effective_duration / timing.step_dt))
            elif opts.headless or not opts.viewer or opts.web:
                default_s = (
                    self._composed.policy_spec.interface.default_duration_s or 5.0
                )
                effective_steps = max(1, math.ceil(default_s / timing.step_dt))

        interactive = opts.viewer and not opts.headless
        reason = "control steps reached"
        steps_run = 0
        while True:
            if effective_steps is not None and steps_run >= effective_steps:
                reason = "control steps reached"
                break
            if interactive and self._sim is not None and not self._sim.is_viewer_open:
                reason = "viewer closed"
                break
            t0 = time.perf_counter()
            step_result = self.step()
            steps_run += 1
            if (
                interactive
                and self._sim is not None
                and hasattr(self._sim, "poll_viewer")
            ):
                self._sim.poll_viewer()
            if step_result.terminated:
                reason = step_result.termination_reason or "terminated"
                if opts.termination_behavior == "auto_reset":
                    self.reset()
                    continue
                break
            if interactive:
                remaining = timing.step_dt - (time.perf_counter() - t0)
                if remaining > 0.0:
                    time.sleep(remaining)

        sim_steps = steps_run * timing.sim_steps_per_control
        summary = PlaygroundResult(
            policy_id=self._composed.policy_spec.policy_id,
            robot_id=self._composed.robot_id,
            variant=self._composed.variant,
            mode=_mode_label(opts),
            reason=reason,
            physics_backend=self._composed.physics_backend,
            simulation_time=sim_steps * timing.physics_dt,
            simulation_steps=sim_steps,
            control_steps=steps_run,
            metrics=self._controller.metrics(),
        )
        return _write_playground_report(opts.output_dir, summary)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._controller.close()
        finally:
            if self._sim is not None:
                try:
                    self._sim.destroy(exit_process=False)
                finally:
                    self._sim = None
                    self._robot = None
                    _flush_simulator_cleanup()


def _infer_local_run_metadata(run_dir: Path) -> tuple[str, str, str]:
    """Read robot ID and physics backend from a local train-rl run directory."""
    from embodichain.learning.rl.policy_evaluation.manifest import RunManifest
    from embodichain.utils.utility import load_config

    manifest = RunManifest.load(run_dir)
    gym_path = manifest.configs.get("gym")
    robot_id = "unknown"
    physics = "default"
    if gym_path is not None and gym_path.is_file():
        gym_cfg = load_config(gym_path)
        if isinstance(gym_cfg, Mapping):
            physics = str(gym_cfg.get("physics", "default"))
            robot_block = gym_cfg.get("robot")
            if isinstance(robot_block, Mapping) and robot_block.get("class_type"):
                robot_id = str(robot_block["class_type"])
    return run_dir.name, robot_id, physics


def _try_build_local_flat_velocity_session(
    run_dir: Path,
    *,
    robot: str | None,
    variant: str | None,
    robot_overrides: Mapping[str, Any] | None,
    policy_overrides: Mapping[str, Any] | None,
    options: PlaygroundRunOptions,
) -> PlaygroundSession | None:
    """Route single-env headless flat-velocity local runs to SimulationPlaygroundSession."""
    if not (
        options.headless
        and options.episodes is None
        and options.num_envs in (None, 1)
        and any(
            value is not None
            for value in (options.command, options.control_steps, options.duration)
        )
    ):
        return None

    from embodichain.learning.rl.policy_evaluation.manifest import RunManifest
    from embodichain.policy_registry import (
        PolicyInterfaceSpec,
        PolicyRuntimeSpec,
        PolicySpec,
        RobotBindingSpec,
    )
    from embodichain.utils.utility import load_config

    try:
        from embodichain.extensions.models.policy.flat_velocity_rl import (
            ENV_ID_TO_TASK_KEY,
        )
    except ImportError:
        return None

    manifest = RunManifest.load(run_dir)
    gym_path = manifest.configs.get("gym")
    train_path = manifest.configs.get("train")
    if gym_path is None or train_path is None or not gym_path.is_file():
        return None
    gym_cfg = load_config(gym_path)
    if not isinstance(gym_cfg, Mapping):
        return None
    env_id = gym_cfg.get("id")
    if not isinstance(env_id, str) or env_id not in ENV_ID_TO_TASK_KEY:
        return None

    physics_backend = options.physics_backend or str(gym_cfg.get("physics", "default"))
    physics_block = gym_cfg.get("physics_config")
    physics_dt = (
        float(physics_block.get("physics_dt", 0.005))
        if isinstance(physics_block, Mapping)
        else 0.005
    )
    env_block = gym_cfg.get("env")
    sim_steps_per_control = (
        int(env_block.get("sim_steps_per_control", 4))
        if isinstance(env_block, Mapping)
        else 4
    )
    robot_block = gym_cfg.get("robot")
    inferred_robot = (
        str(robot_block["class_type"])
        if isinstance(robot_block, Mapping) and robot_block.get("class_type")
        else None
    )
    effective_robot = robot or inferred_robot
    if not effective_robot:
        return None

    provider_config: dict[str, Any] = {
        "run_dir": str(run_dir),
        "task_key": ENV_ID_TO_TASK_KEY[env_id],
        "env_id": env_id,
    }
    if isinstance(physics_block, Mapping):
        provider_config["physics_config"] = dict(physics_block)

    spec = PolicySpec(
        policy_id=run_dir.name,
        title=f"Local RL Run ({run_dir.name})",
        description=f"Local flat-velocity RL run for {env_id}.",
        family="rl_bundle",
        provider_path=(
            "embodichain.extensions.models.policy._providers.rl_bundle:RLBundleProvider"
        ),
        robot=RobotBindingSpec(robot_id=effective_robot),
        runtime=PolicyRuntimeSpec(
            physics_backends=(physics_backend,),
            default_physics_backend=physics_backend,
            physics_dt=physics_dt,
            sim_steps_per_control=sim_steps_per_control,
            supports_viewer=True,
            supports_web=True,
            supports_headless=True,
            supports_session_attach=True,
            scene_mode="task_env",
            default_task_id=env_id,
        ),
        interface=PolicyInterfaceSpec(
            kind="velocity_command",
            execution_mode="continuous",
            command_fields=("vx_mps", "vy_mps", "yaw_rate_radps"),
            default_duration_s=10.0,
        ),
        source="local",
        status="experimental",
        provider_config=provider_config,
    )
    composed = compose_robot_policy(
        effective_robot,
        spec,
        variant=variant,
        physics_backend=physics_backend,
        robot_overrides=robot_overrides,
        policy_overrides=policy_overrides,
        cache_dir=options.cache_dir,
    )
    return composed.create_playground(options)


def _merge_options(
    base: PlaygroundRunOptions, override: PlaygroundRunOptions | None
) -> PlaygroundRunOptions:
    if override is None:
        return base
    defaults = PlaygroundRunOptions()
    updates: dict[str, Any] = {}
    for field_name in base.__dataclass_fields__:
        val = getattr(override, field_name)
        if val != getattr(defaults, field_name):
            updates[field_name] = val
    return replace(base, **updates)


def run_playground(
    *,
    robot: str | None = None,
    policy: str | PolicySpec | None = None,
    variant: str | None = None,
    manifest: str | Path | None = None,
    config: str | Path | None = None,
    run_dir: str | Path | None = None,
    robot_overrides: Mapping[str, Any] | None = None,
    policy_overrides: Mapping[str, Any] | None = None,
    options: PlaygroundRunOptions | None = None,
) -> PlaygroundResult:
    """Unified orchestration entry for running any policy in the Playground.

    Supports selection by:
    - ``policy`` ID / :class:`PolicySpec` (auto-resolving its bound robot),
    - ``robot`` ID (auto-selecting the robot's unique/default policy),
    - ``robot`` + ``policy`` (validating compatibility before launch),
    - ``manifest`` (local YAML policy manifest),
    - ``config`` (declarative ``RobotPolicyCfg`` YAML file), or
    - ``run_dir`` (local ``train-rl`` run directory with ``run-manifest.json``).
    """
    opts = options if options is not None else PlaygroundRunOptions()

    if run_dir is not None:
        if any(x is not None for x in (config, manifest, policy)):
            raise ValueError(
                "run_dir cannot be combined with config, manifest, or policy."
            )
        resolved_run = Path(run_dir).expanduser().resolve()
        standalone = _try_build_local_flat_velocity_session(
            resolved_run,
            robot=robot,
            variant=variant,
            robot_overrides=robot_overrides,
            policy_overrides=policy_overrides,
            options=opts,
        )
        if standalone is not None:
            with standalone as session:
                return session.run()
        policy_id, inferred_robot, physics = _infer_local_run_metadata(resolved_run)
        with NativeGymPlaygroundSession(
            policy_id=policy_id,
            robot_id=robot or inferred_robot,
            variant=variant,
            physics_backend=opts.physics_backend or physics,
            run_dir=resolved_run,
            options=opts,
        ) as session:
            return session.run()

    if config is not None:
        if any(x is not None for x in (manifest, policy)):
            raise ValueError("config cannot be combined with manifest or policy.")
        composed, cfg = compose_from_yaml(
            config,
            robot_overrides=robot_overrides,
            policy_overrides=policy_overrides,
            physics_backend=opts.physics_backend,
            cache_dir=opts.cache_dir,
        )
        effective_opts = _merge_options(cfg.to_run_options(), options)
    else:
        selected_policy: str | PolicySpec | None = policy
        if manifest is not None:
            if policy is not None:
                raise ValueError("manifest and policy are mutually exclusive.")
            selected_policy = load_policy_manifest(manifest)

        effective_robot = robot
        if effective_robot is None:
            if isinstance(selected_policy, PolicySpec):
                effective_robot = selected_policy.robot.robot_id
            elif isinstance(selected_policy, str):
                effective_robot = get_policy_spec(selected_policy).robot.robot_id
            else:
                raise ValueError(
                    "Specify a policy ID, --robot, --config, --manifest, or --run."
                )

        composed = compose_robot_policy(
            effective_robot,
            selected_policy,
            variant=variant,
            physics_backend=opts.physics_backend,
            robot_overrides=robot_overrides,
            policy_overrides=policy_overrides,
            cache_dir=opts.cache_dir,
        )
        effective_opts = opts

    with composed.create_playground(effective_opts) as session:
        return session.run()
