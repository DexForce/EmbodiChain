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

"""Checkpoint validation, random streams, and atomic persistence for RL trainers."""

from __future__ import annotations

import os
import hashlib
import json
import random
import tempfile
import warnings
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import torch

from embodichain.learning.rl.env import ScheduledDifferentiableEnvProtocol

__all__: list[str] = []

_SCHEMA_VERSION = 2


def _atomic_write(path: str | Path, write: Any) -> None:
    """Replace a file only after its complete contents have been written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def _capture_rng(device: torch.device) -> dict[str, Any]:
    numpy_state = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": (numpy_state[0], numpy_state[1].tolist(), *numpy_state[2:]),
        "torch": torch.get_rng_state(),
    }
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def _restore_rng(state: Mapping[str, Any], device: torch.device) -> None:
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state(
        (numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32), *numpy_state[2:])
    )
    torch.set_rng_state(state["torch"].cpu())
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"].cpu(), device)


def _plain(value: Any) -> Any:
    """Convert configuration and space values to weights-only-compatible data."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(v) for v in value]
    if isinstance(value, (torch.Tensor, np.ndarray)):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    return str(value)


def _type_name(value: Any) -> str:
    return f"{type(value).__module__}.{type(value).__qualname__}"


def _raw_gym_snapshot_fingerprint(config: Mapping[str, Any]) -> str:
    encoded = json.dumps(_plain(config), separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _gym_snapshot_fingerprint(config: Mapping[str, Any]) -> str:
    """Identify the exact serializable Gym declaration recorded in a run."""
    # Manager term order is semantic, particularly for policy action columns.
    normalized = (
        _normalize_gym_identity(config) if isinstance(config, Mapping) else config
    )
    return _raw_gym_snapshot_fingerprint(normalized)


def _matches_gym_snapshot(snapshot_hash: str | None, config: Mapping[str, Any]) -> bool:
    if snapshot_hash is None or not isinstance(config, Mapping):
        return False
    return snapshot_hash in {
        _gym_snapshot_fingerprint(config),
        _raw_gym_snapshot_fingerprint(config),
    }


def _normalize_gym_identity(gym_data: Mapping[str, Any]) -> dict[str, Any]:
    """Strip non-semantic runtime provenance toggles from Gym checkpoint identity."""
    normalized = dict(gym_data)
    env_block = normalized.get("env")
    if isinstance(env_block, Mapping) and "episode_context_in_info" in env_block:
        env_copy = dict(env_block)
        env_copy.pop("episode_context_in_info", None)
        normalized["env"] = env_copy
    return normalized


def _checkpoint_context(cfg_data: dict, gym_data: dict | None = None) -> dict:
    """Record stable CLI declarations, including an explicitly empty event set."""
    policy = dict(cfg_data["policy"])
    policy.pop("initial_log_std", None)
    trainer = cfg_data["trainer"]
    result = {"policy": policy, "learning_env": trainer.get("learning_env")}
    if gym_data is not None:
        result["gym"] = (
            _normalize_gym_identity(gym_data)
            if isinstance(gym_data, Mapping)
            else gym_data
        )
        # Raw declarations are stable across runs; resolved recorder output
        # directories and instantiated functors are runtime-owned state.
        result["train_events"] = trainer.get("events", {}).get("train", {})
    result["best_eval_metric"] = trainer.get("best_eval_metric", "eval/avg_reward")
    result["best_eval_mode"] = trainer.get("best_eval_mode", "max")
    return result


def _legacy_training_context(
    path: str | Path, saved: Mapping[str, Any], snapshot_hash: str | None
) -> dict[str, Any]:
    """Recover omitted v2 event declarations from the checkpoint's source run."""
    from embodichain.learning.rl.policy_evaluation.manifest import (
        RUN_MANIFEST_NAME,
        RunManifest,
    )
    from embodichain.utils.utility import load_config

    path = Path(path).expanduser().resolve()
    source = next(
        (root for root in path.parents if (root / RUN_MANIFEST_NAME).is_file()), None
    )
    message = (
        "Legacy native v2 checkpoint lacks metadata.context.train_events; "
        "resume requires its source run manifest and matching train/Gym snapshots. "
        "Keep the checkpoint inside its original run for this one-time migration."
    )
    if source is None:
        raise ValueError(message)
    try:
        # Historical checkpoints belong to this run too; latest/best are
        # selectors, not an exhaustive inventory of valid checkpoint files.
        manifest = RunManifest.load(source, check_files=False)
        config = load_config(manifest.configs["train"])
        gym = load_config(manifest.configs["gym"])
        recovered = _plain(_checkpoint_context(config, gym))
        events = recovered.pop("train_events")
        if not isinstance(events, Mapping):
            raise ValueError("Source training events must be a mapping.")
        saved_normalized = dict(saved)
        if isinstance(saved_normalized.get("gym"), Mapping):
            saved_normalized["gym"] = _normalize_gym_identity(saved_normalized["gym"])
        if _matches_gym_snapshot(snapshot_hash, gym):
            recovered["gym"] = saved_normalized["gym"]
        differences = _differences(saved_normalized, recovered, "metadata.context")
        if differences:
            raise ValueError(
                "Source snapshots differ from checkpoint: " + ", ".join(differences)
            )
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{message} {error}") from error
    return {**saved, "train_events": events}


def _space_layout(space: Any) -> Any:
    if space is None:
        return None
    result = {"type": _type_name(space)}
    spaces = getattr(space, "spaces", None)
    if isinstance(spaces, Mapping):
        result["spaces"] = [[k, _space_layout(v)] for k, v in spaces.items()]
    else:
        for name in ("shape", "dtype", "low", "high", "n", "nvec"):
            if hasattr(space, name):
                result[name] = _plain(getattr(space, name))
    return result


def _policy_normalizers(policy: torch.nn.Module) -> dict[str, Any]:
    return {
        key: (
            value.detach().cpu() if isinstance(value, torch.Tensor) else deepcopy(value)
        )
        for key, value in policy.state_dict().items()
        if "normalizer" in key.split(".")[0]
    }


def _validate_state_layout(
    current: Mapping[str, Any], saved: Mapping[str, Any], name: str
) -> None:
    """Check tensor layout while leaving module extra state to PyTorch."""
    if current.keys() != saved.keys() or any(
        not isinstance(saved[key], torch.Tensor)
        or value.shape != saved[key].shape
        or value.dtype != saved[key].dtype
        for key, value in current.items()
        if isinstance(value, torch.Tensor)
    ):
        raise ValueError(
            f"Incompatible checkpoint {name} state keys, shapes, or dtypes."
        )


def _metadata(trainer: Any) -> dict[str, Any]:
    policy = getattr(trainer.policy, "module", trainer.policy)
    algorithm = trainer.algorithm
    normalizer = getattr(trainer, "observation_normalizer", None)
    attributes = {
        name: _plain(getattr(policy, name, None))
        for name in (
            "obs_dim",
            "action_dim",
            "critic_obs_dim",
            "actor_obs_groups",
            "critic_obs_groups",
            "uses_separate_critic_obs",
            "action_std_range",
        )
    }
    normalizers = {
        name: {"type": _type_name(module), "epsilon": getattr(module, "epsilon", None)}
        for name, module in policy.named_modules()
        if "normalizer" in name
    }
    if normalizer is not None:
        normalizers["observation_normalizer"] = {
            "type": _type_name(normalizer),
            "normalize_mask": _plain(normalizer.normalize_mask),
        }
    trainer_config = {}
    if hasattr(trainer, "bptt_strategy"):
        trainer_config = trainer.bptt_strategy.checkpoint_trainer_config(
            trainer.cfg,
            trainer.env,
            trainer.update_horizon,
        )
        if trainer.adversarial_dr is not None:
            adv_meta = _plain(vars(trainer.adversarial_dr.cfg))
            adv_meta["bounds"] = [
                [
                    key,
                    _plain(trainer.adversarial_dr._lo[key].squeeze(0)),
                    _plain(trainer.adversarial_dr._hi[key].squeeze(0)),
                ]
                for key in trainer.adversarial_dr.param_names
            ]
            trainer_config["adversarial_dr"] = adv_meta
        if hasattr(trainer.env, "differentiation_spec"):
            from .env import _differentiation_spec

            spec = _differentiation_spec(trainer.env)
            if spec is not None:
                trainer_config["differentiation"] = _plain(
                    {**vars(spec), "signals": sorted(spec.signals)}
                )
    elif hasattr(trainer, "_rollout_index"):
        trainer_config = {
            name: getattr(trainer.cfg, name)
            for name in (
                "rollout_mode",
                "deterministic_actions",
                "clip_actions_to_space",
                "action_adjoint_max_norm",
            )
        }
        if trainer.cfg.rollout_mode == "segmented":
            trainer_config["segment_length"] = trainer.cfg.segment_length
            trainer_config["update_horizon"] = trainer.update_horizon
        else:
            trainer_config["gradient_accumulation_steps"] = (
                trainer.cfg.gradient_accumulation_steps
            )
            if not isinstance(trainer.env, ScheduledDifferentiableEnvProtocol):
                trainer_config["update_horizon"] = trainer.update_horizon
    metadata = {
        "trainer": _type_name(trainer),
        "trainer_config": trainer_config,
        "algorithm": _type_name(algorithm),
        "algorithm_config": _plain(
            {
                k: v
                for k, v in vars(algorithm.cfg).items()
                if k
                not in {
                    "device",
                    "optimizer",
                    "lr_scheduler",
                    "compile_update",
                    "amp_dtype",
                }
            }
        ),
        "policy": _type_name(policy),
        "policy_attributes": attributes,
        "modules": [
            [name, _type_name(module), module.extra_repr()]
            for name, module in policy.named_modules()
            if "normalizer" not in name
        ],
        "normalizers": normalizers,
        "environment": _type_name(trainer.env),
        "observation_space": _space_layout(
            getattr(
                trainer.env,
                "single_observation_space",
                getattr(trainer.env, "observation_space", None),
            )
        ),
        "action_space": _space_layout(
            getattr(
                trainer.env,
                "single_action_space",
                getattr(trainer.env, "action_space", None),
            )
        ),
        "optimizer": _type_name(algorithm.optimizer),
        "optimizer_kwargs": _plain(algorithm.cfg.optimizer.kwargs),
        "optimizer_groups": [
            [list(p.shape) for p in group["params"]]
            for group in algorithm.optimizer.param_groups
        ],
        "evaluation": {
            "metric": getattr(
                trainer,
                "best_eval_metric",
                getattr(getattr(trainer, "cfg", None), "best_eval_metric", None),
            ),
            "mode": getattr(
                trainer,
                "best_eval_mode",
                getattr(getattr(trainer, "cfg", None), "best_eval_mode", None),
            ),
        },
        "context": _plain(getattr(trainer, "_checkpoint_context", {})),
    }
    snapshot_hash = getattr(trainer, "_checkpoint_gym_snapshot_hash", None)
    if snapshot_hash is not None:
        metadata["gym_snapshot_sha256"] = snapshot_hash
    describe = getattr(policy, "checkpoint_contract", None)
    if callable(describe):
        components = describe()
        if components:
            metadata["policy_components"] = _plain(components)
    return metadata


def _differences(saved: Any, current: Any, path: str = "metadata") -> list[str]:
    if isinstance(saved, Mapping) and isinstance(current, Mapping):
        differences = []
        # EventManager executes declarations in insertion order. Keep the
        # existing mapping format so earlier checkpoints retain that evidence;
        # ordinary configuration mappings still compare independently of order.
        if path == "metadata.context.train_events" and list(saved) != list(current):
            differences.append(f"{path}.order")
        for key in sorted(saved.keys() | current.keys()):
            child = f"{path}.{key}"
            if key not in saved or key not in current:
                differences.append(child)
            else:
                differences.extend(_differences(saved[key], current[key], child))
        return differences
    return [] if saved == current else [path]


def _sync_errors(error: Exception | None, distributed: bool) -> None:
    """Make every rank fail before any peer enters the next collective."""
    if not distributed:
        if error is not None:
            raise error
        return
    results = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(
        results, None if error is None else f"{type(error).__name__}: {error}"
    )
    failures = [f"rank {rank}: {value}" for rank, value in enumerate(results) if value]
    if failures:
        raise RuntimeError("Checkpoint operation failed: " + "; ".join(failures))


def _validate(
    trainer: Any, payload: Any, scheduler: str, path: str | Path
) -> list[str]:
    if scheduler not in {"restore", "restart"}:
        raise ValueError("resume_scheduler must be 'restore' or 'restart'.")
    if not isinstance(payload, Mapping):
        raise ValueError("Checkpoint must contain a training-state mapping.")
    version = payload.get("schema_version")
    if type(version) is not int or version != _SCHEMA_VERSION:
        raise ValueError(f"Unsupported checkpoint schema version {version!r}.")
    required = {
        "policy",
        "optimizer",
        "global_step",
        "num_updates",
        "metadata",
        "rng_by_rank",
        "normalizer_by_rank",
        "environment_state_by_rank",
        "world_size",
        "best_eval_value",
        "best_checkpoint",
        "lr_scheduler",
        "lr_scheduler_cfg",
        "restart_schedule",
    }
    if hasattr(trainer, "_rollout_index"):
        required.add("rollout_index")
    if getattr(trainer, "adversarial_dr", None) is not None:
        required.add("adversarial_dr")
    strategy = getattr(trainer, "bptt_strategy", None)
    missing = required - payload.keys()
    if missing:
        raise ValueError(f"Checkpoint is missing required fields: {sorted(missing)}")
    if int(payload["global_step"]) < 0 or int(payload["num_updates"]) < 0:
        raise ValueError("Checkpoint training counters cannot be negative.")
    if strategy is not None:
        skipped = payload.get("num_skipped_updates", 0)
        if type(skipped) is not int or not 0 <= skipped <= int(payload["num_updates"]):
            raise ValueError("Invalid checkpoint num_skipped_updates.")
        if type(payload["rollout_index"]) is not int or payload["rollout_index"] < 0:
            raise ValueError("Invalid checkpoint rollout_index.")
    policy = getattr(trainer.policy, "module", trainer.policy)
    _validate_state_layout(policy.state_dict(), payload["policy"], "policy")
    unavailable = []
    saved_metadata = dict(payload["metadata"])
    current_metadata = _metadata(trainer)
    snapshot_hash = saved_metadata.pop("gym_snapshot_sha256", None)
    current_metadata.pop("gym_snapshot_sha256", None)
    current_context = current_metadata["context"]
    if "context" not in saved_metadata or not isinstance(
        saved_metadata["context"], Mapping
    ):
        raise ValueError(
            "Checkpoint metadata.context must contain the current configuration mapping."
        )
    for meta_dict in (saved_metadata, current_metadata):
        alg_cfg = meta_dict.get("algorithm_config")
        if isinstance(alg_cfg, dict):
            alg_cfg.pop("compile_update", None)
            alg_cfg.pop("amp_dtype", None)
    saved_context = saved_metadata["context"]
    if isinstance(saved_context, Mapping) and isinstance(
        saved_context.get("gym"), Mapping
    ):
        saved_context = {
            **saved_context,
            "gym": _normalize_gym_identity(saved_context["gym"]),
        }
        saved_metadata["context"] = saved_context
    if isinstance(current_context, Mapping) and isinstance(
        current_context.get("gym"), Mapping
    ):
        current_context = {
            **current_context,
            "gym": _normalize_gym_identity(current_context["gym"]),
        }
        current_metadata["context"] = current_context
    if (
        "gym" in saved_context
        and "gym" in current_context
        and "train_events" not in saved_context
    ):
        # Old native v2 files omitted both nonempty and empty declarations.
        # Never infer which case applied from the current run's configuration.
        saved_context = _legacy_training_context(path, saved_context, snapshot_hash)
        saved_metadata["context"] = saved_context
    if (
        snapshot_hash is not None
        and isinstance(saved_context, Mapping)
        and "gym" in saved_context
        and isinstance(current_context, Mapping)
        and "gym" in current_context
        and _matches_gym_snapshot(snapshot_hash, current_context["gym"])
    ):
        # Accept only the snapshot actually recorded for this checkpoint;
        # all remaining environment/training checks retain their identity.
        saved_metadata["context"] = {
            **saved_context,
            "gym": current_context["gym"],
        }
    # A directly constructed current Trainer has no CLI declaration. Preserve
    # current-schema CLI/API interoperation while validating every model field.
    if bool(saved_context) != bool(current_context):
        unavailable.append("shared CLI configuration context")
        saved_metadata.pop("context")
        current_metadata.pop("context")
    # Pre-strategy v2 files did not record a differentiation spec. Only a
    # matching environment class may supply its historical transition contract.
    legacy = vars(type(trainer.env)).get("_legacy_v2_differentiation")
    saved_cfg = saved_metadata.get("trainer_config")
    current_cfg = current_metadata["trainer_config"]
    if (
        legacy is not None
        and "bptt_state" not in payload
        and "num_skipped_updates" not in payload
        and isinstance(saved_cfg, Mapping)
        and "differentiation" not in saved_cfg
        and saved_cfg.get("rollout_mode") in ("complete", "segmented")
        and saved_metadata.get("environment") == current_metadata["environment"]
        and "differentiation" in current_cfg
    ):
        # Compare every historical field. Neither dt nor the external reset
        # source was persisted in these checkpoints.
        saved_metadata["trainer_config"] = {**saved_cfg, "differentiation": legacy}
        spec = current_cfg["differentiation"]
        current_cfg["differentiation"] = {
            key: value
            for key, value in spec.items()
            if key not in ("step_dt", "checkpoint_replay")
        }
        unavailable.append("legacy v2 differentiation step_dt and checkpoint_replay")
    differences = _differences(saved_metadata, current_metadata)
    if differences:
        raise ValueError(
            "Incompatible checkpoint configuration: " + ", ".join(differences)
        )
    if strategy is not None:
        bptt_state = payload["bptt_state"] if "bptt_state" in payload else {}
        strategy.validate_state_dict(bptt_state, trainer.cfg)
    if getattr(trainer, "adversarial_dr", None) is not None:
        # Validate all controller tensors and RNG on a temporary generator before
        # _load touches the policy, optimizer, counters or process RNG.
        trainer.adversarial_dr._decode_state(payload["adversarial_dr"])
    world_size = getattr(trainer, "world_size", 1)
    if payload["world_size"] != world_size:
        raise ValueError("Checkpoint world_size differs from the current training job.")
    for name in ("rng_by_rank", "normalizer_by_rank"):
        if len(payload[name]) != world_size:
            raise ValueError(f"Checkpoint {name} must contain one entry per rank.")
    rank = getattr(trainer, "rank", 0)
    rng = payload["rng_by_rank"][rank]
    if not {"python", "numpy", "torch"} <= rng.keys():
        raise ValueError("Checkpoint RNG state is incomplete.")
    if trainer.algorithm.device.type == "cuda" and "cuda" not in rng:
        raise ValueError("Checkpoint has no CUDA RNG for this rank.")
    random.Random().setstate(rng["python"])
    numpy_state = rng["numpy"]
    np.random.RandomState().set_state(
        (
            numpy_state[0],
            np.asarray(numpy_state[1], dtype=np.uint32),
            *numpy_state[2:],
        )
    )
    torch.Generator().set_state(rng["torch"].cpu())
    if trainer.algorithm.device.type == "cuda":
        torch.Generator(device=trainer.algorithm.device).set_state(rng["cuda"].cpu())
    normalizers = payload["normalizer_by_rank"][rank]
    expected = _policy_normalizers(policy)
    _validate_state_layout(expected, normalizers, "rank normalizer")
    environment_states = payload["environment_state_by_rank"]
    if (
        not isinstance(environment_states, list)
        or len(environment_states) != world_size
    ):
        raise ValueError(
            "Checkpoint environment state must contain one entry per rank."
        )
    environment_state = environment_states[rank]
    if environment_state is not None:
        validate = getattr(trainer.env, "validate_training_state", None)
        load = getattr(trainer.env, "load_training_state", None)
        if not callable(validate) or not callable(load):
            raise ValueError("Environment cannot restore checkpoint training state.")
        validate(environment_state)
    elif callable(getattr(trainer.env, "get_training_state", None)):
        unavailable.append("environment training state")
    normalizer = getattr(trainer, "observation_normalizer", None)
    saved_normalizer = payload.get("observation_normalizer")
    if (normalizer is None) != (saved_normalizer is None):
        raise ValueError(
            "Checkpoint observation normalization differs from the trainer."
        )
    if normalizer is not None:
        expected = normalizer.state_dict()
        if float(saved_normalizer["count"]) <= 0:
            raise ValueError(
                "Checkpoint observation normalizer count must be positive."
            )
        for key in ("mean", "var", "normalize_mask"):
            if saved_normalizer[key].shape != expected[key].shape:
                raise ValueError(
                    f"Checkpoint observation_normalizer.{key} shape differs."
                )
        if not torch.equal(
            saved_normalizer["normalize_mask"].cpu(), expected["normalize_mask"].cpu()
        ):
            raise ValueError("Checkpoint observation normalization mask differs.")
    trainer.algorithm.validate_state_dict(payload, resume_scheduler=scheduler)
    return unavailable


def _validate_saved_files(trainer: Any) -> None:
    """Check the last successful local save before writing or reusing it."""
    if getattr(trainer, "_last_saved_update", None) is None:
        return
    path = Path(trainer.latest_checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Previously saved latest checkpoint is missing: {path}"
        )
    run = getattr(trainer, "_checkpoint_run", None)
    if run is not None:
        from embodichain.learning.rl.policy_evaluation.manifest import RunManifest

        RunManifest.load(run)


def _save(trainer: Any, path: str | Path, extra: Mapping[str, Any]) -> str:
    """Collect local state on all ranks; rank zero owns files and callbacks."""
    distributed = getattr(trainer, "distributed", False)
    rank = getattr(trainer, "rank", 0)
    policy = getattr(trainer.policy, "module", trainer.policy)
    error = None
    local = None
    try:
        if rank == 0:
            _validate_saved_files(trainer)
        local = {
            "rng": _capture_rng(trainer.algorithm.device),
            "normalizer": _policy_normalizers(policy),
        }
        get_state = getattr(trainer.env, "get_training_state", None)
        local["environment"] = get_state() if callable(get_state) else None
    except Exception as exc:
        error = exc
    _sync_errors(error, distributed)
    ranks = [local]
    if distributed:
        ranks = [None] * trainer.world_size
        torch.distributed.all_gather_object(ranks, local)
    error = None
    if rank == 0:
        try:
            best = trainer.best_checkpoint_path
            payload = {
                "schema_version": _SCHEMA_VERSION,
                "metadata": _metadata(trainer),
                "world_size": len(ranks),
                "rng_by_rank": [value["rng"] for value in ranks],
                "normalizer_by_rank": [value["normalizer"] for value in ranks],
                "environment_state_by_rank": [value["environment"] for value in ranks],
                "global_step": trainer.global_step,
                "num_updates": trainer.num_updates,
                "policy": policy.state_dict(),
                **trainer.algorithm.state_dict(),
                "best_eval_value": trainer.best_eval_value,
                "best_checkpoint": (
                    os.path.relpath(best, Path(path).parent) if best else None
                ),
                **extra,
            }
            _atomic_write(path, lambda stream: torch.save(payload, stream))
            previous = trainer.latest_checkpoint_path
            trainer.latest_checkpoint_path = str(path)
            try:
                callback = getattr(trainer, "_checkpoint_callback", None)
                if callback is not None:
                    callback(trainer.get_summary())
            except Exception:
                trainer.latest_checkpoint_path = previous
                raise
        except Exception as exc:
            error = exc
    _sync_errors(error, distributed)
    trainer._last_saved_update = trainer.num_updates
    return str(path)


def _load(trainer: Any, path: str | Path, scheduler: str) -> dict[str, Any]:
    distributed = getattr(trainer, "distributed", False)
    payload = None
    error = None
    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        unavailable = _validate(trainer, payload, scheduler, path)
    except Exception as exc:
        error = exc
    _sync_errors(error, distributed)
    error = None
    try:
        policy = getattr(trainer.policy, "module", trainer.policy)
        policy.load_state_dict(payload["policy"])
        trainer.algorithm._load_state_dict(payload, resume_scheduler=scheduler)
        rank = getattr(trainer, "rank", 0)
        policy.load_state_dict(payload["normalizer_by_rank"][rank], strict=False)
        normalizer = getattr(trainer, "observation_normalizer", None)
        if normalizer is not None:
            normalizer.load_state_dict(payload["observation_normalizer"])
        trainer.global_step = int(payload["global_step"])
        trainer.num_updates = int(payload["num_updates"])
        trainer.best_eval_value = payload["best_eval_value"]
        trainer.best_checkpoint_path = None
        trainer.latest_checkpoint_path = str(path)
        trainer._last_saved_update = None
        context = getattr(trainer, "_checkpoint_context", None)
        original = payload["metadata"].get("context") or {}
        if context is not None and "gym" in context and "gym" in original:
            # Retain the source identity across successive snapshot-based resumes.
            restored_gym = deepcopy(original["gym"])
            context["gym"] = (
                _normalize_gym_identity(restored_gym)
                if isinstance(restored_gym, Mapping)
                else restored_gym
            )
        environment_states = payload["environment_state_by_rank"]
        if environment_states[rank] is not None:
            trainer.env.load_training_state(environment_states[rank])
        if hasattr(trainer.collector, "obs_td"):
            trainer.collector.obs_td = trainer.collector._reset_env()
            trainer.curr_ret.zero_()
            trainer.curr_len.zero_()
        else:
            trainer.collector._observation = None
            trainer._episode_return.zero_()
            trainer._episode_length.zero_()
        trainer.ret_window.clear()
        trainer.len_window.clear()
    except Exception as exc:
        error = exc
    _sync_errors(error, distributed)
    error = None
    try:
        _restore_rng(
            payload["rng_by_rank"][getattr(trainer, "rank", 0)],
            trainer.algorithm.device,
        )
    except Exception as exc:
        error = exc
    _sync_errors(error, distributed)
    if unavailable and getattr(trainer, "rank", 0) == 0:
        warnings.warn(
            "Checkpoint cannot validate " + ", ".join(unavailable),
            UserWarning,
            stacklevel=3,
        )
    return payload


def _resolve_resume(resume: str | Path | None, run: str | Path | None) -> Path | None:
    if resume is None:
        if run is not None:
            raise ValueError("--run requires --resume latest or best.")
        return None
    if str(resume) in {"latest", "best"}:
        if run is None:
            raise ValueError("--resume latest/best requires --run.")
        from embodichain.learning.rl.policy_evaluation.manifest import RunManifest

        manifest = RunManifest.load(run, check_files=False)
        path = manifest.checkpoints.get(str(resume))
        if path is None:
            raise FileNotFoundError(
                f"Run manifest has no {resume} checkpoint: {manifest.root}"
            )
    else:
        if run is not None:
            raise ValueError("--run is only used with --resume latest/best.")
        path = Path(resume).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Resume checkpoint ({resume}) does not exist: {path}")
    print(f"Resume checkpoint: {path}")
    return path
