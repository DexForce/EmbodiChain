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

import uuid
from typing import TYPE_CHECKING, Protocol, Sequence, runtime_checkable

import dexsim
import numpy as np
import torch
import warp as wp
from tensordict import TensorDict

from ..base_sensor import BaseSensor, SensorCfg
from ._warp.scatter import (
    reduce_normal_impulses,
    scatter_contact_rows,
    scatter_contact_rows_with_loss,
)
from .history import ContactHistory
from embodichain.utils import configclass, logger
from embodichain.utils.device_utils import current_warp_stream

if TYPE_CHECKING:
    from dexsim.scene import (
        ContactActorInfo,
        ContactBuffer,
        ContactQuery,
        ContactQueryCapabilities,
    )

    from embodichain.lab.sim.sim_manager import SimulationManager

__all__ = [
    "ArticulationContactFilterCfg",
    "ContactSensor",
    "ContactSensorCfg",
    "ContactSamplingObserver",
]


@runtime_checkable
class ContactSamplingObserver(Protocol):
    """Observe sensor sampling boundaries without stepping or issuing commands.

    A sensor owns named observer registrations per instance. Tokens returned by
    ``before_sample`` correlate one source stamp with its completed sample;
    observers own token interpretation, storage bounds and failure reporting.
    Hooks execute outside the sensor's internal CUDA capture.
    """

    def begin_control_step(self) -> None:
        """Observe a new control interval after sensor counters are cleared."""
        ...

    def before_sample(self) -> object:
        """Capture a source stamp before processing this physics-step sample."""
        ...

    def after_sample(self, dt: float, token: object) -> None:
        """Observe the sampled buffer after device work finishes.

        Args:
            dt: Physics interval represented by this sample, in seconds.
            token: The same observer's corresponding before-sample token.
        """
        ...

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """Reset selected observer rows after the sensor's own reset.

        Args:
            env_ids: Native environment rows, or None for the complete batch.
        """
        ...


@configclass
class ContactSensorCfg(SensorCfg):
    """Configuration class for contact sensors.

    This class defines the configuration for contact sensors that detect
    collisions between rigid bodies and articulation links.
    """

    rigid_uid_list: list[str] = []
    """rigid body contact filter configs"""

    articulation_cfg_list: list[ArticulationContactFilterCfg] = []
    """articulation link contact filter configs"""

    filter_need_both_actor: bool = True
    """Whether to filter contact only when both actors are in the filter list."""

    max_contacts_per_env: int = 64
    """Maximum number of contacts per environment the sensor can handle."""

    sensor_type: str = "ContactSensor"


@configclass
class ArticulationContactFilterCfg:
    """Configuration for filtering contacts from an articulation's links.

    This class defines which articulation and which links to monitor
    for contact events.
    """

    articulation_uid: str = ""
    """Articulation unique identifier."""

    link_name_list: list[str] = []
    """link names in the articulation whose contacts need to be filtered."""

    @classmethod
    def from_dict(
        cls, init_dict: dict[str, str | list[str]]
    ) -> "ArticulationContactFilterCfg":
        """Initialize the configuration from a dictionary.

        Args:
            init_dict: Dictionary containing configuration parameters.

        Returns:
            ArticulationContactFilterCfg: The initialized configuration.
        """
        cfg = cls()
        for key, value in init_dict.items():
            if hasattr(cfg, key):
                setattr(cfg, key, value)
            else:
                logger.log_warning(f"Key '{key}' not found in {cls.__name__}.")
        return cfg


class ContactSensor(BaseSensor):
    """Sensor to get contacts from rigid bodies and articulation links.

    The sensor preserves every backend-emitted contact row that passes the
    backend's positive-impulse filter. Geometry-only Newton solvers retain all
    candidate rigid-contact rows. Mixed DexUni reports preserve measured
    MuJoCo rows alongside geometry-only rows. Inspect ``impulse_valid`` and
    ``friction_valid`` per row before interpreting the reported quantities.
    Repeated updates within one completed physics step
    reuse the sample, unless the query's topology changes or the sensor resets.
    """

    SUPPORTED_DATA_TYPES = [
        "position",
        "normal",
        "friction",
        "impulse",
        "distance",
        "user_ids",
        "is_valid",
        "impulse_valid",
        "friction_valid",
    ]

    def __init__(
        self,
        config: ContactSensorCfg,
        device: torch.device = torch.device("cpu"),
        *,
        owner: "SimulationManager | None" = None,
    ) -> None:
        if owner is None:
            from embodichain.lab.sim.sim_manager import SimulationManager

            owner = SimulationManager.get_instance()
        self._sim = owner

        self.item_user_ids: torch.Tensor | None = None
        """Backend-neutral actor IDs selected by the contact query."""

        self.item_env_ids: torch.Tensor | None = None
        """Environment IDs of the selected contact actors."""

        self.item_user_env_ids_map: torch.Tensor | None = None
        """Compatibility map from contact actor ID to environment ID."""

        self._visualizer: dexsim.models.PointCloud | None = None
        """contact point visualizer. Default to None"""
        self.device = device
        self.cfg = config
        self._query: ContactQuery | None = None
        self._empty_contact_buffer: ContactBuffer | None = None
        self._metadata_actor_table: tuple[ContactActorInfo, ...] | None = None
        self._metadata_selected_ids: tuple[int, ...] | None = None

        # Interval/latest rows share storage for one evidence-counter readback.
        # The last column is query-wide; preceding columns are per-environment.
        self._loss_counters = torch.zeros(
            (2, owner.num_envs + 1), dtype=torch.int32, device=device
        )
        self._query_dropped_count = self._loss_counters[0, -1:]
        self._scatter_dropped_count = self._loss_counters[0, :-1]
        self._latest_query_dropped_count = self._loss_counters[1, -1:]
        self._sample_scatter_dropped_count = self._loss_counters[1, :-1]
        self._latest_loss_counters = self._loss_counters[1]
        self._histories: dict[str, ContactHistory] = {}
        self._sampling_observers: dict[str, ContactSamplingObserver] = {}
        self._sample_graph = None
        self._sample_graph_key = None
        self._sample_stream = None
        self._sample_torch_stream = None
        self._last_update_key: tuple[int, int, int] | None = None
        self._last_history_key: tuple[int, int, int] | None = None
        self._last_contact_buffer: ContactBuffer | None = None
        self._sample_ready_stream: torch.cuda.Stream | None = None
        self._num_contacts_per_env: torch.Tensor | None = None
        self._reduce_cmd_cache: tuple[tuple[Any, ...], Any] | None = None
        """Number of contacts per environment."""

        super().__init__(config, device, num_instances=owner.num_envs)

    def destroy(self) -> None:
        """Release query and sampling resources before the owning Scene closes.

        Complete the recorded producer before dropping borrowed native views.
        Repeated destruction is safe. Previously returned observation/history
        tensors retain their owned storage; further sampling needs a new sensor.
        """
        if self._sample_ready_stream is not None:
            self._sample_ready_stream.synchronize()
        self._sample_ready_stream = None
        self._reduce_cmd_cache = None
        self._sample_graph = None
        self._sample_graph_key = None
        self._sample_stream = None
        self._sample_torch_stream = None
        self._last_contact_buffer = None
        self._empty_contact_buffer = None
        self._metadata_actor_table = None
        self._metadata_selected_ids = None
        if self._query is not None:
            close = getattr(self._query, "close", None)
            if callable(close):
                close()
        self._query = None
        self._last_update_key = None
        self._last_history_key = None
        self._sampling_observers.clear()
        self._histories.clear()
        if self._visualizer is not None:
            self._visualizer.clear()
            self._visualizer = None
        self._sim = None

    @property
    def max_total_contacts(self) -> int:
        """Get the maximum total number of contacts across all environments.

        Returns:
            int: Maximum total number of contacts.
        """
        return self.cfg.max_contacts_per_env * self.num_instances

    @property
    def total_current_contacts(self) -> int:
        """Get the current total number of contacts across all environments.

        Note:
            This method returns the total number of contacts detected in the most recent update.

        Returns:
            int: Total number of contacts.
        """
        assert self._num_contacts_per_env is not None
        return int(self._num_contacts_per_env.sum().item())

    @property
    def contact_capabilities(self) -> "ContactQueryCapabilities":
        """Capabilities reported by the active DexSim contact binding."""
        assert self._query is not None
        return self._query.capabilities

    def _build_sensor_from_config(
        self,
        config: ContactSensorCfg,
        device: torch.device,
    ) -> None:
        result = self._sim.spawn_result
        if result is None:
            raise RuntimeError("ContactSensor requires SimulationManager.prepare().")

        targets: list[object] = []
        for uid in config.rigid_uid_list:
            try:
                handles = self._sim._spawn_scene.handles(uid)
            except KeyError as exc:
                raise KeyError(f"Contact rigid-body UID not found: {uid!r}.") from exc
            if not handles:
                raise RuntimeError(f"Contact rigid body {uid!r} is not materialized.")
            targets.extend(handles)

        for articulation_cfg in config.articulation_cfg_list:
            uid = articulation_cfg.articulation_uid
            try:
                handles = self._sim._spawn_scene.handles(uid)
            except KeyError as exc:
                raise KeyError(f"Contact articulation UID not found: {uid!r}.") from exc
            if not handles:
                raise RuntimeError(f"Contact articulation {uid!r} is not materialized.")
            if not articulation_cfg.link_name_list:
                targets.extend(handles)
                continue
            for handle in handles:
                available = set(handle.get_link_names())
                missing = set(articulation_cfg.link_name_list) - available
                if missing:
                    raise ValueError(
                        f"Contact articulation {uid!r} has no links: {sorted(missing)}."
                    )
                targets.extend(
                    (handle, link_name) for link_name in articulation_cfg.link_name_list
                )

        if not targets:
            raise ValueError(
                "ContactSensor requires at least one rigid or link target."
            )

        self._query = result.create_contact_query(
            targets,
            match="all" if config.filter_need_both_actor else "any",
            capacity=self.max_total_contacts,
            capacity_per_env=config.max_contacts_per_env,
            device=device,
            frame="arena",
        )
        self._sync_filter_actor_metadata()

        num_envs = self.num_instances
        self._num_contacts_per_env = torch.zeros(
            num_envs, dtype=torch.int32, device=device
        )

        self._data_buffer = TensorDict(
            {
                "position": torch.zeros(
                    (num_envs, config.max_contacts_per_env, 3), device=device
                ),
                "normal": torch.zeros(
                    (num_envs, config.max_contacts_per_env, 3), device=device
                ),
                "friction": torch.zeros(
                    (num_envs, config.max_contacts_per_env, 3), device=device
                ),
                "impulse": torch.zeros(
                    (num_envs, config.max_contacts_per_env), device=device
                ),
                "distance": torch.zeros(
                    (num_envs, config.max_contacts_per_env), device=device
                ),
                "user_ids": torch.zeros(
                    (num_envs, config.max_contacts_per_env, 2),
                    dtype=torch.int32,
                    device=device,
                ),
                "is_valid": torch.zeros(
                    (num_envs, config.max_contacts_per_env),
                    dtype=torch.bool,
                    device=device,
                ),
                "impulse_valid": torch.zeros(
                    (num_envs, config.max_contacts_per_env),
                    dtype=torch.bool,
                    device=device,
                ),
                "friction_valid": torch.zeros(
                    (num_envs, config.max_contacts_per_env),
                    dtype=torch.bool,
                    device=device,
                ),
            },
            batch_size=[num_envs, config.max_contacts_per_env],
            device=device,
        )

    def _sync_filter_actor_metadata(self) -> None:
        assert self._query is not None
        # ContactQuery replaces these immutable tables when topology refreshes.
        # Avoid visiting every actor and copying metadata on every physics step.
        actors = self._query.actors
        actor_ids = self._query.selected_actor_ids
        if (
            actors is self._metadata_actor_table
            and actor_ids is self._metadata_selected_ids
        ):
            return
        self.item_user_ids = torch.as_tensor(
            actor_ids, dtype=torch.int32, device=self.device
        )
        self.item_env_ids = torch.as_tensor(
            [self._query.actor_info(actor_id).env_id for actor_id in actor_ids],
            dtype=torch.int32,
            device=self.device,
        )
        self.item_user_env_ids_map = torch.full(
            (max(actor_ids, default=-1) + 1,),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        if actor_ids:
            self.item_user_env_ids_map[self.item_user_ids.to(torch.long)] = (
                self.item_env_ids
            )
        self._metadata_actor_table = actors
        self._metadata_selected_ids = actor_ids

    def update(self, **kwargs) -> None:
        """Sample contacts once per physics step and query topology.

        Repeated calls reuse the scattered data and establish readiness on the
        caller's CUDA stream. Resetting sensor buffers permits a fresh read of
        the current backend snapshot without advancing contact history. This
        does not recompute contacts after physical state writes. A report
        invalidated by physics reset yields invalid rows until the next solve.
        Call outside caller-owned CUDA capture; graphs may consume get_data().

        Args:
            **kwargs: Additional keyword arguments for sensor update.
        """

        self._require_eager_sampling()
        self._wait_for_sample()
        key = self._contact_sample_key()
        if key == self._last_update_key:
            return
        buffer = self._fetch_contacts()
        if not self.requires_substep_update:
            self._query_dropped_count.copy_(buffer.dropped_count_device)
            self._scatter_dropped_count.copy_(self._sample_scatter_dropped_count)
        self._last_update_key = key
        self._last_contact_buffer = buffer
        self._record_sample_stream()

    def _require_eager_sampling(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Contact sampling must run outside external CUDA capture. "
                "Sample eagerly before capture/replay, establish stream "
                "dependencies, and consume get_data() buffers inside the graph."
            )

    def _contact_sample_key(self) -> tuple[int, int, int]:
        """Consult public query metadata so topology refreshes cannot be skipped."""
        assert self._query is not None
        return (
            self._sim.physics_step_index,
            id(self._query.actors),
            id(self._query.selected_actor_ids),
        )

    def _wait_for_sample(self) -> None:
        if self._sample_ready_stream is not None:
            # Outer capture cannot depend on an uncaptured producer event.
            # The caller establishes dependencies before capture and replay.
            if torch.cuda.is_current_stream_capturing():
                return
            caller = torch.cuda.current_stream(self.device)
            if caller.cuda_stream != self._sample_ready_stream.cuda_stream:
                caller.wait_stream(self._sample_ready_stream)

    def _record_sample_stream(self) -> None:
        if self.device.type == "cuda" and not torch.cuda.is_current_stream_capturing():
            self._sample_ready_stream = torch.cuda.current_stream(self.device)

    def _fetch_contacts(self) -> ContactBuffer:
        buffer = self._read_contacts()
        self._scatter_contacts(buffer)
        return buffer

    def _read_contacts(self) -> ContactBuffer:
        assert self._query is not None
        try:
            if self.device.type == "cuda":
                buffer = self._query.fetch_solver_report_async()
            else:
                buffer = self._query.fetch_solver_report()
        except RuntimeError as error:
            # DexSim 0.6 has no public report-availability flag or dedicated
            # exception. Only this reset-time state is an empty observation;
            # unrelated query and device failures must still reach the caller.
            if str(error) != (
                "Contact state is unavailable after reset until the next World.update"
            ):
                raise
            if self._empty_contact_buffer is None:
                from dexsim.scene import ContactBuffer

                self._empty_contact_buffer = ContactBuffer.allocate(1, self.device)
            buffer = self._empty_contact_buffer
        if self.device.type == "cpu":
            buffer.device_counts[0] = buffer.count
            buffer.device_counts[1] = buffer.dropped_count
        self._sync_filter_actor_metadata()
        return buffer

    def _reduce_normal_impulses(
        self,
        actor_keys: torch.Tensor,
        actor_rows: torch.Tensor,
        out: torch.Tensor,
        solver_dt: float,
    ) -> None:
        """Reduce a task-owned force snapshot without materializing contact rows.

        This internal path is for consumers that need only normal forces and
        have no row-buffer or substep-history consumers in the current step.
        Sorted keys encode environment and actor identities. The solver
        report contains impulses for the last substep of duration ``solver_dt``.
        """
        self._require_eager_sampling()
        self._wait_for_sample()
        buffer = self._read_contacts()
        out.zero_()
        stream = current_warp_stream(self.device)
        inverse_dt = 1.0 / solver_dt
        out_flat = out.view(-1, 3)
        cache_key = None
        if (
            self.device.type == "cuda"
            and torch.is_inference_mode_enabled()
            and out_flat.is_contiguous()
            and out_flat.dtype == torch.float32
            and not out_flat.requires_grad
            and not out_flat.is_neg()
            and actor_keys.is_contiguous()
            and actor_rows.is_contiguous()
        ):
            cache_key = (
                buffer.capacity,
                buffer.data.data_ptr(),
                buffer.actor_ids.data_ptr(),
                buffer.env_ids.data_ptr(),
                buffer.quantity_valid.data_ptr(),
                buffer.count_device.data_ptr(),
                actor_keys.data_ptr(),
                actor_keys.numel(),
                actor_rows.data_ptr(),
                actor_rows.numel(),
                out_flat.data_ptr(),
                out_flat.shape[0],
                inverse_dt,
            )
        prev = getattr(self, "_reduce_cmd_cache", None)
        if cache_key is not None and prev is not None and prev[0] == cache_key:
            cmd = prev[1]
            if cmd is None:
                cmd = wp.launch(
                    reduce_normal_impulses,
                    dim=buffer.capacity,
                    inputs=[
                        wp.from_torch(buffer.data),
                        wp.from_torch(buffer.actor_ids),
                        wp.from_torch(buffer.env_ids),
                        wp.from_torch(buffer.quantity_valid),
                        wp.from_torch(buffer.count_device),
                        wp.from_torch(actor_keys),
                        wp.from_torch(actor_rows),
                        inverse_dt,
                        wp.from_torch(out_flat),
                    ],
                    device=str(self.device),
                    stream=stream,
                    record_cmd=True,
                )
                self._reduce_cmd_cache = (cache_key, cmd)
            cmd.launch(stream=stream)
        else:
            wp.launch(
                reduce_normal_impulses,
                dim=buffer.capacity,
                inputs=[
                    wp.from_torch(buffer.data),
                    wp.from_torch(buffer.actor_ids),
                    wp.from_torch(buffer.env_ids),
                    wp.from_torch(buffer.quantity_valid),
                    wp.from_torch(buffer.count_device),
                    wp.from_torch(actor_keys),
                    wp.from_torch(actor_rows),
                    inverse_dt,
                    wp.from_torch(out_flat),
                ],
                device=str(self.device),
                stream=stream,
            )
            self._reduce_cmd_cache = (
                (cache_key, None) if cache_key is not None else None
            )
        self._query_dropped_count.copy_(buffer.dropped_count_device)
        self._scatter_dropped_count.zero_()
        self._record_sample_stream()

    def _scatter_contacts(self, buffer: ContactBuffer) -> None:
        if self.device.type == "cpu":
            # A scalar CPU copy avoids a query-count branch on every scatter row.
            self._latest_query_dropped_count.copy_(buffer.dropped_count_device)
            kernel = scatter_contact_rows
        else:
            kernel = scatter_contact_rows_with_loss
        assert self._num_contacts_per_env is not None
        self._num_contacts_per_env.zero_()
        for name in ("is_valid", "impulse_valid", "friction_valid"):
            self._data_buffer[name].zero_()
        self._sample_scatter_dropped_count.zero_()
        quantity_valid = getattr(buffer, "quantity_valid", None)
        capabilities = self.contact_capabilities
        wp.launch(
            kernel=kernel,
            dim=buffer.capacity,
            inputs=[
                wp.from_torch(buffer.data),
                wp.from_torch(buffer.actor_ids),
                wp.from_torch(buffer.env_ids),
                wp.from_torch(self._num_contacts_per_env),
                self.cfg.max_contacts_per_env,
                *[
                    wp.from_torch(self._data_buffer[name])
                    for name in (
                        "position",
                        "normal",
                        "friction",
                        "impulse",
                        "distance",
                        "user_ids",
                        "is_valid",
                    )
                ],
                wp.from_torch(buffer.device_counts),
                wp.from_torch(self._latest_loss_counters),
                wp.from_torch(
                    quantity_valid
                    if quantity_valid is not None
                    else self._data_buffer["is_valid"]
                ),
                quantity_valid is not None,
                capabilities.impulse,
                capabilities.friction,
                wp.from_torch(self._data_buffer["impulse_valid"]),
                wp.from_torch(self._data_buffer["friction_valid"]),
            ],
            device=str(self.device),
            stream=current_warp_stream(self.device),
        )

    @property
    def dropped_contacts_mask(self) -> torch.Tensor:
        """Return environments whose contact evidence may have been truncated.

        Per-environment scatter overflow invalidates only that environment.
        Native query overflow has no environment attribution, so it invalidates
        every environment. The device-local result requires no host read.

        Returns:
            A new boolean tensor with one entry per environment.
        """
        return (self._scatter_dropped_count > 0) | (self._query_dropped_count > 0)

    @property
    def dropped_contacts(self) -> int:
        """Rows lost across the current control interval, or latest standalone update.

        This diagnostic reads device counters only when requested. Query overflow
        and per-environment scatter overflow are counted separately and summed.
        """
        return int(
            (self._query_dropped_count.sum() + self._scatter_dropped_count.sum()).item()
        )

    @property
    def latest_sample_dropped_contacts(self) -> int:
        """Return query and scatter loss from the latest sampled snapshot.

        Unlike interval counters, this diagnostic also covers standalone refreshes
        with observers attached. Reads respect the sampling stream and may
        synchronize device work. Selective reset retains query-wide loss.
        """
        self._wait_for_sample()
        return int(
            (
                self._latest_query_dropped_count.sum()
                + self._sample_scatter_dropped_count.sum()
            ).item()
        )

    @property
    def evidence_dropped_contacts(self) -> int:
        """Return the maximum interval/latest loss with one counter readback.

        The two diagnostics overlap and must not be added. Packed storage avoids
        separate GPU reductions and scalar synchronizations. Reduction uses int64
        on the host, matching the existing Torch integer sums. Counter reads wait
        for the producing stream; negative counters invalidate acquisition.
        """
        self._wait_for_sample()
        counters = self._loss_counters.cpu().numpy()
        if not counters.any():
            return 0
        if (counters < 0).any():
            raise ValueError("Contact dropped count must be nonnegative.")
        return int(counters.sum(axis=1, dtype=np.int64).max())

    def get_arena_pose(self, to_matrix: bool = False) -> torch.Tensor | None:
        """Not used.

        Args:
            to_matrix: If True, return the pose as a 4x4 transformation matrix.

        Returns:
            A tensor representing the pose of the sensor in the arena frame.
        """
        logger.log_error("`get_arena_pose` for contact sensor is not implemented yet.")
        return None

    def get_local_pose(self, to_matrix: bool = False) -> torch.Tensor | None:
        """Get the local pose of the camera.

        Args:
            to_matrix (bool): If True, return the pose as a 4x4 matrix. If False, return as a quaternion.

        Returns:
            torch.Tensor: The local pose of the camera.
        """
        logger.log_error("`get_local_pose` for contact sensor is not implemented yet.")

    def set_local_pose(
        self, pose: torch.Tensor, env_ids: Sequence[int] | None = None
    ) -> None:
        """Set the local pose of the camera.

        Note: The pose should be in the OpenGL coordinate system, which means the Y is up and Z is forward.

        Args:
            pose (torch.Tensor): The local pose to set, should be a 4x4 transformation matrix.
            env_ids (Sequence[int] | None): The environment IDs to set the pose for. If None, set for all environments.
        """
        logger.log_error("`set_local_pose` for contact sensor is not implemented yet.")

    def get_data(self) -> TensorDict:
        """Retrieve data from the sensor.

        Returns:
            Batched contact data. ``position`` is in the Arena frame;
            ``normal`` points from actor 0 toward actor 1; ``friction`` is
            tangential impulse on actor 0; ``impulse`` preserves the native
            scalar magnitude (total for Default CPU, normal otherwise);
            ``distance`` is signed separation;
            ``user_ids`` contains backend-neutral contact actor IDs; and
            ``is_valid`` marks rows populated by the latest update. Values in
            invalid rows are unspecified and may come from an earlier update.
            ``impulse_valid`` and ``friction_valid`` mark measured quantities
            per row; unavailable values are placeholders, not measured zeros.
            These flags may be true even when the aggregate capability is false
            for a mixed DexUni report.
        """
        return self._data_buffer

    def get_actor_info(self, actor_id: int) -> "ContactActorInfo":
        """Resolve an ID from the ``user_ids`` field to its Spawn identity."""
        assert self._query is not None
        return self._query.actor_info(actor_id)

    def get_actor_ids(
        self, uid: str, link_names: Sequence[str] | None = None
    ) -> torch.Tensor:
        """Resolve a scene entity's ordered contact IDs for every environment.

        Args:
            uid: Robot, articulation or rigid-object UID in the Spawn scene.
            link_names: Ordered articulation links; None selects the rigid actor.

        Returns:
            IDs shaped (environments, selected bodies). Global actors are broadcast.
        """
        assert self._query is not None
        handles = self._sim._spawn_scene.handles(uid)
        paths = {handle.path for handle in handles}
        names = (None,) if link_names is None else tuple(link_names)
        actors = {
            (actor.env_id, actor.link_name): actor.actor_id
            for actor in self._query.actors
            if actor.path in paths
        }
        rows = []
        for env_id in range(self.num_instances):
            row = []
            for name in names:
                key = (env_id, name) if (env_id, name) in actors else (-1, name)
                if key not in actors:
                    raise ValueError(
                        f"No contact actor for {uid}/{name} in row {env_id}."
                    )
                row.append(actors[key])
            rows.append(row)
        return torch.tensor(rows, device=self.device, dtype=torch.int32).reshape(
            self.num_instances, len(names)
        )

    def create_history(
        self,
        name: str,
        actor_ids: torch.Tensor,
        *,
        counterpart_ids: torch.Tensor | None = None,
        include_unknown_counterpart: bool = False,
        force_threshold: float = 0.0,
    ) -> ContactHistory:
        """Register a sensor-owned reduction with explicit counterpart filtering.

        Args:
            name: Unique history name within the sensor.
            actor_ids: Body IDs to monitor, in per-environment order.
            counterpart_ids: Allowed counterparts; None accepts all contacts.
            include_unknown_counterpart: Also accept unidentified query counterparts.
            force_threshold: Minimum contact force in newtons for timing events.

        Returns:
            History that automatically enables substep sampling and selected-row reset.
        """
        if name in self._histories:
            raise ValueError(f"Contact history {name!r} already exists.")
        history = ContactHistory(
            actor_ids,
            counterpart_ids=counterpart_ids,
            include_unknown_counterpart=include_unknown_counterpart,
            force_threshold=force_threshold,
        )
        self._histories[name] = history
        return history

    def add_sampling_observer(
        self, name: str, observer: ContactSamplingObserver
    ) -> None:
        """Register one instance-owned observer on the existing substep lifecycle.

        Args:
            name: Unique non-empty observer name within this sensor.
            observer: Read-only sampling observer with bounded, owned state.

        Raises:
            ValueError: If the name is empty or already registered.
            TypeError: If the observer does not implement the sampling port.
        """
        if type(name) is not str or not name or name != name.strip():
            raise ValueError("Sampling observer name must be a non-empty exact string.")
        if name in self._sampling_observers:
            raise ValueError(f"Sampling observer {name!r} already exists.")
        if not isinstance(observer, ContactSamplingObserver):
            raise TypeError("observer must implement ContactSamplingObserver.")
        self._sampling_observers[name] = observer

    def remove_sampling_observer(
        self,
        name: str,
        *,
        expected: ContactSamplingObserver | None = None,
    ) -> ContactSamplingObserver:
        """Detach a registered observer without changing contact histories.

        Args:
            name: Previously registered observer name.
            expected: Optional exact owner. A different current owner is retained.

        Returns:
            The detached observer; the caller retains its recorded data.

        Raises:
            ValueError: The current observer differs from ``expected``.
            KeyError: No observer is registered under this name.
        """
        current = self._sampling_observers[name]
        if expected is not None and current is not expected:
            raise ValueError("Sampling observer belongs to a different owner.")
        return self._sampling_observers.pop(name)

    @property
    def requires_substep_update(self) -> bool:
        """Whether this sensor participates in the physics-substep lifecycle."""
        return bool(self._histories or self._sampling_observers)

    def begin_control_step(self) -> None:
        """Start a new interval without discarding persistent contact timing."""
        self._wait_for_sample()
        self._query_dropped_count.zero_()
        self._scatter_dropped_count.zero_()
        for history in self._histories.values():
            history.begin_control_step()
        if self._sampling_observers:
            for observer in self._sampling_observers.values():
                observer.begin_control_step()

        self._record_sample_stream()

    def update_physics_step(self, dt: float) -> None:
        """Sample contacts and advance registered histories after physics.

        Args:
            dt: Elapsed physics time in seconds.
        """
        if dt <= 0:
            raise ValueError("Contact sampling dt must be positive.")
        self._require_eager_sampling()
        self._wait_for_sample()
        observers = self._sampling_observers
        key = self._contact_sample_key()
        if key == self._last_history_key:
            return
        # Keep the default history-only path free of observer snapshots and
        # generator allocation. Capture a stable subscription set only when used.
        tokens = None
        if observers:
            tokens = tuple(
                (observer, observer.before_sample())
                for observer in tuple(observers.values())
            )
        buffer = (
            self._last_contact_buffer
            if key == self._last_update_key
            else self._read_contacts()
        )
        assert buffer is not None
        self._sample_physics_contacts(buffer, dt)
        self._last_update_key = key
        self._last_history_key = key
        self._last_contact_buffer = buffer
        self._record_sample_stream()
        if tokens is not None:
            for observer, token in tokens:
                observer.after_sample(dt, token)

    @property
    def normal_impulse_available(self) -> bool:
        """Whether the reported scalar impulse is the signed-normal magnitude."""
        return not (self._sim.physics.name == "default" and self.device.type == "cpu")

    def get_impulse_duration(self, physics_dt: float) -> float:
        """Return the duration represented by the current solver's impulse.

        Args:
            physics_dt: Duration of one completed manager physics step, in seconds.

        Returns:
            Duration of the native impulse integration interval.
        """
        if getattr(getattr(self._sim, "physics", None), "name", None) == "newton":
            from dexsim.engine.newton_physics.backend_registry import get_newton_backend

            backend = get_newton_backend(self._sim._world)
            return physics_dt / max(int(backend.cfg.num_substeps), 1)
        return physics_dt

    def get_latest_contact_loss_mask(self) -> torch.Tensor:
        """Return per-environment loss, including query-wide overflow."""
        self._wait_for_sample()
        return (self._sample_scatter_dropped_count != 0) | (
            self._latest_query_dropped_count != 0
        )

    def _sample_physics_contacts(self, buffer: ContactBuffer, dt: float) -> None:
        """Run the reduction on the existing caller/capture stream boundary."""
        impulse_dt = self.get_impulse_duration(dt) if self._histories else dt
        if self.device.type != "cuda":
            self._sample_contacts(buffer, dt, impulse_dt)
            return
        key = (
            id(buffer),
            id(getattr(buffer, "quantity_valid", None)),
            self.contact_capabilities.impulse,
            self.contact_capabilities.friction,
            dt,
            impulse_dt,
            self.cfg.max_contacts_per_env,
            tuple(
                (
                    id(h),
                    h.force_threshold,
                    h.include_unknown_counterpart,
                    h.counterpart_ids is None,
                )
                for h in self._histories.values()
            ),
        )
        if self._sample_stream is None:
            self._sample_stream = wp.get_stream(str(self.device))
            self._sample_torch_stream = wp.stream_to_torch(self._sample_stream)
        caller = torch.cuda.current_stream(self.device)
        same_stream = caller.cuda_stream == self._sample_torch_stream.cuda_stream
        if not same_stream:
            self._sample_torch_stream.wait_stream(caller)
        with (
            wp.ScopedStream(self._sample_stream),
            torch.cuda.stream(self._sample_torch_stream),
        ):
            if key != self._sample_graph_key:
                self._sample_graph = None
                self._sample_graph_key = key
                # This real sample also compiles/warms every kernel. Do not
                # execute history updates twice while preparing capture.
                self._sample_contacts(buffer, dt, impulse_dt)
            else:
                if self._sample_graph is None:
                    with wp.ScopedCapture(stream=self._sample_stream) as capture:
                        self._sample_contacts(buffer, dt, impulse_dt)
                    self._sample_graph = capture.graph
                wp.capture_launch(self._sample_graph, stream=self._sample_stream)
        if not same_stream:
            caller.wait_stream(self._sample_torch_stream)

    def _sample_contacts(
        self, buffer: ContactBuffer, dt: float, impulse_dt: float
    ) -> None:
        self._scatter_contacts(buffer)
        self._query_dropped_count.add_(buffer.dropped_count_device)
        self._scatter_dropped_count.add_(self._sample_scatter_dropped_count)
        for history in self._histories.values():
            history._update_from_query(
                buffer,
                dt,
                impulse_dt=impulse_dt,
                impulse_available=self.contact_capabilities.impulse,
                friction_available=self.contact_capabilities.friction,
            )

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        """Clear contact samples and histories only for the selected rows.

        The next update may refresh the current backend snapshot. Clearing
        these buffers does not reset physics or invalidate a solved snapshot.

        Args:
            env_ids: Rows to reset. None selects every row.
        """
        ids = (
            None
            if env_ids is None
            else torch.as_tensor(env_ids, dtype=torch.long).to(
                self.device, non_blocking=True
            )
        )
        if ids is not None and ids.numel() == 0:
            return
        self._wait_for_sample()
        for value in (
            self._data_buffer["is_valid"],
            self._data_buffer["impulse_valid"],
            self._data_buffer["friction_valid"],
            self._num_contacts_per_env,
            self._scatter_dropped_count,
            self._sample_scatter_dropped_count,
        ):
            if ids is None:
                value.zero_()
            else:
                value.index_fill_(0, ids, 0)
        if env_ids is None:
            self._query_dropped_count.zero_()
            self._latest_query_dropped_count.zero_()
        for history in self._histories.values():
            history.reset(ids)
        if self._sampling_observers:
            for observer in self._sampling_observers.values():
                observer.reset(env_ids)

        self._last_update_key = None
        self._last_history_key = None
        self._last_contact_buffer = None
        self._record_sample_stream()

    def filter_by_user_ids(
        self, item_user_ids: torch.Tensor, env_ids: Sequence[int] | None = None
    ) -> TensorDict:
        """Filter contact report by backend-neutral contact actor IDs.

        Args:
            item_user_ids: Actor IDs from this sensor's ``user_ids`` field.
            env_ids: Environment IDs to filter. If None, filter all environments.

        Returns:
            data: A TensorDict containing only the filtered contacts for the specified environments.
        """
        env_ids_tensor = (
            torch.arange(self.num_instances, device=self.device)
            if env_ids is None
            else torch.as_tensor(list(env_ids), dtype=torch.long, device=self.device)
        )
        item_user_ids = item_user_ids.to(device=self.device, dtype=torch.int32)

        # Flatten data across all specified environments
        env_data = {
            "position": self._data_buffer["position"][env_ids_tensor].flatten(0, 1),
            "normal": self._data_buffer["normal"][env_ids_tensor].flatten(0, 1),
            "friction": self._data_buffer["friction"][env_ids_tensor].flatten(0, 1),
            "impulse": self._data_buffer["impulse"][env_ids_tensor].flatten(0, 1),
            "distance": self._data_buffer["distance"][env_ids_tensor].flatten(0, 1),
            "user_ids": self._data_buffer["user_ids"][env_ids_tensor].flatten(0, 1),
            "is_valid": self._data_buffer["is_valid"][env_ids_tensor].flatten(0, 1),
            "impulse_valid": self._data_buffer["impulse_valid"][env_ids_tensor].flatten(
                0, 1
            ),
            "friction_valid": self._data_buffer["friction_valid"][
                env_ids_tensor
            ].flatten(0, 1),
        }

        # Create valid mask (only slots up to _num_contacts_per_env are valid)
        num_envs_to_filter = len(env_ids_tensor)
        valid_mask = (
            torch.arange(self.cfg.max_contacts_per_env, device=self.device).expand(
                num_envs_to_filter, -1
            )
            < self._num_contacts_per_env[env_ids_tensor][:, None]
        )
        valid_mask = valid_mask.flatten()

        # Create user ID filter mask
        user_ids_flat = env_data["user_ids"]
        filter0_mask = torch.isin(user_ids_flat[:, 0], item_user_ids)
        filter1_mask = torch.isin(user_ids_flat[:, 1], item_user_ids)

        if self.cfg.filter_need_both_actor:
            filter_mask = torch.logical_and(filter0_mask, filter1_mask)
        else:
            filter_mask = torch.logical_or(filter0_mask, filter1_mask)

        # Combine valid and user ID filters
        combined_mask = torch.logical_and(valid_mask, filter_mask)

        if not bool(combined_mask.any()):
            # Return empty TensorDict if no matches
            return TensorDict(
                {
                    "position": torch.empty((0, 3), device=self.device),
                    "normal": torch.empty((0, 3), device=self.device),
                    "friction": torch.empty((0, 3), device=self.device),
                    "impulse": torch.empty((0,), device=self.device),
                    "distance": torch.empty((0,), device=self.device),
                    "user_ids": torch.empty(
                        (0, 2), dtype=torch.int32, device=self.device
                    ),
                    "is_valid": torch.empty((0,), dtype=torch.bool, device=self.device),
                    "impulse_valid": torch.empty(
                        (0,), dtype=torch.bool, device=self.device
                    ),
                    "friction_valid": torch.empty(
                        (0,), dtype=torch.bool, device=self.device
                    ),
                },
                batch_size=[0],
                device=self.device,
            )

        # Extract filtered data using the combined mask
        filtered_data = {key: value[combined_mask] for key, value in env_data.items()}

        return TensorDict(
            filtered_data,
            batch_size=[filtered_data["position"].shape[0]],
            device=self.device,
        )

    def set_contact_point_visibility(
        self,
        visible: bool = True,
        rgba: Sequence[float] | None = None,
        point_size: float = 3.0,
        env_ids: Sequence[int] | None = None,
    ) -> None:
        if env_ids is None:
            env_ids = range(self.num_instances)

        if visible:
            # Convert env_ids to tensor if needed
            env_ids_tensor = (
                torch.tensor(env_ids, device=self.device)
                if not isinstance(env_ids, torch.Tensor)
                else env_ids
            )

            # Get number of contacts for each environment
            num_contacts = self._num_contacts_per_env[env_ids_tensor]

            # Create mask for valid contacts across all environments
            # Shape: [num_envs, max_contacts_per_env]
            contact_mask = torch.arange(
                self.cfg.max_contacts_per_env, device=self.device
            ).unsqueeze(0) < num_contacts.unsqueeze(1)

            if not contact_mask.any():
                # No contacts to visualize
                if isinstance(self._visualizer, dexsim.models.PointCloud):
                    self._visualizer.clear()
                return

            # Extract contact positions for all specified environments
            # Shape: [num_envs, max_contacts_per_env, 3]
            contact_position_arena = self._data_buffer["position"][env_ids_tensor]

            # Get arena offsets and broadcast to match positions shape
            # Shape: [num_envs, 1, 3] -> [num_envs, max_contacts_per_env, 3]
            contact_offsets = self._sim.arena_offsets[env_ids_tensor].unsqueeze(1)

            # Convert to world coordinates and apply mask in one go
            contact_position_world = (contact_position_arena + contact_offsets)[
                contact_mask
            ]

            if self._visualizer is None:
                # create new visualizer
                temp_str = uuid.uuid4().hex
                self._visualizer = self._sim.get_env().create_point_cloud(name=temp_str)
            else:
                # update existing visualizer points
                self._visualizer.clear()
            rgba = rgba if rgba is not None else (0.8, 0.2, 0.2, 1.0)
            if len(rgba) != 4:
                logger.log_error(
                    f"Invalid rgba {rgba}, should be a sequence of 4 floats."
                )
            rgba = np.array(
                [
                    rgba[0],
                    rgba[1],
                    rgba[2],
                    rgba[3],
                ]
            )
            self._visualizer.add_points(
                points=contact_position_world.to("cpu").numpy(), color=rgba
            )
            self._visualizer.set_point_size(point_size)
        else:
            if isinstance(self._visualizer, dexsim.models.PointCloud):
                self._visualizer.clear()
