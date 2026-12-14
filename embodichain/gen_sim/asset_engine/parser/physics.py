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

__all__: list[str] = []

from embodichain.gen_sim.services.runtime import GenSimServices, service_entry


import json
from copy import deepcopy
from pathlib import Path
from typing import Dict, Any, List

from embodichain.gen_sim.asset_engine.core.asset import Asset
from embodichain.gen_sim.asset_engine.parser.base import AssetParser
from embodichain.gen_sim.asset_engine.parser._physics_inference import (
    DEFAULT_RIGID_PHYSICS,
    DEFAULT_SOFTBODY_PHYSICS,
    infer_physics,
)
from embodichain.gen_sim.asset_engine.utils.simready_utils import (
    process_mesh,
    delete_rendered_pngs,
)


def _load_simready_finalize_config() -> dict:
    config_path = Path(__file__).resolve().parents[1] / "configs" / "gen_config.json"
    with config_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    return cfg.get("mesh_processing", {}).get("simready_finalize", {})


SIMREADY_FINALIZE_CONFIG = _load_simready_finalize_config()


class PhysicsParser(AssetParser):
    """
    Physics inference & completion parser.
    """

    name = "physics"

    def __init__(self, *, services: GenSimServices | None = None) -> None:
        super().__init__()
        self._services = services

    @service_entry
    def parse(
        self, asset: Asset, asset_root: Path, *, services: GenSimServices | None = None
    ) -> None:
        services = self._services or services
        self._ensure_sections(asset)
        self._simready_process(asset, asset_root, services=services)
        self._infer_physics(asset, services=services)
        self._ensure_properties(asset)
        self._update_simulation_status(asset)

    def _ensure_sections(self, asset: Asset) -> None:
        asset.physics.setdefault("mode", None)
        asset.physics.setdefault("properties", {})
        asset.physics.setdefault("source", None)
        asset.physics.setdefault("confidence", None)

        asset.simulation["sim_ready"].setdefault("is_sim_ready", False)
        asset.simulation["sim_ready"].setdefault("sim_ready_path", None)
        asset.simulation.setdefault("blockers", [])

    def _simready_process(
        self, asset: Asset, asset_root: Path, *, services: GenSimServices
    ) -> None:

        # mesh_path = asset_root / asset.asset_data.get("path")
        archive_dir = asset_root / "asset_archive"
        src_name = str(asset.identity.get("source_file"))
        mesh_path = next(archive_dir.rglob(src_name), None)

        out_path = asset_root / "asset_simready"

        result = process_mesh(
            mesh_path,
            "asset",
            extra_text=str(asset.ingest_info["extra_info"].get("simready_info", "")),
            out_dir=out_path,
            res=int(SIMREADY_FINALIZE_CONFIG.get("render_resolution", 1024)),
            services=services,
        )
        print(result)
        semantics_generated = {}
        semantics_generated["object_name_generated"] = result["semantics_result"][
            "object_name"
        ]
        semantics_generated["semantic_tag_generated"] = result["semantics_result"][
            "semantic_tag"
        ]
        semantics_generated["description_generated"] = result["semantics_result"][
            "description"
        ]
        semantics_generated["primary_materials_generated"] = result["semantics_result"][
            "primary_materials"
        ]
        asset.semantics.update(semantics_generated)
        delete_rendered_pngs(out_path)
        asset.simulation["sim_ready"]["is_sim_ready"] = True
        sim_ready_path = asset_root / "asset_simready" / "asset_simready.glb"
        rel_path = sim_ready_path.relative_to(asset_root)
        asset.simulation["sim_ready"]["sim_ready_path"] = str(rel_path)
        return

    def _infer_physics(self, asset: Asset, *, services: GenSimServices) -> None:
        if asset.physics.get("mode"):
            return

        description = (
            asset.semantics.get("description")
            or asset.semantics.get("description_generated")
            or ""
        ).strip()

        try:
            result = infer_physics(description, services=services)
            asset.physics["mode"] = result["mode"]
            asset.physics["properties"] = {
                "mode": result["mode"],
                "data": result["properties"],
            }
            asset.physics["source"] = "generative"
            asset.physics["confidence"] = result["confidence"]

        except Exception:
            mode = self._fallback_mode(asset)
            asset.physics["mode"] = mode
            asset.physics["properties"] = {
                "mode": mode,
                "data": self._default_properties(mode),
            }
            asset.physics["source"] = "default"
            asset.physics["confidence"] = 0.0

    def _fallback_mode(self, asset: Asset) -> str:
        if asset.asset_data.get("type") == "articulation":
            return "articulation"
        return "rigid"

    def _default_properties(self, mode: str) -> Dict[str, Any]:
        if mode == "rigid":
            return deepcopy(DEFAULT_RIGID_PHYSICS)
        if mode == "softbody":
            return deepcopy(DEFAULT_SOFTBODY_PHYSICS)
        return {}

    def _ensure_properties(self, asset: Asset) -> None:
        props = asset.physics.get("properties", {})
        if not props or not props.get("data"):
            mode = asset.physics.get("mode")
            asset.physics["properties"] = {
                "mode": mode,
                "data": self._default_properties(mode),
            }
            asset.physics["source"] = "default"

    def _update_simulation_status(self, asset: Asset) -> None:
        blockers: List[str] = []

        if not asset.physics.get("mode"):
            blockers.append("missing_physics_mode")

        props = asset.physics.get("properties", {})
        if not props.get("data"):
            blockers.append("missing_physics_properties")

        asset.simulation["blockers"] = blockers
        # asset.simulation["sim_ready"] = len(blockers) == 0
