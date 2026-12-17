# ----------------------------------------------------------------------------
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ----------------------------------------------------------------------------

"""Build the Robots gallery from presentation metadata and the bundled registry."""

from __future__ import annotations

import runpy
from collections import Counter
from pathlib import Path
from typing import TYPE_CHECKING

import yaml
from jinja2 import Environment, FileSystemLoader, StrictUndefined
from sphinx.errors import ExtensionError

if TYPE_CHECKING:
    from sphinx.application import Sphinx

__all__ = ["robot_redirects", "setup"]

_SOURCE = Path(__file__).resolve().parents[1] / "source"
_BASE = "resources/robot"
_CATALOG = _SOURCE / _BASE / "catalog.yaml"
_TEMPLATE = _SOURCE / "_templates/robot_catalog.md.jinja"
_REGISTRY = (
    _SOURCE.parents[1] / "extensions/src/embodichain/extensions/robots/_catalog.py"
)
_MARKER = "<!-- robot-catalog -->"


def robot_redirects() -> dict[str, str]:
    """Map former vendor and model pages directly to the first relevant model."""
    redirects = {
        f"{_BASE}/{guide}": f"guides/{guide}"
        for guide in ("dual_arm", "parallel_jaw_grippers", "locomotion")
    }
    redirects.update(
        {
            f"{_BASE}/end_effectors": "resources/end_effectors",
            f"{_BASE}/robotiq/assets": "resources/end_effectors#robotiq-shared",
            f"{_BASE}/robotiq/robotiq_2f85": "resources/end_effectors#robotiq-standalone",
        }
    )
    for slug, category in yaml.safe_load(_CATALOG.read_text()).items():
        for model in category["models"]:
            target = f"{_BASE}/{slug}#robot-{model['anchor']}"
            vendor = model["notes"].split("/")[0]
            redirects.setdefault(f"{_BASE}/{vendor}/index", target)
            for field in ("notes", "compatibility"):
                if field in model:
                    redirects.setdefault(f"{_BASE}/{model[field]}", target)
    return redirects


def _preset(name: str, spec: dict) -> dict:
    variants = spec.get("variants", {})
    required = next(iter(variants)) if variants and "dof" not in spec else None
    return {
        "name": name,
        "config": spec["class_path"].split(":")[-1],
        "dof": variants[required]["dof"] if required else spec["dof"],
        "variants": list(variants),
        "default": spec.get("default_variant"),
        "required": required,
    }


def _render(app: Sphinx, docname: str, source: list[str]) -> None:
    if not docname.startswith(_BASE + "/") or _MARKER not in source[0]:
        return
    for path in (_CATALOG, _REGISTRY, _TEMPLATE):
        app.env.note_dependency(str(path))
    categories = yaml.safe_load(_CATALOG.read_text())
    # The bundled catalog is pure metadata. Importing the runtime requires a GPU installation.
    registry = runpy.run_path(str(_REGISTRY))["ROBOT_CONFIGS"]
    expected = set(registry) - set(registry["URRobot"]["variants"])
    listed = Counter()
    slug = docname.split("/")[-1]
    groups = {}
    for key, category in categories.items():
        category["count"] = sum(len(model["presets"]) for model in category["models"])
        for model in category["models"]:
            listed.update(model["presets"])
            portrait = _SOURCE / "_static/robots" / model["image"]
            if not portrait.is_file():
                raise ExtensionError(f"Missing robot portrait: {portrait}")
            if model["anchor"] == category["cover"]:
                category["image"] = model["image"]
            if key != slug:
                continue
            model["specs"] = [
                _preset(name, registry[name]) for name in model["presets"]
            ]
            model["details"] = []
            for field in ("notes", "compatibility"):
                if field in model:
                    path = _CATALOG.parent / (model[field] + ".md")
                    app.env.note_dependency(str(path))
                    model["details"].append(path.read_text().strip())
            groups.setdefault(model.get("group", model["brand"]), []).append(model)
    if listed != Counter(expected):
        raise ExtensionError(
            f"Check {_CATALOG}: missing {expected - listed.keys()}, "
            f"extra or duplicated {dict(listed - Counter(expected))}"
        )
    template = Environment(
        loader=FileSystemLoader(_TEMPLATE.parent),
        undefined=StrictUndefined,
    ).get_template(_TEMPLATE.name)
    source[0] = source[0].replace(
        _MARKER, template.render(categories=categories, groups=groups, current=slug)
    )


def setup(app: Sphinx) -> dict[str, bool]:
    """Expand the catalog before MyST parses headings, examples and cross-references."""
    app.connect("source-read", _render)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
