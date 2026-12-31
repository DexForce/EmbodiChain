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

"""Trace prepared collision inputs back to editable assets."""

from __future__ import annotations

import filecmp
from functools import cache
import inspect
from pathlib import Path
import re
from xml.etree import ElementTree as ET

from embodichain.data.constants import EMBODICHAIN_DEFAULT_DATA_ROOT
from embodichain.toolkits.urdf_assembly.name_normalizer import NameNormalizer

__all__ = []

_EXTRACT = Path(EMBODICHAIN_DEFAULT_DATA_ROOT).expanduser().resolve() / "extract"
_HUB = "https://huggingface.co/datasets/DexForceAI/embodichain_data"


def _archive(cls: type, source: str) -> str:
    """Resolve simple published descriptor forms; never infer a ZIP from its ID."""
    if not cls.__module__.startswith(
        ("embodichain.data.assets.", "embodichain.extensions.robots.")
    ):
        return ""
    namespace = cls.__init__.__globals__
    base = namespace.get("EMBODICHAIN_DOWNLOAD_PREFIX", "")
    if base.replace("hf-mirror.com", "huggingface.co") != f"{_HUB}/resolve/main/":
        return ""
    pairs = re.findall(
        r'os\.path\.join\(\s*EMBODICHAIN_DOWNLOAD_PREFIX,\s*(\w+|"\w+"),\s*"([\w.-]+\.(?:zip|glb))"',
        source,
    )
    if 'f"{EMBODICHAIN_DOWNLOAD_PREFIX}{filename}"' in source:
        if "prefix = type(self).__name__" in source:
            source = source.replace("{prefix}", cls.__name__)
        literal = re.search(r'filename = f?"(\w+/[\w.-]+\.zip)"', source)
        if literal:
            return literal[1]
        pairs += re.findall(r'filename = f"\{(\w+)\}/([\w.-]+\.zip)"', source)
    if len(pairs) != 1:
        return ""
    key, filename = pairs[0]
    directory = key.strip('"') if key.startswith('"') else namespace.get(key, "")
    return f"{directory}/{filename}" if re.fullmatch(r"\w+", directory) else ""


@cache
def _asset(prefix: str) -> dict | None:
    from embodichain.data.download import get_registry

    candidates = [
        (name, cls)
        for entries in get_registry().values()
        for name, cls in entries
        if getattr(cls, "cache_prefix", name)
        in (prefix, re.sub(r"V[0-9]+$", "", prefix))
    ]
    if len(candidates) != 1:
        return None
    name, cls = candidates[0]
    try:
        source = inspect.getsource(cls.__init__)
    except (OSError, TypeError):
        source = ""
    # Some robot bundles put a version suffix on the cache, not the asset ID.
    suffix = re.search(r'prefix = f"\{type\(self\)\.__name__\}(V\d+)"', source)
    if prefix != getattr(cls, "cache_prefix", name + (suffix[1] if suffix else "")):
        return None
    archive = _archive(cls, source) if source else ""
    return dict(
        asset_id=name,
        definition=inspect.getsourcefile(cls) or "",
        archive=archive,
        upload=f"{_HUB}/tree/main/{Path(archive).parent}" if archive else "",
    )


def _frame_inertia(link: ET.Element) -> bool:
    inertial = link.find("inertial")
    if inertial is None:
        return True
    # SO101's fixed gripper frame carries a 1e-9 kg placeholder.
    mass = inertial.find("mass")
    inertia = inertial.find("inertia")
    if mass is None or inertia is None:
        return False
    try:
        return 0 <= float(mass.attrib["value"]) <= 1e-9 and all(
            float(inertia.attrib[key]) == 0
            for key in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")
        )
    except (KeyError, ValueError):
        return False


def _frame_links(cfg) -> set[str]:
    """Find empty URDF frames. Newton can assign mass even to a bare frame."""
    path = getattr(cfg, "fpath", None) or getattr(
        getattr(cfg, "urdf_cfg", None), "fpath", None
    )
    if not path or Path(path).suffix.lower() != ".urdf":
        return set()
    try:
        model = ET.parse(Path(path).expanduser())
    except (ET.ParseError, OSError):
        return set()
    movable = {
        child.get("link")
        for joint in model.findall("joint")
        if joint.get("type") != "fixed"
        for child in joint.findall("child")
    }
    return {
        name
        for link in model.findall("link")
        if (name := link.get("name"))
        and name not in movable
        and link.find("visual") is None
        and link.find("collision") is None
        and _frame_inertia(link)
    }


def _asset_path(name: str) -> Path:
    """Resolve mesh and attachment IDs using the same registry as URDF composition."""
    from embodichain.data import get_data_path

    try:
        return Path(get_data_path(name)).resolve()
    except (AttributeError, KeyError, OSError, RuntimeError, ValueError) as exc:
        local = _EXTRACT / name
        if local.is_file():
            return local.resolve()
        raise ValueError(f"Cannot resolve collision asset {name!r}: {exc}") from exc


def _collisions(
    path: Path,
    link: str,
    prefix: str | None = None,
    case: str | None = None,
    *,
    root_links: list[str] | None = None,
) -> list[Path]:
    normalizer = NameNormalizer({"link": case or "original"})
    try:
        root = ET.parse(path)
    except (ET.ParseError, OSError):
        return []
    if root_links is not None:
        # An attachment can mount only selected subtrees of a larger URDF.
        parents = {
            joint.find("child").attrib["link"]: joint.find("parent").attrib["link"]
            for joint in root.findall("joint")
        }
        ancestor = link
        while ancestor not in root_links:
            if ancestor not in parents:
                return []
            ancestor = parents.pop(ancestor)
    for node in root.findall("link"):
        if normalizer.component_name("link", node.get("name", ""), prefix) != link:
            continue
        files = [path]
        for mesh in node.findall("collision/geometry/mesh"):
            name = mesh.get("filename", "")
            base = path.parent
            if name.startswith("package://"):
                package, _, name = name[10:].partition("/")
                base = next((p for p in path.parents if p.name == package), None)
            elif name.startswith("asset://"):
                files.append(_asset_path(name.removeprefix("asset://")))
                continue
            if base and name:
                files.append((base / name.removeprefix("file://")).resolve())
        return files
    return []


def _sources(cfg, link: str | None, owners: list[str]) -> dict:
    """Return the source component first, followed by assembled and owning files."""
    files = []
    assembly = getattr(cfg, "urdf_cfg", None)
    fpath = getattr(cfg, "fpath", None) or getattr(assembly, "fpath", None)
    if fpath:
        path = Path(fpath).expanduser().resolve()
        files = (
            _collisions(path, link) if link and path.suffix.lower() == ".urdf" else []
        )
        if files and assembly is not None:
            parts = getattr(assembly, "components", {})
            prefixes = NameNormalizer.resolve_component_prefixes(
                getattr(assembly, "component_prefix", None)
            )
            case = (getattr(assembly, "name_case", None) or {}).get("link")
            matches = []
            for key, part in parts.items():
                original = Path(part["urdf_path"]).resolve()
                if original == path:
                    continue
                source = _collisions(original, link, prefixes.get(key), case)
                if len(source) == len(files) and all(
                    a.is_file() and b.is_file() and filecmp.cmp(a, b, shallow=False)
                    for a, b in zip(source[1:], files[1:])
                ):
                    matches.append(source)
            if len(matches) == 1:
                files = matches[0] + files
        files = files or [path]
    if link:
        for attachment in getattr(cfg, "urdf_attachments", ()) or ():
            fragment = _asset_path(attachment["file_path"])
            source = _collisions(
                fragment, link, root_links=attachment.get("root_links")
            )
            if source:
                files = source + files
                break
    shape = getattr(cfg, "shape", None)
    source = getattr(cfg, "source", None)
    paths = [getattr(source, "file_path", None), getattr(shape, "fpath", None)]
    paths.extend(
        getattr(p.shape, "fpath", None) for p in getattr(shape, "parts", []) or []
    )
    files.extend(Path(p).expanduser().resolve() for p in paths if p)
    prefixes = dict.fromkeys(
        p.relative_to(_EXTRACT).parts[0]
        for p in files
        if p.is_relative_to(_EXTRACT) and p != _EXTRACT
    )
    files.extend(Path(p).resolve() for p in owners)
    return {
        "files": list(dict.fromkeys(map(str, files))),
        "assets": [a for prefix in prefixes if (a := _asset(prefix))],
    }
