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

"""Stage an opt-in MuJoCo Warp 3.17 overlay without editing the installed package."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
from pathlib import Path
import shutil

__all__ = ["prepare"]

_DIGEST = "ee41b6a91c3d70e2567481f1b0567af853c4b19e20935da1e8f9fe59857e04f3"
_ENTRY = "@event_scope\ndef make_constraint("
_HOOK = "      det_atomics = bool(m.opt.deterministic & types.DeterminismType.ATOMICS)"
_LAUNCH = """      if m.opt.deterministic & types.DeterminismType.CONSTRAINT:
        if m.is_sparse or has_flex:
          raise ValueError("Ordered contacts require dense rigid constraints")
        wp.launch(_order_dense_contacts, dim=d.nworld, inputs=[
          d.ne,d.nf,d.nl,d.nefc,d.njmax,d.contact.geom,d.contact.pos,d.contact.dist,
          d.efc.id,d.contact.efc_address])
"""


def prepare(directory: Path) -> Path:
    """Create a fresh local package and reject unrecognized solver versions."""
    spec = importlib.util.find_spec("mujoco_warp")
    if not spec or not spec.origin:
        raise ImportError("Install mujoco-warp 3.17.0 before preparing the overlay")
    src = Path(spec.origin).resolve().parent
    raw = (src / "_src" / "constraint.py").read_bytes()
    if hashlib.sha256(raw).hexdigest() != _DIGEST:
        raise ValueError("Expected the unmodified mujoco-warp 3.17.0 constraint source")
    text = raw.decode()
    if text.count(_ENTRY) != 1 or text.count(_HOOK) != 1:
        raise ValueError("Unexpected contact builder layout")
    path = directory.resolve() / "mujoco_warp"
    if path.is_relative_to(src):
        raise ValueError("Use an output directory outside the installed package")
    shutil.copytree(
        src, path, ignore=shutil.ignore_patterns("__pycache__", "test_data")
    )
    shutil.copyfile(
        Path(__file__).with_name("_contact_order.py"),
        path / "_src" / "_ec_contact_order.py",
    )
    imp = "from mujoco_warp._src._ec_contact_order import _order_dense_contacts\n\n"
    (path / "_src" / "constraint.py").write_text(
        text.replace(_ENTRY, imp + _ENTRY).replace(_HOOK, _LAUNCH + _HOOK)
    )
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(prepare(parser.parse_args().directory))
