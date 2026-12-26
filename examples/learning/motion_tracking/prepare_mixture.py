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

"""Convert reference data or build a mixed training and held-out motion corpus."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from embodichain.data_pipeline.datasets._motion_corpus import build_corpus, pack_party
from embodichain.extensions.robots._motion import load_tracking_profile

__all__: list[str] = []


def main() -> None:
    """Build CPU-only motion archives without changing the source data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", required=True, help="Robot profile with input joint order"
    )
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--party-glob", help="Pack matching PartyMimic clips from the input root"
    )
    mode.add_argument(
        "--config", type=Path, help="YAML with named training and held-out sources"
    )
    parser.add_argument(
        "--selection",
        type=Path,
        help="Reuse the split and selected clips of a reference corpus",
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    joints = load_tracking_profile(args.profile).joint_names
    if args.party_glob:
        if args.selection:
            parser.error("--selection requires --config")
        pack_party(sorted(args.root.glob(args.party_glob)), joints, args.output)
        return
    manifest = build_corpus(
        yaml.safe_load(args.config.read_text()),
        args.root,
        args.output,
        joints,
        selection=args.selection,
    )
    for key in ("train", "heldout"):
        print(key, len(manifest[key]["clips"]), manifest[key]["content_digest"])


if __name__ == "__main__":
    main()
