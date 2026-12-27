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

"""Convert local references or build a standard or custom tracking dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml

from embodichain.data_pipeline.datasets.motion import build_corpus
from embodichain.data_pipeline.datasets.motion.sources import pack_clips
from embodichain.data_pipeline.datasets.motion.sources.party import (
    party_clips,
    party_recording,
)
from embodichain.data_pipeline.datasets.motion.sources.any4hdmi import benchmark_clips
from embodichain.extensions.robots._motion import load_motion_profile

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
        "--benchmark",
        action="store_true",
        help="Import an any4hdmi qpos test set from --root",
    )
    mode.add_argument(
        "--bones-list",
        type=Path,
        help="BONES-SEED v004 archive paths or catalog indices",
    )
    parser.add_argument(
        "--workers", type=int, default=3, help="BONES-SEED converter processes"
    )
    parser.add_argument(
        "--kungfu-qa",
        type=Path,
        help="Map KungfuAthlete cuts to original videos with PartyMimic qa.json",
    )
    mode.add_argument(
        "--preset",
        choices=("lafan1", "mixed", "bones_seed"),
        help="Build a pinned dataset from prepared sources",
    )
    mode.add_argument(
        "--config",
        type=Path,
        help="Custom YAML with train and optional heldout sources",
    )
    parser.add_argument(
        "--selection",
        type=Path,
        help="Reuse the split and selected clips of a reference corpus",
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    joints = load_motion_profile(args.profile).joint_names
    if args.selection and not (args.config or args.preset):
        parser.error("--selection requires --config or --preset")
    if args.kungfu_qa and not (args.party_glob or args.benchmark):
        parser.error("--kungfu-qa requires --party-glob or --benchmark")
    if args.bones_list:
        from embodichain.data_pipeline.datasets.motion.sources.bones_seed import (
            pack_bones,
        )

        pack_bones(args.root, args.bones_list, joints, args.output, args.workers)
        return
    if args.party_glob or args.benchmark:
        clips = (
            party_clips(sorted(args.root.glob(args.party_glob)))
            if args.party_glob
            else benchmark_clips(args.root, joints)
        )
        recording = (
            party_recording(args.kungfu_qa)
            if args.party_glob or args.kungfu_qa
            else None
        )
        pack_clips(clips, joints, args.output, recording=recording)
        return
    config = args.config or Path(__file__).parent / "datasets" / f"{args.preset}.yaml"
    manifest = build_corpus(
        yaml.safe_load(config.read_text(encoding="utf-8")),
        args.root,
        args.output,
        joints,
        selection=args.selection,
        preset=args.preset or "custom",
    )
    for key in manifest["sources"]:
        rows = manifest[key]["clips"]
        print(
            key,
            len(rows),
            "clips",
            sum(r["frames"] for r in rows),
            "frames",
            manifest[key]["content_digest"],
        )


if __name__ == "__main__":
    main()
