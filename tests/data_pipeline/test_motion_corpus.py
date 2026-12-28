# Copyright (c) 2026 The EmbodiChain Project Developers
# Copyright (c) 2021-2026 DexForce Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Mixed motion selection, source isolation and fixed cross-robot evaluation."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np
import pytest
import torch

from embodichain.data_pipeline.datasets.motion import (
    ConvertedSplit,
    MotionLibrary,
    MotionCorpus,
    build_corpus,
)
from embodichain.data_pipeline.datasets.motion.sources import pack_clips
from embodichain.data_pipeline.datasets.motion.sources.party import (
    party_clips,
    party_recording,
)
from embodichain.data_pipeline.datasets.motion.sources.any4hdmi import benchmark_clips


def _archive(path, names, heights):
    qpos = np.zeros((len(names) * 51, 8), np.float32)
    qpos[:, 2] = np.repeat(heights, 51)
    qpos[:, 6] = 1
    MotionLibrary(
        qpos,
        np.zeros((len(qpos), 7), np.float32),
        [51] * len(names),
        names,
        ["joint"],
        50,
    ).save_npz(path)


def test_party_import_keeps_clip_order_and_world_velocities(tmp_path):
    path = tmp_path / "clip.npz"
    np.savez(
        path,
        body_pos_w=np.array([[[0, 0, 0]], [[1, 0, 0]]]),
        body_quat_w=np.array([[[1, 0, 0, 0]]] * 2),
        joint_pos=np.array([[0.0], [0.5]]),
        fps=[25.0],
    )
    pack_clips(party_clips([path]), ("joint",), tmp_path / "packed")
    motion = MotionLibrary.from_npz(
        tmp_path / "packed/motion.npz", ["joint"], quaternion_order="xyzw"
    )
    assert motion.lengths.tolist() == [3]
    mid = motion.frame(torch.tensor(1))
    torch.testing.assert_close(mid["quat"], torch.tensor([0.0, 0.0, 0.0, 1.0]))
    torch.testing.assert_close(mid["v"], torch.tensor([25.0, 0.0, 0.0]))
    torch.testing.assert_close(mid["q"], torch.tensor([0.25]))


def test_pack_clips_publishes_groups_with_archive(tmp_path, monkeypatch):
    output = tmp_path / "source"

    def pack():
        pose = np.zeros((3, 8), dtype=np.float32)
        pose[:, 3] = 1
        pack_clips(
            [(Path("jump_M"), pose, 50)],
            ("joint",),
            output,
            recording=party_recording(),
        )

    def fail_write(path, *args, **kwargs):
        assert path.name == "groups.json"
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", fail_write)
        with pytest.raises(OSError, match="disk full"):
            pack()
    assert not output.exists()
    pack()
    assert json.loads((output / "groups.json").read_text()) == {"jump_M": "jump"}
    with pytest.raises(FileExistsError):
        pack()


def test_selection_covers_rare_cluster_and_reuses_clip_plan(tmp_path):
    _archive(tmp_path / "base.npz", ["walk"], [0.6])
    _archive(tmp_path / "pool.npz", ["a", "b", "rare"], [1, 1, 0])
    _archive(tmp_path / "test.npz", ["crawl"], [0.2])
    config = {
        "train": {
            "base": {"path": "base.npz"},
            "pool": {"path": "pool.npz", "limit": 2, "clusters": 2},
        },
        "heldout": {"ground": {"path": "test.npz"}},
    }
    root = tmp_path / "corpus"
    corpus = build_corpus(config, tmp_path, root, ("joint",))
    motion = MotionLibrary.from_npz(
        root / "train/motion.npz", ["joint"], quaternion_order="xyzw"
    )
    assert motion.names == ("base/walk", "pool/a", "pool/rare")
    corpus.train.verify(motion.content_digest, motion.names)
    with pytest.raises(ValueError, match="does not match"):
        corpus.heldout.verify(motion.content_digest, motion.names)
    # Another robot would pick b as its rare clip if selection were re-fitted.
    _archive(tmp_path / "pool.npz", ["a", "b", "rare"], [1, 0, 1])
    other = build_corpus(
        config, tmp_path, tmp_path / "other", ("joint",), selection=root
    )
    assert other.train.names == motion.names
    assert other.train.content_digest != motion.content_digest


def test_converted_manifest_preserves_selection_and_checks_target_leakage(tmp_path):
    _archive(tmp_path / "train.npz", ["left", "right"], [0.6, 0.7])
    _archive(tmp_path / "test.npz", ["jump"], [0.8])
    corpus = build_corpus(
        {"train": {"a": {"path": "train.npz"}}, "heldout": {"b": {"path": "test.npz"}}},
        tmp_path,
        tmp_path / "source",
        ("joint",),
    )
    target = tmp_path / "target"
    target.mkdir()
    results = {
        key: ConvertedSplit(key, bank.names, bank.frames, bank.names)
        for key, bank in corpus.splits()
    }
    train = results["train"]
    for change in (dict(names=train.names[::-1]), dict(frames=(1, 1))):
        with pytest.raises(ValueError, match="layout"):
            corpus.write_retargeted(
                target, dict(results, train=train._replace(**change)), provenance={}
            )
    with pytest.raises(ValueError, match="pose_sha256"):
        corpus.write_retargeted(
            target,
            dict(
                results,
                heldout=results["heldout"]._replace(pose_digests=train.names[:1]),
            ),
            provenance={},
        )
    assert not (target / "manifest.json").exists()
    corpus.write_retargeted(target, results, provenance={"solver": "test"})
    converted = MotionCorpus(target)
    assert converted.train.groups == corpus.train.groups
    assert converted.train.content_digest == "train" != corpus.train.content_digest
    assert converted.digest != corpus.digest


@pytest.mark.parametrize("leak", ["cut", "renamed", "recording", "opposite_sign"])
def test_holdout_leakage_rejected_before_selection(tmp_path, leak):
    _archive(tmp_path / "train.npz", ["walk", "take_p0"], [0.6, 0.7])
    _archive(
        tmp_path / "test.npz",
        ["take_p1_M" if leak == "cut" else "dance"],
        [0.7 if leak in ("renamed", "opposite_sign") else 0.8],
    )
    if leak == "opposite_sign":
        path = tmp_path / "test.npz"
        with np.load(path) as data:
            states = dict(data)
        states["qpos"][::2, 3:7] *= -1
        states["qpos"][:, 0] = -0.0
        np.savez(path, **states)
    recording = party_recording()
    (tmp_path / "training.json").write_text(
        json.dumps({"walk": "walk", "take_p0": recording("take_p0")})
    )
    test = {"path": "test.npz"}
    if leak == "cut":
        (tmp_path / "cuts.json").write_text(
            json.dumps({"take_p1_M": recording("take_p1_M")})
        )
        test["groups"] = "cuts.json"
    if leak == "recording":
        (tmp_path / "groups.json").write_text(json.dumps({"dance": "take"}))
        test["groups"] = "groups.json"
    config = {
        "train": {"a": {"path": "train.npz", "limit": 1, "groups": "training.json"}},
        "heldout": {"b": test},
    }
    with pytest.raises(ValueError, match="overlap"):
        build_corpus(config, tmp_path, tmp_path / "out", ("joint",))
    assert not (tmp_path / "out").exists()


def test_train_only_preserves_packed_bytes_and_rejects_wrong_catalog(tmp_path):
    path = tmp_path / "base.npz"
    _archive(path, ["walk", "turn"], [0.7, 0.6])
    source = {
        "path": path.name,
        "count": 2,
        "frames": 102,
        "names_sha256": hashlib.sha256(b"turn\nwalk\n").hexdigest(),
    }
    config = {"train": {"base": source}}
    root = tmp_path / "corpus"
    corpus = build_corpus(config, tmp_path, root, ("joint",))
    assert corpus.heldout is None and not (root / "heldout").exists()
    assert (root / "train/motion.npz").read_bytes() == path.read_bytes()
    motion = MotionLibrary.from_npz(path, ["joint"], quaternion_order="xyzw")
    corpus.train.verify(motion.content_digest, motion.names)
    with pytest.raises(ValueError, match="splits differ"):
        build_corpus(
            dict(config, heldout={"test": source}),
            tmp_path,
            tmp_path / "bad",
            ("joint",),
            selection=root,
        )
    _archive(path, ["walk", "jump"], [0.7, 0.6])
    with pytest.raises(ValueError, match="pinned selection"):
        build_corpus(config, tmp_path, tmp_path / "bad", ("joint",))
    source["frames"] = 1
    with pytest.raises(ValueError, match="unexpected size"):
        build_corpus(config, tmp_path, tmp_path / "bad", ("joint",))
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("paired", [False, True])
def test_prepared_records_survive_corpus_selection_and_retargeting(tmp_path, paired):
    config = {"train": {"lafan": {"path": "input/motion.npz"}}}
    if paired:
        config["heldout"] = {"lafan": {"path": "other/motion.npz"}}
    for index, (split, sources) in enumerate(config.items()):
        archive = tmp_path / sources["lafan"]["path"]
        source = archive.parent
        (source / "sources/retargeting").mkdir(parents=True)
        _archive(archive, [split], [0.5 + index])
        (source / "SOURCES.md").write_text(f"revision {index}")
        (source / "preparation.json").write_text(json.dumps({"revision": index}))
        (source / "sources/retargeting/LICENSE").write_bytes(f"{split}\r\n".encode())

    root = tmp_path / "corpus"
    corpus = build_corpus(config, tmp_path, root, ("joint",))
    for sources in config.values():
        source = (tmp_path / sources["lafan"]["path"]).parent
        source.rename(tmp_path / (source.name + "-offline"))
    target = tmp_path / "retargeted"
    target.mkdir()
    results = {
        key: ConvertedSplit(key, bank.names, bank.frames, bank.names)
        for key, bank in corpus.splits()
    }
    corpus.write_retargeted(target, results, provenance={})
    for directory in (root, target):
        for index, split in enumerate(config):
            records = directory / f"sources/{split}/lafan" if paired else directory
            assert not (records / "preparation.json").exists()
            assert (records / "SOURCES.md").read_text() == f"revision {index}"
            assert json.loads((records / "sources/preparation.json").read_text()) == {
                "revision": index
            }
            assert (
                records / "sources/retargeting/LICENSE"
            ).read_bytes() == f"{split}\r\n".encode()


def test_qpos_benchmark_uses_timestep_and_recording_ids(tmp_path):
    name = "kf_jump_flip_10_p1"
    path = tmp_path / f"{name}.npz"
    np.savez(path, qpos=np.tile([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], (13, 1)))
    second = tmp_path / "kf_jump_flip_10_p2.npz"
    second.write_bytes(path.read_bytes())
    (tmp_path / "motion-list.txt").write_text(f"{path.name}\n{second.name}\n")
    info = dict(
        timestep=1 / 120,
        num_motions=2,
        qpos_names=[
            "root_tx",
            "root_ty",
            "root_tz",
            "root_qw",
            "root_qx",
            "root_qy",
            "root_qz",
            "joint",
        ],
    )
    (tmp_path / "manifest.json").write_text(json.dumps(info))
    (tmp_path / "checksums.json").write_text(
        json.dumps(
            {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (path, second)}
        )
    )
    qa = tmp_path / "qa.json"
    qa.write_text(json.dumps([{"id": "10", "video": "original"}]))
    output = tmp_path / "packed"
    pack_clips(
        benchmark_clips(tmp_path, ("joint",)),
        ("joint",),
        output,
        recording=party_recording(qa),
    )
    with np.load(output / "motion.npz") as raw:
        assert raw["lengths"].tolist() == [6, 6]
        np.testing.assert_array_equal(raw["qpos"][:, 6], 1)
    assert json.loads((output / "groups.json").read_text()) == {
        name: "original",
        second.stem: "original",
    }
    with pytest.raises(ValueError, match="joint order"):
        pack_clips(
            benchmark_clips(tmp_path, ("different",)), ("different",), tmp_path / "bad"
        )
    clips = benchmark_clips(tmp_path, ("joint",))
    assert next(clips)[0] == path
    np.savez(second, qpos=np.zeros((13, 8)))
    with pytest.raises(ValueError, match="checksum"):
        next(clips)


def test_bones_indices_pin_catalog_and_convert_named_columns(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as parquet
    from embodichain.data_pipeline.datasets.motion.sources.bones_seed import pack_bones

    names = ["g1/csv/day/a_M.csv", "g1/csv/day/a.csv"]
    meta = tmp_path / "metadata"
    meta.mkdir()
    parquet.write_table(
        pa.table(dict(move_g1_path=names, move_duration_frames=[13, 13])),
        meta / "seed_metadata_v004.parquet",
    )
    header = "Frame,joint_dof,root_translateX,root_translateY,root_translateZ,root_rotateX,root_rotateY,root_rotateZ\n"
    with tarfile.open(tmp_path / "g1.tar.gz", "w:gz") as archive:
        for name, height in zip(names, [50, 125], strict=True):
            data = (
                header + "".join(f"{i},90,0,0,{height},0,0,90\n" for i in range(13))
            ).encode()
            entry = tarfile.TarInfo(name)
            entry.size = len(data)
            archive.addfile(entry, io.BytesIO(data))
    selection = tmp_path / "selection.txt"
    selection.write_text("# catalog-sha256 wrong\n0\n")
    with pytest.raises(ValueError, match="catalog-sha256"):
        pack_bones(tmp_path, selection, ("joint",), tmp_path / "packed", 1)
    digest = hashlib.sha256(
        "".join(p + "\n" for p in sorted(names)).encode()
    ).hexdigest()
    selection.write_text(f"# catalog-sha256 {digest}\n1\n0\n")
    pack_bones(tmp_path, selection, ("joint",), tmp_path / "packed", 1)
    assert json.loads((tmp_path / "packed/groups.json").read_text()) == {
        "a": "a",
        "a_M": "a",
    }
    with np.load(tmp_path / "packed/motion.npz") as raw:
        assert raw["names"].tolist() == ["a", "a_M"]
        assert raw["lengths"].tolist() == [6, 6]
        np.testing.assert_allclose(raw["qpos"][[0, 6], 2], [1.25, 0.5])
        np.testing.assert_allclose(
            raw["qpos"][0, 5:], [2**-0.5, 2**-0.5, np.pi / 2], rtol=1e-6
        )
        np.testing.assert_allclose(raw["qvel"], 0, atol=1e-5)


def test_corpus_binds_candidate_pool_and_paired_holdout(tmp_path):
    """A discarded clustering candidate cannot become a paired test clip."""
    for names, heights in [("ab", [1, 2]), ("a", [1]), ("b", [2]), ("c", [3])]:
        _archive(tmp_path / f"{names}.npz", list(names), heights)

    def build(pool, held, selection=None):
        path = tmp_path / (pool + held + (selection or ""))
        build_corpus(
            dict(
                train={"input": dict(path=pool + ".npz", limit=1, clusters=1)},
                heldout={"test": dict(path=held + ".npz")},
            ),
            tmp_path,
            path,
            ("joint",),
            selection=tmp_path / selection if selection else None,
        )
        return MotionCorpus(path)

    trained = build("ab", "c")
    trained.verify_pair(trained.digest)
    plain = build("a", "c")
    swapped = build("a", "b")
    for source, other in ((trained, plain), (plain, swapped), (trained, swapped)):
        other.train.verify(source.train.content_digest, source.train.names)
        with pytest.raises(ValueError, match="paired training corpus"):
            other.verify_pair(source.digest)

    # Both source plans choose a. Only one considered the discarded b.
    # Reusing them on identical target data must retain that distinction.
    from_pool = build("a", "c", selection="abc")
    from_single = build("a", "c", selection="ac")
    from_pool.train.verify(from_single.train.content_digest, from_single.train.names)
    with pytest.raises(ValueError, match="paired training corpus"):
        from_pool.verify_pair(from_single.digest)
