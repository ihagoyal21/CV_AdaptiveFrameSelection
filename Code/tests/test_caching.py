"""Cache-key regression tests.

Every one of these fails against the pre-fix code. They all guard the same
invariant: a cache entry keyed by a frame *index* is only valid for the
candidate grid it was built on, and only for the video it was built from.
"""
import copy
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from afs.evaluate import Evaluator
from afs.features import FeatureStore, feat_path, find_feat
from afs.utils import Paths, grid_tag, load_config, reader_tag

CFG = load_config(str(Path(__file__).resolve().parents[1] / "configs" / "default.yaml"))


def regrid(fps=2.0, max_candidates=450):
    c = copy.deepcopy(CFG)
    c["frames"]["sample_fps"] = fps
    c["frames"]["max_candidates"] = max_candidates
    return c


# ------------------------------------------------- grid is part of the key

def test_feature_dir_depends_on_the_grid():
    a, b = Paths(CFG, "s"), Paths(regrid(), "s")
    assert a.feat_dir != b.feat_dir


def test_reader_cache_depends_on_the_grid():
    """The sharpest one: reader answers all share a single file, so a stale hit
    under a changed grid would be invisible."""
    a, b = Paths(CFG, "s"), Paths(regrid(), "s")
    assert a.reader_cache != b.reader_cache


def test_frame_jpeg_dir_depends_on_the_grid():
    a, b = Paths(CFG, "s"), Paths(regrid(), "s")
    assert a.frame_dir != b.frame_dir


def test_fps_and_max_candidates_each_matter():
    base = Paths(CFG, "s").feat_dir
    assert Paths(regrid(fps=2.0, max_candidates=CFG["frames"]["max_candidates"]), "s").feat_dir != base
    assert Paths(regrid(fps=CFG["frames"]["sample_fps"], max_candidates=13), "s").feat_dir != base


def test_text_features_are_grid_independent():
    """Text embeddings describe the question, not the frames - re-encoding them
    on every grid change would be pure waste."""
    assert Paths(CFG, "s").text_file == Paths(regrid(), "s").text_file


def test_grid_tag_is_readable_and_stable():
    assert grid_tag(CFG) == f"fps{float(CFG['frames']['sample_fps']):g}_max{CFG['frames']['max_candidates']}"
    assert grid_tag(CFG) in reader_tag(CFG)


# ------------------------------------------- name-based lookup can't guess

def test_find_feat_exact_path_match(tmp_path):
    v = "data/setA/clip7.mp4"
    p = feat_path(tmp_path, v)
    np.savez(p, feats=np.zeros((3, 4), np.float32))
    assert find_feat(tmp_path, v) == p


def test_find_feat_falls_back_by_name_when_unambiguous(tmp_path):
    """Keeps the Windows-cache-on-Colab case working."""
    np.savez(feat_path(tmp_path, "C:/win/path/clip7.mp4"), feats=np.zeros((3, 4), np.float32))
    assert find_feat(tmp_path, "/linux/path/clip7.mp4") is not None


def test_find_feat_raises_on_a_stem_collision(tmp_path):
    """Previously it returned whichever sorted first - one video's features
    silently served for a different video."""
    for v in ("data/setA/clip7.mp4", "data/setB/clip7.mp4"):
        np.savez(feat_path(tmp_path, v), feats=np.zeros((3, 4), np.float32))
    assert find_feat(tmp_path, "data/setA/clip7.mp4") is not None      # exact hit still fine
    with pytest.raises(RuntimeError, match="ambiguous"):
        find_feat(tmp_path, "data/setC/clip7.mp4")


def test_find_feat_missing_returns_none(tmp_path):
    assert find_feat(tmp_path, "data/nope.mp4") is None


def test_store_rejects_features_from_a_different_video(tmp_path):
    np.savez(feat_path(tmp_path, "data/setA/clip7.mp4"),
             feats=np.zeros((3, 4), np.float32), video_stem=np.array("something_else"))
    with pytest.raises(RuntimeError, match="built from video"):
        FeatureStore(tmp_path, tmp_path / "none.npz").frames("data/setA/clip7.mp4")


def test_store_accepts_matching_stem_and_hides_the_marker(tmp_path):
    np.savez(feat_path(tmp_path, "data/setA/clip7.mp4"),
             feats=np.zeros((3, 4), np.float32), times=np.arange(3, dtype=np.float32),
             video_stem=np.array("clip7"))
    d = FeatureStore(tmp_path, tmp_path / "none.npz").frames("data/setA/clip7.mp4")
    assert set(d) == {"feats", "times"}      # marker must not leak into the data dict


def test_store_tolerates_legacy_files_without_the_marker(tmp_path):
    np.savez(feat_path(tmp_path, "data/setA/clip7.mp4"), feats=np.zeros((3, 4), np.float32))
    assert "feats" in FeatureStore(tmp_path, tmp_path / "none.npz").frames("data/setA/clip7.mp4")


# ------------------------------------------------- jpeg dirs can't collide

def test_jpeg_dirs_differ_for_same_stem_different_video(tmp_path):
    ev = Evaluator(reader=None, cache=None, store=None, max_side=448, frame_dir=tmp_path)
    d = {"frame_idx": np.arange(10)}
    seen = set()
    for v in ("data/setA/clip7.mp4", "data/setB/clip7.mp4"):
        try:
            ev._frames(v, d, [0])
        except Exception:
            pass                                  # decoding fails; we only want the path
        seen |= {p.name for p in tmp_path.iterdir() if p.is_dir()}
    assert len(seen) == 2, seen
