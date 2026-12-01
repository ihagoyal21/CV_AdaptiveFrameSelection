"""Regression tests for the cleanup pass: memoisation must not change results,
subset sizes must be honoured, and the FLOPs model must include attention.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from afs.ctx import Ctx
from afs.data import build_subset, parse_answer
from afs.submodular import SubmodParams, _prepare_uncached, prepare, select_submodular


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def make_ctx(N=60, D=16, seed=0):
    rng = np.random.default_rng(seed)
    F = unit(rng.normal(size=(N, D))).astype(np.float32)
    text = unit(rng.normal(size=(1, D))).astype(np.float32)
    return Ctx("t", F, np.arange(N, dtype=np.float32), text, np.random.default_rng(seed))


# ---------------------------------------------------------- memoised prepare

@pytest.mark.parametrize("seed", range(4))
def test_memoised_prepare_matches_the_uncached_one(seed):
    ctx, p = make_ctx(seed=seed), SubmodParams()
    a, b = prepare(ctx, p), _prepare_uncached(make_ctx(seed=seed), p)
    for k in ("r", "S", "T", "w"):
        assert np.array_equal(a[k], b[k]), k


def test_memoisation_does_not_change_selection():
    for seed in range(5):
        p = SubmodParams()
        fresh = select_submodular(make_ctx(seed=seed), 8, p)      # cold cache each time
        ctx = make_ctx(seed=seed)
        repeated = [select_submodular(ctx, 8, p) for _ in range(3)]   # warm cache
        for r in repeated:
            assert np.array_equal(r, fresh), seed


def test_prepare_is_actually_reused():
    ctx, p = make_ctx(), SubmodParams()
    assert prepare(ctx, p) is prepare(ctx, p)


def test_params_that_change_prepare_get_their_own_entry():
    ctx = make_ctx()
    a = prepare(ctx, SubmodParams(sim_temp=0.1))
    b = prepare(ctx, SubmodParams(sim_temp=0.5))
    assert a is not b
    assert not np.array_equal(a["S"], b["S"])


def test_weight_only_changes_share_one_prepare():
    """w_rel/w_div/w_time are applied in greedy(), so a weight sweep must not
    rebuild the matrices - that is most of the saving in 05_tune_diversity."""
    ctx = make_ctx()
    assert prepare(ctx, SubmodParams(w_div=1.0)) is prepare(ctx, SubmodParams(w_div=4.0))


def test_cache_is_per_question_not_global():
    a, b = make_ctx(seed=1), make_ctx(seed=2)
    assert prepare(a, SubmodParams()) is not prepare(b, SubmodParams())
    assert not np.array_equal(prepare(a, SubmodParams())["S"], prepare(b, SubmodParams())["S"])


# ------------------------------------------------------------ subset sizing

def _rows(counts):
    out = []
    for qtype, n in counts.items():
        out += [dict(qid=f"{qtype}{i}", qtype=qtype, video_path=f"/v/{qtype}{i}.mp4") for i in range(n)]
    return out


def test_subset_hits_the_requested_size_with_a_tiny_group():
    """A type smaller than its quota used to leave the subset short."""
    rows = _rows({"CW": 200, "CH": 200, "TP": 2})     # TP's quota exceeds its size
    picked = build_subset(rows, n=120, dev_frac=0.25, seed=0, stratify=True)
    assert len(picked) == 120


def test_subset_size_is_exact_across_seeds():
    rows = _rows({"A": 50, "B": 50, "C": 3, "D": 2})
    for seed in range(5):
        assert len(build_subset(rows, n=80, dev_frac=0.25, seed=seed, stratify=True)) == 80


def test_subset_never_duplicates_a_question():
    rows = _rows({"A": 100, "B": 100, "C": 1})
    picked = build_subset(rows, n=150, dev_frac=0.25, seed=0, stratify=True)
    assert len({r["qid"] for r in picked}) == len(picked)


def test_subset_caps_at_the_pool_size():
    rows = _rows({"A": 10})
    assert len(build_subset(rows, n=999, dev_frac=0.25, seed=0, stratify=True)) == 10


def test_dev_test_split_shares_no_video():
    rows = _rows({"A": 60, "B": 60})
    picked = build_subset(rows, n=100, dev_frac=0.25, seed=0, stratify=True)
    dev = {r["video_path"] for r in picked if r["split"] == "dev"}
    test = {r["video_path"] for r in picked if r["split"] == "test"}
    assert dev and test and not (dev & test)


# -------------------------------------------------------------- answer parsing

def test_parse_answer_rejects_booleans():
    with pytest.raises(ValueError):
        parse_answer(True, ["yes", "no"])


def test_parse_answer_handles_numpy_text_without_crashing():
    opts = ["unwrap it", "share it"]
    assert parse_answer(np.str_("unwrap it"), opts) == 0
    assert parse_answer(np.int64(1), opts) == 1


# ------------------------------------------------------------- flops model

class _FakeReader:
    p_llm, p_vit, n_layers, d_model = 3e9, 0.6e9, 36, 2048
    count_attention_flops = False
    prefill_gflops = None


def _flops(attn: bool):
    from afs.reader import QwenVLReader
    r = _FakeReader()
    r.count_attention_flops = attn
    return r, QwenVLReader.prefill_gflops.__get__(r, _FakeReader)


def test_default_is_the_linear_model_the_report_documents():
    """The report's tables were produced without the quadratic term and say so,
    so the shipped default must keep reproducing them."""
    r, f = _flops(False)
    for n, i in ((256, 144), (4096, 2304)):
        assert f(n, i) == pytest.approx(2.0 * (r.p_llm * n + r.p_vit * i * 4) / 1e9)


def test_attention_term_opt_in_grows_quadratically():
    r, lin = _flops(False)
    _, att = _flops(True)
    assert att(256, 144) > lin(256, 144)
    short_gap = att(256, 144) - lin(256, 144)
    long_gap = att(4096, 2304) - lin(4096, 2304)
    assert long_gap / short_gap > 100          # quadratic, not linear


def test_flops_is_monotone_in_tokens_either_way():
    for attn in (False, True):
        _, f = _flops(attn)
        vals = [f(n, n // 2) for n in (128, 512, 1024, 4096)]
        assert vals == sorted(vals)
