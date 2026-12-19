"""Tests of BAYAN's model-free logic: beam search core, guard spans and decision, windowing and word assignment."""
import numpy as np
import pytest
import torch

from bayan import fb2d, guard, pipeline, windows
from bayan.text import normalize


# ---------------------------------------------------------------- beam search core
class FakeBackend:
    """Deterministic toy decoder: next-token log-probs depend only on the row's token history. Token 0 is EOS and gets likelier with length."""

    def __init__(self, V=7):
        self.V = V
        self.hist = None
        self.rows_per_step = []

    def _lp(self, h):
        g = torch.Generator().manual_seed(hash(tuple(h)) % (2 ** 31))
        x = torch.randn(self.V, generator=g) * 2.0
        x[0] += len(h) - 4
        return torch.log_softmax(x, -1)

    def prefill(self):
        self.hist = [[]]
        return torch.stack([self._lp(h) for h in self.hist])

    def step(self, pg, tok, uor, identity, layout_changed):
        self.hist = [self.hist[p] + [t] for p, t in zip(pg.tolist(), tok.tolist())]
        self.rows_per_step.append(len(self.hist))
        return torch.stack([self._lp(h) for h in self.hist])


def _greedy(be, max_new):
    h = []
    for _ in range(max_new):
        t = int(torch.argmax(be._lp(h)))
        h.append(t)
        if t == 0:
            break
    return h


@pytest.mark.parametrize("seed_shift", range(5))
def test_beam1_equals_greedy(seed_shift):
    be = FakeBackend(V=5 + seed_shift)
    out = fb2d._run_core(be, 1, 1, 30, {0}, 1)[0]
    assert out[0]["gen_ids"] == _greedy(FakeBackend(V=5 + seed_shift), 30)


def test_beam2_is_deterministic_and_keeps_two_live_rows():
    a = fb2d._run_core(FakeBackend(), 1, 2, 30, {0}, 1)[0]
    b = fb2d._run_core(FakeBackend(), 1, 2, 30, {0}, 1)[0]
    assert [c["gen_ids"] for c in a] == [c["gen_ids"] for c in b]
    be = FakeBackend()
    fb2d._run_core(be, 1, fb2d.K_FB2D, 30, {0}, 1)
    # The beam never narrows to one hypothesis because the model is confident: every step forwards exactly K rows.
    assert set(be.rows_per_step) == {fb2d.K_FB2D}


def test_beam2_candidates_sorted_by_length_normalised_score():
    out = fb2d._run_core(FakeBackend(), 1, 2, 30, {0}, 1)[0]
    assert len(out) == 2
    assert out[0]["score"] >= out[1]["score"]
    for c in out:
        assert c["score"] == pytest.approx(c["logprob"] / c["finish_step"])


# ---------------------------------------------------------------- guard
def test_spans_deletion():
    base, c2 = "a b c d e f g".split(), "a b c f g".split()
    s0, s1 = guard.compute_spans([base, c2])
    assert [base[i] for i in sorted(s0)] == ["c", "d", "e", "f"]
    assert [c2[i] for i in sorted(s1)] == ["c", "f"]


def test_spans_insertion_and_identical():
    base, c2 = "a b c d".split(), "a b x c d".split()
    s0, s1 = guard.compute_spans([base, c2])
    assert [base[i] for i in sorted(s0)] == ["b", "c"]
    assert [c2[i] for i in sorted(s1)] == ["b", "x", "c"]
    s0, s1 = guard.compute_spans([base, list(base)])
    assert s0 == s1 == set(range(len(base)))  # no difference -> whole sentence


def test_guard_margin():
    assert guard.guard_decision([-4.0, -4.05])          # slightly worse, within the 0.1 nat margin
    assert not guard.guard_decision([-4.0, -4.2])
    assert guard.guard_decision([-4.0, -4.2], margin=-0.5)
    assert not guard.guard_decision([None, -1.0])


def test_word_map_tracks_raw_offsets():
    words, rng = guard.word_map("مرحبا، يا أحمد")
    assert words == ["مرحبا", "يا", "احمد"]
    assert rng[0] == (0, 6) and rng[2] == (10, 14)


# ---------------------------------------------------------------- windowing
def test_make_windows_covers_recording():
    for dur in [5.0, 20.0, 20.5, 37.3, 600.0]:
        w = windows.make_windows(dur)
        assert w[0][0] == 0.0 and w[-1][1] == pytest.approx(dur)
        assert all(e - s <= windows.WIN + 1e-9 for s, e in w)
        assert all(b[0] < a[1] for a, b in zip(w, w[1:]))  # consecutive windows overlap


def test_c2_assigns_each_word_once(monkeypatch):
    """Words at 1 word/s over 45 s; every window 'hears' the words inside it. Each word must reach exactly one segment."""
    words = [(f"w{i}", i + 0.2, i + 0.8) for i in range(45)]

    def fake_decode(engine, x):
        s = fake_decode.starts.pop(0)
        e = s + len(x) / windows.SR
        ws = [(w, b - s, en - s) for w, b, en in words if b >= s and en <= e]
        return " ".join(w for w, _, _ in ws), ws, {}

    x = np.zeros(45 * windows.SR, dtype="float32")
    fake_decode.starts = [s for s, _ in windows.make_windows(45.0)]
    monkeypatch.setattr(windows, "decode_clip", fake_decode)
    segs = [(0.0, 10.0), (10.0, 25.0), (25.0, 45.0)]
    texts, info = windows.c2_texts(None, x, segs)
    got = " ".join(texts).split()
    assert got == [w for w, _, _ in words]
    assert info["words_dropped"] == 0


# ---------------------------------------------------------------- long audio rows
def test_chunk_rows_splits_multi_chunk_inputs():
    inp = {"input_features": torch.zeros(3, 128, 10), "attention_mask": torch.ones(3, 10, dtype=torch.long),
           "decoder_input_ids": torch.ones(3, 9, dtype=torch.long), "audio_chunk_index": [(0, 0), (0, 1), (0, 2)]}
    rows = pipeline._chunk_rows(inp)
    assert len(rows) == 3
    assert all(r["input_features"].shape[0] == 1 and r["audio_chunk_index"] == [(0, None)] for r in rows)
    single = dict(inp, input_features=inp["input_features"][:1])
    assert pipeline._chunk_rows(single) == [single]


# ---------------------------------------------------------------- text
def test_normalize():
    assert normalize("أَحْمَد  إلى المدرسة!") == "احمد الي المدرسه"
    assert normalize("عندي 3 كتب امم") == "عندي ثلاثه كتب"
    assert normalize("٢٥") == "خمسه وعشرين"
