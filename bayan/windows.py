"""C2: 20 s windows with a 10 s hop over the whole recording; FB2D + word timestamps per window; words kept by Voronoi cell of the window
centres; kept words assigned to segments by time."""
import numpy as np

from .align import require_torchaudio, word_times
from .fb2d import fb2d

TOL = 0.1
WIN = 20.0
HOP = 10.0
SR = 16000


def decode_clip(engine, x):
    """FB2D on a 16 kHz float32 clip -> (text, [(word, start_s, end_s)], flags). Times are relative to the clip."""
    inp = engine.make_inputs(x)
    enc = engine.encode(inp, alignment=True)  # one encoder pass serves both decoding and word timing
    text = fb2d(engine, inp, enc)["text"]
    words, flags = word_times(engine, inp, text, len(x), enc=enc)
    return text, words, flags


def make_windows(dur, win=WIN, hop=HOP):
    wins = []
    s = 0.0
    while s < dur - 1e-6:
        e = min(s + win, dur)
        if not (wins and e - s < 1.0):
            wins.append((s, e))
        s += hop
    return wins


def c2_texts(engine, x, segments, win=WIN, hop=HOP, tol=TOL):
    """segments: list of (start_s, end_s) relative to the recording. Returns (list of C2 texts, one per segment, info dict)."""
    require_torchaudio()
    dur = len(x) / float(SR)
    T = [{"start": float(a), "end": float(b), "i": i} for i, (a, b) in enumerate(segments)]
    wins = make_windows(dur, win, hop)
    cents = [(s + e) / 2 for s, e in wins]
    allw = []
    nfb = 0
    for i, (s, e) in enumerate(wins):
        text, words, fl = decode_clip(engine, x[int(s * SR):int(e * SR)])
        nfb += int(bool(fl.get("align_fallback")))
        lo = -1e18 if i == 0 else (cents[i - 1] + cents[i]) / 2
        hi = 1e18 if i == len(wins) - 1 else (cents[i] + cents[i + 1]) / 2
        for (w, b, en) in words:
            c = s + (b + en) / 2
            if lo <= c < hi:
                allw.append((c, s + b, s + en, w))
    allw.sort()
    bucket = {t["i"]: [] for t in T}
    dropped = 0
    for (c, b, en, w) in allw:
        inside = [t for t in T if t["start"] <= c <= t["end"]]
        if not inside:
            near = [(min(abs(c - t["start"]), abs(c - t["end"])), t) for t in T]
            if near:
                d, tn = min(near, key=lambda z: z[0])
                if d <= tol:
                    inside = [tn]
        if not inside:
            dropped += 1
            continue
        best = max(inside, key=lambda t: (min(en, t["end"]) - max(b, t["start"]), -t["start"]))
        bucket[best["i"]].append((w, b, en))
    texts = [" ".join(w for w, _, _ in bucket[t["i"]]) for t in T]
    return texts, {"n_windows": len(wins), "words_dropped": dropped, "align_fallback_windows": nfb}
