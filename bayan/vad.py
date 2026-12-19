"""Simple energy-based voice activity detection. A CONVENIENCE for recordings without segment times; it is NOT part of the evaluated method
(BAYAN was evaluated with externally supplied segment times)."""
import numpy as np

SR = 16000


def energy_segments(x, frame_ms=30, min_speech=0.3, min_silence=0.5, pad=0.1, max_len=30.0):
    """x: 16 kHz mono float32. Frames whose RMS (dB) lies above noise_floor + 30 % of the (noise floor -> loud) range are speech;
    gaps shorter than min_silence are bridged, runs shorter than min_speech dropped, segments padded by `pad` s and cut at max_len s.
    Returns [(start_s, end_s)]."""
    n = int(SR * frame_ms / 1000)
    nf = len(x) // n
    if nf == 0:
        return []
    fr = x[:nf * n].reshape(nf, n).astype("float64")
    db = 10 * np.log10((fr ** 2).mean(1) + 1e-10)
    lo, hi = np.percentile(db, 10), np.percentile(db, 95)
    if hi - lo < 6:
        return []
    sp = db > lo + 0.3 * (hi - lo)
    runs, i = [], 0
    while i < nf:
        if sp[i]:
            j = i
            while j < nf and sp[j]:
                j += 1
            runs.append([i, j]); i = j
        else:
            i += 1
    gap = int(min_silence * 1000 / frame_ms)
    merged = []
    for r in runs:
        if merged and r[0] - merged[-1][1] <= gap:
            merged[-1][1] = r[1]
        else:
            merged.append(r)
    dur = len(x) / SR
    out = []
    for a, b in merged:
        s, e = a * frame_ms / 1000, b * frame_ms / 1000
        if e - s < min_speech:
            continue
        s, e = max(0.0, s - pad), min(dur, e + pad)
        while e - s > max_len:
            out.append((s, s + max_len)); s += max_len
        out.append((s, e))
    return out
