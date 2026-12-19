"""Ablation on SADA test recordings: greedy vs FB2D vs C2 vs the damage guard (summed or per-token span score, any margin), one model
pass per recording.

    python scripts/eval_sada.py decode --files batch_1/6k_SBA_107_0.wav ... --out runs/sada.jsonl
    python scripts/eval_sada.py score runs/sada.jsonl

`decode` downloads each full recording and test.csv from the khaledalganem/sada2022 mirror on the Hugging Face Hub (CC BY-NC-SA 4.0)
and writes one JSON line per segment: reference, greedy, FB2D and C2 texts, and the guard's span scores and token counts whenever C2
differs. `score` computes WER for every system and guard variant offline, with a bootstrap over recordings.

WER uses bayan.text.normalize on GroundTruthText. That is BAYAN's own Arabic normaliser, not the Open Universal Arabic ASR Leaderboard
normaliser, so absolute numbers are not comparable with the README table; differences between rows are.
"""
import argparse
import csv
import json
import os
import random
import sys
import time

REPO = "khaledalganem/sada2022"


def _rows(test_csv, files):
    rows = [r for r in csv.DictReader(open(test_csv, encoding="utf-8")) if r["FileName"] in set(files)]
    rows.sort(key=lambda r: (r["FileName"], float(r["SegmentStart"])))
    return rows


def decode(args):
    from huggingface_hub import hf_hub_download

    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    from bayan import Bayan
    from bayan.guard import PAD_S, span_scores
    from bayan.pipeline import load_audio
    from bayan.text import normalize
    from bayan.windows import SR, c2_texts

    test_csv = hf_hub_download(REPO, "test.csv", repo_type="dataset")
    done = set()
    if os.path.exists(args.out):
        done = {json.loads(l)["file"] for l in open(args.out, encoding="utf-8")}
    b = Bayan(device=args.device)
    eng = b.engine
    for f in args.files:
        if f in done:
            print("skip", f, file=sys.stderr); continue
        rows = _rows(test_csv, [f])
        x = load_audio(hf_hub_download(REPO, f, repo_type="dataset"))
        dur = len(x) / SR
        segs = [(float(r["SegmentStart"]), float(r["SegmentEnd"])) for r in rows]
        t0 = time.perf_counter()
        clips = [x[int(max(0, a) * SR):int(min(dur, e) * SR)] for a, e in segs]
        greedy = [b.greedy_clip(c) if len(c) else "" for c in clips]
        t1 = time.perf_counter()
        base = [b._fb2d_clip(c) for c in clips]
        t2 = time.perf_counter()
        c2, info = c2_texts(eng, x, segs)
        t3 = time.perf_counter()
        out = []
        for r, (a, e), g, fb, w in zip(rows, segs, greedy, base, c2):
            rec = {"file": f, "segment": r["SegmentID"], "start": a, "end": e, "ref": r["GroundTruthText"],
                   "greedy": g, "fb2d": fb, "c2": w}
            if normalize(w) != normalize(fb):
                pad = x[int(max(0, a - PAD_S) * SR):int(min(dur, e + PAD_S) * SR)]
                _, ss, nt = span_scores(eng, pad, [fb, w])
                rec["span_scores"], rec["span_tokens"] = ss, nt
            out.append(rec)
        t4 = time.perf_counter()
        with open(args.out, "a", encoding="utf-8") as fh:
            for rec in out:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(json.dumps({"file": f, "segments": len(rows), "audio_s": round(dur, 1), "greedy_s": round(t1 - t0, 1),
                          "fb2d_s": round(t2 - t1, 1), "c2_s": round(t3 - t2, 1), "guard_s": round(t4 - t3, 1), **info}), file=sys.stderr)


def _errors(ref, hyp):
    import jiwer
    from bayan.text import normalize
    r, h = normalize(ref), normalize(hyp)
    if not r:
        return 0, len(h.split()), 0, len(h.split()), 0
    o = jiwer.process_words(r, h)
    return o.substitutions + o.deletions + o.insertions, len(r.split()), o.deletions, o.insertions, o.substitutions


def score(args):
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    recs = [json.loads(l) for l in open(args.jsonl, encoding="utf-8")]

    def pick(rec, sysname):
        if sysname in ("greedy", "fb2d", "c2"):
            return rec[sysname]
        norm, margin = sysname.split("@")
        if "span_scores" not in rec:
            return rec["fb2d"]
        (a, b), (na, nb) = rec["span_scores"], rec["span_tokens"]
        if norm == "mean":
            a, b = a / max(na, 1), b / max(nb, 1)
        return rec["c2"] if b - a >= float(margin) else rec["fb2d"]

    systems = ["greedy", "fb2d", "c2"] + [f"sum@{m}" for m in args.margins] + [f"mean@{m}" for m in args.mean_margins]
    per = {s: {} for s in systems}  # system -> file -> [errors, words, del, ins, sub]
    for rec in recs:
        for s in systems:
            e = _errors(rec["ref"], pick(rec, s))
            acc = per[s].setdefault(rec["file"], [0, 0, 0, 0, 0])
            for i in range(5):
                acc[i] += e[i]
    files = sorted({r["file"] for r in recs})
    n_diff = sum("span_scores" in r for r in recs)
    print(f"{len(files)} recordings, {len(recs)} segments, C2 differs from FB2D on {n_diff}")
    print(f"{'system':<12}{'WER %':>8}{'del':>7}{'ins':>7}{'sub':>7}   C2 accepted   d(errors) vs fb2d, 95% CI over recordings")
    rng = random.Random(0)
    boots = [[rng.choice(files) for _ in files] for _ in range(2000)]
    for s in systems:
        tot = [sum(per[s][f][i] for f in files) for i in range(5)]
        acc = sum(1 for r in recs if "span_scores" in r and pick(r, s) == r["c2"]) if "@" in s else ""
        d = [sum(per[s][f][0] - per["fb2d"][f][0] for f in bs) for bs in boots]
        d.sort()
        ci = "" if s == "fb2d" else f"{sum(per[s][f][0] - per['fb2d'][f][0] for f in files):+d} [{d[50]:+d}, {d[1949]:+d}]"
        print(f"{s:<12}{100 * tot[0] / tot[1]:>8.2f}{tot[2]:>7}{tot[3]:>7}{tot[4]:>7}   {str(acc):>11}   {ci}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("decode")
    d.add_argument("--files", nargs="+", required=True, help="FileName values from SADA test.csv")
    d.add_argument("--out", required=True)
    d.add_argument("--device", default="auto")
    s = sub.add_parser("score")
    s.add_argument("jsonl")
    s.add_argument("--margins", nargs="+", type=float, default=[-0.5, -0.1, 0.0, 0.5], help="guard margins, summed span score")
    s.add_argument("--mean-margins", nargs="*", type=float, default=[-0.1, 0.0], help="guard margins, per-token span score")
    a = ap.parse_args()
    decode(a) if a.cmd == "decode" else score(a)


if __name__ == "__main__":
    main()
