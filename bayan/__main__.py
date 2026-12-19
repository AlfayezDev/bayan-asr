import argparse
import json
import sys


def _load_segments(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if isinstance(d, dict):
        if "segments" in d:
            d = d["segments"]
        elif "turns" in d:
            d = d["turns"]
        else:                                    # {"<recording>": {"turns": [...]}} (single recording)
            d = next(iter(d.values()))["turns"]
    return [(float(s["start"]), float(s["end"])) if isinstance(s, dict) else (float(s[0]), float(s[1])) for s in d]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m bayan", description="BAYAN decoding layer on frozen Cohere Transcribe 2.0 Nano.")
    ap.add_argument("audio")
    ap.add_argument("--segments", help="JSON: list of [start,end] / {start,end}, or {\"segments\"|\"turns\": [...]} (seconds, relative to AUDIO)")
    ap.add_argument("--light", action="store_true", help="FB2D per segment only (no C2 / guard)")
    ap.add_argument("--clip", action="store_true", help="treat AUDIO as one short isolated clip (FB2D only)")
    ap.add_argument("--device", default="auto", choices=["cpu", "cuda", "auto"])
    ap.add_argument("--language", default="ar", help="ar | auto")
    ap.add_argument("--mode", default="clean", choices=["clean", "verbatim"])
    ap.add_argument("--out", help="write JSON here (default: stdout)")
    a = ap.parse_args(argv)
    from .pipeline import Bayan
    b = Bayan(device=a.device, language=a.language, mode=a.mode)
    if a.clip:
        res = [{"text": b.transcribe_clip(a.audio), "source": "FB2D"}]
    else:
        segs = _load_segments(a.segments) if a.segments else None
        res = b.transcribe_recording(a.audio, segments=segs, light=a.light)
    print("timings (s):", {k: round(v, 2) if isinstance(v, float) else v for k, v in b.timings.items()}, file=sys.stderr)
    s = json.dumps(res, ensure_ascii=False, indent=1)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(s)
    else:
        sys.stdout.buffer.write((s + "\n").encode("utf-8"))


if __name__ == "__main__":
    main()
