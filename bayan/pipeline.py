"""Public API: the Bayan class."""
import time
from math import gcd

import numpy as np

from . import fb2d as _fb2d
from .guard import PAD_S, accept_c2
from .model import Engine
from .text import normalize
from .vad import energy_segments
from .windows import SR, c2_texts


def _chunk_rows(inp):
    """The processor splits audio longer than one model chunk (~35 s) into several rows at quiet points. FB2D decodes one row at a
    time, so return single-row inputs, one per chunk, in order."""
    n = int(inp["input_features"].shape[0])
    if n == 1:
        return [inp]
    keys = ("input_features", "attention_mask", "decoder_input_ids")
    return [dict({k: inp[k][i:i + 1] for k in keys}, audio_chunk_index=[(0, None)]) for i in range(n)]


def load_audio(path):
    """16 kHz mono float32 array (soundfile; channels averaged; scipy resample_poly if the file is not 16 kHz)."""
    import soundfile as sf
    x, sr = sf.read(path, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    if sr != SR:
        import scipy.signal as ss
        g = gcd(SR, sr)
        x = ss.resample_poly(x, SR // g, sr // g).astype("float32")
    return x


class Bayan:
    """BAYAN = FB2D (deterministic dynamic beam-2) + C2 windowing + G6 damage guard on top of the frozen Cohere Transcribe 2.0 Nano.

    b = Bayan(device="auto", language="ar", mode="clean")
    b.transcribe_clip(path)                              # FB2D only (isolated short clips)
    b.transcribe_recording(path, segments=[(s, e), ...])  # full BAYAN
    b.greedy_clip(path)                                  # plain greedy baseline
    The model is loaded once and shared by all stages. `b.timings` holds the wall seconds of the last call per stage.
    """

    def __init__(self, device="auto", language="ar", mode="clean", token=None):
        self.engine = Engine(device=device, language=language, mode=mode, token=token)
        self.timings = {}
        self.details = {}

    # ------------------------------------------------------------------ clips
    def _fb2d_audio(self, audio):
        """FB2D on a path or 16 kHz float32 array. Audio longer than one model chunk is split by the processor at quiet points and
        each chunk is decoded on its own (FB2D decodes one chunk at a time)."""
        texts = []
        for inp in _chunk_rows(self.engine.make_inputs(audio)):
            enc = self.engine.encode(inp)
            texts.append(_fb2d.fb2d(self.engine, inp, enc)["text"])
        return " ".join(t.strip() for t in texts if t and t.strip())

    def transcribe_clip(self, path):
        """FB2D transcript of an isolated clip (path or 16 kHz float32 array)."""
        t0 = time.perf_counter()
        text = self._fb2d_audio(path)
        self.timings = {"fb2d": time.perf_counter() - t0}
        return text

    def greedy_clip(self, path):
        """Plain greedy transcript (baseline for comparison)."""
        t0 = time.perf_counter()
        inp = self.engine.make_inputs(path)
        enc = self.engine.encode(inp)
        text = _fb2d.greedy(self.engine, inp, enc)
        self.timings = {"greedy": time.perf_counter() - t0}
        return text

    # ------------------------------------------------------------------ recordings
    def transcribe_recording(self, path, segments=None, light=False):
        """Transcribe segments of a recording.

        segments: [(start_s, end_s), ...] relative to the recording. If None, segments are created with a simple energy-based VAD
        (bayan.vad.energy_segments): a convenience, NOT part of the evaluated method.
        light=True: FB2D per segment only. light=False: full BAYAN (FB2D + C2 windowing over the whole recording + G6 guard per segment).
        Returns [{"start","end","text","source": "FB2D"|"C2"}].
        """
        x = load_audio(path) if isinstance(path, (str, bytes)) or hasattr(path, "__fspath__") else np.asarray(path, dtype="float32")
        dur = len(x) / float(SR)
        if segments is None:
            segments = energy_segments(x)
        segments = [(float(a), float(b)) for a, b in segments]
        tm = {}
        t0 = time.perf_counter()
        base = []
        for a, b in segments:
            clip = x[int(max(0, a) * SR):int(min(dur, b) * SR)]
            base.append(self._fb2d_clip(clip))
        tm["fb2d"] = time.perf_counter() - t0
        out = [{"start": a, "end": b, "text": t, "source": "FB2D"} for (a, b), t in zip(segments, base)]
        if not light and segments:
            t0 = time.perf_counter()
            c2, info = c2_texts(self.engine, x, segments)
            tm["c2"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            n_diff = 0
            for i, (a, b) in enumerate(segments):
                if normalize(c2[i]) == normalize(base[i]):
                    continue
                n_diff += 1
                pad = x[int(max(0, a - PAD_S) * SR):int(min(dur, b + PAD_S) * SR)]
                ok, ss, nt = accept_c2(self.engine, pad, base[i], c2[i])
                out[i]["guard_span_scores"] = {"FB2D": ss[0], "C2": ss[1]}
                out[i]["guard_span_tokens"] = {"FB2D": nt[0], "C2": nt[1]}
                if ok:
                    out[i]["text"] = c2[i]; out[i]["source"] = "C2"
            tm["guard"] = time.perf_counter() - t0
            tm["n_c2_differs"] = n_diff
            tm.update(info)
        self.timings = tm
        self.details = {"fb2d": base, "c2": c2 if (not light and segments) else None}
        return out

    def _fb2d_clip(self, clip):
        if len(clip) == 0:
            return ""
        return self._fb2d_audio(clip)
