"""Official word timestamps (alignment heads of the Nano model + processor.align_word_timestamps; needs torchaudio forced_align)."""
import warnings

import torch


def require_torchaudio():
    """Word timing needs torchaudio. Without it every window would silently fall back to character-proportional timing and
    windowed words would land in the wrong segments, so fail loudly instead."""
    from transformers.utils import is_torchaudio_available
    if not is_torchaudio_available():
        raise ImportError("BAYAN's windowed re-decoding needs torchaudio for word timing (pip install torchaudio). "
                          "Use light=True / --light to run without it.")


@torch.inference_mode()
def _alignment_logits(engine, inp, enc):
    """Alignment logits from an encoder output that kept the alignment hidden states (engine.encode(inp, alignment=True));
    runs the encoder again only if it did not."""
    model = engine.model
    if getattr(enc, "hidden_states", None) is None:
        enc = engine.encode(inp, alignment=True)
    return model.get_alignment_logits(enc, inp["input_features"], inp["attention_mask"])


def _official_align(engine, al, inp, text):
    from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2AlignmentLogits
    al = CohereAsrV2AlignmentLogits(word_timestamp_logits=al.word_timestamp_logits.detach().float().cpu(),
                                    word_boundary_logits=al.word_boundary_logits.detach().float().cpu())
    try:
        r = engine.proc.align_word_timestamps(text, al, inp["attention_mask"].cpu(), language=engine.language,
                                              audio_chunk_index=inp.get("audio_chunk_index"))
    except ImportError:
        raise
    except Exception as e:  # an alignment failure on one window: fall back for that window, but say so
        warnings.warn(f"word alignment failed ({type(e).__name__}: {e}); using character-proportional timing for this window")
        return {"chunks": [], "unaligned_words": [], "alignment_error": f"EXC {type(e).__name__}: {e}"}
    return {"chunks": [{"text": c["text"], "timestamp": list(c["timestamp"])} for c in r["chunks"]],
            "unaligned_words": r.get("unaligned_words", []), "alignment_error": r.get("alignment_error")}


def word_times(engine, inp, text, n_samples, enc=None):
    """-> (words [(word, start_s, end_s)] relative to the clip, flags dict).

    enc: the encoder output used to decode `text`; pass one from engine.encode(inp, alignment=True) to avoid a second encoder pass.
    If the processor split the audio into several chunks, or alignment fails / returns nothing for non-empty text, words are spread
    over the clip in proportion to their character counts and flags["align_fallback"] is set.
    """
    flags = {}
    words = []
    if not text.strip():
        return words, flags
    multi = int(inp["input_features"].shape[0]) != 1
    fb = False
    if multi:
        fb = True; flags["multi_chunk"] = True
    else:
        off = _official_align(engine, _alignment_logits(engine, inp, enc), inp, text)
        words = [(c["text"], float(c["timestamp"][0]), float(c["timestamp"][1])) for c in off["chunks"]
                 if c["timestamp"] is not None and c["timestamp"][0] is not None and c["timestamp"][1] is not None]
        if off.get("alignment_error") or not words:
            fb = True; flags["align_error"] = str(off.get("alignment_error"))[:200]
        if off.get("unaligned_words"):
            flags["n_unaligned"] = len(off["unaligned_words"])
    if fb:
        dur = n_samples / 16000.0
        ws = text.split(); tot = sum(len(w) for w in ws) or 1; t = 0.0; words = []
        for w in ws:
            d = dur * len(w) / tot; words.append((w, t, t + d)); t += d
        flags["align_fallback"] = True
    return words, flags
