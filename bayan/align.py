"""Official word timestamps (CTC alignment head of the Nano model + processor.align_word_timestamps; needs torchaudio forced_align)."""
import torch


@torch.inference_mode()
def _heads_official(engine, inp):
    model = engine.model
    enc = model.model.encoder(inp["input_features"], attention_mask=inp["attention_mask"], output_hidden_states=True)
    al = model.get_alignment_logits(enc, inp["input_features"], inp["attention_mask"])
    return al.word_timestamp_logits[0].float(), al.word_boundary_logits[0].float()


def _official_align(engine, ctc, bnd, inp, text):
    from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2AlignmentLogits
    al = CohereAsrV2AlignmentLogits(word_timestamp_logits=ctc.detach().float().cpu()[None], word_boundary_logits=bnd.detach().float().cpu()[None])
    try:
        r = engine.proc.align_word_timestamps(text, al, inp["attention_mask"].cpu(), language="ar", audio_chunk_index=inp.get("audio_chunk_index"))
        return {"chunks": [{"text": c["text"], "timestamp": list(c["timestamp"])} for c in r["chunks"]],
                "unaligned_words": r.get("unaligned_words", []), "alignment_error": r.get("alignment_error")}
    except Exception as e:
        return {"chunks": [], "unaligned_words": [], "alignment_error": f"EXC {type(e).__name__}: {e}"}


def word_times(engine, inp, text, n_samples):
    """-> (words [(word, start_s, end_s)] relative to the clip, flags dict).

    If the processor split the audio into several chunks, or alignment fails / returns nothing for non-empty text, words are spread over the clip
    in proportion to their character counts and flags["align_fallback"] is set.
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
        ctc, bnd = _heads_official(engine, inp)
        off = _official_align(engine, ctc, bnd, inp, text)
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
