"""G6 damage guard: accept the C2 text for a segment only if its Nano teacher-forced log-probability, restricted to the words in which C2 and
FB2D differ (+-1 word) and measured on the segment audio padded by 1 s on both sides, is not worse than FB2D's by more than 0.1 nat.

SPAN RULE
  1. Each text is split on whitespace; each raw word is normalised (text.normalize_phase1) and may yield 0, 1 or more normalised words.
  2. For the candidate (C2): difflib.SequenceMatcher opcodes vs the base (FB2D) words; every non-equal opcode on candidate range [j1, j2)
     covers [j1-1, j2+1) clipped. For the base: the same on base ranges [i1-1, i2+1). No difference -> whole sentence.
  3. The span score is the sum of log p over the tokens whose character offsets overlap the raw words of the span (EOS added iff the span
     contains the last normalised word).
"""
import difflib
import re

import torch

from .text import normalize_phase1

PAD_S = 1.0
MARGIN = -0.1


def word_map(text):
    """-> (norm_words, ranges); ranges[i] = (char_start, char_end) of the raw word that produced norm word i."""
    words, rng = [], []
    for m in re.finditer(r"\S+", text or ""):
        for w in normalize_phase1(m.group(0)).split():
            words.append(w); rng.append((m.start(), m.end()))
    return words, rng


def compute_spans(wlists):
    n = len(wlists)
    spans = [set() for _ in range(n)]
    base = wlists[0]
    for k in range(1, n):
        sm = difflib.SequenceMatcher(None, base, wlists[k], autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            spans[0].update(range(max(0, i1 - 1), min(len(base), i2 + 1)))
            spans[k].update(range(max(0, j1 - 1), min(len(wlists[k]), j2 + 1)))
    for k in range(n):
        if not spans[k]:
            spans[k] = set(range(len(wlists[k])))
    return spans


def _tokens_with_offsets(tk, text):
    if getattr(tk, "is_fast", False):
        en = tk(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = [int(x) for x in en["input_ids"]]
        offs = []
        for s, t in en["offset_mapping"]:
            while s < t and text[s].isspace():
                s += 1
            offs.append((s, t))
        return ids, offs
    ids = [int(x) for x in tk.encode(text, add_special_tokens=False)]
    offs, prev = [], 0
    for i in range(len(ids)):
        cur = len(tk.decode(ids[:i + 1]))
        offs.append((min(prev, len(text)), min(cur, len(text)))); prev = cur
    return ids, offs


@torch.inference_mode()
def span_scores(engine, audio, texts, chunk=8):
    """Teacher-forced Nano scores of `texts` (texts[0] = base) on `audio`. Returns (scores, span_scores), natural-log units, higher = better."""
    from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2EncoderModelOutput
    model, proc = engine.model, engine.proc
    tk = proc.tokenizer
    e = model.generation_config.eos_token_id
    eos = int(sorted(e if isinstance(e, (list, tuple)) else [e])[0])
    maps = [word_map(t) for t in texts]
    spans = compute_spans([m[0] for m in maps])
    inp = engine.make_inputs(audio)
    enc = engine.encode(inp)
    prompt = inp["decoder_input_ids"][0].tolist(); pl = len(prompt)
    toks = [_tokens_with_offsets(tk, t) for t in texts]
    sc, ss = [None] * len(texts), [None] * len(texts)
    for c0 in range(0, len(texts), chunk):
        idx = list(range(c0, min(len(texts), c0 + chunk)))
        N = len(idx)
        seqs = [prompt + toks[i][0] + [eos] for i in idx]
        Lm = max(len(s) for s in seqs)
        x = torch.zeros(N, Lm, dtype=torch.long)
        for b, s in enumerate(seqs):
            x[b, :len(s)] = torch.tensor(s)
        x = x.to(model.device)
        h = enc.last_hidden_state.expand(N, -1, -1).contiguous(); m = enc.attention_mask.expand(N, -1).contiguous()
        lg = model(attention_mask=inp["attention_mask"].repeat(N, 1), decoder_input_ids=x[:, :-1],
                   encoder_outputs=CohereAsrV2EncoderModelOutput(last_hidden_state=h, attention_mask=m), use_cache=False).logits
        lp = torch.log_softmax(lg[:, pl - 1:].float(), -1).gather(2, x[:, pl:, None])[:, :, 0].cpu().tolist()
        for b, i in enumerate(idx):
            ids, offs = toks[i]
            tl = lp[b][:len(ids) + 1]
            sc[i] = float(sum(tl))
            words, rng = maps[i]
            sp = spans[i]
            if len(sp) == len(words):
                ss[i] = sc[i]; continue
            ivs = [rng[w] for w in sp]
            tot = 0.0
            for t, (s, e_) in enumerate(offs):
                if any(s < b2 and e_ > a2 for a2, b2 in ivs):
                    tot += tl[t]
            if words and (len(words) - 1) in sp:
                tot += tl[len(ids)]
            ss[i] = float(tot)
    return sc, ss


def accept_c2(engine, audio_padded, fb2d_text, c2_text):
    """Returns (accept: bool, span_scores [fb2d, c2])."""
    _, ss = span_scores(engine, audio_padded, [fb2d_text, c2_text])
    ok = ss[0] is not None and ss[1] is not None and ss[1] - ss[0] >= MARGIN
    return bool(ok), ss
