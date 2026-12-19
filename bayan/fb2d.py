"""FB2D: deterministic dynamic beam-2 decoding on the frozen Nano decoder (plus the greedy baseline).

Per-utterance beams, early stopping when the finished pool holds K hypotheses, length-normalised score cum / g**lp (fp32),
stable sort for deterministic tie-breaking, compact ("dynamic") cache layout in which only live rows are forwarded.
"""
import numpy as np
import torch

K_FB2D = 2


# ============================================================================ backend-agnostic search core
def _run_core(be, B, K, max_new, eos, n_eos, lp=1.0):
    eos = set(int(e) for e in eos)
    logp = be.prefill()
    dev = logp.device
    V = logp.shape[-1]
    kk = min(max(2, 1 + n_eos) * K, K * V)
    m = [1] * B
    rows = [[u] for u in range(B)]
    cum = [[0.0] for _ in range(B)]
    hyps = [[[]] for _ in range(B)]
    anc = [[[]] for _ in range(B)]
    pool = [[] for _ in range(B)]
    for g in range(1, max_new + 1):
        if not any(x > 0 for x in m):
            break
        G = np.zeros((B, K), dtype=np.int64)
        C = np.full((B, K), -np.inf, dtype=np.float32)
        for u in range(B):
            r0 = rows[u][0] if rows[u] else 0
            for j in range(K):
                if j < m[u]:
                    G[u, j] = rows[u][j]; C[u, j] = cum[u][j]
                else:
                    G[u, j] = r0
        gi = torch.as_tensor(G, device=dev)
        ct = torch.as_tensor(C, dtype=torch.float32, device=dev)
        acc = (logp[gi] + ct[:, :, None]).reshape(B, K * V)
        idx = torch.sort(acc, dim=1, descending=True, stable=True)[1][:, :kk]
        vals = acc.gather(1, idx); flat = idx
        if torch.isnan(vals).any():
            raise FloatingPointError("NaN in candidate scores at step %d" % g)
        sc = vals / float(g ** lp)
        v_np = vals.cpu().numpy(); s_np = sc.cpu().numpy(); f_np = flat.cpu().numpy()
        upd = [None] * B
        for u in range(B):
            if m[u] == 0:
                continue
            v = v_np[u]; s = s_np[u]; f = f_np[u]
            par = f // V; tok = f % V
            nk = int(np.isfinite(v).sum())
            hit = [(int(tok[j]) in eos) or g >= max_new for j in range(nk)]
            if len(pool[u]) < K:
                for j in range(min(K, nk)):
                    if hit[j]:
                        pool[u].append((float(s[j]), hyps[u][par[j]] + [int(tok[j])], float(v[j]), int(tok[j]) in eos, g,
                                        anc[u][par[j]] + [int(par[j])]))
                pool[u] = sorted(pool[u], key=lambda x: -x[0])[:K]
            run = [j for j in range(nk) if not hit[j]][:K]
            if len(pool[u]) >= K or not run or g >= max_new:
                m[u] = 0
                continue
            upd[u] = run
        if not any(upd[u] is not None for u in range(B)):
            break
        R_old = logp.shape[0]
        pg, tk, uor = [], [], []
        new_rows, new_m, new_cum, new_hyps, new_anc = [], [], [], [], []
        for u in range(B):
            run = upd[u]
            if run is None:
                new_rows.append([]); new_m.append(0); new_cum.append([]); new_hyps.append([]); new_anc.append([])
                continue
            v = v_np[u]; f = f_np[u]
            par = f // V; tok = f % V
            ps = [int(par[j]) for j in run]
            tks = [int(tok[j]) for j in run]
            parent_rows = [rows[u][p] for p in ps]
            start = len(pg)
            for j in range(len(run)):
                pg.append(parent_rows[j]); tk.append(tks[j]); uor.append(u)
            new_rows.append(list(range(start, start + len(run))))
            new_m.append(len(run))
            new_cum.append([float(v[j]) for j in run])
            new_hyps.append([hyps[u][p] + [t] for p, t in zip(ps, tks)])
            new_anc.append([anc[u][p] + [p] for p in ps])
        R_new = len(pg)
        if R_new == 0:
            break
        identity = (R_new == R_old) and pg == list(range(R_old))
        pgt = torch.as_tensor(pg, dtype=torch.long, device=dev)
        tkt = torch.as_tensor(tk, dtype=torch.long, device=dev)
        uort = torch.as_tensor(uor, dtype=torch.long, device=dev)
        logp = be.step(pgt, tkt, uort, identity, not identity)
        rows, m, cum, hyps, anc = new_rows, new_m, new_cum, new_hyps, new_anc
    out = []
    for u in range(B):
        cands = [{"gen_ids": f[1], "score": f[0], "logprob": f[2], "eos": f[3], "finish_step": f[4], "parents": f[5]} for f in pool[u]]
        order = sorted(range(len(cands)), key=lambda i: (-cands[i]["score"], i))
        out.append([cands[i] for i in order])
    return out


# ============================================================================ HF backend
class _ZeroProj(torch.nn.Module):
    """Stand-in for multi_modal_projector during cached decoder steps (cross K/V are already cached): zero-cost view of the right width."""

    def __init__(self, dd, dtype, device):
        super().__init__()
        self.dd = dd
        self.register_buffer("buf", torch.zeros(1, 1, dd, dtype=dtype, device=device), persistent=False)

    def forward(self, x):
        return self.buf.expand(x.shape[0], x.shape[1], self.dd)


class _HFBackend:
    def __init__(self, model, inp, enc):
        self.model = model
        self.dev = model.device
        self.prompts = inp["decoder_input_ids"][0][None].to(self.dev).long()
        h = enc.last_hidden_state
        h = h[0] if h.dim() == 3 else h
        am = getattr(enc, "attention_mask", None)
        am = torch.ones(h.shape[0], dtype=torch.long, device=h.device) if am is None else am.reshape(-1).long()
        Tmax = h.shape[0]; D = h.shape[-1]; dt = h.dtype
        self.lhs = torch.zeros(1, Tmax, D, dtype=dt, device=self.dev)
        self.mask = torch.zeros(1, Tmax, dtype=torch.long, device=self.dev)
        self.lhs[0, :h.shape[0]] = h.to(self.dev)
        self.mask[0, :am.shape[0]] = am.to(self.dev)
        self.zero = torch.zeros(1, Tmax, D, dtype=dt, device=self.dev)
        with torch.inference_mode():
            dd = int(self.model.model.multi_modal_projector(self.lhs[:1, :1]).shape[-1])
        self._zproj = _ZeroProj(dd, dt, self.dev)
        self.cache = None

    def _eo(self, mask_rows, lhs):
        from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2EncoderModelOutput
        return CohereAsrV2EncoderModelOutput(last_hidden_state=lhs, attention_mask=mask_rows)

    @torch.inference_mode()
    def prefill(self):
        eo = self._eo(self.mask, self.lhs)
        o = self.model(attention_mask=None, decoder_input_ids=self.prompts, encoder_outputs=eo, cache=None, use_cache=True)
        self.cache = o.cache
        return torch.log_softmax(o.logits[:, -1, :].float(), dim=-1)

    @torch.inference_mode()
    def step(self, pg, tok, uor, identity, layout_changed):
        if not identity:
            for layer in self.cache.self_attention_cache.layers:
                layer.reorder_cache(pg)
            if layout_changed:
                for layer in self.cache.cross_attention_cache.layers:
                    layer.reorder_cache(pg)
        eo = self._eo(self.mask[uor], self.zero.expand(uor.shape[0], self.mask.shape[1], -1))
        inner = self.model.model
        real = inner.multi_modal_projector
        inner.multi_modal_projector = self._zproj
        try:
            o = self.model(attention_mask=None, decoder_input_ids=tok[:, None], encoder_outputs=eo, cache=self.cache, use_cache=True)
        finally:
            inner.multi_modal_projector = real
        self.cache = o.cache
        return torch.log_softmax(o.logits[:, -1, :].float(), dim=-1)


# ============================================================================ public functions
@torch.inference_mode()
def fb2d(engine, inp, enc, max_new=512):
    """FB2D on one utterance. Returns {"text", "gen_ids", "score", "candidates"} (candidates best first, each with "text")."""
    be = _HFBackend(engine.model, inp, enc)
    cands = _run_core(be, 1, K_FB2D, max_new, engine.eos, engine.n_eos)[0]
    prompt = inp["decoder_input_ids"][0].tolist()
    for c in cands:
        c["text"] = engine.proc.decode(torch.tensor([prompt + c["gen_ids"]]), skip_special_tokens=True, audio_chunk_index=inp["audio_chunk_index"])[0]
    if not cands:
        raise RuntimeError("no finished candidate")
    best = cands[0]
    return {"text": best["text"], "gen_ids": best["gen_ids"], "score": best["score"], "candidates": cands}


@torch.inference_mode()
def greedy(engine, inp, enc, max_new_tokens=512):
    """Plain greedy decoding (baseline) with the model's own generate()."""
    out = engine.model.generate(attention_mask=inp["attention_mask"], decoder_input_ids=inp["decoder_input_ids"], encoder_outputs=enc,
                                do_sample=False, max_new_tokens=max_new_tokens)
    return engine.proc.decode(out, skip_special_tokens=True, audio_chunk_index=inp["audio_chunk_index"])[0]
