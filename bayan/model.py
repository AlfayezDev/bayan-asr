"""Frozen Cohere Transcribe 2.0 Nano: loading, prompt construction, and the native B0 encoder. No weights are ever modified."""
import os

import torch

NANO_REPO = "CohereLabs/cohere-transcribe-2.0-nano"
NANO_REV = "5c711e69110b7a9759876fe2e1ad4d831ab7bdc8"


def resolve_device(device="auto"):
    if device in (None, "auto"):
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


class Engine:
    """Holds the single model + processor instance shared by every stage (FB2D, alignment, guard)."""

    def __init__(self, device="auto", language="ar", mode="clean", dtype=None, token=None):
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
        self.device = resolve_device(device)
        if dtype is None:
            dtype = torch.float32 if self.device == "cpu" else torch.bfloat16
        token = token or os.environ.get("HF_TOKEN") or None
        self.language = None if language in (None, "auto") else language
        self.mode = mode
        self.proc = AutoProcessor.from_pretrained(NANO_REPO, revision=NANO_REV, token=token)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(NANO_REPO, revision=NANO_REV, dtype=dtype, token=token).to(self.device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        self.model = model
        e = model.generation_config.eos_token_id
        self.eos = set(e if isinstance(e, (list, tuple)) else [e])
        self.n_eos = len(e) if isinstance(e, (list, tuple)) else (1 if e is not None else len(self.eos))

    # ------------------------------------------------------------------ inputs
    def make_inputs(self, audio):
        """audio: path to an audio file, or a 16 kHz mono float32 numpy array."""
        return self.proc.apply_transcription_request(audio, language=self.language, transcript_mode=self.mode).to(self.model.device, dtype=self.model.dtype)

    # ------------------------------------------------------------------ encoder (native, B0)
    def _prepare(self, inp):
        from transformers.masking_utils import create_bidirectional_mask
        enc = self.model.model.encoder
        am = inp["attention_mask"]
        with torch.no_grad():
            h = enc.subsampler(inp["input_features"], am)
            pos_ids = torch.arange(h.shape[1], device=h.device)[None]
            pe = enc.rotary_emb(h, pos_ids)
            om = enc._get_output_attention_mask(am, target_length=h.shape[1])
            cm = om[:, None, None, :]
            amask = create_bidirectional_mask(config=enc.config, inputs_embeds=h, attention_mask=om)
        return h, pe, om, cm, amask

    def encode(self, inp):
        """Native encoder output object (what the decoder expects). Layer-by-layer, op-for-op identical to the block forward."""
        from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2EncoderModelOutput
        enc = self.model.model.encoder
        h, pe, om, cm, amask = self._prepare(inp)
        with torch.inference_mode():
            for blk in enc.layers:
                h = h + 0.5 * blk.feed_forward1(blk.norm_feed_forward1(h))
                att, _ = blk.self_attn(hidden_states=blk.norm_self_att(h), position_embeddings=pe, attention_mask=amask)
                h = h + att
                h = h + blk.conv(blk.norm_conv(h), attention_mask=cm)
                h = h + 0.5 * blk.feed_forward2(blk.norm_feed_forward2(h))
            h = enc.out_norm(h)
        return CohereAsrV2EncoderModelOutput(last_hidden_state=h, attention_mask=om.int() if om is not None else None)
