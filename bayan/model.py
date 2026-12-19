"""Frozen Cohere Transcribe 2.0 Nano: loading, prompt construction and encoding. No weights are ever modified."""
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

    # ------------------------------------------------------------------ encoder
    @torch.inference_mode()
    def encode(self, inp, alignment=False):
        """Encoder output for the decoder (the model's own encoder forward).

        alignment=True also keeps the two hidden states the alignment heads read, so word timing (bayan.align) reuses this pass
        instead of running the encoder a second time.
        """
        kw = {}
        if alignment:
            hc = self.model.config.alignment_head_config
            kw["output_hidden_states"] = [hc.word_timestamp_layer + 1, hc.word_boundary_layer + 1]
        return self.model.model.encoder(inp["input_features"], attention_mask=inp["attention_mask"], **kw)
