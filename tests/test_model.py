"""Tests that load the frozen Nano model (about 1 GB download). Run with BAYAN_MODEL_TESTS=1 python -m pytest tests/test_model.py."""
import os

import numpy as np
import pytest
import torch

pytestmark = pytest.mark.skipif(os.environ.get("BAYAN_MODEL_TESTS") != "1", reason="set BAYAN_MODEL_TESTS=1 to load the model")

CLIPS = ["ar_eg-1672__row_000408.wav", "ar_eg-1795__row_000336.wav"]


@pytest.fixture(scope="module")
def bayan():
    from bayan import Bayan
    return Bayan(device="cpu")


@pytest.fixture(scope="module")
def clips():
    from huggingface_hub import hf_hub_download

    from bayan.model import NANO_REPO, NANO_REV
    from bayan.pipeline import load_audio
    return [load_audio(hf_hub_download(NANO_REPO, f"tests/audio/{f}", revision=NANO_REV)) for f in CLIPS]


def _legacy_encode(engine, inp):
    """The encoder forward BAYAN 0.1.0 re-implemented layer by layer (kept here only to prove the native call is identical)."""
    from transformers.masking_utils import create_bidirectional_mask
    enc = engine.model.model.encoder
    am = inp["attention_mask"]
    with torch.inference_mode():
        h = enc.subsampler(inp["input_features"], am)
        pe = enc.rotary_emb(h, torch.arange(h.shape[1], device=h.device)[None])
        om = enc._get_output_attention_mask(am, target_length=h.shape[1])
        amask = create_bidirectional_mask(config=enc.config, inputs_embeds=h, attention_mask=om)
        for blk in enc.layers:
            h = h + 0.5 * blk.feed_forward1(blk.norm_feed_forward1(h))
            h = h + blk.self_attn(hidden_states=blk.norm_self_att(h), position_embeddings=pe, attention_mask=amask)[0]
            h = h + blk.conv(blk.norm_conv(h), attention_mask=om[:, None, None, :])
            h = h + 0.5 * blk.feed_forward2(blk.norm_feed_forward2(h))
        return enc.out_norm(h), om.int()


def test_native_encoder_matches_legacy(bayan, clips):
    for x in clips:
        inp = bayan.engine.make_inputs(x)
        h, m = _legacy_encode(bayan.engine, inp)
        for alignment in (False, True):
            enc = bayan.engine.encode(inp, alignment=alignment)
            assert torch.equal(enc.attention_mask, m)
            assert torch.equal(enc.last_hidden_state, h)


def test_single_pass_alignment_matches_second_pass(bayan, clips):
    from bayan.align import word_times
    for x in clips:
        inp = bayan.engine.make_inputs(x)
        enc = bayan.engine.encode(inp, alignment=True)
        text = bayan.transcribe_clip(x)
        one_pass = word_times(bayan.engine, inp, text, len(x), enc=enc)
        two_pass = word_times(bayan.engine, inp, text, len(x))  # no hidden states: runs the encoder again
        assert one_pass == two_pass
        assert not one_pass[1].get("align_fallback")


def test_long_clip_is_decoded_in_chunks(bayan, clips):
    a, b = clips
    gap = np.zeros(8000, dtype="float32")
    long = np.concatenate([b, gap, a, gap, b])  # about 60 s: more than one model chunk
    assert bayan.engine.make_inputs(long)["input_features"].shape[0] > 1
    text = bayan.transcribe_clip(long)
    first, last = bayan.transcribe_clip(b).split(), bayan.transcribe_clip(a).split()
    assert first[0] in text.split()[:3] and last[-1].strip(".") in text.replace(".", "")


def test_recording_with_a_long_segment(bayan, clips):
    a, b = clips
    x = np.concatenate([b, a, b, a])
    dur = len(x) / 16000
    rows = bayan.transcribe_recording(x, segments=[(0.0, dur - 12.0), (dur - 10.0, dur)])
    assert len(rows) == 2 and all(r["text"] for r in rows)


def test_fb2d_matches_hf_beam2(bayan, clips):
    """FB2D is standard beam search: the same output as generate(num_beams=2, length_penalty=1.0, early_stopping=True)."""
    from bayan import fb2d
    eng = bayan.engine
    for x in clips:
        inp = eng.make_inputs(x)
        enc = eng.encode(inp)
        ours = fb2d.fb2d(eng, inp, enc)["text"]
        out = eng.model.generate(attention_mask=inp["attention_mask"], decoder_input_ids=inp["decoder_input_ids"], encoder_outputs=enc,
                                 do_sample=False, num_beams=2, length_penalty=1.0, early_stopping=True, max_new_tokens=512)
        assert ours == eng.proc.decode(out, skip_special_tokens=True, audio_chunk_index=inp["audio_chunk_index"])[0]
