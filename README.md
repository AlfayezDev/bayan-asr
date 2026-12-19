---
license: apache-2.0
language:
- ar
- en
base_model: CohereLabs/cohere-transcribe-2.0-nano
pipeline_tag: automatic-speech-recognition
tags:
- arabic
- saudi-dialect
- speech-recognition
- decoding
---

# BAYAN (بَيَان)

**BAYAN is a decoding layer on top of the frozen [Cohere Transcribe 2.0 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) model.** It adds no weights and does no training. It changes only how Nano's outputs are searched and assembled.

On the Saudi-dialect test set SADA, it cuts Nano's word error rate from **33.0% to 28.0%**. That puts small Nano ahead of the larger 2B model with standard decoding (29.7%).

## How it works
1. **Beam-2 decoding.** Deterministic beam search with two hypotheses, ranked by length-normalised log-probability, stopping once two hypotheses have finished. "Dynamic" refers to the compact cache layout: only live rows are forwarded. Its output is the same as `generate(num_beams=2, length_penalty=1.0, early_stopping=True)` (checked in `tests/test_model.py`). This step runs on every clip.
2. **Windowed re-decoding of long recordings.** 20 s windows with a 10 s hop slide over the whole recording, so each segment is decoded with its surrounding audio. Each word is timed and mapped back to its segment.
3. **Damage guard.** For each segment where the two versions differ, Nano scores both on the segment audio. The windowed version replaces the per-segment version only if its summed log-probability on the differing words (plus one word either side) is not worse by more than 0.1 nat. The sum leans towards the shorter text, which blocks the windowed version's typical error, inserted words from neighbouring audio (see `bayan/guard.py`).

Steps 2 and 3 apply only when a full recording is available. For isolated short clips, BAYAN is step 1 alone.

## Results

### Arabic: Open Universal Arabic ASR Leaderboard sets
WER %, lower is better. Official test lists and official normalizer; all systems decoded the same audio.

| System | SADA | MASC clean | MASC noisy | Casablanca | Avg (4) |
|---|---|---|---|---|---|
| Nano, Cohere settings (our run) | 33.01 | 15.85 | 24.82 | 50.69 | 31.09 |
| **Nano + BAYAN** | **28.02** | 15.91 | 24.50 | **48.48** | **29.23** |
| 2B, standard decoding (our run) | 29.70 | 15.11 | 22.81 | 44.33 | 27.99 |
| *Nano, published by Cohere* | *30.61* | *15.61* | *24.35* | *47.53* | *29.53* |
| *2B, published by Cohere* | *26.89* | *14.98* | *22.75* | *42.42* | *26.76* |

- **SADA** gain vs Nano greedy decoding with the same Arabic/clean prompt BAYAN uses (36.21 WER): 7020 fewer word errors, 95% CI [4980, 9230] (bootstrap clustered by episode).
- **Casablanca** gain: 1688 fewer errors, 95% CI [724, 2875]. MASC: no meaningful change.
- **Not run:** MGB-2 and Common Voice 18 were not available to us.
- **Reproduction gap:** our run of Nano in Cohere's settings matches their published MASC numbers within 0.5 points. It is 2.4 points worse on SADA and 3.2 points worse on Casablanca, for reasons we have not identified. Comparisons inside our table are like-for-like; comparisons against published numbers carry this gap.

### English: Open ASR Leaderboard sets (no harm check)
About 2000 utterances per set, sampled deterministically. Cohere settings, official normalizer. All clips are short and isolated, so BAYAN here is step 1 alone.

| | SPGISpeech | VoxPopuli | URGENT24 | GigaSpeech | AMI | Earnings22 | Avg |
|---|---|---|---|---|---|---|---|
| Nano | 2.23 | 6.51 | 8.83 | 7.78 | 8.41 | 8.61 | 7.06 |
| **Nano + BAYAN** | **2.14** | **6.47** | 8.73 | 7.78 | 8.42 | 8.63 | **7.03** |
| 2B | 1.98 | 6.36 | 6.74 | 7.47 | 7.42 | 8.35 | 6.39 |

- **Significant improvements:** SPGISpeech and VoxPopuli.
- **No change:** the other four sets.
- **No significant regressions** on any set.

### Settings and tuning
- **Frozen models:** Nano revision `5c711e69`, 2B revision `48365bd7`.
- **Guard threshold (0.1):** chosen on a private Saudi conversational development set. It was confirmed on a separate held-out split and never tuned on any test set above.

## Usage
```bash
pip install -r requirements.txt   # torchaudio is required for word timing
python -m bayan recording.wav --segments segments.json --out result.json
python -m bayan clip.wav --light            # step 1 only (short clips, or fastest mode)
```
```python
from bayan import Bayan
b = Bayan(device="auto")                     # GPU if available, else CPU
text = b.transcribe_clip("clip.wav")
rows = b.transcribe_recording("recording.wav", segments=[(3.99, 14.89), (15.96, 19.30)])
```
If no segments are given, a simple energy-based voice activity detector creates them. That detector is a convenience and was not part of the evaluated method.

Audio longer than one model chunk (about 35 s) is split by the processor at quiet points, and each chunk is decoded on its own.

## CPU
- **Hardware:** BAYAN runs on CPU and GPU. Device is chosen automatically, using float32 on CPU and bfloat16 on GPU.
- **Speed:** on a laptop CPU (Intel Core Ultra 7 155H), 10 SADA segments (30.6 s of speech):
  - Nano: 4–7 s
  - BAYAN light (step 1 only): 4–10 s
  - BAYAN full: about 20–25 s
  - 2B: 12–22 s
  - Laptop timings varied up to 2× between runs.
- **Where the full mode spends its time:** windowed re-decoding of the recording.
- **Requirement:** load the model once per process. The first call pays a warm-up cost.

## Requirements and caveats
- **`torchaudio` is required** for the full mode (word timing). Without it, `transcribe_recording` raises `ImportError`; `--light` still works.
- **`transformers`** is pinned to the commit used in our evaluation.
- **Use case:** BAYAN helps most on long, conversational dialect recordings. On isolated read or broadcast clips, expect small or no gains.

## Tests and evaluation
```bash
python -m pytest                                   # model-free logic tests
BAYAN_MODEL_TESTS=1 python -m pytest tests/test_model.py   # loads Nano (~1 GB)
python scripts/eval_sada.py decode --files batch_1/6k_SBA_107_0.wav --out runs/sada.jsonl
python scripts/eval_sada.py score runs/sada.jsonl  # greedy / FB2D / C2 / guard margins, with deletions and insertions
```

## Credits and license
- **Base model:** Cohere Transcribe 2.0 Nano by Cohere Labs (Apache-2.0).
- **BAYAN code:** Apache-2.0.
