# Dataset provenance and release boundaries — Nano and related research

This repository publishes decoding algorithms and aggregate statistics, **not** private Skyrim game audio, synthesised training recordings, fine-tuned weights or protected benchmark inputs.

## Nano's original domain adaptation

The Nano fine-tune was trained on locally extracted Skyrim voice lines and general speech replay, distinct from the published decoder project:

| Source | Training rows | Held-out validation rows | Purpose |
| --- | ---: | ---: | --- |
| Approved Skyrim original voice lines | 6,170 | 318 | Real in-world speech, NPC names, vocabulary and voice types |
| LibriSpeech replay | 1,200 | 96 | General English retention |
| **Total** | **7,370** | **414** | Training/validation dataset, not the public 356-clip benchmark |

The Skyrim corpus contains copyrighted game recordings and derived text; no raw audio or dialogue manifests may be redistributed here. LibriSpeech is an external corpus; source attribution and original conditions apply (https://www.openslr.org/12). Speaker-aware and training/evaluation exclusions were applied, but upstream pretraining overlap for the base models is not independently auditable.

## Independent benchmarks

- **9 December 356-clip Mac MLX test:** 200 held-out Skyrim voice clips, 108 synthetic test recordings, 48 LibriSpeech recordings; fixed 96-term hint list with distractors. The recorded 164 hinted-term occurrences are not the same as the PC benchmark's name-target counts. See [original benchmark](benchmark-2026-12-09.md).
- **13 December frozen 4,417-clip PC test:** 2,559 fresh clips (vanilla seen/unseen voices, modded dialogue, custom names, 400 clean LibriSpeech) plus 1,234 prior validation clips, 384 diagnostic/control clips, and 240 noise/echo clips. Fresh subset used for main 5.195% → 4.366% raw Nano comparison. See [expanded benchmark](benchmark-2026-12-13-frozen.md).
- **Production-path benchmarks** on the Mac are kept separate from CUDA experiments and vendor API latency. In particular, results from a 2B contextual decoder cannot be attributed to Nano.

## Later 2B data work (documented for comparison only)

The separate 2B project expanded training to 13,181 V7 examples: 6,170 original Skyrim voice lines, 5,811 examples derived from **actual SkyrimNet dialogue captured in live-play conversation logs and subsequently spoken by Reverb TTS with cloned character voices**, and 1,200 LibriSpeech replay examples. Those 5,811 examples were processed into reviewed, speaker-/character-tagged **audio–transcript pairs**: the recorded gameplay dialogue remained the target text, while the speech signal was synthesized. Unsupported tags, pathological utterances and unresolved voice mappings were filtered. These data were **not** used to train this Nano checkpoint. Cloned synthetic audio may carry shared TTS artefacts, so independent real-speaker evaluation remains essential.

A newer **V9 candidate is in preparation**, targeting accent and acoustic weaknesses using a bounded selection of VCTK (CC BY 4.0), FLEURS English US (CC BY 4.0), OpenSLR room responses/noise, and EdAcc for independent evaluation only. **Those datasets were not part of Nano, V7 or V8 training.** Downloading or preprocessing a dataset is not evidence that a subsequent checkpoint trained on it.

Official sources: [VCTK 16 kHz](https://huggingface.co/datasets/saeedzou/vctk-16khz), [FLEURS](https://huggingface.co/datasets/google/fleurs), [OpenSLR28](https://www.openslr.org/28/), [EdAcc](https://huggingface.co/datasets/edinburghcstr/edacc). Check original dataset cards and redistribution terms before publishing derivative audio or annotations.

## Public-repo rules

Publish only authored decoder source, package metadata, synthetic examples explicitly cleared for redistribution, testing code, aggregate numeric results and methodology. Never commit training audio, original Skyrim subtitles, speaker/voice mappings, raw benchmark hypotheses, private term-frequency counts, model/adapter files, credentials or downloaded corpora. Dates and scores are experiment-specific rather than guarantees of production performance.
