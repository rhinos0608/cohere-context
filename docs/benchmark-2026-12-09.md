# December 2026: fixed-corpus comparison and lessons

The first public release compared contextual search on 134 recordings (126 synthesized and 8 real human controls). Those clips helped develop the decoder, so they are development results, not independent test results. The later research used an optional privately trained Skyrim-specific Nano checkpoint, new in-world negatives, and a matched comparison with AssemblyAI Universal 3.6 Pro via OpenRouter. The standalone package now exposes the strongest local methods as named presets, independent of whether a checkpoint has been adapted.

## Final matched comparison

356 unique clips, 24.58 minutes, 4,296 reference words and 164 exact target-term occurrences. Each of 16 configurations completed all 356 clips (5,696 successful transcriptions). Every hinted method received the same fixed 96-term vocabulary, not reference-specific hints. Audio was mono 16 kHz PCM WAV.

| Source | Clips | Purpose |
|---|---:|---|
| Genuine Skyrim, with target terms | 100 | In-domain recognition |
| Genuine Skyrim, without target terms | 100 | Negative controls |
| Synthetic, custom characters | 48 | Eight positive/negative pairs, three voices |
| Synthetic, in-world terminology | 60 | Ten positive/negative pairs, three voices |
| LibriSpeech test-clean | 48 | Real out-of-domain speech |

Game clips came from voice types held out from adapter training; previous evaluation files and selected subtitle strings were excluded. LibriSpeech test offsets 350, 750, 1150, 1550 (12 rows each) were distinct from the test offsets used during adapter selection. The base model's pretraining corpus cannot be independently audited. The synthetic voices are not a substitute for spontaneous player speech.

All WERs use normalized word edit distance (case and punctuation ignored; numbers not expanded). Recall counts exact target occurrences, including multiword phrases. Strict false clips contain any excess hinted term, including a repeated term; spelling and grammatical variants can count as false. Inspect actual errors before treating this metric as a count of hallucinations.

| Method | Base WER | Base hits/164 | Base false clips | Adapted WER | Adapted hits/164 | Adapted false clips |
|---|---:|---:|---:|---:|---:|---:|
| Greedy, no hints | 5.656% | 76 | 0 | 3.934% | 119 | 1 |
| V3 +8 (balanced) | 4.795% | 105 | 1 | 3.678% | 143 | 11 |
| V3 +16 (recall) | 4.423% | 141 | 7 | 5.074% | 153 | 35 |
| Precision +8 | 4.865% | 103 | 0 | 3.468% | 142 | 2 |
| Precision +16 | 4.609% | 124 | 2 | 3.980% | 145 | 3 |
| Frequency-adaptive | 4.958% | 101 | 1 | 3.329% | 143 | 2 |
| Confidence-gated second pass (research only) | 4.818% | 111 | 1 | 3.655% | 144 | 7 |

| Configuration | Overall WER | Overall hits/164 | Real Skyrim hits/110 | Custom hits/24 | Strict false clips | Median ms |
|---|---:|---:|---:|---:|---:|---:|
| Base V3 +16 | 4.423% | 141 | 103 | 14 | 7 | 79.9 |
| Adapted greedy | 3.934% | 119 | 103 | 2 | 1 | 65.0 |
| Adapted adaptive | 3.329% | 143 | 105 | 17 | 2 | 79.7 |
| Adapted precision +8 | 3.468% | 142 | 108 | 13 | 2 | 112.0 |
| AssemblyAI without hints | 4.143% | 101 | 87 | 5 | 0 | 802.5 |
| AssemblyAI with hints | 2.491% | 159 | 110 | 21 | 1 | 789.5 |

The cloud model wins absolute accuracy on this test; the adapted precision profile is a local latency/privacy/precision compromise, not a claim of universal superiority. General LibriSpeech WER was 3.388% for adapted precision +8, 3.523% for unhinted base, 3.930% for AssemblyAI with hints. Cloud requests cost US$0.2457571 for 712 successful transcriptions. In-flight credit rejections were retried at lower concurrency; the final comparison has complete matched coverage. Local latency includes shared encoder time allocated to each method; remote latency includes the network and service under concurrency. The selected profile was also replayed through the original proxy HTTP bridge: 356 successful requests, 351 exact matches to direct inference, identical aggregate metrics, 127.42 ms median / 270.18 ms p95.

[Full aggregate data](../benchmarks/reports/2026-12-09.json) includes all configurations and per-source results. The adjusted false counts additionally tolerate a small predefined list of spelling variants and inflections. Strict counts remain available.

## Standalone package port validation

The extracted standalone implementation was replayed on all 356 final clips for six configurations (base recall, base precision +8, base adaptive, adapted balanced, adapted precision +8 and adapted adaptive). All 2,136 output strings matched the historical comparator exactly. The 21 unit tests, a small manifest-runner smoke test, and an actual standalone HTTP transcription and word-timestamp smoke test passed. This is an implementation regression check on the same corpus, not an additional independent evaluation.

## What we learned

- **Weight adaptation changes the optimal reward.** A base-model +16 reward can be too strong after fine-tuning; the adapted +16 beam produced 35 strict false clips, versus 11 at +8 and 2 with span verification. A good default for stock is not automatically good for a fine-tuned model.
- **Name recall and precision are distinct.** Adaptive bias recovered 17/24 custom-name occurrences versus 13/24 for adapted precision +8, and had slightly lower overall WER. But its remaining errors included an ordinary "sure" becoming "Shor." The precision candidate instead retained a homophonic spelling and a singular/plural error. Its 108/110 real game target hits and no false flags on the 100 name-free game clips made it the local Skyrim deployment choice.
- **A reference-spelling mismatch is not necessarily an unsupported entity.** The earlier 878-clip real corpus had five strict false-positive clips that were subtitle spelling variants, plus a Riften/Rifton distinction. Report strict metrics and adjudicate errors separately; never erase real grammatical or semantic errors to improve the numbers.
- **Protect word boundaries.** A new in-world stress set exposed phrases such as "winter hold its grip" and "at dawn, guard..." fused into contextual names. A narrow contrastive fusion rule repaired four such examples across earlier regressions without changing previously correct names. It compares the unhinted and contextual hypotheses using the same encoder; decoder log probabilities are evidence, not independent acoustic likelihoods.
- **Do not use a modern-world vocabulary veto.** It made the earlier artificial negative benchmark look better by changing plausible contextual names (e.g. Lucien to Lucian). For an application supplying known names, those spellings are often exactly the purpose of context. The guard was rejected as a deployment candidate and is not shipped.
- **Frequency-adaptive bias is promising, but calibrated.** The tested configuration smoothly decreases reward for terms seen in adaptation training, from +12 to +5, including reduced fragmentation bonuses. It needs genuine training-term counts; inventing counts or passing a different checkpoint changes the experiment.
- **Confidence-gated second passes are not automatically better.** They recover names but can lose ordinary speech precision, add latency, or alter other spans. The tested second-pass methodology is retained in the research comparison, not offered as a supported preset.
- **Separate ambiguity from hallucination.** Homophones may be impossible to resolve from audio alone. Application knowledge (present characters, recently mentioned entities, active locations) is more useful than another pass over the same audio. Per-entity relevance, real speakers, noisy audio, and overlap remain future work.

The final set was used to select the local profile; it is not a second blind test after selection. No claims of statistical significance, multilingual performance, or generalization to spontaneous noisy conversation are made. No raw game audio, extracted subtitles, private evaluation manifests, adapter tensors or training counts are distributed. Users may evaluate their own licensed audio and locally trained merged projections.

## Reproduction

The original synthetic suite remains reproducible with `benchmarks/run.py`. The manifest runner `benchmarks/compare.py` evaluates the new public presets on a user-supplied JSON manifest with an identical audio file and hint list per request. It can optionally evaluate a local merged adapter separately. See [configuration](configuration.md). The historical final corpus is not included, so users should not expect to reproduce the exact historical numbers from the public synthetic data.

Manifest format (paths may be relative to the manifest):

```json
[
  {"id":"example-1","audio":"speech.wav","ref":"Meet me at Winterhold.",
   "hints":["Winterhold","Dawnguard"],"group":"positive"}
]
```

Run with the base checkpoint, or add a compatible adapter and real counts:

```sh
python benchmarks/compare.py --manifest ~/private-asr/manifest.json \
  --output ~/private-asr/results.json --presets stock balanced recall precision

python benchmarks/compare.py --manifest ~/private-asr/manifest.json \
  --output ~/private-asr/adapted-comparison.json --adapter /path/to/merged.safetensors \
  --training-counts /path/to/counts.json --presets stock balanced recall precision adaptive
```

The runner uses exactly the supplied audio and hint lists, checks hashes when supplied, and reports strict occurrence metrics and warmed local latency. It intentionally does not call cloud APIs. Its metrics use Unicode word tokenization, so non-ASCII references may differ from the historical report's English normalization. Keep output files private: they contain references and individual hypotheses.
