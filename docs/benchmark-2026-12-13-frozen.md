# Expanded Cohere Nano benchmark — 13 December 2026

This report supplements the [356-clip contextual-decoder benchmark](benchmark-2026-12-09.md), **not** replaces it. The expanded test was executed on the Windows/CUDA benchmark harness using the frozen 4,417-recording manifest. The raw Nano results below use **no contextual hints** (greedy decoding), not the MLX precision, adaptive, or recall algorithms in the original report.

## Frozen evaluation design

The full 4,417 recordings include 2,559 *fresh* evaluation recordings, 1,234 legacy validation recordings, 384 custom-name diagnostic/control recordings, and 240 stress recordings (120 noise, 120 room echo). The fresh set contains previously unseen voice types, modded Skyrim dialogue, custom names, and 400 LibriSpeech clean recordings. Audio provenance and membership are fixed in the PC benchmark manifest, with SHA-256 verification of recordings. Scores below refer **only to the 2,559 fresh recordings** unless a row explicitly identifies another group. Do not silently compare these results to a 356-clip Mac benchmark or to a hinted cloud service.

### Exact fresh-subset membership and unseen-speaker caveat

| Group | Clips | Voice labels or human reader IDs |
| --- | ---: | --- |
| Original Skyrim/DLC, previously trained voice types | 650 | 79 game voice-type labels |
| Original Skyrim/DLC, held-out training voice types | 749 | 12 game voice-type labels |
| Original Skyrim/DLC, rare terms | 9 | 5 previously trained game voice types |
| Original modded dialogue | 560 | 8 mod voice labels |
| Original modded custom-name dialogue | 191 | 6 labels shared with the modded group above |
| LibriSpeech clean human speech | 400 | **10 reader IDs disjoint from local train and validation** |
| **Total fresh** | **2,559** | **1,408 original Skyrim/DLC + 751 recorded mod + 400 LibriSpeech** |

All 12 allegedly “unseen” Skyrim voice categories are absent from original-game **training**, but **already appear in held-out validation**; these are engine voice-type identifiers, *not* proven unique, previously unheard human actors. Several mod characters have cloned-voice examples in the 2B training material, so mod voices also cannot be declared actor-disjoint. The **ten LibriSpeech reader IDs** are verified disjoint from local LibriSpeech training (22 reader IDs) and validation (3 IDs), although original public base-model pretraining cannot be independently audited.

The complete suite additionally includes **820 held-out Reverb-synthesized SkyrimNet conversation clips** and **384 generated name/control diagnostic clips**, both **outside** the 2,559 fresh natural-speech recordings. There are 1,219 term-positive and 1,340 term-negative clips in the fresh subset. The original and adapted Nano raw weights were scored on the *same* fresh files.

The **separate Scribe V3 contextual benchmark**, also on those 2,559 files, used a fixed 96-term vocabulary: **3.620% to 2.848% WER** and **81.04% to 95.44% name recall** without versus with keyterms. Its strongest relative benefit appeared on 191 voiced-mod custom-name clips (**7.713% to 3.381% WER**), not on the 400 LibriSpeech reader-held-out clips (**2.134% to 2.209% WER**). No Nano checkpoint was run through the 2,559-clip hinted-decoder benchmark; Nano's own contextual evaluation is the separate matched 356-clip MLX test.

### Main fresh subset — raw greedy/no contextual hints

| Metric | Original Nano | Privately fine-tuned Nano |
| --- | ---: | ---: |
| Word error rate (WER) | 5.195% | **4.366%** |
| Name recall, all targets | 65.41% | **76.34%** |
| Custom-name recall | **33.06%** | 27.27% |
| False name insertions (benchmark scorer) | 4 | 20 |
| Fresh clips | 2,559 | 2,559 |

The fine-tuned Nano is markedly more accurate overall but **worse on the specific custom-name diagnostic** and produces more false name insertions. Do not interpret the lower WER as evidence that unhinted custom names are solved. This is one reason decoding-time contextual hints and later 2B fine-tunes were explored. In the earlier *different* 356-clip MLX experiment, the adapted Nano's adaptive hinted decoder scored 3.33% WER and recovered 143/164 terms; that value is not directly comparable to the raw unhinted 4,417-clip results above.

### Other groups — raw greedy WER

| Subset | Original Nano | Fine-tuned Nano |
| --- | ---: | ---: |
| Fresh vanilla, unseen voices | 5.677% | 4.419% |
| Fresh original modded dialogue | 6.633% | 5.569% |
| Fresh custom-name modded dialogue | 9.384% | 9.043% |
| Fresh LibriSpeech clean | 2.403% | 2.269% |
| Noise at 10 dB SNR (stress, separate from fresh) | 8.065% | 7.050% |
| Room echo (stress, separate from fresh) | 5.977% | 4.310% |

The model improvement on general English and environmental degradation is real in these matched groups, but custom-name recall remains inconsistent. The model is still a useful **small, local** option, not a universal substitute for larger ASR systems.

## How to read these numbers

- WER is normalized case/punctuation-insensitive word edit distance. The frozen PC scoring and earlier 356-clip Mac scoring must not be assumed identical in normalization, transcript selection, or runtime.
- The **2,559 fresh subset** excludes the dedicated 384 diagnostic clips and 240 stress clips. All 4,417 recordings were processed, but combining groups would over-weight targeted edge cases.
- The scorer's *false name insertions* counts references to its fixed vocabulary not present in the matching reference. Some are spelling/inflection variations; this metric does not alone establish a semantic hallucination.
- These raw Nano checkpoints were not run through the 2B CUDA 96-term contextual decoder sweep. In particular, **do not copy V7/V8 hinted results onto Nano**.
- PC batch/CUDA throughput and Mac MLX per-request latency measure different execution paths. The Nano README's 65–112 ms figures belong to its earlier Mac test, not this PC run.
- All fine-tuned Nano weights, Skyrim voice recordings, extracted subtitle corpora, speaker mapping, private validation references, and per-example hypotheses remain excluded from this public repository.

The data inventory, provenance and licensing constraints are in [datasets.md](datasets.md). The separate 2B evaluation and V7 production selection are documented in the independent `cohere-context-2b` repository.
