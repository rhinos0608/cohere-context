# Speech recognition benchmark, 9 December 2026

Cohere Context was built to recognise names in SkyrimNet. I want it to spell a character's name correctly when the application knows who is present, without turning unrelated speech into names. This report compares the original Nano checkpoint, a privately fine-tuned Skyrim checkpoint, and AssemblyAI Universal 3.6 Pro.

## Test data

The same 356 recordings were transcribed by all 16 configurations, for 5,696 successful transcriptions. The audio totals 24.58 minutes and the references contain 4,296 words and 164 exact occurrences of terms from the hint list.

| Source | Recordings | Purpose |
| --- | ---: | --- |
| Skyrim voice lines with listed terms | 100 | Recognise actual game vocabulary |
| Skyrim voice lines without listed terms | 100 | Detect unwanted substitutions in ordinary game dialogue |
| Synthetic custom-character speech | 48 | Eight positive/negative sentence pairs, three voices |
| Synthetic in-world speech | 60 | Ten positive/negative sentence pairs, three voices |
| LibriSpeech test-clean | 48 | Ordinary English read by real speakers |

The game recordings came from voice types excluded from fine-tuning. Previous evaluation files and subtitle strings used in the training selection were excluded. The LibriSpeech clips came from test offsets 350, 750, 1150 and 1550 (12 rows each), outside the offsets used to select the adapter. The original Nano's pretraining data cannot be independently audited.

All recordings were mono 16 kHz PCM WAV. Every hinted method received a fixed list of 96 terms, including distractors; the actual reference was never used to select hints for an individual clip. The list includes known Skyrim vocabulary and custom names. It is a deliberately crowded list, not a typical short list of characters in a scene.

The fine-tuned model uses the same 8-bit MLX encoder and a merged epoch-one update to 24 decoder attention projections in layers 1 to 3. The two checkpoint comparisons also use the same training-term counts for the precision and adaptive methods. In particular, the original-weight precision and adaptive results below use this private metadata; they are not measurements of those presets with no counts supplied.

## How the scores work

| Metric | Meaning |
| --- | --- |
| Word error rate (WER) | Word substitutions, deletions and insertions divided by the reference word count. Case and punctuation are ignored except for word-internal apostrophes; numbers are not expanded. |
| Term recall | For each of the 96 terms, count matching occurrences in the reference and output. Credit at most the number present in the reference. Divide the total recovered by 164. |
| Clips with extra hinted terms | Count a recording once if any listed term appears more often in the output than in the reference. The historical JSON calls this `false_clips`. |
| Extra occurrences | Sum the number of excess occurrences across all terms and recordings (`excess` in the JSON). A term repeated three extra times contributes three. |

Matching is case-insensitive and uses word boundaries. A correct term with a different spelling can be counted as both missed and extra. For example, if `Kaidan` is a hint but the reference says `Caden`, the output `Kaidan` counts as an extra occurrence. The score alone cannot determine which spelling the speaker intended.

The extra-term count also includes terms in outputs from unhinted models, using the same 96-term list for scoring. A flag therefore does not prove that hints caused the error. To assess that, compare the hinted output with the corresponding unhinted output. Errors involving words outside the list are measured by WER but may never produce an extra-term flag.

There were 202 recordings without an exact listed term in their reference. These include the 100 game negatives, 48 LibriSpeech clips and 54 synthetic negatives. Reporting their flags separately helps reveal unwanted bias in speech where no listed name belongs.

## Results

All counts are per configuration, using the full 356 recordings and 164 target occurrences. The following tables round WER to two decimal places and latency to one millisecond.

### Original Nano weights

| Decoder | WER | Terms recovered | Clips with extra hinted terms | Of those, clips with no reference hints |
| --- | ---: | ---: | ---: | ---: |
| No hints | 5.66% | 76 | 0 | 0 |
| V3, bias 8 (`balanced`) | 4.80% | 105 | 1 | 0 |
| V3, bias 16 (`recall`) | 4.42% | 141 | 7 | 3 |
| Precision, bias 8 | 4.87% | 103 | 0 | 0 |
| Precision, bias 16 | 4.61% | 124 | 2 | 0 |
| Frequency-adaptive | 4.96% | 101 | 1 | 0 |
| Confidence-gated second pass | 4.82% | 111 | 1 | 0 |

### Fine-tuned Nano weights

| Decoder | WER | Terms recovered | Clips with extra hinted terms | Of those, clips with no reference hints |
| --- | ---: | ---: | ---: | ---: |
| No hints | 3.93% | 119 | 1 | 0 |
| V3, bias 8 (`balanced`) | 3.68% | 143 | 11 | 6 |
| V3, bias 16 (`recall`) | 5.07% | 153 | 35 | 21 |
| Precision, bias 8 | 3.47% | 142 | 2 | 0 |
| Precision, bias 16 | 3.98% | 145 | 3 | 2 |
| Frequency-adaptive | 3.33% | 143 | 2 | 1 |
| Confidence-gated second pass | 3.66% | 144 | 7 | 1 |

### Comparison with AssemblyAI

| Model and decoder | WER | Game terms (of 110) | Custom terms (of 24) | All terms (of 164) | Clips with extra hinted terms | Median time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Nano, no hints | 5.66% | 69 | 2 | 76 | 0 | 65 ms |
| Original Nano, `recall` | 4.42% | 103 | 14 | 141 | 7 | 80 ms |
| Fine-tuned Nano, no hints | 3.93% | 103 | 2 | 119 | 1 | 65 ms |
| Fine-tuned Nano, `adaptive` | 3.33% | 105 | 17 | 143 | 2 | 80 ms |
| Fine-tuned Nano, `precision` | 3.47% | 108 | 13 | 142 | 2 | 112 ms |
| AssemblyAI, no hints | 4.14% | 87 | 5 | 101 | 0 | 803 ms |
| AssemblyAI, with hints | 2.49% | 110 | 21 | 159 | 1 | 790 ms |

The remaining 30 target occurrences are from synthetic in-world dialogue. AssemblyAI with hints recovered 28, original Nano with `recall` recovered 24, and fine-tuned Nano with `precision` recovered 21.

On the 48 LibriSpeech recordings, WER was 3.52% for original Nano without hints, 3.39% for fine-tuned precision and 3.93% for AssemblyAI with hints. None of these three configurations had extra hinted terms on that subset.

## What the extra-term flags meant

These examples come from reviewing the saved reference and output text and comparing each result with the corresponding unhinted transcript. They are not a new blinded listening test.

### Original Nano, default bias 16

All seven flagged recordings are accounted for here. The excerpts omit unrelated words.

| Reference | Hinted output | Unhinted output | Clips | Interpretation |
| --- | --- | --- | ---: | --- |
| Asgeir | Astrid | Astier | 1 | Wrong character name |
| blade | blades | blade | 1 | Wrong inflection; the list contains Blades |
| Shor's Crown | Shor, Shor, Shor | Shore's crown | 1 | Repetition and loss of the intended phrase |
| Morvayn | Morvayne | Morvane | 1 | Same-sounding name, different spelling |
| winter hold | Winterhold | winter hold | 2 | Ordinary words combined into a place name |
| jarls | Jarl | Jarls | 1 | Singular instead of plural |

Thus, seven flags do not mean seven fabricated characters. The name substitution, repeated Shor and two fused Winterhold instances are particularly disruptive. The spelling and inflection differences still count as errors in the strict metrics.

### Fine-tuned Nano, leading candidates

These are all flagged recordings for the two leading local candidates and AssemblyAI with hints.

| Configuration | Reference | Output | Interpretation |
| --- | --- | --- | --- |
| `precision` | Morvayn | Morvayne | Spelling mismatch already present without hints |
| `precision` | jarls | Jarl | Extra singular occurrence where a plural was spoken |
| `adaptive` | Morvayn | Morvayne | Same mismatch as the unhinted model |
| `adaptive` | sure | Shor | Ordinary speech replaced by a deity's name; unhinted output was correct |
| AssemblyAI with hints | Morvayn | Morvayne | Spelling mismatch; unhinted AssemblyAI wrote Morvayn |

The chosen fine-tuned precision profile has two strict flags but no obvious new, unrelated named entity in either excerpt. The plural error is real and the spelling could be important if both character names exist in the application. Zero flags on the 202 reference-negative clips does not establish that every word in those transcripts was correct.

The historical aggregate report includes an adjusted flag count as well. It allows these reference variants for matching output terms: Boethia for Boethiah, Baalgruuf for Balgruuf, and the plural forms septims, jarls and draugrs for their singular forms. These are allowances in the extra-term counter only; WER and strict recall are unchanged. Under that convention, fine-tuned precision has one adjusted flag (Morvayne), and adaptive has two. It is not a separate measure of hallucination or meaning.

### Missed names that the flag count cannot show

A decoder can have no extra-term flags and still fail to recognise a name. Here are four examples from the synthetic custom-name recordings. Each row compares the same recording across the two fine-tuned presets and the cloud model with hints.

| Intended name | Voice | Fine-tuned precision | Fine-tuned adaptive | AssemblyAI with hints |
| --- | --- | --- | --- | --- |
| Feris | Moira | Ferris | Feris | Feris |
| Kaidan | Tessa | Caden | Kaidan | Kaidan |
| Vaelthar | Moira | Veelthr | Veelthr | Vaelthar |
| Aniya | Tessa | Anya | Aniya | Anya |

For SkyrimNet, Ferris instead of Feris may stop the application from matching the character's name, even though the speech sounds similar. Such a miss counts against recall and WER but does not produce an extra-term flag unless the alternate spelling is also in the hint list. The examples explain some of the advantage of the adaptive method on custom names and why the precision preset is not universally preferable.

### Excessive bias

At bias 16, fine-tuned Nano recovered 153 terms, 11 more than precision at bias 8. However, it flagged 35 recordings, including 21 where the reference contained no listed term. Some examples are clear failures: `a healer` became `Aela`, `bridge` became `Brynjolf`, and `Winterhold` became `Windhelm Dawnguard`. Others involved repeated names, such as `Kaidan` replacing part of `standing stones` later in the same sentence.

The strict count includes those repetitions and ambiguous spellings. It should not be relabelled as 35 hallucinations. Nevertheless, several of these changes would give a conversational agent the wrong idea of what happened.

## Choosing a decoder

For the original model, V3 at bias 16 remains the default. It recovered 141 of 164 terms in the full test, versus 105 at bias 8. If the application cannot tolerate an unexpected character name, try bias 8 and test the missed names as well as the mistakes it prevents.

Fine-tuning changes that balance. With the adapted model, bias 16 increased exact term recall but also worsened WER. Frequency-adaptive bias had the lowest local WER and recognised 17 of 24 custom-name occurrences. I chose precision at bias 8 for the Skyrim deployment because it recognised more actual game terms (108 versus 105) and did not turn `sure` into `Shor` in this test. That choice trades some custom-name recognition for fewer meaning-changing substitutions. It is specific to this adapter and application.

AssemblyAI with hints had the lowest overall WER and highest exact recall, especially for custom names. Local Nano has no per-transcription API charge and had a shorter median inference time on the test Mac.

## What changed during development

The original V3 method keeps a temporary score bonus for unfinished spellings. Once the model is fine-tuned on game vocabulary, a strong contextual reward can reinforce a name even in unrelated speech. The later precision verifier compares the contextual hypothesis with an unhinted greedy hypothesis using the same encoder output. It uses the unmodified decoder's token log probabilities and lexical and phonetic similarity; these scores are not independent acoustic measurements.

The fusion check rejects some strongly disfavoured combinations of separate words into a hinted term. Earlier tests included `winter hold` and `dawn, guard` being combined into names. Four such examples were corrected in a replay of eligible cases without changing the genuine Winterhold example in that replay. The thresholds were chosen using observed errors, so this was a development check.

A rejected experiment used modern-world vocabulary as a reason to favour the original model. It reduced strict flags on an artificial negative set but also changed plausible character spellings, such as Lucien to Lucian. Modern vocabulary does not determine whether a named character was mentioned. That guard is not part of this package.

Frequency-adaptive bias uses the number of training occurrences of each term to interpolate the base reward from 12 for unseen terms to 5 for terms with at least 32 occurrences, on a logarithmic scale. Fragmentation and vocabulary size modify that reward. Confidence-gated second-pass retrieval also recovered some names but produced more extra-term clips and is included only as a research comparison.

Earlier experiments on 878 game recordings also showed why flags need review: differences such as Boethia/Boethiah and Baalgruuf/Balgruuf counted as extra terms even when the intended entity was plausible. Homophones remain difficult to resolve from the recording alone. A short list of names relevant to the current scene may be more useful than a large list of every possible character; that comparison has not yet been measured here.

## Earlier benchmarks

The first release used 54 synthetic recordings and eight LibriSpeech controls. A second set added 72 synthetic recordings and a 73-term vocabulary. Both sets informed decoder development, so neither is an independent test of the selected decoder.

| Original 62 recordings | Original Nano | V2 | V3 |
| --- | ---: | ---: | ---: |
| Terms recovered (of 30) | 2 | 19 | 27 |
| WER | 6.11% | 2.79% | 1.05% |
| Clips with extra hinted terms | 0 | 0 | 0 |
| Median time | ~113 ms | 128 ms | 128 ms |

| Additional 72 recordings | V2 | V3 |
| --- | ---: | ---: |
| Terms recovered (of 40) | 23 | 27 |
| WER | 7.44% | 5.79% |
| Clips with extra hinted terms | 8 | 4 |
| Median time | 130 ms | 130 ms |

Across both sets, recall rose from 42/70 to 54/70 and WER fell from 4.92% to 3.22% between V2 and V3. WER on the eight human controls was 0.463% in both modes. Those earlier runners used a clip-level check for terms absent from the reference rather than the later occurrence-based count, so their flags do not measure extra repetitions in the same way.

## Runtime and verification

Local timings were measured on a 2021 M1 Pro using warmed 8-bit MLX inference. The benchmark shared encoder work across decoding methods and assigned the encoder time to each method. Cloud timings include request and network time, with concurrent requests. These are different timing boundaries and should not be treated as a universal speed ratio.

The 712 successful AssemblyAI transcriptions through OpenRouter cost US$0.2457571. Initial requests rejected due to in-flight credit reservations were retried at lower concurrency. All 356 recordings have both cloud outputs in the final comparison.

The selected fine-tuned precision profile was replayed through the original MultiProxy HTTP bridge. All 356 requests succeeded, with median latency 127 ms and p95 latency 270 ms. There were 351 exact transcript matches to direct inference; the five differences did not change the aggregate scores.

The standalone package was then checked against the same corpus in six configurations: original recall, precision at bias 8 and adaptive, plus fine-tuned balanced, precision and adaptive. All 2,136 output strings matched their previous direct-inference results. The 21 unit tests, manifest-runner smoke test, HTTP transcription and timestamp tests passed. This checks that the standalone port preserved behaviour; it is not another independent accuracy test.

## Limits

The final corpus excluded known fine-tuning and earlier evaluation data as described above, but it was also used to select the deployed configuration. There is no further blind test after selection. Acted game lines, synthesized voices and clean audiobook readings do not reproduce spontaneous player speech, combat noise or overlapping voices. The test also does not establish multilingual performance, results for larger Cohere checkpoints or statistical significance of small differences.

[Aggregate results](../benchmarks/reports/2026-12-09.json) contain the stored metrics at their original precision and the per-source breakdown. The private game audio, reference corpus, individual outputs, fine-tuned weights and counts are not distributed.

## Reproduce the tests

The original synthetic suite can be regenerated:

```sh
python benchmarks/run.py --human-controls
```

The newer manifest runner compares the public presets on your own recordings. Each entry supplies the audio file, reference and hint list. Paths can be relative to the manifest:

```json
[
  {
    "id": "example-1",
    "audio": "speech.wav",
    "ref": "Meet me at Winterhold.",
    "hints": ["Winterhold", "Dawnguard"],
    "group": "positive"
  }
]
```

Run the original checkpoint comparison, or add compatible local merged weights and training counts:

```sh
python benchmarks/compare.py --manifest ~/private-asr/manifest.json \
  --output ~/private-asr/results.json --presets stock balanced recall precision

python benchmarks/compare.py --manifest ~/private-asr/manifest.json \
  --output ~/private-asr/adapted-comparison.json --adapter /path/to/merged.safetensors \
  --training-counts /path/to/counts.json --presets stock balanced recall precision adaptive
```

Use [the configuration guide](configuration.md) for adapter requirements. The runner checks supplied SHA-256 hashes and reports occurrence-based metrics and warmed local latency. It uses Unicode word tokenization, which can differ from the historical English normalization for non-ASCII references. It does not call cloud APIs. Its output contains the individual references and transcripts; store it outside public Git repositories.
