# Decoder configuration

The defaults are a reasonable starting point for the tested English vocabulary. If you're seeing incorrect hinted names in otherwise good transcriptions, try lowering the bias. If rare spellings are being missed, try adjusting it upward. Check both positive and negative examples as you tune.

Set environment variables before starting the server or running your Python program. For example:

```sh
COHERE_CONTEXT_BIAS=12 cohere-context-server --port 8094
```

| Variable | Default | Effect |
| --- | --- | --- |
| `COHERE_CONTEXT_ENABLED` | `1` | Set to `0` to disable contextual decoding |
| `COHERE_CONTEXT_PROFILE` | `auto` | Focused mode for up to 32 unique hints, crowded mode above 32; use `legacy` for V2 or select `focused` / `crowded` explicitly |
| `COHERE_CONTEXT_BIAS` | `16` | Base score bonus, adjusted by the profile |
| `COHERE_CONTEXT_START_GAP` | `9` | How far below the best token a hint may start (log-score units) |
| `COHERE_CONTEXT_BEAMS` | `4` | Number of candidates, bounded to 2–8 |
| `COHERE_CONTEXT_OPT` | `1` | Enable optional server optimisations; set to `0` to disable |
| `COHERE_CONTEXT_EVAL_INTERVAL` | adaptive | Override encoder evaluation grouping interval |
