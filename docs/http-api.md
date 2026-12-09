# HTTP API

Cohere Context accepts multipart audio uploads at `POST /v1/audio/transcriptions`. For clients supporting an OpenAI-compatible transcription provider, use:

| Setting | Value |
| --- | --- |
| Base URL | `http://127.0.0.1:8094/v1` |
| Model | `cohere-transcribe-2.0-nano-8bit` |

Start the server with the desired [decoder preset](configuration.md). For example:

```sh
cohere-context-server --preset balanced --port 8094
```

Check readiness:

```sh
curl http://127.0.0.1:8094/health
```

The response includes the model ID, `ready` and the active preset.

## Transcribe audio

```sh
curl http://127.0.0.1:8094/v1/audio/transcriptions \
  -F file=@speech.wav \
  -F 'hotwords=["Vaelthar","Winterhold"]'
```

| Multipart field | Purpose |
| --- | --- |
| `file` | Audio upload, up to 25 MiB (required) |
| `model` | Optional model ID; defaults to Nano |
| `hotwords` | JSON array of names or phrases |
| `prompt`, `context`, `initial_prompt` | Alternative hint fields for compatible clients |
| `language` | Language code, such as `en` (default), or `auto` |
| `transcript_mode` | `clean` (default) or `verbatim` |
| `response_format` | `json` (default), `text` or `verbose_json` |

Use `hotwords` as a JSON array when possible. The parser accepts plain text too, but may drop or shorten phrases extracted from prose. These fields provide vocabulary; the server does not follow instructions written in them. It accepts up to 96 unique hints across all fields, truncates each field at 8,192 characters and accepts phrases of up to five words.

For word-level timestamps, add `-F response_format=verbose_json` to the request. The response includes the transcript, segments and word timings when the checkpoint supports alignment. For ordinary JSON, the response contains a `text` field.

Precision and adaptive presets accept only English when hints are supplied. Other supported language codes may be used with the original contextual methods, but their recognition accuracy has not been established by this project's benchmarks.

## Server configuration

Use `--list-presets` to show the available presets without loading weights. To use an existing local checkpoint, pass `--model /path/to/model`. The accepted HTTP model IDs still refer to Nano. The optional adapter and training counts are startup settings, not multipart fields.

The server binds to localhost and has no authentication. To expose it to another machine, use an authenticated tunnel or reverse proxy. It implements the transcription endpoint and health check, not the full OpenAI API.
