# HTTP API

The server accepts multipart requests at `http://127.0.0.1:8094/v1/audio/transcriptions`, using the same basic request format as OpenAI's transcription endpoint. Set your application's base URL to `http://127.0.0.1:8094/v1` and its model to `cohere-transcribe-2.0-nano-8bit` if it supports a custom transcription provider.

Use `hotwords` to supply a JSON array of expected terms. The server also accepts `prompt`, `context` and `initial_prompt` for applications that already send context through those fields. They are interpreted as vocabulary hints, not instructions. Plain text is supported, but a JSON list is more reliable.

| Field | Purpose |
| --- | --- |
| `file` | Audio upload, up to 25 MiB (required) |
| `model` | Optional model ID; defaults to Nano |
| `hotwords` | JSON array of names or phrases, up to 96 unique hints across all hint fields |
| `language` | Language code, e.g. `en` (default), or `auto` |
| `transcript_mode` | `clean` (default) or `verbatim` |
| `response_format` | `json` (default), `text` or `verbose_json` |

For word-level timestamps, add `-F response_format=verbose_json` to the example request. The response includes the transcription, segments and a list of words with their timing when the checkpoint supports alignment.

Keep context relevant to the current recording. Each hint field accepts up to 8,192 characters, and phrases of up to five words. The parser may drop or shorten some entries, especially when given prose.

The server binds to localhost and has no authentication. If you need to access it from another machine, use an authenticated tunnel or reverse proxy. Only the transcription endpoint and health check are implemented; this is not a full OpenAI API replacement.

To use an existing local model directory, start the server with `--model /path/to/model`. The supported HTTP model IDs still refer to Nano.

Select the server-wide decoder with `--preset balanced` or another [named preset](configuration.md). The health response includes the active preset. Use `--list-presets` to list choices without loading the model. The optional adapter and training counts are local startup settings, not multipart request fields.
