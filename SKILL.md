# voice — TTS & STT tool for AI agents

`voice` speaks text aloud with Kokoro-82M TTS and transcribes speech with Whisper STT in pure Rust (Metal on Apple Silicon, CPU on Linux). No background daemon is required; overlapping `voice` processes serialize speaker and mic turns automatically via `~/.voice/audio.lock`.

## Quick reference

### Speak (TTS)

```bash
voice say "I finished the task."
voice say -v af_sky "Switching to a brighter voice."
echo "Build complete." | voice say
voice say --markdown -f README.md
voice say -o result.wav "Here is your audio."
voice say --phonemes "həlˈO wˈɜɹld"
```

### Converse (speak + listen)

```bash
voice converse "How are you today?"
voice converse -v af_sky -s 1.2 "What do you think about that?"
```

### Listen & Transcribe (STT)

```bash
voice listen
voice listen --continuous
voice transcribe recording.wav
```

### MCP & JSON-RPC

```bash
voice mcp    # MCP server on stdio (speak, converse, set_voice, set_speed, list_voices)
voice serve  # JSON-RPC 2.0 server on stdio
```

## Defaults & built-in voices

- **Built-in voices (no download)**: `af_heart` (default), `af_bella`, `af_sarah`, `af_sky`, `am_michael`, `am_adam`, `bf_emma`.
- **Default STT**: `distil-whisper/distil-large-v3.5` on macOS (Metal), `distil-whisper/distil-medium.en` on Linux (CPU). Override with `--stt-model` or `STT_MODEL`.
