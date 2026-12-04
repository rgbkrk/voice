# voice

Fast local text-to-speech (**Kokoro-82M**) and speech-to-text (**Whisper**) in pure Rust powered by Candle. Runs on Metal on Apple Silicon and CPU on Linux — no Python, no MLX, no daemon, no cloud APIs.

## Install

```bash
cargo install voice
```

On Linux, install ALSA development headers (`libasound2-dev pkg-config`) first.

## Usage

```bash
# Speak aloud
voice say "Hello world"
voice say -v af_sky "Switching to a brighter voice."
echo "Build complete." | voice say

# Speak a prompt, then listen with VAD auto-stop and print the transcript
voice converse "What should we work on next?"

# Record from the mic and transcribe (Enter or Ctrl+C to stop)
voice listen
voice listen --continuous

# Transcribe an audio file
voice transcribe recording.wav

# Save speech to WAV or Ogg/Opus
voice say -o greeting.wav "Saved to disk."
voice say -o note.ogg "Compressed voice note."

# Inspect G2P phonemes without loading models
voice phonemes "Hello world"

# Run MCP or JSON-RPC 2.0 server on stdio
voice mcp
voice serve
```

## Per-machine defaults

- **macOS (Apple Silicon / Metal)**: Kokoro-82M TTS + `distil-whisper/distil-large-v3.5` STT
- **Linux (CPU)**: Kokoro-82M TTS + `distil-whisper/distil-medium.en` STT

Override the STT model with `--stt-model` or `STT_MODEL`.

7 voices are embedded in the binary for zero-network startup (`af_heart`, `af_bella`, `af_sarah`, `af_sky`, `am_michael`, `am_adam`, `bf_emma`); run `voice --list-voices` to see all downloadable Kokoro voices.
