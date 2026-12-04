# voice

Fast local text-to-speech (**Kokoro-82M**) and speech-to-text (**Whisper**) in pure Rust powered by [Candle](https://github.com/huggingface/candle). Runs on Metal on Apple Silicon and CPU on Linux — no Python, no MLX, no daemon, no cloud APIs.

## Quick start

```bash
git clone https://github.com/rgbkrk/voice.git
cd voice
cargo install --path crates/voice-cli
```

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
```

## Per-machine defaults

| Platform | Compute | TTS | STT (default) |
|---|---|---|---|
| macOS (Apple Silicon) | Metal GPU | `prince-canuma/Kokoro-82M` | `distil-whisper/distil-large-v3.5` |
| Linux | CPU | `prince-canuma/Kokoro-82M` | `distil-whisper/distil-medium.en` |

Override the STT model with `--stt-model` or `STT_MODEL`:

```bash
STT_MODEL=openai/whisper-large-v3 voice transcribe french.wav
voice converse --stt-model distil-whisper/distil-medium.en "Quick test"
```

7 Kokoro voices (`af_heart`, `af_bella`, `af_sarah`, `af_sky`, `am_michael`, `am_adam`, `bf_emma`) and the English G2P dictionary/tagger are embedded in the binary. Weights download from HuggingFace on first run and stay cached locally.

## Overlapping agents & MCP

Live speaker and microphone calls acquire an OS advisory lock (`~/.voice/audio.lock`, overridable via `VOICE_AUDIO_LOCK`) so overlapping `voice` processes wait their turn instead of talking over each other, with automatic kernel release on exit or `^C`.

```bash
voice mcp    # Model Context Protocol server over stdio (models stay resident)
voice serve  # JSON-RPC 2.0 server over stdio
```

See [SKILL.md](SKILL.md) for agent tool usage.

## Workspace crates

| Crate | Purpose |
|---|---|
| `voice-cli` (`voice`) | CLI binary (`say`, `converse`, `listen`, `transcribe`, `phonemes`, `mcp`, `serve`, `bench`) |
| `voice-tts` | High-level Kokoro TTS API, embedded voices, and voice catalog |
| `voice-kokoro` | Kokoro-82M model on Candle (Metal + CPU) |
| `voice-g2p` | English G2P pipeline (misaki dictionary, perceptron POS tagger, espeak-ng fallback) |
| `voice-stt` | High-level Whisper STT API, audio decoding, resampling, per-machine defaults |
| `voice-whisper` | Whisper decoder on Candle with pause-aware chunking and anti-loop fallback |
| `voice-vad` | Pure-Candle Silero VAD v5 + Pipecat Smart Turn v3.2 semantic end-of-turn detection |
| `voice-audio` | WAV / Ogg-Opus encoding, speed adjustment, and channel downmixing |

## Development

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release -p voice
```

On Linux, install ALSA headers (`libasound2-dev pkg-config`) before building.
