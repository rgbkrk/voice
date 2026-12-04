# Agent context for voice

## What this project is

A pure-Rust local TTS and STT toolkit implementing [Kokoro-82M](https://huggingface.co/prince-canuma/Kokoro-82M) TTS and Whisper STT on [candle](https://github.com/huggingface/candle). Runs on Metal on Apple Silicon and CPU on Linux, with zero Python, MLX, or background daemon dependencies.

## Workspace layout

| Crate | Purpose |
|---|---|
| `crates/voice-kokoro/` | Kokoro-82M model — ALBERT encoder, prosody predictor, text encoder, iSTFT decoder |
| `crates/voice-tts/` | High-level Kokoro TTS API — model loading, 7 embedded voices, voice catalog |
| `crates/voice-g2p/` | English G2P — misaki dictionary, embedded perceptron POS tagger, espeak-ng fallback |
| `crates/voice-whisper/` | Whisper STT backend — pause-aware chunking, GPU/CPU mel spectrogram, KV-cached decoding, compression-ratio fallback |
| `crates/voice-vad/` | Pure-Candle Silero VAD v5 + Pipecat Smart Turn v3.2 semantic end-of-turn detection and speech trimming |
| `crates/voice-stt/` | High-level STT API — Whisper model loading, per-machine defaults, audio file decoding, resampling |
| `crates/voice-audio/` | Shared audio helpers — WAV, Ogg/Opus, speed scaling, `InterleavedMonoMixer` |
| `crates/voice-cli/` | `voice` CLI binary (`main.rs`, `audio_lock.rs`, `text.rs`, `listen.rs`, `mcp.rs`, `jsonrpc.rs`) |

## Key invariants

- **Metal on macOS, CPU on Linux**: `voice-tts` and `voice-stt` select `Device::new_metal(0)` on macOS and `Device::Cpu` on non-macOS.
- **Per-machine STT defaults**: `voice-stt::builtin::DEFAULT_MODEL_REPO` defaults to `distil-whisper/distil-large-v3.5` on macOS (Metal) and `distil-whisper/distil-medium.en` on CPU hosts. Override via `--stt-model` or `STT_MODEL`.
- **Whisper 30s window math**: Whisper's encoder conv2 has stride 2, so `max_source_positions` (1500) corresponds to `3000` mel frames (30s). `voice-whisper/src/decoder.rs` splits audio >28s at low-energy pause valleys, computes exact `3000`-frame mel chunks, and checks both `avg_logprob < -1.0` and `compression_ratio > 2.4` before accepting a decode.
- **Daemonless cross-process serialization**: `voice-cli/src/audio_lock.rs` uses `std::fs::File::try_lock()` on `~/.voice/audio.lock` around live speaker/mic calls so overlapping agents queue cleanly without a background daemon.
- **Bounded playback drains & responsive `^C`**: Every `rodio::Player` drain loop checks interrupts and enforces a duration-based deadline; a second `^C` exits immediately (`130`).

## Build and test

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo build --release -p voice
```
