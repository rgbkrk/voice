//! JSON-RPC 2.0 stdio server for voice TTS.
//!
//! Reads newline-delimited JSON-RPC requests from stdin, writes responses to
//! stdout. The model and a default voice are loaded once at startup; callers
//! can switch voices mid-session.
//!
//! ## Methods
//!
//! - `speak`        — Generate and play audio from text or phonemes.
//! - `listen`       — Record from mic (VAD auto-stop), transcribe, return text.
//! - `transcribe`   — Transcribe an audio file using the warm Whisper STT model (non-interruptible mid-inference).
//! - `cancel`       — Interrupt the current utterance's playback or recording.
//! - `set_voice`    — Change the session's default voice.
//! - `set_speed`    — Change the session's default speed.
//! - `list_voices`  — Return the list of builtin voice names.
//! - `ping`         — Health check, returns `"pong"`.
//!
//! ## Example session (stdin → stdout)
//!
//! ```jsonl
//! → {"jsonrpc":"2.0","method":"speak","params":{"text":"Hello world"},"id":1}
//! ← {"jsonrpc":"2.0","result":{"duration_ms":1840,"chunks":1},"id":1}
//!
//! → {"jsonrpc":"2.0","method":"speak","params":{"text":"Hello. How are you?","detail":"full"},"id":2}
//! ← {"jsonrpc":"2.0","method":"speak.progress","params":{"chunk":1,"total":2,"phonemes":"həlˈO."}}
//! ← {"jsonrpc":"2.0","method":"speak.progress","params":{"chunk":2,"total":2,"phonemes":"hˌaʊ ɑːɹ ɪU?"}}
//! ← {"jsonrpc":"2.0","result":{"duration_ms":2100,"chunks":2,"phonemes":["həlˈO.","hˌaʊ ɑːɹ ɪU?"]},"id":2}
//!
//! → {"jsonrpc":"2.0","method":"set_voice","params":{"voice":"am_michael"},"id":3}
//! ← {"jsonrpc":"2.0","result":{"voice":"am_michael"},"id":3}
//!
//! → {"jsonrpc":"2.0","method":"list_voices","id":4}
//! ← {"jsonrpc":"2.0","result":{"voices":["af_heart","af_bella","af_sarah","af_sky","am_michael","am_adam","bf_emma"]},"id":4}
//! ```
//!
//! Notifications (requests without `id`) are executed but produce no response.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashMap;
use std::io::{self, BufRead, Write};
use std::num::NonZero;
use std::sync::atomic::Ordering;
use std::sync::mpsc;
use std::time::Instant;

use crate::{
    apply_substitutions, apply_tech_subs, collect_subs, interrupted, listen, strip_markdown,
    INTERRUPTED, QUIET,
};

// ── JSON-RPC 2.0 types ────────────────────────────────────────────────

const JSONRPC_VERSION: &str = "2.0";

#[derive(Debug, Deserialize)]
struct Request {
    #[allow(dead_code)]
    jsonrpc: Option<String>,
    method: String,
    #[serde(default)]
    params: Value,
    id: Option<Value>,
}

#[derive(Debug, Serialize)]
struct Response {
    jsonrpc: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<RpcError>,
    id: Value,
}

#[derive(Debug, Serialize)]
struct RpcError {
    code: i64,
    message: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<Value>,
}

// Standard JSON-RPC error codes
const PARSE_ERROR: i64 = -32700;
const METHOD_NOT_FOUND: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;
const INTERNAL_ERROR: i64 = -32603;

impl Response {
    fn success(id: Value, result: Value) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION,
            result: Some(result),
            error: None,
            id,
        }
    }

    fn error(id: Value, code: i64, message: impl Into<String>) -> Self {
        Self {
            jsonrpc: JSONRPC_VERSION,
            result: None,
            error: Some(RpcError {
                code,
                message: message.into(),
                data: None,
            }),
            id,
        }
    }
}

// ── Method params ──────────────────────────────────────────────────────

#[derive(Debug, Deserialize)]
struct SpeakParams {
    /// Text to speak (mutually exclusive with `phonemes`).
    text: Option<String>,
    /// Raw phoneme string, bypasses G2P.
    phonemes: Option<String>,
    /// Override voice for this utterance only.
    voice: Option<String>,
    /// Override speed for this utterance only.
    speed: Option<f32>,
    /// Strip markdown/MDX formatting before G2P conversion.
    #[serde(default)]
    markdown: bool,
    /// Response detail level: "normal" (default) or "full" (includes phonemes).
    #[serde(default)]
    detail: Detail,
}

#[derive(Debug, Default, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
enum Detail {
    #[default]
    Normal,
    Full,
}

#[derive(Debug, Deserialize)]
struct SetVoiceParams {
    voice: String,
}

#[derive(Debug, Deserialize)]
struct SetSpeedParams {
    speed: f32,
}

#[derive(Debug, Deserialize)]
struct TranscribeParams {
    /// Path to a WAV audio file to transcribe using the warm STT model.
    path: String,
}

#[derive(Debug, Deserialize)]
struct ListenParams {
    /// Maximum recording duration in milliseconds (default: 30000).
    max_duration_ms: Option<u64>,
    /// Maximum silence ceiling in ms after speech before stopping (default: 2000).
    /// With Smart Turn v3 active, completed turns stop earlier (~768 ms); unfinished
    /// pauses stay open up to this ceiling.
    silence_timeout_ms: Option<u64>,
    /// Minimum amplitude threshold for voice activity detection (default: 0.01).
    /// The actual threshold is max(this, noise_floor × noise_multiplier).
    silence_threshold: Option<f32>,
    /// Multiplier applied to the calibrated noise floor to set the adaptive
    /// threshold (default: 3.0). Higher = less sensitive, lower = more sensitive.
    noise_multiplier: Option<f32>,
    /// Duration in milliseconds to calibrate the noise floor at the start
    /// of recording (default: 500). Set to 0 to skip calibration and use
    /// silence_threshold directly.
    calibration_ms: Option<u64>,
}

// ── Session state ──────────────────────────────────────────────────────

struct Session {
    model: voice_tts::KokoroModel,
    voice: candle_core::Tensor,
    voice_name: String,
    speed: f32,
    sample_rate: u32,
    repo_id: String,
    subs: Vec<(String, String)>,
    phoneme_overrides: HashMap<String, String>,
    /// Cache of loaded voices so we don't re-load on every `speak`.
    voice_cache: HashMap<String, candle_core::Tensor>,
    /// Lazily-loaded STT model (only initialized on first `listen` call).
    stt_model: Option<voice_stt::WhisperModel>,
    /// Lazily-loaded Silero VAD v5 + Smart Turn v3.2 detector.
    vad_detector: Option<listen::NeuralVad>,
    vad_attempted: bool,
}

impl Session {
    fn get_voice(&mut self, name: &str) -> Result<&candle_core::Tensor, String> {
        if !self.voice_cache.contains_key(name) {
            let v = self
                .model
                .load_voice(name, Some(&self.repo_id))
                .map_err(|e| format!("Failed to load voice '{name}': {e}"))?;
            self.voice_cache.insert(name.to_string(), v);
        }
        Ok(&self.voice_cache[name])
    }
}

// ── Public entry point ─────────────────────────────────────────────────

/// Configuration for starting the JSON-RPC server, bundled to avoid
/// passing too many positional arguments.
pub struct ServerConfig {
    pub model: voice_tts::KokoroModel,
    pub voice: candle_core::Tensor,
    pub voice_name: String,
    pub speed: f32,
    pub sample_rate: u32,
    pub repo_id: String,
    pub cli_subs: Vec<String>,
    pub sub_file_path: Option<std::path::PathBuf>,
}

/// Parsed message from the stdin reader thread.
enum StdinMsg {
    Request(Request),
    ParseError(String),
    Closed,
}

/// Run the JSON-RPC stdio server. Blocks until stdin is closed or interrupted.
///
/// Stdin is read on a dedicated thread so that `cancel` requests can arrive
/// while a `speak` call is still generating/playing audio. The main loop
/// pulls parsed messages from an mpsc channel.
pub fn run(config: ServerConfig) {
    let (subs, phoneme_overrides) = collect_subs(&config.cli_subs, config.sub_file_path.as_deref());

    let mut voice_cache = HashMap::new();
    voice_cache.insert(config.voice_name.clone(), config.voice.clone());

    let mut session = Session {
        model: config.model,
        voice: config.voice,
        voice_name: config.voice_name,
        speed: config.speed,
        sample_rate: config.sample_rate,
        repo_id: config.repo_id,
        subs,
        phoneme_overrides,
        voice_cache,
        stt_model: None,
        vad_detector: None,
        vad_attempted: false,
    };

    let mut stdout = io::stdout();

    if !QUIET.load(Ordering::Relaxed) {
        eprintln!("voice jsonrpc server ready");
    }

    // Spawn a reader thread so stdin isn't blocked while speak is running.
    // This lets `cancel` arrive mid-playback.
    let (tx, rx) = mpsc::channel::<StdinMsg>();
    std::thread::spawn(move || {
        let stdin = io::stdin();
        for line in stdin.lock().lines() {
            let msg = match line {
                Ok(l) => {
                    let l = l.trim().to_string();
                    if l.is_empty() {
                        continue;
                    }
                    match serde_json::from_str::<Request>(&l) {
                        Ok(req) => {
                            // Set the interrupt flag immediately on the reader
                            // thread so it takes effect while speak is blocked
                            // on the main thread.
                            if req.method == "cancel" {
                                INTERRUPTED.store(true, Ordering::SeqCst);
                            }
                            StdinMsg::Request(req)
                        }
                        Err(e) => StdinMsg::ParseError(format!("Parse error: {e}")),
                    }
                }
                Err(_) => StdinMsg::Closed,
            };
            let is_closed = matches!(msg, StdinMsg::Closed);
            if tx.send(msg).is_err() || is_closed {
                break;
            }
        }
        // EOF — signal the main loop
        let _ = tx.send(StdinMsg::Closed);
    });

    // Main dispatch loop — drains the channel, handles requests.
    // Between speak chunks we also drain any queued cancel requests
    // via the interrupted() flag (set by handle_cancel or Ctrl+C).
    while let Ok(msg) = rx.recv() {
        match msg {
            StdinMsg::Closed => break,
            StdinMsg::ParseError(e) => {
                let resp = Response::error(Value::Null, PARSE_ERROR, e);
                write_response(&mut stdout, &resp);
            }
            StdinMsg::Request(req) => {
                let is_notification = req.id.is_none();
                let id = req.id.clone().unwrap_or(Value::Null);

                let resp = dispatch(&mut session, &mut stdout, &req.method, req.params, id);

                if !is_notification {
                    if let Some(resp) = resp {
                        write_response(&mut stdout, &resp);
                    }
                }

                // Reset so the next speak isn't pre-cancelled.
                INTERRUPTED.store(false, Ordering::Relaxed);

                // Drain any requests that arrived while we were busy (e.g.
                // a cancel that came in right at the tail end of playback).
                drain_pending(&rx, &mut session, &mut stdout);
            }
        }
    }
}

/// Process any already-queued messages without blocking.
fn drain_pending(rx: &mpsc::Receiver<StdinMsg>, session: &mut Session, stdout: &mut io::Stdout) {
    loop {
        match rx.try_recv() {
            Ok(StdinMsg::Request(req)) => {
                let is_notification = req.id.is_none();
                let id = req.id.clone().unwrap_or(Value::Null);
                let resp = dispatch(session, stdout, &req.method, req.params, id);
                if !is_notification {
                    if let Some(resp) = resp {
                        write_response(stdout, &resp);
                    }
                }
                INTERRUPTED.store(false, Ordering::Relaxed);
            }
            Ok(StdinMsg::ParseError(e)) => {
                let resp = Response::error(Value::Null, PARSE_ERROR, e);
                write_response(stdout, &resp);
            }
            _ => break, // empty or closed
        }
    }
}

// ── Dispatch ───────────────────────────────────────────────────────────

fn dispatch(
    session: &mut Session,
    stdout: &mut io::Stdout,
    method: &str,
    params: Value,
    id: Value,
) -> Option<Response> {
    let _audio_guard = if matches!(method, "speak" | "listen") {
        match crate::audio_lock::acquire() {
            Ok(Some(guard)) => Some(guard),
            Ok(None) => {
                return Some(
                    RpcErr::internal("Interrupted while waiting for audio lock").into_response(id),
                );
            }
            Err(e) => {
                return Some(RpcErr::internal(format!("Audio lock error: {e}")).into_response(id));
            }
        }
    } else {
        None
    };

    let result = match method {
        "speak" => handle_speak(session, stdout, params),
        "listen" => handle_listen(session, params),
        "transcribe" => handle_transcribe(session, params),
        "cancel" => handle_cancel(),
        "set_voice" => handle_set_voice(session, params),
        "set_speed" => handle_set_speed(session, params),
        "list_voices" => handle_list_voices(),
        "ping" => Ok(serde_json::json!("pong")),
        _ => {
            return Some(Response::error(
                id,
                METHOD_NOT_FOUND,
                format!("Unknown method: {method}"),
            ));
        }
    };

    Some(match result {
        Ok(value) => Response::success(id, value),
        Err(e) => e.into_response(id),
    })
}

// ── Error helper ───────────────────────────────────────────────────────

struct RpcErr {
    code: i64,
    message: String,
}

impl RpcErr {
    fn invalid_params(msg: impl Into<String>) -> Self {
        Self {
            code: INVALID_PARAMS,
            message: msg.into(),
        }
    }

    fn internal(msg: impl Into<String>) -> Self {
        Self {
            code: INTERNAL_ERROR,
            message: msg.into(),
        }
    }

    fn into_response(self, id: Value) -> Response {
        Response::error(id, self.code, self.message)
    }
}

// ── Method handlers ────────────────────────────────────────────────────

fn handle_cancel() -> Result<Value, RpcErr> {
    INTERRUPTED.store(true, Ordering::SeqCst);
    Ok(serde_json::json!({"cancelled": true}))
}

fn validate_transcribe_path(raw: &str) -> Result<&std::path::Path, RpcErr> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(RpcErr::invalid_params("path must not be empty"));
    }
    let path = std::path::Path::new(trimmed);
    if !path.exists() {
        return Err(RpcErr::invalid_params(format!(
            "file not found: {}",
            path.display()
        )));
    }
    Ok(path)
}

fn handle_transcribe(session: &mut Session, params: Value) -> Result<Value, RpcErr> {
    let p: TranscribeParams =
        serde_json::from_value(params).map_err(|e| RpcErr::invalid_params(e.to_string()))?;
    let path = validate_transcribe_path(&p.path)?;

    if interrupted() {
        INTERRUPTED.store(false, Ordering::Relaxed);
        return Err(RpcErr::internal("Transcription cancelled"));
    }

    // Lazily load STT model once and keep it warm across calls.
    if session.stt_model.is_none() {
        if !QUIET.load(Ordering::Relaxed) {
            eprintln!("Loading STT model...");
        }
        let model = listen::try_load_stt()
            .map_err(|e| RpcErr::internal(format!("Failed to load STT model: {e}")))?;
        session.stt_model = Some(model);
        if !QUIET.load(Ordering::Relaxed) {
            eprintln!("STT model loaded.");
        }
    }

    let audio = listen::load_transcription_audio(path).map_err(RpcErr::invalid_params)?;

    if interrupted() {
        INTERRUPTED.store(false, Ordering::Relaxed);
        return Err(RpcErr::internal("Transcription cancelled"));
    }

    // Note: Whisper inference runs synchronously and cannot be interrupted mid-decode.
    let started = Instant::now();
    let stt_model = session.stt_model.as_mut().unwrap();
    let result = stt_model
        .transcribe_audio(&audio.samples, audio.sample_rate)
        .map_err(|e| RpcErr::internal(format!("Transcription failed: {e}")))?;
    let duration_ms = started.elapsed().as_millis() as u64;

    Ok(serde_json::json!({
        "text": result.text,
        "tokens": result.tokens.len(),
        "duration_ms": duration_ms,
    }))
}

fn handle_listen(session: &mut Session, params: Value) -> Result<Value, RpcErr> {
    let p: ListenParams = if params.is_null() {
        ListenParams {
            max_duration_ms: None,
            silence_timeout_ms: None,
            silence_threshold: None,
            noise_multiplier: None,
            calibration_ms: None,
        }
    } else {
        serde_json::from_value(params)
            .map_err(|e| RpcErr::invalid_params(format!("bad listen params: {e}")))?
    };

    let max_duration = p.max_duration_ms.unwrap_or(30_000);
    let silence_timeout = p.silence_timeout_ms.unwrap_or(2_000);
    let threshold = p.silence_threshold.unwrap_or(0.01);
    let noise_multiplier = p.noise_multiplier.unwrap_or(3.0);
    let calibration_ms = p.calibration_ms.unwrap_or(500);

    // Lazily load STT model on first listen call
    if session.stt_model.is_none() {
        if !QUIET.load(Ordering::Relaxed) {
            eprintln!("Loading STT model...");
        }

        let model = listen::try_load_stt()
            .map_err(|e| RpcErr::internal(format!("Failed to load STT model: {e}")))?;

        session.stt_model = Some(model);

        if !QUIET.load(Ordering::Relaxed) {
            eprintln!("STT model loaded.");
        }
    }

    if !session.vad_attempted {
        session.vad_attempted = true;
        match listen::try_load_neural_vad(true, 750, silence_timeout) {
            Ok(detector) => session.vad_detector = Some(detector),
            Err(e) => {
                if !QUIET.load(Ordering::Relaxed) {
                    eprintln!("Neural VAD unavailable ({e}); using energy VAD.");
                }
            }
        }
    }

    let stt_model = session.stt_model.as_mut().unwrap();
    if let Some(detector) = session.vad_detector.as_mut() {
        detector.set_pause_windows(750, silence_timeout);
    }
    let vad_detector = session.vad_detector.as_mut();

    let started = Instant::now();

    let result = listen::listen_and_transcribe_vad(
        stt_model,
        vad_detector,
        max_duration,
        silence_timeout,
        threshold,
        noise_multiplier,
        calibration_ms,
    );

    let duration_ms = started.elapsed().as_millis() as u64;

    // Reset interrupt flag after listen completes
    INTERRUPTED.store(false, Ordering::Relaxed);

    match result {
        Some(r) => Ok(serde_json::json!({
            "text": r.text,
            "tokens": r.tokens.len(),
            "duration_ms": duration_ms,
        })),
        None => Ok(serde_json::json!({
            "text": "",
            "tokens": 0,
            "duration_ms": duration_ms,
        })),
    }
}

fn handle_speak(
    session: &mut Session,
    stdout: &mut io::Stdout,
    params: Value,
) -> Result<Value, RpcErr> {
    let p: SpeakParams =
        serde_json::from_value(params).map_err(|e| RpcErr::invalid_params(e.to_string()))?;

    let speed = p.speed.unwrap_or(session.speed);

    let voice = if let Some(ref name) = p.voice {
        session
            .get_voice(name)
            .map_err(RpcErr::invalid_params)?
            .clone()
    } else {
        session.voice.clone()
    };

    // Resolve phoneme chunks
    let chunks: Vec<String> = if let Some(ref phonemes) = p.phonemes {
        vec![phonemes.clone()]
    } else if let Some(ref text) = p.text {
        let text = if p.markdown {
            strip_markdown(text)
        } else {
            text.clone()
        };
        let text = apply_tech_subs(&text);
        let text = if session.subs.is_empty() {
            text
        } else {
            apply_substitutions(&text, &session.subs)
        };
        let result = if session.phoneme_overrides.is_empty() {
            voice_g2p::text_to_phoneme_chunks(&text)
        } else {
            voice_g2p::text_to_phoneme_chunks_with_overrides(&text, &session.phoneme_overrides)
        };
        result.map_err(|e| RpcErr::internal(format!("G2P error: {e}")))?
    } else {
        return Err(RpcErr::invalid_params(
            "Either 'text' or 'phonemes' is required",
        ));
    };

    // Generate and play
    let detail_full = p.detail == Detail::Full;
    let started = Instant::now();
    stream_chunks(session, stdout, &voice, &chunks, speed, detail_full)?;
    let duration_ms = started.elapsed().as_millis() as u64;

    let mut result = serde_json::json!({
        "duration_ms": duration_ms,
        "chunks": chunks.len(),
    });

    if p.detail == Detail::Full {
        result["phonemes"] = serde_json::json!(chunks);
    }

    Ok(result)
}

fn handle_set_voice(session: &mut Session, params: Value) -> Result<Value, RpcErr> {
    let p: SetVoiceParams =
        serde_json::from_value(params).map_err(|e| RpcErr::invalid_params(e.to_string()))?;

    // Pre-load to validate the voice exists
    let voice = session
        .get_voice(&p.voice)
        .map_err(RpcErr::invalid_params)?
        .clone();

    session.voice = voice;
    session.voice_name = p.voice.clone();

    Ok(serde_json::json!({ "voice": p.voice }))
}

fn handle_set_speed(session: &mut Session, params: Value) -> Result<Value, RpcErr> {
    let p: SetSpeedParams =
        serde_json::from_value(params).map_err(|e| RpcErr::invalid_params(e.to_string()))?;

    if p.speed <= 0.0 || p.speed > 5.0 {
        return Err(RpcErr::invalid_params(
            "Speed must be between 0.0 (exclusive) and 5.0 (inclusive)",
        ));
    }

    session.speed = p.speed;

    Ok(serde_json::json!({ "speed": p.speed }))
}

fn handle_list_voices() -> Result<Value, RpcErr> {
    Ok(serde_json::json!({
        "voices": voice_tts::builtin::BUILTIN_VOICES,
    }))
}

// ── Audio playback ─────────────────────────────────────────────────────

fn stream_chunks(
    session: &mut Session,
    stdout: &mut io::Stdout,
    voice: &candle_core::Tensor,
    chunks: &[String],
    speed: f32,
    progress: bool,
) -> Result<(), RpcErr> {
    use rodio::{buffer::SamplesBuffer, DeviceSinkBuilder, Player};

    listen::wait_for_stable_output_rate();
    let mut stream =
        DeviceSinkBuilder::open_default_sink().map_err(|e| RpcErr::internal(e.to_string()))?;
    stream.log_on_drop(false);
    let player = Player::connect_new(stream.mixer());

    let channels = NonZero::new(1u16).unwrap();
    let rate = NonZero::new(session.sample_rate).unwrap();

    let mut total_samples: usize = 0;
    for (i, phonemes) in chunks.iter().enumerate() {
        if interrupted() {
            player.stop();
            break;
        }
        if phonemes.is_empty() {
            continue;
        }
        if chunks.len() > 1 && !QUIET.load(Ordering::Relaxed) {
            eprintln!("  generating chunk {}/{}...", i + 1, chunks.len());
        }
        if progress {
            write_notification(
                stdout,
                "speak.progress",
                serde_json::json!({
                    "chunk": i + 1,
                    "total": chunks.len(),
                    "phonemes": phonemes,
                }),
            );
        }
        match voice_tts::generate(&mut session.model, phonemes, voice, speed) {
            Ok(audio) => {
                total_samples += audio.len();
                let source = SamplesBuffer::new(channels, rate, audio);
                player.append(source);
            }
            Err(e) => {
                player.stop();
                return Err(RpcErr::internal(format!(
                    "Generation failed on chunk {}: {e}",
                    i + 1
                )));
            }
        }
    }

    // Wait for playback, checking for Ctrl+C and bounding against stalled audio sinks
    let expected_secs = total_samples as f32 / session.sample_rate.max(1) as f32;
    let deadline = Instant::now()
        + std::time::Duration::from_secs_f32((expected_secs * 1.35 + 5.0).clamp(5.0, 600.0));
    while !player.empty() {
        if interrupted() || Instant::now() > deadline {
            player.stop();
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }

    Ok(())
}

// ── IO ─────────────────────────────────────────────────────────────────

fn write_response(stdout: &mut io::Stdout, resp: &Response) {
    // Unwrap is fine — our Response type is always serializable.
    let json = serde_json::to_string(resp).unwrap();
    let _ = writeln!(stdout, "{json}");
    let _ = stdout.flush();
}

/// Emit a server-initiated notification (no `id`).
fn write_notification(stdout: &mut io::Stdout, method: &str, params: Value) {
    let msg = serde_json::json!({
        "jsonrpc": JSONRPC_VERSION,
        "method": method,
        "params": params,
    });
    let json = serde_json::to_string(&msg).unwrap();
    let _ = writeln!(stdout, "{json}");
    let _ = stdout.flush();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transcribe_params_requires_path() {
        assert!(serde_json::from_value::<TranscribeParams>(Value::Null).is_err());
        assert!(serde_json::from_value::<TranscribeParams>(serde_json::json!({})).is_err());
        let parsed = serde_json::from_value::<TranscribeParams>(serde_json::json!({
            "path": "/tmp/example.wav"
        }))
        .expect("valid params");
        assert_eq!(parsed.path, "/tmp/example.wav");
    }

    #[test]
    fn validate_transcribe_path_rejects_empty_and_missing() {
        let empty_err = validate_transcribe_path("   ").unwrap_err();
        assert_eq!(empty_err.code, INVALID_PARAMS);
        assert!(empty_err.message.contains("empty"));

        let missing_err =
            validate_transcribe_path("/nonexistent/pi-voice-missing-file.wav").unwrap_err();
        assert_eq!(missing_err.code, INVALID_PARAMS);
        assert!(missing_err.message.contains("file not found"));
    }
}
