//! Fast local TTS (Kokoro-82M) and STT (Whisper) CLI powered by Candle.

mod audio_lock;
mod jsonrpc;
mod listen;
mod mcp;
mod text;

use clap::{Args as ClapArgs, Parser, Subcommand, ValueEnum};
use std::io::{self, IsTerminal, Read};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

pub(crate) use text::{apply_substitutions, apply_tech_subs, collect_subs, strip_markdown};

const MODEL_REPO: &str = "prince-canuma/Kokoro-82M";
const DEFAULT_VOICE: &str = "af_heart";

/// Set by the Ctrl+C handler so playback and recording exit cleanly.
pub(crate) static INTERRUPTED: AtomicBool = AtomicBool::new(false);

/// Set when `-q` / `--quiet` is active.
pub(crate) static QUIET: AtomicBool = AtomicBool::new(false);

pub(crate) fn interrupted() -> bool {
    INTERRUPTED.load(Ordering::Relaxed)
}

macro_rules! info {
    ($($arg:tt)*) => {
        if !QUIET.load(Ordering::Relaxed) {
            eprintln!($($arg)*);
        }
    };
}

#[derive(Parser, Debug)]
#[command(
    name = "voice",
    about = "Fast local text-to-speech (Kokoro-82M) and speech-to-text (Whisper)",
    version,
    after_help = "Examples:\n  \
                  voice say Hello world\n  \
                  voice say -v af_sky \"How are you today?\"\n  \
                  voice say -o greeting.wav \"Saved to disk\"\n  \
                  voice converse \"What should we work on next?\"\n  \
                  voice listen\n  \
                  voice transcribe recording.wav\n  \
                  voice mcp"
)]
struct Args {
    /// Suppress status output on stderr
    #[arg(short = 'q', long, global = true)]
    quiet: bool,

    /// List available Kokoro voices and exit
    #[arg(long)]
    list_voices: bool,

    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Speak text aloud or synthesize to an audio file
    Say(SayArgs),
    /// Speak a prompt, then listen with VAD auto-stop and print the transcript
    Converse(ConverseArgs),
    /// Record from the microphone and transcribe
    Listen(ListenArgs),
    /// Transcribe an audio file
    Transcribe(TranscribeArgs),
    /// Inspect G2P phonemes for text without loading models
    Phonemes(PhonemesArgs),
    /// Run the MCP (Model Context Protocol) server on stdin/stdout
    Mcp(ServeArgs),
    /// Run a JSON-RPC 2.0 server on stdin/stdout
    Serve(ServeArgs),
    /// Benchmark Kokoro TTS synthesis speed
    Bench(BenchArgs),
}

#[derive(ValueEnum, Clone, Copy, Debug, PartialEq, Eq)]
enum OutputFormat {
    Wav,
    #[value(name = "ogg-opus")]
    OggOpus,
}

impl OutputFormat {
    fn to_audio_format(self) -> voice_audio::AudioOutputFormat {
        match self {
            Self::Wav => voice_audio::AudioOutputFormat::Wav,
            Self::OggOpus => voice_audio::AudioOutputFormat::OggOpus,
        }
    }
}

#[derive(ClapArgs, Debug)]
struct SayArgs {
    /// Text to speak (reads stdin if omitted)
    text: Vec<String>,

    /// Read text from a file (use "-" for stdin)
    #[arg(short = 'f', long = "file")]
    input_file: Option<PathBuf>,

    /// Kokoro voice name (e.g. af_heart, af_sky, am_adam, bf_emma)
    #[arg(short = 'v', long, default_value = DEFAULT_VOICE)]
    voice: String,

    /// Speech speed multiplier (0.1 to 5.0)
    #[arg(short = 's', long, default_value_t = 1.0)]
    speed: f32,

    /// Save audio to file instead of playing aloud
    #[arg(short = 'o', long)]
    output: Option<PathBuf>,

    /// Output file format (inferred from extension when omitted)
    #[arg(long, value_enum)]
    format: Option<OutputFormat>,

    /// Strip markdown formatting before speaking
    #[arg(short = 'm', long)]
    markdown: bool,

    /// Word/phoneme substitution (`WORD=REPLACEMENT` or `WORD=/phonemes/`)
    #[arg(long = "sub")]
    subs: Vec<String>,

    /// Load substitutions from a file (auto-discovers `.voice-subs` if omitted)
    #[arg(long = "sub-file")]
    sub_file: Option<PathBuf>,

    /// Speak raw IPA phonemes directly, skipping G2P
    #[arg(long)]
    phonemes: Option<String>,

    /// Use deterministic synthesis mode
    #[arg(long)]
    deterministic: bool,
}

#[derive(ClapArgs, Debug)]
struct ConverseArgs {
    /// Prompt to speak before listening (reads stdin if omitted)
    text: Vec<String>,

    /// Read prompt from a file (use "-" for stdin)
    #[arg(short = 'f', long = "file")]
    input_file: Option<PathBuf>,

    /// Kokoro voice name for the spoken prompt
    #[arg(short = 'v', long, default_value = DEFAULT_VOICE)]
    voice: String,

    /// Speech speed multiplier (0.1 to 5.0)
    #[arg(short = 's', long, default_value_t = 1.0)]
    speed: f32,

    /// Maximum recording duration in milliseconds
    #[arg(long, default_value_t = 60_000)]
    max_duration: u64,

    /// Pause duration after speech before Smart Turn checks if your turn is complete, in milliseconds
    #[arg(long, default_value_t = 750)]
    turn_pause: u64,

    /// Maximum silence ceiling after speech before stopping, in milliseconds
    /// (held open up to this limit when Smart Turn detects an unfinished thought)
    #[arg(long, default_value_t = 2_500)]
    silence_timeout: u64,

    /// Disable Smart Turn v3 semantic end-of-turn detection (use Silero VAD + fixed silence timeout)
    #[arg(long)]
    no_smart_turn: bool,

    /// Fall back to classic amplitude-threshold VAD instead of neural Silero VAD + Smart Turn
    #[arg(long)]
    energy_vad: bool,

    /// Minimum peak amplitude threshold for fallback energy VAD
    #[arg(long, default_value_t = 0.01)]
    silence_threshold: f32,

    /// Noise floor multiplier for adaptive VAD threshold
    #[arg(long, default_value_t = 3.0)]
    noise_multiplier: f32,

    /// Noise floor calibration window in milliseconds
    #[arg(long, default_value_t = 500)]
    calibration_ms: u64,

    /// Override the Whisper STT model (HuggingFace repo ID or local path)
    #[arg(long = "stt-model")]
    stt_model: Option<String>,

    /// Strip markdown formatting from the spoken prompt
    #[arg(short = 'm', long)]
    markdown: bool,

    /// Word/phoneme substitution (`WORD=REPLACEMENT` or `WORD=/phonemes/`)
    #[arg(long = "sub")]
    subs: Vec<String>,

    /// Load substitutions from a file
    #[arg(long = "sub-file")]
    sub_file: Option<PathBuf>,

    /// Custom WAV file for recording start cue
    #[arg(long)]
    start_sound: Option<PathBuf>,

    /// Custom WAV file for recording stop cue
    #[arg(long)]
    stop_sound: Option<PathBuf>,
}

#[derive(ClapArgs, Debug)]
struct ListenArgs {
    /// Listen continuously, transcribing each utterance as you pause
    #[arg(short = 'c', long)]
    continuous: bool,

    /// Override the Whisper STT model (HuggingFace repo ID or local path)
    #[arg(long = "stt-model")]
    stt_model: Option<String>,

    /// Custom WAV file for recording start cue
    #[arg(long)]
    start_sound: Option<PathBuf>,

    /// Custom WAV file for recording stop cue
    #[arg(long)]
    stop_sound: Option<PathBuf>,
}

#[derive(ClapArgs, Debug)]
struct TranscribeArgs {
    /// Path to an audio file (WAV, MP3, M4A, FLAC, OGG, etc.)
    file: PathBuf,

    /// Override the Whisper STT model (HuggingFace repo ID or local path)
    #[arg(long = "stt-model")]
    stt_model: Option<String>,
}

#[derive(ClapArgs, Debug)]
struct PhonemesArgs {
    /// Text to convert to phonemes (reads stdin if omitted)
    text: Vec<String>,

    /// Read text from a file (use "-" for stdin)
    #[arg(short = 'f', long = "file")]
    input_file: Option<PathBuf>,

    /// Strip markdown formatting before G2P
    #[arg(short = 'm', long)]
    markdown: bool,

    /// Word/phoneme substitution (`WORD=REPLACEMENT` or `WORD=/phonemes/`)
    #[arg(long = "sub")]
    subs: Vec<String>,

    /// Load substitutions from a file
    #[arg(long = "sub-file")]
    sub_file: Option<PathBuf>,
}

#[derive(ClapArgs, Debug)]
struct ServeArgs {
    /// Default Kokoro voice name
    #[arg(short = 'v', long, default_value = DEFAULT_VOICE)]
    voice: String,

    /// Default speech speed multiplier
    #[arg(short = 's', long, default_value_t = 1.0)]
    speed: f32,

    /// Word/phoneme substitution
    #[arg(long = "sub")]
    subs: Vec<String>,

    /// Load substitutions from a file
    #[arg(long = "sub-file")]
    sub_file: Option<PathBuf>,

    /// Custom WAV file for recording start cue
    #[arg(long)]
    start_sound: Option<PathBuf>,

    /// Custom WAV file for recording stop cue
    #[arg(long)]
    stop_sound: Option<PathBuf>,

    /// Print memory statistics on stderr
    #[arg(long)]
    mem: bool,
}

#[derive(ClapArgs, Debug)]
struct BenchArgs {
    /// Text to synthesize during benchmark
    text: Vec<String>,

    /// Kokoro voice name
    #[arg(short = 'v', long, default_value = DEFAULT_VOICE)]
    voice: String,

    /// Number of timed runs after warmup
    #[arg(long, default_value_t = 3)]
    runs: usize,
}

fn main() {
    let args = Args::parse();

    if args.quiet {
        QUIET.store(true, Ordering::Relaxed);
    }

    if let Err(e) = ctrlc::set_handler(|| {
        // First Ctrl+C requests graceful stop (e.g. finish recording & transcribe).
        // Second Ctrl+C exits immediately so the user is never trapped in a blocking call.
        if INTERRUPTED.swap(true, Ordering::SeqCst) {
            std::process::exit(130);
        }
    }) {
        eprintln!("Warning: could not set Ctrl+C handler: {e}");
    }

    if args.list_voices {
        print_voices();
        return;
    }

    match args.command {
        Some(Command::Say(say_args)) => run_say(say_args),
        Some(Command::Converse(converse_args)) => run_converse(converse_args),
        Some(Command::Listen(listen_args)) => run_listen(listen_args),
        Some(Command::Transcribe(transcribe_args)) => {
            listen::transcribe_file(&transcribe_args.file, transcribe_args.stt_model.as_deref());
        }
        Some(Command::Phonemes(phonemes_args)) => run_phonemes(phonemes_args),
        Some(Command::Mcp(serve_args)) => run_mcp(serve_args),
        Some(Command::Serve(serve_args)) => run_serve(serve_args),
        Some(Command::Bench(bench_args)) => run_bench(bench_args),
        None => {
            use clap::CommandFactory;
            let _ = Args::command().print_help();
            println!();
        }
    }
}

fn print_voices() {
    println!("Available Kokoro voices (default: {DEFAULT_VOICE}):\n");
    for v in voice_tts::catalog::ALL_VOICES {
        let tag = if voice_tts::catalog::is_builtin(v.id) {
            "built-in"
        } else {
            "download"
        };
        println!(
            "  {:<14} {:<12} {:<10} {:<8} ({})",
            v.id, v.name, v.language, v.gender, tag
        );
    }
}

fn configure_sounds(start: Option<&std::path::Path>, stop: Option<&std::path::Path>) {
    if let Some(path) = start {
        match listen::load_wav_sound(path) {
            Ok(sound) => listen::set_start_sound(Some(sound)),
            Err(e) => {
                eprintln!("Failed to load start sound {}: {e}", path.display());
                std::process::exit(1);
            }
        }
    }
    if let Some(path) = stop {
        match listen::load_wav_sound(path) {
            Ok(sound) => listen::set_stop_sound(Some(sound)),
            Err(e) => {
                eprintln!("Failed to load stop sound {}: {e}", path.display());
                std::process::exit(1);
            }
        }
    }
}

fn validate_speed(speed: f32) -> Result<(), String> {
    if !speed.is_finite() || !(0.1..=5.0).contains(&speed) {
        return Err("speed must be a finite number between 0.1 and 5.0".to_string());
    }
    Ok(())
}

fn read_text_input(text_args: &[String], input_file: Option<&PathBuf>) -> Result<String, String> {
    if let Some(path) = input_file {
        let text = if path.to_str() == Some("-") {
            let mut buf = String::new();
            io::stdin()
                .read_to_string(&mut buf)
                .map_err(|e| format!("Failed to read stdin: {e}"))?;
            buf
        } else {
            std::fs::read_to_string(path)
                .map_err(|e| format!("Failed to read {}: {e}", path.display()))?
        };
        let text = text.trim().to_string();
        if text.is_empty() {
            return Err("Input file is empty".into());
        }
        return Ok(text);
    }

    if !text_args.is_empty() {
        return Ok(text_args.join(" "));
    }

    if io::stdin().is_terminal() {
        return Err("No text provided. Pass text as arguments, use -f, or pipe to stdin.".into());
    }

    let mut buf = String::new();
    io::stdin()
        .read_to_string(&mut buf)
        .map_err(|e| format!("Failed to read stdin: {e}"))?;
    let text = buf.trim().to_string();
    if text.is_empty() {
        return Err("No text provided on stdin".into());
    }
    Ok(text)
}

fn load_tts_model(
    handle: std::thread::JoinHandle<voice_tts::Result<voice_tts::KokoroModel>>,
) -> voice_tts::KokoroModel {
    match handle.join() {
        Ok(Ok(model)) => model,
        Ok(Err(e)) => {
            eprintln!("Failed to load TTS model: {e}");
            std::process::exit(1);
        }
        Err(_) => {
            eprintln!("TTS model loading thread panicked");
            std::process::exit(1);
        }
    }
}

fn run_say(args: SayArgs) {
    if let Err(msg) = validate_speed(args.speed) {
        eprintln!("Error: {msg}");
        std::process::exit(1);
    }
    if voice_tts::catalog::voice_info(&args.voice).is_none() {
        eprintln!(
            "Unknown voice '{}'. Run `voice --list-voices` to see available voices.",
            args.voice
        );
        std::process::exit(1);
    }

    let output_format = match args.output.as_ref() {
        Some(path) => {
            match voice_audio::resolve_output_format(
                path,
                args.format.map(OutputFormat::to_audio_format),
            ) {
                Ok(fmt) => Some(fmt),
                Err(msg) => {
                    eprintln!("Error: {msg}");
                    std::process::exit(1);
                }
            }
        }
        None => None,
    };

    let model_handle = std::thread::spawn(|| voice_tts::load_model(MODEL_REPO));

    let phoneme_chunks = if let Some(phonemes) = &args.phonemes {
        vec![phonemes.clone()]
    } else {
        let raw_text = match read_text_input(&args.text, args.input_file.as_ref()) {
            Ok(t) => t,
            Err(msg) => {
                eprintln!("Error: {msg}");
                std::process::exit(1);
            }
        };
        let (text, phoneme_overrides) =
            text::preprocess_text(raw_text, args.markdown, &args.subs, args.sub_file.clone());
        let chunks = if phoneme_overrides.is_empty() {
            voice_g2p::text_to_phoneme_chunks(&text)
        } else {
            voice_g2p::text_to_phoneme_chunks_with_overrides(&text, &phoneme_overrides)
        };
        match chunks {
            Ok(c) => c,
            Err(e) => {
                eprintln!("G2P failed: {e}");
                std::process::exit(1);
            }
        }
    };

    if phoneme_chunks.is_empty() {
        return;
    }

    let mut model = load_tts_model(model_handle);
    let voice = match model.load_voice(&args.voice, Some(MODEL_REPO)) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Failed to load voice '{}': {e}", args.voice);
            std::process::exit(1);
        }
    };
    let sample_rate = model.sample_rate;
    let mode = if args.deterministic {
        voice_tts::SynthesisMode::Deterministic
    } else {
        voice_tts::SynthesisMode::Stochastic
    };

    if let Some(output_path) = &args.output {
        let format = output_format.expect("output format resolved");
        let mut all_samples = Vec::new();
        for (i, phonemes) in phoneme_chunks.iter().enumerate() {
            if phonemes.is_empty() {
                continue;
            }
            match voice_tts::generate_with_mode(&mut model, phonemes, &voice, args.speed, mode) {
                Ok(audio) => all_samples.extend_from_slice(&audio),
                Err(e) => {
                    eprintln!("Failed to generate chunk {}: {e}", i + 1);
                    std::process::exit(1);
                }
            }
        }
        if let Err(e) = voice_audio::save_audio(&all_samples, output_path, sample_rate, format) {
            eprintln!("Failed to save audio: {e}");
            std::process::exit(1);
        }
        let secs = all_samples.len() as f32 / sample_rate as f32;
        info!("Saved {secs:.1}s to {}", output_path.display());
    } else {
        let _audio_guard = match audio_lock::acquire() {
            Ok(Some(guard)) => guard,
            Ok(None) => return,
            Err(e) => {
                eprintln!("Warning: could not acquire audio lock: {e}");
                return;
            }
        };
        stream_playback(
            &mut model,
            &voice,
            &phoneme_chunks,
            args.speed,
            sample_rate,
            mode,
        );
    }
}

fn run_converse(args: ConverseArgs) {
    if let Err(msg) = validate_speed(args.speed) {
        eprintln!("Error: {msg}");
        std::process::exit(1);
    }
    if voice_tts::catalog::voice_info(&args.voice).is_none() {
        eprintln!(
            "Unknown voice '{}'. Run `voice --list-voices` to see available voices.",
            args.voice
        );
        std::process::exit(1);
    }

    configure_sounds(args.start_sound.as_deref(), args.stop_sound.as_deref());

    let raw_text = match read_text_input(&args.text, args.input_file.as_ref()) {
        Ok(t) => t,
        Err(msg) => {
            eprintln!("Error: {msg}");
            std::process::exit(1);
        }
    };
    let (text, phoneme_overrides) =
        text::preprocess_text(raw_text, args.markdown, &args.subs, args.sub_file.clone());

    // Load Kokoro (~85 ms), Whisper STT, and neural VAD (Silero v5 + Smart Turn v3.2)
    // in parallel so `voice converse` starts speaking immediately and opens the
    // mic with zero extra model-load delay.
    let tts_handle = std::thread::spawn(|| voice_tts::load_model(MODEL_REPO));
    let stt_model_override = args.stt_model.clone();
    let stt_handle =
        std::thread::spawn(move || listen::try_load_stt_model_quiet(stt_model_override.as_deref()));
    let use_neural_vad = !args.energy_vad;
    let use_smart_turn = !args.no_smart_turn;
    let turn_pause_ms = args.turn_pause;
    let max_pause_ms = args.silence_timeout;
    let vad_handle = if use_neural_vad {
        Some(std::thread::spawn(move || {
            listen::try_load_neural_vad(use_smart_turn, turn_pause_ms, max_pause_ms)
        }))
    } else {
        None
    };

    let chunks = if phoneme_overrides.is_empty() {
        voice_g2p::text_to_phoneme_chunks(&text)
    } else {
        voice_g2p::text_to_phoneme_chunks_with_overrides(&text, &phoneme_overrides)
    };
    let phoneme_chunks = match chunks {
        Ok(c) => c,
        Err(e) => {
            eprintln!("G2P failed: {e}");
            std::process::exit(1);
        }
    };
    let mut model = load_tts_model(tts_handle);
    let voice = match model.load_voice(&args.voice, Some(MODEL_REPO)) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Failed to load voice '{}': {e}", args.voice);
            std::process::exit(1);
        }
    };
    let sample_rate = model.sample_rate;
    let _audio_guard = match audio_lock::acquire() {
        Ok(Some(guard)) => guard,
        Ok(None) => return,
        Err(e) => {
            eprintln!("Warning: could not acquire audio lock: {e}");
            return;
        }
    };
    stream_playback(
        &mut model,
        &voice,
        &phoneme_chunks,
        args.speed,
        sample_rate,
        voice_tts::SynthesisMode::Stochastic,
    );

    if interrupted() {
        return;
    }

    let mut stt_model = match stt_handle.join() {
        Ok(Ok(m)) => m,
        Ok(Err(e)) => {
            eprintln!("{e}");
            eprintln!("Model weights will be downloaded from HuggingFace on first run.");
            std::process::exit(1);
        }
        Err(_) => {
            eprintln!("STT model loading panicked");
            std::process::exit(1);
        }
    };

    let mut neural_vad = vad_handle.and_then(|h| match h.join() {
        Ok(Ok(detector)) => Some(detector),
        Ok(Err(e)) => {
            info!("Neural VAD unavailable ({e}); falling back to energy VAD.");
            None
        }
        Err(_) => None,
    });

    if let Some(result) = listen::listen_and_transcribe_vad(
        &mut stt_model,
        neural_vad.as_mut(),
        args.max_duration,
        args.silence_timeout,
        args.silence_threshold,
        args.noise_multiplier,
        args.calibration_ms,
    ) {
        println!("{}", result.text);
        info!("\n({} tokens)", result.tokens.len());
    }
}

fn run_listen(args: ListenArgs) {
    configure_sounds(args.start_sound.as_deref(), args.stop_sound.as_deref());
    let _audio_guard = match audio_lock::acquire() {
        Ok(Some(guard)) => guard,
        Ok(None) => return,
        Err(e) => {
            eprintln!("Warning: could not acquire audio lock: {e}");
            return;
        }
    };
    if args.continuous {
        listen::listen_continuous(args.stt_model.as_deref());
    } else {
        listen::listen_and_transcribe(args.stt_model.as_deref());
    }
}

fn run_phonemes(args: PhonemesArgs) {
    let raw_text = match read_text_input(&args.text, args.input_file.as_ref()) {
        Ok(t) => t,
        Err(msg) => {
            eprintln!("Error: {msg}");
            std::process::exit(1);
        }
    };
    let (text, phoneme_overrides) =
        text::preprocess_text(raw_text, args.markdown, &args.subs, args.sub_file.clone());
    let chunks = if phoneme_overrides.is_empty() {
        voice_g2p::text_to_phoneme_chunks(&text)
    } else {
        voice_g2p::text_to_phoneme_chunks_with_overrides(&text, &phoneme_overrides)
    };
    match chunks {
        Ok(chunks) => {
            for chunk in chunks {
                println!("{chunk}");
            }
        }
        Err(e) => {
            eprintln!("G2P failed: {e}");
            std::process::exit(1);
        }
    }
}

fn run_serve(args: ServeArgs) {
    configure_sounds(args.start_sound.as_deref(), args.stop_sound.as_deref());
    let model = load_tts_model(std::thread::spawn(|| voice_tts::load_model(MODEL_REPO)));
    let voice = match model.load_voice(&args.voice, Some(MODEL_REPO)) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Failed to load voice '{}': {e}", args.voice);
            std::process::exit(1);
        }
    };
    let sample_rate = model.sample_rate;
    let sub_file = args.sub_file.clone().or_else(text::find_sub_file);
    jsonrpc::run(jsonrpc::ServerConfig {
        model,
        voice,
        voice_name: args.voice,
        speed: args.speed,
        sample_rate,
        repo_id: MODEL_REPO.to_string(),
        cli_subs: args.subs,
        sub_file_path: sub_file,
    });
}

fn run_mcp(args: ServeArgs) {
    configure_sounds(args.start_sound.as_deref(), args.stop_sound.as_deref());
    let model = load_tts_model(std::thread::spawn(|| voice_tts::load_model(MODEL_REPO)));
    let voice = match model.load_voice(&args.voice, Some(MODEL_REPO)) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Failed to load voice '{}': {e}", args.voice);
            std::process::exit(1);
        }
    };
    let sample_rate = model.sample_rate;
    let sub_file = args.sub_file.clone().or_else(text::find_sub_file);
    mcp::run(mcp::ServerConfig {
        model,
        voice,
        voice_name: args.voice,
        speed: args.speed,
        sample_rate,
        repo_id: MODEL_REPO.to_string(),
        cli_subs: args.subs,
        sub_file_path: sub_file,
        mem_stats: args.mem,
    });
}

fn run_bench(args: BenchArgs) {
    let text = if args.text.is_empty() {
        "The quick brown fox jumps over the lazy dog.".to_string()
    } else {
        args.text.join(" ")
    };

    let load_start = Instant::now();
    let mut model = load_tts_model(std::thread::spawn(|| voice_tts::load_model(MODEL_REPO)));
    let load_ms = load_start.elapsed().as_secs_f64() * 1000.0;
    let voice = match model.load_voice(&args.voice, Some(MODEL_REPO)) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("Failed to load voice '{}': {e}", args.voice);
            std::process::exit(1);
        }
    };
    let sample_rate = model.sample_rate;
    let chunks = voice_g2p::text_to_phoneme_chunks(&text).expect("G2P failed");

    // Warmup run
    for phonemes in &chunks {
        let _ = voice_tts::generate(&mut model, phonemes, &voice, 1.0).expect("warmup failed");
    }

    println!(
        "Kokoro-82M benchmark (voice={}, load={load_ms:.1} ms)",
        args.voice
    );
    for run in 1..=args.runs.max(1) {
        let t0 = Instant::now();
        let mut total_samples = 0usize;
        for phonemes in &chunks {
            let audio =
                voice_tts::generate(&mut model, phonemes, &voice, 1.0).expect("generation failed");
            total_samples += audio.len();
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let audio_ms = total_samples as f64 * 1000.0 / sample_rate as f64;
        let rtf = elapsed_ms / audio_ms.max(1.0);
        println!(
            "  run {run}: synth={elapsed_ms:.1} ms  audio={audio_ms:.1} ms  rtf={rtf:.3} ({:.1}x realtime)",
            1.0 / rtf.max(1e-6)
        );
    }
}

/// Generate audio chunks and stream them to the speakers with a bounded drain
/// watchdog so stalled CoreAudio sinks cannot hang the process.
fn stream_playback(
    model: &mut voice_tts::KokoroModel,
    voice: &candle_core::Tensor,
    chunks: &[String],
    speed: f32,
    sample_rate: u32,
    synthesis_mode: voice_tts::SynthesisMode,
) {
    use rodio::{buffer::SamplesBuffer, DeviceSinkBuilder, Player};
    use std::num::NonZero;

    listen::wait_for_stable_output_rate();
    let mut stream = DeviceSinkBuilder::open_default_sink().expect("Failed to open audio output");
    stream.log_on_drop(false);
    let player = Player::connect_new(stream.mixer());

    let channels = NonZero::new(1u16).unwrap();
    let rate = NonZero::new(sample_rate).unwrap();
    let mut total_samples = 0usize;

    for (i, phonemes) in chunks.iter().enumerate() {
        if interrupted() {
            player.stop();
            break;
        }
        if phonemes.is_empty() {
            continue;
        }
        if chunks.len() > 1 {
            info!("  generating chunk {}/{}...", i + 1, chunks.len());
        }
        match voice_tts::generate_with_mode(model, phonemes, voice, speed, synthesis_mode) {
            Ok(audio) => {
                total_samples += audio.len();
                let source = SamplesBuffer::new(channels, rate, audio);
                player.append(source);
            }
            Err(e) => {
                player.stop();
                eprintln!("Failed to generate audio for chunk {}: {e}", i + 1);
                std::process::exit(1);
            }
        }
    }

    // Append a short silence tail so Bluetooth A2DP/HFP output buffers finish
    // draining the final syllable before `stream` drops.
    if total_samples > 0 && !interrupted() {
        let tail_samples = (sample_rate as usize) * 150 / 1000;
        total_samples += tail_samples;
        player.append(SamplesBuffer::new(
            channels,
            rate,
            vec![0.0f32; tail_samples],
        ));
    }

    let expected_secs = total_samples as f32 / sample_rate.max(1) as f32;
    let deadline =
        Instant::now() + Duration::from_secs_f32((expected_secs * 1.35 + 5.0).clamp(5.0, 600.0));
    while !player.empty() {
        if interrupted() || Instant::now() > deadline {
            player.stop();
            break;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
}
