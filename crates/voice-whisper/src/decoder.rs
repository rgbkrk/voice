//! Greedy decode loop for Whisper with KV-caching, pause-aware chunking,
//! and compression-ratio / logprob temperature fallback.

use candle_core::{Device, IndexOp, Tensor};
use candle_nn::ops::softmax;
use candle_transformers::models::whisper::{self as m, Config};
use flate2::write::ZlibEncoder;
use flate2::Compression;
use rand::SeedableRng;
use std::io::Write;
use tokenizers::Tokenizer;

const SAMPLE_RATE: usize = m::SAMPLE_RATE; // 16_000 Hz
/// Target split window when audio exceeds a single 30s Whisper window.
const CHUNK_TARGET_SAMPLES: usize = 25 * SAMPLE_RATE;
/// Earliest point inside a long window where we will look for a speech pause.
const CHUNK_MIN_SAMPLES: usize = 15 * SAMPLE_RATE;
/// Maximum single chunk before forcing a pause-aware split (leaves headroom inside 30s).
const CHUNK_MAX_SAMPLES: usize = 28 * SAMPLE_RATE;
/// Window size (200 ms) used to locate low-energy pause valleys when splitting long audio.
const PAUSE_WINDOW_SAMPLES: usize = SAMPLE_RATE / 5;

/// Result of decoding a single audio segment.
#[derive(Debug, Clone)]
pub struct DecodingResult {
    /// Decoded token IDs (including special tokens).
    pub tokens: Vec<u32>,
    /// Decoded text with special tokens stripped.
    pub text: String,
    /// Average log-probability of decoded tokens.
    pub avg_logprob: f64,
    /// Probability that the segment contains no speech.
    pub no_speech_prob: f64,
    /// Temperature used for this decode.
    pub temperature: f64,
}

/// Whisper decoder wrapping the model, tokenizer, and mel filters.
///
/// Handles greedy autoregressive decoding with KV-caching and temperature fallback.
pub struct WhisperDecoder {
    model: m::model::Whisper,
    config: Config,
    device: Device,
    mel_filters: Vec<f32>,
    mel_backend: MelBackend,
    tokenizer: Tokenizer,
    suppress_tokens: Tensor,
    sot_token: u32,
    eot_token: u32,
    transcribe_token: u32,
    no_speech_token: u32,
    no_timestamps_token: u32,
    language_token: Option<u32>,
}

enum MelBackend {
    Cpu,
    Gpu(crate::mel::GpuMelSpec),
}

impl WhisperDecoder {
    /// Create a new decoder.
    ///
    /// `language_token` should be `None` for `.en` models and `Some(token_id)`
    /// for multilingual models (e.g. the `<|en|>` token).
    pub fn new(
        model: m::model::Whisper,
        config: Config,
        tokenizer: Tokenizer,
        mel_filters: Vec<f32>,
        device: Device,
        language_token: Option<u32>,
    ) -> candle_core::Result<Self> {
        let no_timestamps_token = token_id(&tokenizer, m::NO_TIMESTAMPS_TOKEN)?;
        let sot_token = token_id(&tokenizer, m::SOT_TOKEN)?;
        let transcribe_token = token_id(&tokenizer, m::TRANSCRIBE_TOKEN)?;
        let eot_token = token_id(&tokenizer, m::EOT_TOKEN)?;
        let no_speech_token = m::NO_SPEECH_TOKENS
            .iter()
            .find_map(|token| token_id(&tokenizer, token).ok())
            .ok_or_else(|| {
                candle_core::Error::Msg("unable to find any no-speech token".to_string())
            })?;

        let suppress_tokens: Vec<f32> = (0..config.vocab_size as u32)
            .map(|i| {
                if config.suppress_tokens.contains(&i) {
                    f32::NEG_INFINITY
                } else {
                    0f32
                }
            })
            .collect();
        let suppress_tokens = Tensor::new(suppress_tokens.as_slice(), &device)?;

        let mel_backend = match &device {
            Device::Cpu => MelBackend::Cpu,
            _ => MelBackend::Gpu(crate::mel::GpuMelSpec::new(&config, &mel_filters, &device)?),
        };

        Ok(Self {
            model,
            config,
            device,
            mel_filters,
            mel_backend,
            tokenizer,
            suppress_tokens,
            sot_token,
            eot_token,
            transcribe_token,
            no_speech_token,
            no_timestamps_token,
            language_token,
        })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn mel_filters(&self) -> &[f32] {
        &self.mel_filters
    }

    /// Maximum mel spectrogram frames accepted by the audio encoder.
    ///
    /// Whisper's conv2 layer has stride 2, so `max_source_positions` (1500)
    /// corresponds to `2 * max_source_positions` (3000) mel frames = 30.0 s.
    fn max_mel_frames(&self) -> usize {
        (self.config.max_source_positions * 2).min(m::N_FRAMES)
    }

    /// Transcribe PCM audio samples (mono, 16kHz f32).
    ///
    /// Audio up to 28s is decoded in one 30s-padded Whisper window (`N_FRAMES = 3000`).
    /// Longer audio is split at low-energy pause valleys before computing fixed-size
    /// mel windows so nothing is silently truncated at 15s and no phantom trailing
    /// silence window is decoded.
    pub fn transcribe(&mut self, samples: &[f32]) -> candle_core::Result<DecodingResult> {
        if samples.is_empty() {
            return Ok(DecodingResult {
                tokens: Vec::new(),
                text: String::new(),
                avg_logprob: f64::NEG_INFINITY,
                no_speech_prob: 1.0,
                temperature: 0.0,
            });
        }

        let max_mel_frames = self.max_mel_frames();
        let chunks = split_audio_chunks(samples);

        let mut all_tokens = vec![];
        let mut all_text = String::new();
        let mut total_logprob = 0f64;
        let mut total_decode_tokens = 0usize;
        let mut last_no_speech_prob = 0f64;
        let mut last_temperature = 0.0;

        for chunk in chunks {
            if chunk.is_empty() {
                continue;
            }

            let mel_chunk = match &self.mel_backend {
                MelBackend::Cpu => crate::mel::pcm_to_mel_chunk(
                    &self.config,
                    chunk,
                    &self.mel_filters,
                    max_mel_frames,
                    &self.device,
                )?,
                MelBackend::Gpu(gpu_mel) => gpu_mel.compute_fixed(chunk, max_mel_frames)?,
            };

            let dr = self.decode_with_fallback(&mel_chunk)?;
            last_no_speech_prob = dr.no_speech_prob;
            last_temperature = dr.temperature;

            // Skip chunks classified as silence with low confidence
            let is_silent =
                dr.no_speech_prob > m::NO_SPEECH_THRESHOLD && dr.avg_logprob < m::LOGPROB_THRESHOLD;
            let trimmed = dr.text.trim();
            if !is_silent && !trimmed.is_empty() {
                if !all_text.is_empty() {
                    all_text.push(' ');
                }
                all_text.push_str(trimmed);
                all_tokens.extend_from_slice(&dr.tokens);
                total_logprob += dr.avg_logprob * dr.tokens.len() as f64;
                total_decode_tokens += dr.tokens.len();
            }
        }

        let avg_logprob = if total_decode_tokens > 0 {
            total_logprob / total_decode_tokens as f64
        } else {
            f64::NEG_INFINITY
        };

        Ok(DecodingResult {
            tokens: all_tokens,
            text: all_text,
            avg_logprob,
            no_speech_prob: last_no_speech_prob,
            temperature: last_temperature,
        })
    }

    /// Transcribe and return just the text + tokens.
    pub fn transcribe_text(&mut self, samples: &[f32]) -> candle_core::Result<(String, Vec<u32>)> {
        let result = self.transcribe(samples)?;
        Ok((result.text, result.tokens))
    }

    /// Decode a mel spectrogram segment at the given temperature.
    ///
    /// Temperature 0.0 = greedy (argmax), >0 = softmax sampling with a
    /// per-decode RNG stream.
    fn decode(
        &mut self,
        mel: &Tensor,
        temperature: f64,
        seed: u64,
    ) -> candle_core::Result<DecodingResult> {
        let audio_features = self.model.encoder.forward(mel, true)?;

        let sample_len = self.config.max_target_positions / 2;
        let mut sum_logprob = 0f64;
        let mut no_speech_prob = f64::NAN;
        let mut tokens = vec![self.sot_token];

        if let Some(language_token) = self.language_token {
            tokens.push(language_token);
        }
        tokens.push(self.transcribe_token);
        tokens.push(self.no_timestamps_token);

        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);

        for i in 0..sample_len {
            let tokens_t = Tensor::new(tokens.as_slice(), mel.device())?;
            let tokens_t = tokens_t.unsqueeze(0)?;
            let ys = self
                .model
                .decoder
                .forward(&tokens_t, &audio_features, i == 0)?;

            if i == 0 {
                let logits = self.model.decoder.final_linear(&ys.i(..1)?)?.i(0)?.i(0)?;
                no_speech_prob = softmax(&logits, 0)?
                    .i(self.no_speech_token as usize)?
                    .to_scalar::<f32>()? as f64;
            }

            let (_, seq_len, _) = ys.dims3()?;
            let logits = self
                .model
                .decoder
                .final_linear(&ys.i((..1, seq_len - 1..))?)?
                .i(0)?
                .i(0)?;

            let logits = logits.broadcast_add(&self.suppress_tokens)?;

            let next_token = if temperature > 0.0 {
                sample_token(&logits, temperature, &mut rng)?
            } else {
                logits.argmax(0)?.to_scalar::<u32>()?
            };

            tokens.push(next_token);

            let prob = softmax(&logits, candle_core::D::Minus1)?
                .i(next_token as usize)?
                .to_scalar::<f32>()? as f64;

            if next_token == self.eot_token || tokens.len() > self.config.max_target_positions {
                break;
            }

            sum_logprob += prob.ln();
        }

        let text = self
            .tokenizer
            .decode(&tokens, true)
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        let avg_logprob = sum_logprob / tokens.len() as f64;

        Ok(DecodingResult {
            tokens,
            text,
            avg_logprob,
            no_speech_prob,
            temperature,
        })
    }

    /// Decode with temperature fallback for low-confidence or repetitive output.
    ///
    /// Matches OpenAI Whisper's fallback criteria: retries at increasing
    /// temperatures when `avg_logprob < LOGPROB_THRESHOLD` (-1.0) or
    /// `compression_ratio > COMPRESSION_RATIO_THRESHOLD` (2.4).
    fn decode_with_fallback(&mut self, mel: &Tensor) -> candle_core::Result<DecodingResult> {
        for (i, &t) in m::TEMPERATURES.iter().enumerate() {
            let dr = self.decode(mel, t, 299_792_458 + i as u64);
            if i == m::TEMPERATURES.len() - 1 {
                return dr;
            }
            match dr {
                Ok(dr) => {
                    let ratio = compression_ratio(&dr.text);
                    let needs_fallback = dr.avg_logprob < m::LOGPROB_THRESHOLD
                        || ratio > m::COMPRESSION_RATIO_THRESHOLD;
                    if !needs_fallback || dr.no_speech_prob > m::NO_SPEECH_THRESHOLD {
                        return Ok(dr);
                    }
                }
                Err(_) => continue,
            }
        }
        unreachable!()
    }
}

/// Split 16kHz PCM audio into chunks that each fit cleanly inside one 30s
/// Whisper window, preferring low-energy pause valleys between 15s and 28s.
fn split_audio_chunks(samples: &[f32]) -> Vec<&[f32]> {
    if samples.len() <= CHUNK_MAX_SAMPLES {
        return vec![samples];
    }

    let mut chunks = Vec::new();
    let mut start = 0;

    while start < samples.len() {
        let remaining = samples.len() - start;
        if remaining <= CHUNK_MAX_SAMPLES {
            chunks.push(&samples[start..]);
            break;
        }

        let search_lo = start + CHUNK_MIN_SAMPLES;
        let search_hi = (start + CHUNK_MAX_SAMPLES).min(samples.len());
        let split_at = find_quietest_split(samples, search_lo, search_hi)
            .unwrap_or(start + CHUNK_TARGET_SAMPLES);

        chunks.push(&samples[start..split_at]);
        start = split_at;
    }

    chunks
}

/// Find the midpoint of the lowest-RMS 200ms window in `samples[lo..hi]`.
fn find_quietest_split(samples: &[f32], lo: usize, hi: usize) -> Option<usize> {
    if hi <= lo + PAUSE_WINDOW_SAMPLES {
        return None;
    }

    let step = PAUSE_WINDOW_SAMPLES / 2;
    let mut best_pos = lo + PAUSE_WINDOW_SAMPLES / 2;
    let mut best_energy = f64::INFINITY;

    let mut pos = lo;
    while pos + PAUSE_WINDOW_SAMPLES <= hi {
        let energy: f64 = samples[pos..pos + PAUSE_WINDOW_SAMPLES]
            .iter()
            .map(|&s| (s as f64) * (s as f64))
            .sum();
        if energy < best_energy {
            best_energy = energy;
            best_pos = pos + PAUSE_WINDOW_SAMPLES / 2;
        }
        pos += step;
    }

    Some(best_pos)
}

/// Zlib compression ratio (`raw_len / compressed_len`) used to detect
/// autoregressive repetition loops in Whisper output.
pub(crate) fn compression_ratio(text: &str) -> f64 {
    let bytes = text.as_bytes();
    if bytes.is_empty() {
        return 0.0;
    }
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::default());
    if encoder.write_all(bytes).is_err() {
        return 0.0;
    }
    match encoder.finish() {
        Ok(compressed) if !compressed.is_empty() => bytes.len() as f64 / compressed.len() as f64,
        _ => 0.0,
    }
}

fn token_id(tokenizer: &Tokenizer, token: &str) -> candle_core::Result<u32> {
    match tokenizer.token_to_id(token) {
        None => candle_core::bail!("no token-id for {token}"),
        Some(id) => Ok(id),
    }
}

fn sample_token(
    logits: &Tensor,
    temperature: f64,
    rng: &mut rand::rngs::StdRng,
) -> candle_core::Result<u32> {
    use rand::distr::weighted::WeightedIndex;
    use rand::distr::Distribution;

    let prs = softmax(&(logits / temperature)?, 0)?;
    let logits_v: Vec<f32> = prs.to_vec1()?;
    let distr = WeightedIndex::new(&logits_v)
        .map_err(|e| candle_core::Error::Msg(format!("WeightedIndex error: {e}")))?;
    Ok(distr.sample(rng) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_and_27s_clips_stay_single_chunk() {
        let short = vec![0.1f32; 5 * SAMPLE_RATE];
        assert_eq!(split_audio_chunks(&short).len(), 1);

        let twenty_seven = vec![0.1f32; 27 * SAMPLE_RATE + 5_000];
        let chunks = split_audio_chunks(&twenty_seven);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].len(), twenty_seven.len());
    }

    #[test]
    fn long_audio_splits_on_quiet_pause_valley() {
        // 45 seconds of speech-like energy with a 1s silence valley at 20..21s.
        let mut samples = vec![0.2f32; 45 * SAMPLE_RATE];
        for s in &mut samples[20 * SAMPLE_RATE..21 * SAMPLE_RATE] {
            *s = 0.0;
        }

        let chunks = split_audio_chunks(&samples);
        assert_eq!(chunks.len(), 2);
        let split_secs = chunks[0].len() as f32 / SAMPLE_RATE as f32;
        assert!(
            (20.0..=21.0).contains(&split_secs),
            "expected split inside 20..21s pause valley, got {split_secs:.2}s"
        );
        assert_eq!(chunks[0].len() + chunks[1].len(), samples.len());
    }

    #[test]
    fn compression_ratio_catches_repetition_loops() {
        let normal = "This is a longer test recording to see what happens when someone talks for more than fifteen seconds in a single turn.";
        let looped = "and then ask a follow up question ".repeat(15);

        assert!(
            compression_ratio(normal) < m::COMPRESSION_RATIO_THRESHOLD,
            "normal speech ratio should stay below threshold: {}",
            compression_ratio(normal)
        );
        assert!(
            compression_ratio(&looped) > m::COMPRESSION_RATIO_THRESHOLD,
            "looped text ratio should exceed threshold: {}",
            compression_ratio(&looped)
        );
    }
}
