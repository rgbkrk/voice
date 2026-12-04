//! Pure-Candle implementation of Silero VAD v5 (16 kHz, 512-sample / 32 ms frames).
//!
//! Loads `silero-vad-v5.safetensors` (~1.24 MB, MIT license) from
//! `idle-intelligence/silero-vad-v5-safetensors` and executes strictly on CPU
//! (< 0.3 ms per 32 ms frame).

use crate::{Result, VadError};
use candle_core::{DType, Device, IndexOp, Module, Tensor};
use candle_nn::{conv1d, conv1d_no_bias, ops::sigmoid, Conv1d, Conv1dConfig, VarBuilder};
use std::path::Path;

/// HuggingFace repository hosting the MIT-licensed Silero VAD v5 safetensors weights.
pub const SILERO_REPO_ID: &str = "idle-intelligence/silero-vad-v5-safetensors";
pub const SILERO_WEIGHTS_FILE: &str = "silero-vad-v5.safetensors";

/// Required sample rate for Silero VAD v5.
pub const SILERO_SAMPLE_RATE: u32 = 16_000;

/// Exact frame length in samples (32 ms at 16 kHz).
pub const SILERO_FRAME_SAMPLES: usize = 512;

/// Trailing context carried from the previous frame (4 ms at 16 kHz).
const CONTEXT_SAMPLES: usize = 64;

/// Right-side reflection padding applied before the STFT conv.
const STFT_RIGHT_PAD: usize = 64;

/// Hidden size of the Silero VAD v5 LSTM decoder.
const LSTM_HIDDEN: usize = 128;

/// Stateful Silero VAD v5 model running on CPU via Candle.
pub struct SileroVad {
    stft_conv: Conv1d,
    enc0: Conv1d,
    enc1: Conv1d,
    enc2: Conv1d,
    enc3: Conv1d,
    lstm_w_ih_t: Tensor,
    lstm_w_hh_t: Tensor,
    lstm_bias: Tensor,
    out_weight: Tensor,
    out_bias: Tensor,
    context: [f32; CONTEXT_SAMPLES],
    h: Tensor,
    c: Tensor,
}

impl SileroVad {
    /// Download (or load from HuggingFace cache) the default Silero VAD v5 model.
    pub fn load_default() -> Result<Self> {
        let api = hf_hub::api::sync::Api::new().map_err(|e| VadError::Hub(e.to_string()))?;
        let repo = api.model(SILERO_REPO_ID.to_string());
        let path = repo
            .get(SILERO_WEIGHTS_FILE)
            .map_err(|e| VadError::Hub(e.to_string()))?;
        Self::from_safetensors(&path)
    }

    /// Load Silero VAD v5 from a local `.safetensors` file.
    pub fn from_safetensors(path: &Path) -> Result<Self> {
        let device = Device::Cpu;
        // SAFETY: safetensors file is read-only and stays mapped only while tensors are copied/loaded.
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[path], DType::F32, &device)? };

        let stft_conv = conv1d_no_bias(
            1,
            258,
            256,
            Conv1dConfig {
                stride: 128,
                padding: 0,
                ..Default::default()
            },
            vb.pp("stft.conv"),
        )?;

        let enc0 = conv1d(
            129,
            128,
            3,
            Conv1dConfig {
                stride: 1,
                padding: 1,
                ..Default::default()
            },
            vb.pp("encoder.0.conv"),
        )?;
        let enc1 = conv1d(
            128,
            64,
            3,
            Conv1dConfig {
                stride: 2,
                padding: 1,
                ..Default::default()
            },
            vb.pp("encoder.1.conv"),
        )?;
        let enc2 = conv1d(
            64,
            64,
            3,
            Conv1dConfig {
                stride: 2,
                padding: 1,
                ..Default::default()
            },
            vb.pp("encoder.2.conv"),
        )?;
        let enc3 = conv1d(
            64,
            128,
            3,
            Conv1dConfig {
                stride: 1,
                padding: 1,
                ..Default::default()
            },
            vb.pp("encoder.3.conv"),
        )?;

        let lstm_vb = vb.pp("decoder.lstm");
        let w_ih = lstm_vb.get((4 * LSTM_HIDDEN, LSTM_HIDDEN), "weight_ih_l0")?;
        let w_hh = lstm_vb.get((4 * LSTM_HIDDEN, LSTM_HIDDEN), "weight_hh_l0")?;
        let b_ih = lstm_vb.get(4 * LSTM_HIDDEN, "bias_ih_l0")?;
        let b_hh = lstm_vb.get(4 * LSTM_HIDDEN, "bias_hh_l0")?;
        let lstm_bias = (b_ih + b_hh)?.unsqueeze(0)?;

        let out_vb = vb.pp("decoder.output");
        let out_weight = out_vb.get((1, LSTM_HIDDEN, 1), "weight")?.squeeze(2)?; // [1, 128]
        let out_bias = out_vb.get(1, "bias")?;

        let h = Tensor::zeros((1, LSTM_HIDDEN), DType::F32, &device)?;
        let c = Tensor::zeros((1, LSTM_HIDDEN), DType::F32, &device)?;

        Ok(Self {
            stft_conv,
            enc0,
            enc1,
            enc2,
            enc3,
            lstm_w_ih_t: w_ih.t()?.contiguous()?,
            lstm_w_hh_t: w_hh.t()?.contiguous()?,
            lstm_bias,
            out_weight: out_weight.t()?.contiguous()?, // [128, 1]
            out_bias,
            context: [0.0; CONTEXT_SAMPLES],
            h,
            c,
        })
    }

    /// Reset LSTM recurrent state and audio context buffer between utterances.
    pub fn reset(&mut self) -> Result<()> {
        self.context = [0.0; CONTEXT_SAMPLES];
        self.h = Tensor::zeros((1, LSTM_HIDDEN), DType::F32, &Device::Cpu)?;
        self.c = Tensor::zeros((1, LSTM_HIDDEN), DType::F32, &Device::Cpu)?;
        Ok(())
    }

    /// Compute speech probability in `[0.0, 1.0]` for one 512-sample (32 ms)
    /// 16 kHz mono PCM frame, advancing internal recurrent state.
    pub fn process_frame(&mut self, frame: &[f32]) -> Result<f32> {
        if frame.len() != SILERO_FRAME_SAMPLES {
            return Err(VadError::Model(format!(
                "expected {SILERO_FRAME_SAMPLES} samples per Silero frame, got {}",
                frame.len()
            )));
        }

        // Build [1, 1, 640]: 64 context + 512 frame + 64 right reflection pad.
        let mut padded =
            Vec::with_capacity(CONTEXT_SAMPLES + SILERO_FRAME_SAMPLES + STFT_RIGHT_PAD);
        padded.extend_from_slice(&self.context);
        padded.extend_from_slice(frame);
        let base_len = padded.len(); // 576
        for k in 1..=STFT_RIGHT_PAD {
            padded.push(padded[base_len - 1 - k]);
        }

        // Save trailing 64 samples as context for the next call.
        self.context
            .copy_from_slice(&frame[SILERO_FRAME_SAMPLES - CONTEXT_SAMPLES..]);

        let x = Tensor::from_vec(padded, (1, 1, base_len + STFT_RIGHT_PAD), &Device::Cpu)?;

        // STFT conv -> [1, 258, 4], split into real [1, 129, 4] and imag [1, 129, 4].
        let stft = self.stft_conv.forward(&x)?;
        let real = stft.narrow(1, 0, 129)?;
        let imag = stft.narrow(1, 129, 129)?;
        let mag = (real.sqr()? + imag.sqr()?)?.sqrt()?;

        // 4-layer strided Conv1d encoder -> [1, 128, 1] -> [1, 128].
        let x = self.enc0.forward(&mag)?.relu()?;
        let x = self.enc1.forward(&x)?.relu()?;
        let x = self.enc2.forward(&x)?.relu()?;
        let x = self.enc3.forward(&x)?.relu()?.squeeze(2)?;

        // Single-step LSTM cell (PyTorch gate order: i, f, g, o).
        let gates = (x.matmul(&self.lstm_w_ih_t)? + self.h.matmul(&self.lstm_w_hh_t)?)?
            .broadcast_add(&self.lstm_bias)?;
        let i_gate = sigmoid(&gates.narrow(1, 0, LSTM_HIDDEN)?)?;
        let f_gate = sigmoid(&gates.narrow(1, LSTM_HIDDEN, LSTM_HIDDEN)?)?;
        let g_gate = gates.narrow(1, 2 * LSTM_HIDDEN, LSTM_HIDDEN)?.tanh()?;
        let o_gate = sigmoid(&gates.narrow(1, 3 * LSTM_HIDDEN, LSTM_HIDDEN)?)?;

        let c_next = ((f_gate * &self.c)? + (i_gate * g_gate)?)?;
        let h_next = (o_gate * c_next.tanh()?)?;

        let logit = h_next
            .relu()?
            .matmul(&self.out_weight)?
            .broadcast_add(&self.out_bias)?;
        let prob = sigmoid(&logit)?.i((0, 0))?.to_scalar::<f32>()?;

        self.h = h_next;
        self.c = c_next;

        Ok(prob)
    }

    /// Score every 512-sample frame of a 16 kHz mono buffer after resetting state.
    pub fn frame_probabilities(&mut self, samples_16khz: &[f32]) -> Result<Vec<f32>> {
        self.reset()?;
        let mut probs = Vec::with_capacity(samples_16khz.len() / SILERO_FRAME_SAMPLES + 1);
        for chunk in samples_16khz.chunks(SILERO_FRAME_SAMPLES) {
            if chunk.len() == SILERO_FRAME_SAMPLES {
                probs.push(self.process_frame(chunk)?);
            } else if !chunk.is_empty() {
                let mut padded = [0.0f32; SILERO_FRAME_SAMPLES];
                padded[..chunk.len()].copy_from_slice(chunk);
                probs.push(self.process_frame(&padded)?);
            }
        }
        Ok(probs)
    }

    /// Trim leading and trailing non-speech using Silero VAD probabilities,
    /// preserving `pad_ms` (typically 200 ms) of audio on both sides so soft
    /// initial/final consonants are never clipped.
    ///
    /// Returns the trimmed slice bounds `(start_sample, end_sample)` in the
    /// original `sample_rate`, or `None` if no speech frames exceeded `threshold`.
    pub fn speech_bounds(
        &mut self,
        samples: &[f32],
        sample_rate: u32,
        threshold: f32,
        pad_ms: u64,
    ) -> Result<Option<(usize, usize)>> {
        if samples.is_empty() {
            return Ok(None);
        }
        let samples_16k = crate::resample_to_16khz(samples, sample_rate);
        let probs = self.frame_probabilities(&samples_16k)?;
        let first = probs.iter().position(|&p| p >= threshold);
        let last = probs.iter().rposition(|&p| p >= threshold);

        let (Some(first_frame), Some(last_frame)) = (first, last) else {
            return Ok(None);
        };

        let start_16k = first_frame * SILERO_FRAME_SAMPLES;
        let end_16k = ((last_frame + 1) * SILERO_FRAME_SAMPLES).min(samples_16k.len());

        let scale = sample_rate as f64 / SILERO_SAMPLE_RATE as f64;
        let pad_samples = (sample_rate as u64 * pad_ms / 1_000) as usize;

        let start = ((start_16k as f64 * scale).floor() as usize).saturating_sub(pad_samples);
        let end = (((end_16k as f64 * scale).ceil() as usize) + pad_samples).min(samples.len());
        Ok(Some((start, end)))
    }
}
