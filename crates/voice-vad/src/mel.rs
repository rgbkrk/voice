//! Whisper-style 80-bin Slaney log-mel feature extractor for Pipecat Smart Turn v3.
//!
//! Matches `transformers.WhisperFeatureExtractor(chunk_length=8, do_normalize=True)`
//! and Pipecat's `_whisper_features.compute_whisper_log_mel_features`:
//! - Truncates to the last 8 seconds (128,000 samples @ 16 kHz) or left-pads with zeros.
//! - Applies zero-mean unit-variance waveform normalization in f32 (`eps = 1e-7`).
//! - Reflect-pads `(200, 200)` and computes 400-point periodic Hann STFT at hop 160.
//! - Projects power spectrum through an 80-band Slaney mel filterbank, drops the
//!   trailing frame (801 → 800), applies `log10`, clamps to `max - 8.0`, and scales
//!   `(log_spec + 4.0) / 4.0` to produce `[1, 80, 800]`.

use crate::Result;
use candle_core::{Device, Tensor};
use std::f64::consts::PI;

pub const SMART_TURN_SAMPLE_RATE: u32 = 16_000;
pub const SMART_TURN_MAX_SAMPLES: usize = 8 * SMART_TURN_SAMPLE_RATE as usize; // 128,000
pub const SMART_TURN_N_MELS: usize = 80;
pub const SMART_TURN_N_FRAMES: usize = 800;

const N_FFT: usize = 400;
const HOP_LENGTH: usize = 160;
const N_FREQ: usize = N_FFT / 2 + 1; // 201
const MEL_FLOOR: f32 = 1e-10;
const NORM_VARIANCE_EPS: f32 = 1e-7;

/// Precomputed DFT & Slaney mel filterbank matrices on the inference device.
pub struct SmartTurnMelExtractor {
    hann_window: Tensor, // [N_FFT]
    dft_real: Tensor,    // [N_FFT, N_FREQ]
    dft_imag: Tensor,    // [N_FFT, N_FREQ]
    mel_filters: Tensor, // [N_FREQ, SMART_TURN_N_MELS]
    device: Device,
}

impl SmartTurnMelExtractor {
    pub fn new(device: &Device) -> Result<Self> {
        // Periodic Hann window matching `torch.hann_window(400)` / `np.hanning(401)[:-1]`.
        let hann: Vec<f32> = (0..N_FFT)
            .map(|n| (0.5 * (1.0 - (2.0 * PI * n as f64 / N_FFT as f64).cos())) as f32)
            .collect();
        let hann_window = Tensor::from_vec(hann, N_FFT, device)?;

        // DFT basis matrices: [N_FFT, N_FREQ].
        let mut dft_r = vec![0.0f32; N_FFT * N_FREQ];
        let mut dft_i = vec![0.0f32; N_FFT * N_FREQ];
        for n in 0..N_FFT {
            for k in 0..N_FREQ {
                let angle = -2.0 * PI * (k as f64) * (n as f64) / (N_FFT as f64);
                dft_r[n * N_FREQ + k] = angle.cos() as f32;
                dft_i[n * N_FREQ + k] = angle.sin() as f32;
            }
        }
        let dft_real = Tensor::from_vec(dft_r, (N_FFT, N_FREQ), device)?;
        let dft_imag = Tensor::from_vec(dft_i, (N_FFT, N_FREQ), device)?;

        let mel_fb = build_slaney_mel_filterbank(
            N_FREQ,
            SMART_TURN_N_MELS,
            0.0,
            SMART_TURN_SAMPLE_RATE as f64 / 2.0,
            SMART_TURN_SAMPLE_RATE,
        );
        let mel_filters = Tensor::from_vec(mel_fb, (N_FREQ, SMART_TURN_N_MELS), device)?;

        Ok(Self {
            hann_window,
            dft_real,
            dft_imag,
            mel_filters,
            device: device.clone(),
        })
    }

    /// Compute `[1, 80, 800]` log-mel features for the trailing ≤8s of 16 kHz mono audio.
    pub fn compute(&self, samples_16khz: &[f32]) -> Result<Tensor> {
        // 1. Truncate to last 8s or left-pad with zeros (matching Pipecat `truncate_audio_to_last_n_seconds`).
        let mut x = vec![0.0f32; SMART_TURN_MAX_SAMPLES];
        if samples_16khz.len() >= SMART_TURN_MAX_SAMPLES {
            x.copy_from_slice(&samples_16khz[samples_16khz.len() - SMART_TURN_MAX_SAMPLES..]);
        } else {
            let pad = SMART_TURN_MAX_SAMPLES - samples_16khz.len();
            x[pad..].copy_from_slice(samples_16khz);
        }

        // 2. Zero-mean unit-variance waveform normalization in f32 (`do_normalize=True`).
        let n = x.len() as f64;
        let mean = (x.iter().map(|&v| f64::from(v)).sum::<f64>() / n) as f32;
        let var = (x
            .iter()
            .map(|&v| {
                let d = f64::from(v - mean);
                d * d
            })
            .sum::<f64>()
            / n) as f32;
        let inv_std = 1.0 / (var + NORM_VARIANCE_EPS).sqrt();
        for v in &mut x {
            *v = (*v - mean) * inv_std;
        }

        // 3. Center reflect-pad by N_FFT/2 = 200 on both sides, then extract 800 frames.
        // Note: Pipecat computes 801 frames and drops the trailing frame (`log_spec[:, :-1]`),
        // so computing frames 0..800 directly yields the exact same 800 frames.
        let pad = N_FFT / 2;
        let padded_len = SMART_TURN_MAX_SAMPLES + 2 * pad;
        let mut padded = Vec::with_capacity(padded_len);
        // Left reflect pad: x[pad], x[pad-1], ..., x[1]
        for k in (1..=pad).rev() {
            padded.push(x[k]);
        }
        padded.extend_from_slice(&x);
        // Right reflect pad: x[len-2], x[len-3], ..., x[len-1-pad]
        let last = x.len() - 1;
        for k in 1..=pad {
            padded.push(x[last - k]);
        }

        let mut frames_data = vec![0.0f32; SMART_TURN_N_FRAMES * N_FFT];
        for i in 0..SMART_TURN_N_FRAMES {
            let offset = i * HOP_LENGTH;
            frames_data[i * N_FFT..(i + 1) * N_FFT]
                .copy_from_slice(&padded[offset..offset + N_FFT]);
        }

        // 4. Batched STFT power spectrum + Slaney mel projection on device.
        let frames = Tensor::from_vec(frames_data, (SMART_TURN_N_FRAMES, N_FFT), &self.device)?;
        let windowed = frames.broadcast_mul(&self.hann_window)?;
        let re = windowed.matmul(&self.dft_real)?;
        let im = windowed.matmul(&self.dft_imag)?;
        let power = (re.sqr()? + im.sqr()?)?; // [800, 201]

        let mel = power.matmul(&self.mel_filters)?; // [800, 80]
        let mel = mel.clamp(MEL_FLOOR, f32::MAX)?;
        let log_spec = (mel.log()? / std::f64::consts::LN_10)?; // log10

        let max_val = log_spec
            .max(candle_core::D::Minus1)?
            .max(0)?
            .to_scalar::<f32>()?;
        let log_spec = log_spec.clamp(max_val - 8.0, f32::MAX)?;
        let log_spec = ((log_spec + 4.0)? / 4.0)?;

        // Return [1, 80, 800]
        Ok(log_spec.t()?.contiguous()?.unsqueeze(0)?)
    }
}

fn hertz_to_mel_slaney(freq: f64) -> f64 {
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    let logstep = 27.0 / 6.4_f64.ln();
    if freq >= MIN_LOG_HZ {
        MIN_LOG_MEL + (freq / MIN_LOG_HZ).ln() * logstep
    } else {
        3.0 * freq / 200.0
    }
}

fn mel_to_hertz_slaney(mel: f64) -> f64 {
    const MIN_LOG_HZ: f64 = 1000.0;
    const MIN_LOG_MEL: f64 = 15.0;
    let logstep = 6.4_f64.ln() / 27.0;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HZ * (logstep * (mel - MIN_LOG_MEL)).exp()
    } else {
        200.0 * mel / 3.0
    }
}

/// Build Slaney area-normalized mel filterbank flattened as `[num_freq_bins, num_mels]`.
fn build_slaney_mel_filterbank(
    num_freq_bins: usize,
    num_mels: usize,
    min_freq: f64,
    max_freq: f64,
    sample_rate: u32,
) -> Vec<f32> {
    let mel_min = hertz_to_mel_slaney(min_freq);
    let mel_max = hertz_to_mel_slaney(max_freq);

    let filter_freqs: Vec<f64> = (0..num_mels + 2)
        .map(|i| {
            let m = mel_min + (mel_max - mel_min) * (i as f64) / ((num_mels + 1) as f64);
            mel_to_hertz_slaney(m)
        })
        .collect();

    let nyquist = (sample_rate / 2) as f64;
    let fft_freqs: Vec<f64> = (0..num_freq_bins)
        .map(|i| nyquist * (i as f64) / ((num_freq_bins - 1) as f64))
        .collect();

    let mut out = vec![0.0f32; num_freq_bins * num_mels];
    for (f_idx, &fft_f) in fft_freqs.iter().enumerate() {
        for m in 0..num_mels {
            let f_left = filter_freqs[m];
            let f_center = filter_freqs[m + 1];
            let f_right = filter_freqs[m + 2];

            let down = (fft_f - f_left) / (f_center - f_left);
            let up = (f_right - fft_f) / (f_right - f_center);
            let w = down.min(up).max(0.0);
            let enorm = 2.0 / (f_right - f_left);
            out[f_idx * num_mels + m] = (w * enorm) as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slaney_mel_roundtrip_and_shape() {
        for &hz in &[0.0, 200.0, 1000.0, 4000.0, 8000.0] {
            let rt = mel_to_hertz_slaney(hertz_to_mel_slaney(hz));
            assert!((rt - hz).abs() < 1e-6, "roundtrip failed for {hz}: {rt}");
        }

        let extractor = SmartTurnMelExtractor::new(&Device::Cpu).unwrap();
        let sine: Vec<f32> = (0..16_000)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin() * 0.2)
            .collect();
        let mel = extractor.compute(&sine).unwrap();
        assert_eq!(mel.dims(), &[1, SMART_TURN_N_MELS, SMART_TURN_N_FRAMES]);
    }
}
