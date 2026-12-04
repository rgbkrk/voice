//! Neural Voice Activity Detection (**Silero VAD v5**) and semantic
//! end-of-turn detection (**Pipecat Smart Turn v3.2**) in pure Rust on Candle.
//!
//! Runs natively on Apple Silicon (Metal) and Linux (CPU) with zero Python,
//! MLX, or ONNX Runtime dependencies.

pub mod endpoint;
pub mod mel;
pub(crate) mod onnx_weights;
pub mod silero;
pub mod smart_turn;

pub use endpoint::{EndpointAction, EndpointConfig, TurnEndpointDetector};
pub use silero::{SileroVad, SILERO_FRAME_SAMPLES, SILERO_REPO_ID, SILERO_SAMPLE_RATE};
pub use smart_turn::{
    SmartTurnPrediction, SmartTurnV3, SMART_TURN_MAX_SAMPLES, SMART_TURN_REPO_ID,
    SMART_TURN_SAMPLE_RATE,
};

use candle_core::Device;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum VadError {
    #[error("candle error: {0}")]
    Candle(#[from] candle_core::Error),
    #[error("huggingface hub error: {0}")]
    Hub(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("model error: {0}")]
    Model(String),
}

pub type Result<T> = std::result::Result<T, VadError>;

/// Default compute device for Smart Turn v3 inference (Metal on macOS, CPU elsewhere).
///
/// Silero VAD v5 always runs on CPU because its 300K-param stateful LSTM executes
/// in ~0.2 ms on CPU, faster than a GPU launch round-trip.
pub fn default_turn_device() -> Result<Device> {
    #[cfg(target_os = "macos")]
    {
        Ok(Device::new_metal(0)?)
    }

    #[cfg(not(target_os = "macos"))]
    {
        Ok(Device::Cpu)
    }
}

/// Linear-interpolation resampler to 16 kHz mono for VAD / Smart Turn input.
pub fn resample_to_16khz(samples: &[f32], src_rate: u32) -> Vec<f32> {
    if src_rate == SILERO_SAMPLE_RATE || samples.is_empty() {
        return samples.to_vec();
    }
    let ratio = src_rate as f64 / SILERO_SAMPLE_RATE as f64;
    let out_len = ((samples.len() as f64) / ratio).floor() as usize;
    let mut out = Vec::with_capacity(out_len);
    for i in 0..out_len {
        let pos = i as f64 * ratio;
        let idx = pos as usize;
        let frac = (pos - idx as f64) as f32;
        let s0 = samples[idx];
        let s1 = samples.get(idx + 1).copied().unwrap_or(s0);
        out.push(s0 + (s1 - s0) * frac);
    }
    out
}

/// Phase-continuous streaming resampler to 16 kHz mono.
///
/// Preserves fractional sample phase and boundary samples across arbitrarily
/// sized mic chunks (e.g. 44.1 kHz or 48 kHz callbacks) so chunked VAD input
/// has zero boundary clicks or timing drift.
pub struct StreamingResampler16k {
    src_rate: u32,
    ratio: f64,
    phase: f64,
    carry: Vec<f32>,
}

impl StreamingResampler16k {
    pub fn new(src_rate: u32) -> Self {
        let rate = src_rate.max(1);
        Self {
            src_rate: rate,
            ratio: rate as f64 / SILERO_SAMPLE_RATE as f64,
            phase: 0.0,
            carry: Vec::new(),
        }
    }

    pub fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        if samples.is_empty() {
            return Vec::new();
        }
        if self.src_rate == SILERO_SAMPLE_RATE {
            return samples.to_vec();
        }

        self.carry.extend_from_slice(samples);
        if self.carry.len() < 2 {
            return Vec::new();
        }

        let max_pos = (self.carry.len() - 1) as f64;
        let mut out =
            Vec::with_capacity(((max_pos - self.phase).max(0.0) / self.ratio) as usize + 1);
        let mut pos = self.phase;
        while pos < max_pos {
            let idx = pos as usize;
            let frac = (pos - idx as f64) as f32;
            let s0 = self.carry[idx];
            let s1 = self.carry[idx + 1];
            out.push(s0 + (s1 - s0) * frac);
            pos += self.ratio;
        }

        let consumed = (pos.floor() as usize).min(self.carry.len().saturating_sub(1));
        self.carry.drain(..consumed);
        self.phase = pos - consumed as f64;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_resampler_matches_oneshot_without_drift_at_44k1_and_48k() {
        for &src_rate in &[44_100u32, 48_000, 24_000, 16_000] {
            let total = src_rate as usize; // 1 second
            let input: Vec<f32> = (0..total)
                .map(|i| (2.0 * std::f32::consts::PI * 330.0 * i as f32 / src_rate as f32).sin())
                .collect();

            let oneshot = resample_to_16khz(&input, src_rate);
            let mut resampler = StreamingResampler16k::new(src_rate);
            let mut streamed = Vec::new();
            // Irregular chunk sizes (not multiples of 3 or 2) to stress phase continuity.
            for chunk in input.chunks(513) {
                streamed.extend(resampler.push(chunk));
            }

            let min_len = oneshot.len().min(streamed.len());
            assert!(
                (oneshot.len() as isize - streamed.len() as isize).abs() <= 2,
                "length drift at {src_rate}Hz: oneshot={} streamed={}",
                oneshot.len(),
                streamed.len()
            );
            let max_diff = oneshot[..min_len]
                .iter()
                .zip(&streamed[..min_len])
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "phase discontinuity at {src_rate}Hz: max_diff={max_diff}"
            );
        }
    }
}
