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
