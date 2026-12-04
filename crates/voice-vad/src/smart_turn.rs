//! Pure-Candle implementation of Pipecat Smart Turn v3.2 (`pipecat-ai/smart-turn-v3`).
//!
//! Architecture:
//! - Whisper Tiny audio encoder (4 layers, `d_model = 384`, 6 attention heads,
//!   `max_source_positions = 400` = 8 seconds of 80-mel frames)
//! - Learned attention pooling (`384 -> 256 -> Tanh -> 1 -> Softmax`)
//! - 3-layer MLP classifier (`384 -> 256 + LayerNorm + GELU -> 64 + GELU -> 1 -> Sigmoid`)
//!
//! Loads the official `smart-turn-v3.2-gpu.onnx` (32 MB F32, BSD-2-Clause) directly
//! from HuggingFace using our zero-dependency protobuf extractor and runs natively
//! on Metal (macOS) or CPU (Linux).

use crate::mel::{SmartTurnMelExtractor, SMART_TURN_N_FRAMES, SMART_TURN_N_MELS};
pub use crate::mel::{SMART_TURN_MAX_SAMPLES, SMART_TURN_SAMPLE_RATE};
use crate::onnx_weights::OnnxGraphWeights;
use crate::{Result, VadError};
use candle_core::{Device, IndexOp, Module, Tensor, D};
use candle_nn::{
    ops::{sigmoid, softmax},
    Conv1d, Conv1dConfig, LayerNorm, Linear,
};
use std::path::Path;

/// Official Pipecat Smart Turn v3 HuggingFace repository (BSD-2-Clause).
pub const SMART_TURN_REPO_ID: &str = "pipecat-ai/smart-turn-v3";
pub const SMART_TURN_WEIGHTS_FILE: &str = "smart-turn-v3.2-gpu.onnx";

const NUM_LAYERS: usize = 4;
const D_MODEL: usize = 384;
const NUM_HEADS: usize = 6;
const HEAD_DIM: usize = D_MODEL / NUM_HEADS; // 64
const LAYER_NORM_EPS: f64 = 1e-5;

/// Output of a Smart Turn v3 endpoint evaluation.
#[derive(Debug, Clone, Copy)]
pub struct SmartTurnPrediction {
    /// Probability in `[0.0, 1.0]` that the speaker has finished their turn.
    pub probability: f32,
    /// `true` when `probability >= 0.5`.
    pub is_complete: bool,
}

/// Linear layer storing weight in transposed `[in_features, out_features]` layout
/// matching ONNX `MatMul(x, W) + b` initializers.
struct MatMulLinear {
    weight_t: Tensor,
    bias: Option<Tensor>,
}

impl MatMulLinear {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let y = x.broadcast_matmul(&self.weight_t)?;
        match &self.bias {
            Some(b) => y.broadcast_add(b),
            None => Ok(y),
        }
    }
}

struct EncoderLayer {
    self_attn_ln: LayerNorm,
    q_proj: MatMulLinear,
    k_proj: MatMulLinear,
    v_proj: MatMulLinear,
    out_proj: MatMulLinear,
    final_ln: LayerNorm,
    fc1: MatMulLinear,
    fc2: MatMulLinear,
}

impl EncoderLayer {
    fn forward(&self, x: &Tensor) -> candle_core::Result<Tensor> {
        let residual = x;
        let h = self.self_attn_ln.forward(x)?;

        let (b, seq_len, _) = h.dims3()?;
        let q = self
            .q_proj
            .forward(&h)?
            .reshape((b, seq_len, NUM_HEADS, HEAD_DIM))?
            .transpose(1, 2)?
            .contiguous()?;
        let k = self
            .k_proj
            .forward(&h)?
            .reshape((b, seq_len, NUM_HEADS, HEAD_DIM))?
            .transpose(1, 2)?
            .contiguous()?;
        let v = self
            .v_proj
            .forward(&h)?
            .reshape((b, seq_len, NUM_HEADS, HEAD_DIM))?
            .transpose(1, 2)?
            .contiguous()?;

        let scale = 1.0 / (HEAD_DIM as f64).sqrt();
        let scores = (q.matmul(&k.transpose(2, 3)?)? * scale)?;
        let weights = softmax(&scores, D::Minus1)?;
        let attn = weights
            .matmul(&v)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, seq_len, D_MODEL))?;

        let x = (residual + self.out_proj.forward(&attn)?)?;

        let residual = &x;
        let h = self.final_ln.forward(&x)?;
        let h = self.fc1.forward(&h)?.gelu_erf()?;
        let h = self.fc2.forward(&h)?;
        residual + h
    }
}

/// Pure-Candle Smart Turn v3.2 end-of-turn classifier.
pub struct SmartTurnV3 {
    mel: SmartTurnMelExtractor,
    conv1: Conv1d,
    conv2: Conv1d,
    embed_positions: Tensor,
    layers: Vec<EncoderLayer>,
    encoder_ln: LayerNorm,
    pool_fc1: MatMulLinear,
    pool_fc2: MatMulLinear,
    cls_fc1: Linear,
    cls_ln: LayerNorm,
    cls_fc2: Linear,
    cls_fc3: Linear,
}

impl SmartTurnV3 {
    /// Download (or load from HuggingFace cache) the default Smart Turn v3.2 model
    /// on the platform's default device (Metal on macOS, CPU on Linux).
    pub fn load_default() -> Result<Self> {
        let device = crate::default_turn_device()?;
        Self::load_on_device(&device)
    }

    /// Download (or load from HuggingFace cache) Smart Turn v3.2 on `device`.
    pub fn load_on_device(device: &Device) -> Result<Self> {
        let api = hf_hub::api::sync::Api::new().map_err(|e| VadError::Hub(e.to_string()))?;
        let repo = api.model(SMART_TURN_REPO_ID.to_string());
        let path = repo
            .get(SMART_TURN_WEIGHTS_FILE)
            .map_err(|e| VadError::Hub(e.to_string()))?;
        Self::from_onnx_path(&path, device)
    }

    /// Load Smart Turn v3.2 directly from a local `smart-turn-v3.2-gpu.onnx` file.
    pub fn from_onnx_path(path: &Path, device: &Device) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let graph = OnnxGraphWeights::parse(&bytes)?;

        let conv1 = Conv1d::new(
            graph.tensor("inner.encoder.conv1.weight", device)?,
            Some(graph.tensor("inner.encoder.conv1.bias", device)?),
            Conv1dConfig {
                stride: 1,
                padding: 1,
                ..Default::default()
            },
        );
        let conv2 = Conv1d::new(
            graph.tensor("inner.encoder.conv2.weight", device)?,
            Some(graph.tensor("inner.encoder.conv2.bias", device)?),
            Conv1dConfig {
                stride: 2,
                padding: 1,
                ..Default::default()
            },
        );
        let embed_positions = graph
            .tensor("inner.encoder.embed_positions.weight", device)?
            .unsqueeze(0)?;

        let mut layers = Vec::with_capacity(NUM_LAYERS);
        for i in 0..NUM_LAYERS {
            let p = format!("inner.encoder.layers.{i}");

            let q_bias_name = format!("{p}.self_attn.q_proj.bias");
            let v_bias_name = format!("{p}.self_attn.v_proj.bias");
            let out_bias_name = format!("{p}.self_attn.out_proj.bias");
            let fc1_bias_name = format!("{p}.fc1.bias");
            let fc2_bias_name = format!("{p}.fc2.bias");

            let q_w_name = graph.matmul_weight_for_bias(&q_bias_name)?;
            let v_w_name = graph.matmul_weight_for_bias(&v_bias_name)?;
            let k_w_name = graph.k_proj_weight(i, &q_w_name, &v_w_name)?;
            let out_w_name = graph.matmul_weight_for_bias(&out_bias_name)?;
            let fc1_w_name = graph.matmul_weight_for_bias(&fc1_bias_name)?;
            let fc2_w_name = graph.matmul_weight_for_bias(&fc2_bias_name)?;

            layers.push(EncoderLayer {
                self_attn_ln: LayerNorm::new(
                    graph.tensor(&format!("{p}.self_attn_layer_norm.weight"), device)?,
                    graph.tensor(&format!("{p}.self_attn_layer_norm.bias"), device)?,
                    LAYER_NORM_EPS,
                ),
                q_proj: MatMulLinear {
                    weight_t: graph.tensor(&q_w_name, device)?,
                    bias: Some(graph.tensor(&q_bias_name, device)?),
                },
                k_proj: MatMulLinear {
                    weight_t: graph.tensor(&k_w_name, device)?,
                    bias: None,
                },
                v_proj: MatMulLinear {
                    weight_t: graph.tensor(&v_w_name, device)?,
                    bias: Some(graph.tensor(&v_bias_name, device)?),
                },
                out_proj: MatMulLinear {
                    weight_t: graph.tensor(&out_w_name, device)?,
                    bias: Some(graph.tensor(&out_bias_name, device)?),
                },
                final_ln: LayerNorm::new(
                    graph.tensor(&format!("{p}.final_layer_norm.weight"), device)?,
                    graph.tensor(&format!("{p}.final_layer_norm.bias"), device)?,
                    LAYER_NORM_EPS,
                ),
                fc1: MatMulLinear {
                    weight_t: graph.tensor(&fc1_w_name, device)?,
                    bias: Some(graph.tensor(&fc1_bias_name, device)?),
                },
                fc2: MatMulLinear {
                    weight_t: graph.tensor(&fc2_w_name, device)?,
                    bias: Some(graph.tensor(&fc2_bias_name, device)?),
                },
            });
        }

        let encoder_ln = LayerNorm::new(
            graph.tensor("inner.encoder.layer_norm.weight", device)?,
            graph.tensor("inner.encoder.layer_norm.bias", device)?,
            LAYER_NORM_EPS,
        );

        let pool0_bias = "inner.pool_attention.0.bias";
        let pool2_bias = "inner.pool_attention.2.bias";
        let pool_fc1 = MatMulLinear {
            weight_t: graph.tensor(&graph.matmul_weight_for_bias(pool0_bias)?, device)?,
            bias: Some(graph.tensor(pool0_bias, device)?),
        };
        let pool_fc2 = MatMulLinear {
            weight_t: graph.tensor(&graph.matmul_weight_for_bias(pool2_bias)?, device)?,
            bias: Some(graph.tensor(pool2_bias, device)?),
        };

        let cls_fc1 = Linear::new(
            graph.tensor("inner.classifier.0.weight", device)?,
            Some(graph.tensor("inner.classifier.0.bias", device)?),
        );
        let cls_ln = LayerNorm::new(
            graph.tensor("inner.classifier.1.weight", device)?,
            graph.tensor("inner.classifier.1.bias", device)?,
            LAYER_NORM_EPS,
        );
        let cls_fc2 = Linear::new(
            graph.tensor("inner.classifier.4.weight", device)?,
            Some(graph.tensor("inner.classifier.4.bias", device)?),
        );
        let cls_fc3 = Linear::new(
            graph.tensor("inner.classifier.6.weight", device)?,
            Some(graph.tensor("inner.classifier.6.bias", device)?),
        );

        let mel = SmartTurnMelExtractor::new(device)?;

        Ok(Self {
            mel,
            conv1,
            conv2,
            embed_positions,
            layers,
            encoder_ln,
            pool_fc1,
            pool_fc2,
            cls_fc1,
            cls_ln,
            cls_fc2,
            cls_fc3,
        })
    }

    /// Predict whether the speaker has completed their turn from 16 kHz mono audio.
    pub fn predict_16khz(&self, samples_16khz: &[f32]) -> Result<SmartTurnPrediction> {
        let features = self.mel.compute(samples_16khz)?;
        self.predict_features(&features)
    }

    /// Predict from arbitrary sample-rate mono audio (resamples to 16 kHz internally).
    pub fn predict(&self, samples: &[f32], sample_rate: u32) -> Result<SmartTurnPrediction> {
        let samples_16k = crate::resample_to_16khz(samples, sample_rate);
        self.predict_16khz(&samples_16k)
    }

    /// Forward pass from precomputed `[1, 80, 800]` log-mel features.
    pub fn predict_features(&self, input_features: &Tensor) -> Result<SmartTurnPrediction> {
        if input_features.dims() != [1, SMART_TURN_N_MELS, SMART_TURN_N_FRAMES] {
            return Err(VadError::Model(format!(
                "expected Smart Turn features shape [1, {SMART_TURN_N_MELS}, {SMART_TURN_N_FRAMES}], got {:?}",
                input_features.dims()
            )));
        }

        // Whisper encoder stem: conv1 + gelu -> conv2 (stride 2) + gelu -> [1, 400, 384].
        let x = self.conv1.forward(input_features)?.gelu_erf()?;
        let x = self.conv2.forward(&x)?.gelu_erf()?;
        let x = x.transpose(1, 2)?.contiguous()?;
        let mut x = x.broadcast_add(&self.embed_positions)?;

        for layer in &self.layers {
            x = layer.forward(&x)?;
        }
        let hidden = self.encoder_ln.forward(&x)?; // [1, 400, 384]

        // Attention pooling over the 400 time frames -> [1, 384].
        let attn_logits = self
            .pool_fc2
            .forward(&self.pool_fc1.forward(&hidden)?.tanh()?)?; // [1, 400, 1]
        let attn_weights = softmax(&attn_logits, 1)?;
        let pooled = hidden.broadcast_mul(&attn_weights)?.sum(1)?; // [1, 384]

        // Classifier head -> sigmoid probability.
        let h = self
            .cls_ln
            .forward(&self.cls_fc1.forward(&pooled)?)?
            .gelu_erf()?;
        let h = self.cls_fc2.forward(&h)?.gelu_erf()?;
        let logits = self.cls_fc3.forward(&h)?;
        let probability = sigmoid(&logits)?.i((0, 0))?.to_scalar::<f32>()?;

        Ok(SmartTurnPrediction {
            probability,
            is_complete: probability >= 0.5,
        })
    }
}
