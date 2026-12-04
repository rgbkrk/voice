//! Minimal zero-dependency ONNX protobuf reader for extracting F32 weight
//! initializers and `MatMul -> Add(bias)` weight-to-layer mappings from
//! `pipecat-ai/smart-turn-v3`'s `smart-turn-v3.2-gpu.onnx` file.

use crate::{Result, VadError};
use candle_core::{Device, Tensor};
use std::collections::HashMap;

/// Extracted F32 initializer tensor (raw data + shape).
pub(crate) struct RawTensor {
    pub dims: Vec<usize>,
    pub data: Vec<f32>,
}

/// Extracted ONNX graph weights and node edges.
pub(crate) struct OnnxGraphWeights {
    pub tensors: HashMap<String, RawTensor>,
    /// Directed nodes: `(op_type, inputs, outputs)`.
    pub nodes: Vec<(String, Vec<String>, Vec<String>)>,
}

impl OnnxGraphWeights {
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let mut graph_bytes: Option<&[u8]> = None;
        for (field, wire, val) in iter_fields(bytes)? {
            // ModelProto.graph = field 7 (length-delimited)
            if field == 7 && wire == 2 {
                graph_bytes = Some(val.as_bytes()?);
                break;
            }
        }
        let graph = graph_bytes
            .ok_or_else(|| VadError::Model("ONNX ModelProto missing graph field".into()))?;

        let mut tensors = HashMap::new();
        let mut nodes = Vec::new();

        for (field, wire, val) in iter_fields(graph)? {
            if wire != 2 {
                continue;
            }
            let buf = val.as_bytes()?;
            match field {
                // GraphProto.node = field 1
                1 => {
                    let mut op = String::new();
                    let mut inputs = Vec::new();
                    let mut outputs = Vec::new();
                    for (nf, nw, nv) in iter_fields(buf)? {
                        if nw != 2 {
                            continue;
                        }
                        if matches!(nf, 1 | 2 | 4) {
                            let s = std::str::from_utf8(nv.as_bytes()?).map_err(|e| {
                                VadError::Model(format!("invalid UTF-8 in node field {nf}: {e}"))
                            })?;
                            match nf {
                                1 => inputs.push(s.to_string()),
                                2 => outputs.push(s.to_string()),
                                4 => op = s.to_string(),
                                _ => {}
                            }
                        }
                    }
                    nodes.push((op, inputs, outputs));
                }
                // GraphProto.initializer = field 5
                5 => {
                    if let Some((name, tensor)) = parse_f32_tensor_proto(buf)? {
                        tensors.insert(name, tensor);
                    }
                }
                _ => {}
            }
        }

        Ok(Self { tensors, nodes })
    }

    /// Take an F32 initializer tensor by exact name and upload it to `device`.
    pub fn tensor(&self, name: &str, device: &Device) -> Result<Tensor> {
        let raw = self
            .tensors
            .get(name)
            .ok_or_else(|| VadError::Model(format!("missing ONNX initializer '{name}'")))?;
        Ok(Tensor::from_slice(&raw.data, raw.dims.as_slice(), device)?)
    }

    /// Find the `MatMul` weight initializer name whose output feeds directly into
    /// an `Add` node with the given `bias_name` (e.g. `inner.encoder.layers.0.fc1.bias`).
    pub fn matmul_weight_for_bias(&self, bias_name: &str) -> Result<String> {
        // Find the Add node taking `bias_name`.
        let add_other_input = self
            .nodes
            .iter()
            .find_map(|(op, ins, _)| {
                if op == "Add" && ins.len() == 2 {
                    if ins[0] == bias_name {
                        return Some(ins[1].as_str());
                    }
                    if ins[1] == bias_name {
                        return Some(ins[0].as_str());
                    }
                }
                None
            })
            .ok_or_else(|| {
                VadError::Model(format!("could not locate Add node for bias '{bias_name}'"))
            })?;

        // Find the MatMul node producing `add_other_input`.
        self.nodes
            .iter()
            .find_map(|(op, ins, outs)| {
                if op == "MatMul"
                    && ins.len() == 2
                    && outs.first().map(String::as_str) == Some(add_other_input)
                {
                    if self.tensors.contains_key(&ins[1]) {
                        return Some(ins[1].clone());
                    }
                    if self.tensors.contains_key(&ins[0]) {
                        return Some(ins[0].clone());
                    }
                }
                None
            })
            .ok_or_else(|| {
                VadError::Model(format!(
                    "could not locate MatMul weight feeding bias '{bias_name}'"
                ))
            })
    }

    /// Find the biasless `k_proj` MatMul weight initializer in encoder layer `layer_idx`:
    /// it takes the same `LayerNormalization` output as `q_proj` and `v_proj`,
    /// but is neither `q_weight` nor `v_weight`.
    pub fn k_proj_weight(
        &self,
        layer_idx: usize,
        q_weight: &str,
        v_weight: &str,
    ) -> Result<String> {
        let ln_weight = format!("inner.encoder.layers.{layer_idx}.self_attn_layer_norm.weight");
        let ln_out = self
            .nodes
            .iter()
            .find_map(|(op, ins, outs)| {
                if op == "LayerNormalization" && ins.iter().any(|i| i == &ln_weight) {
                    outs.first().cloned()
                } else {
                    None
                }
            })
            .ok_or_else(|| {
                VadError::Model(format!(
                    "could not locate LayerNormalization output for encoder layer {layer_idx}"
                ))
            })?;

        self.nodes
            .iter()
            .find_map(|(op, ins, _)| {
                if op == "MatMul" && ins.len() == 2 && ins[0] == ln_out {
                    let w = &ins[1];
                    if w != q_weight && w != v_weight && self.tensors.contains_key(w) {
                        return Some(w.clone());
                    }
                }
                None
            })
            .ok_or_else(|| {
                VadError::Model(format!(
                    "could not locate k_proj MatMul weight for encoder layer {layer_idx}"
                ))
            })
    }
}

fn parse_f32_tensor_proto(buf: &[u8]) -> Result<Option<(String, RawTensor)>> {
    let mut dims: Vec<usize> = Vec::new();
    let mut data_type: u64 = 0;
    let mut name = String::new();
    let mut float_data: Vec<f32> = Vec::new();
    let mut raw_data: Option<&[u8]> = None;

    for (field, wire, val) in iter_fields(buf)? {
        match (field, wire) {
            // dims (repeated int64, unpacked or packed)
            (1, 0) => dims.push(val.as_u64()? as usize),
            (1, 2) => {
                let b = val.as_bytes()?;
                let mut i = 0;
                while i < b.len() {
                    let (v, next) = read_varint(b, i)?;
                    dims.push(v as usize);
                    i = next;
                }
            }
            // data_type (1 = FLOAT)
            (2, 0) => data_type = val.as_u64()?,
            // float_data (repeated float, unpacked or packed)
            (4, 5) => float_data.push(f32::from_le_bytes(val.as_fixed32()?)),
            (4, 2) => {
                let b = val.as_bytes()?;
                if !b.len().is_multiple_of(4) {
                    return Err(VadError::Model(format!(
                        "corrupt packed float_data length {} for tensor '{name}'",
                        b.len()
                    )));
                }
                for chunk in b.chunks_exact(4) {
                    float_data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                }
            }
            // name
            (8, 2) => {
                name = std::str::from_utf8(val.as_bytes()?)
                    .map_err(|e| VadError::Model(format!("invalid UTF-8 tensor name: {e}")))?
                    .to_string();
            }
            // raw_data
            (9, 2) => raw_data = Some(val.as_bytes()?),
            _ => {}
        }
    }

    // Only decode FLOAT (data_type == 1) initializers; ignore int64 shape constants.
    if data_type != 1 || name.is_empty() {
        return Ok(None);
    }

    let data = if let Some(raw) = raw_data {
        if !raw.len().is_multiple_of(4) {
            return Err(VadError::Model(format!(
                "corrupt raw_data length {} for tensor '{name}'",
                raw.len()
            )));
        }
        raw.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    } else {
        float_data
    };

    let expected_elems = dims
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| VadError::Model(format!("tensor '{name}' dims overflow: {dims:?}")))?;
    if expected_elems != data.len() {
        return Err(VadError::Model(format!(
            "tensor '{name}' shape {dims:?} expects {expected_elems} floats, got {}",
            data.len()
        )));
    }

    Ok(Some((name, RawTensor { dims, data })))
}

enum FieldVal<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
    Fixed32([u8; 4]),
    Fixed64,
}

impl<'a> FieldVal<'a> {
    fn as_u64(&self) -> Result<u64> {
        match *self {
            Self::Varint(v) => Ok(v),
            _ => Err(VadError::Model("expected protobuf varint".into())),
        }
    }

    fn as_bytes(&self) -> Result<&'a [u8]> {
        match *self {
            Self::Bytes(b) => Ok(b),
            _ => Err(VadError::Model("expected protobuf length-delimited".into())),
        }
    }

    fn as_fixed32(&self) -> Result<[u8; 4]> {
        match *self {
            Self::Fixed32(b) => Ok(b),
            _ => Err(VadError::Model("expected protobuf fixed32".into())),
        }
    }
}

fn read_varint(buf: &[u8], mut i: usize) -> Result<(u64, usize)> {
    let mut shift = 0u32;
    let mut val = 0u64;
    loop {
        let b = *buf
            .get(i)
            .ok_or_else(|| VadError::Model("unexpected EOF in protobuf varint".into()))?;
        i += 1;
        val |= u64::from(b & 0x7f) << shift;
        if b & 0x80 == 0 {
            return Ok((val, i));
        }
        shift += 7;
        if shift >= 64 {
            return Err(VadError::Model("protobuf varint overflow".into()));
        }
    }
}

fn iter_fields(buf: &[u8]) -> Result<Vec<(u32, u8, FieldVal<'_>)>> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < buf.len() {
        let (tag, next) = read_varint(buf, i)?;
        i = next;
        let field = (tag >> 3) as u32;
        let wire = (tag & 7) as u8;
        match wire {
            0 => {
                let (v, next) = read_varint(buf, i)?;
                i = next;
                out.push((field, wire, FieldVal::Varint(v)));
            }
            1 => {
                let end = i + 8;
                if end > buf.len() {
                    return Err(VadError::Model("unexpected EOF in fixed64".into()));
                }
                i = end;
                out.push((field, wire, FieldVal::Fixed64));
            }
            2 => {
                let (len, next) = read_varint(buf, i)?;
                let start = next;
                let end = start
                    .checked_add(len as usize)
                    .ok_or_else(|| VadError::Model("protobuf length overflow".into()))?;
                if end > buf.len() {
                    return Err(VadError::Model("unexpected EOF in length-delimited".into()));
                }
                i = end;
                out.push((field, wire, FieldVal::Bytes(&buf[start..end])));
            }
            5 => {
                let end = i + 4;
                if end > buf.len() {
                    return Err(VadError::Model("unexpected EOF in fixed32".into()));
                }
                let mut arr = [0u8; 4];
                arr.copy_from_slice(&buf[i..end]);
                i = end;
                out.push((field, wire, FieldVal::Fixed32(arr)));
            }
            other => {
                return Err(VadError::Model(format!(
                    "unsupported protobuf wire type {other}"
                )));
            }
        }
    }
    Ok(out)
}
