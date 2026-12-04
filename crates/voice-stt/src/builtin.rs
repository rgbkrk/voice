//! Embedded model config and tokenizer for instant startup.
//!
//! The distil-medium.en, distil-large-v3, and distil-large-v3.5 configs and
//! tokenizers are compiled into the binary via `include_str!`, enabling instant
//! model initialization with no network or filesystem access for metadata.
//! Only the model weights are downloaded from HuggingFace Hub on first run.

use crate::error::{Result, SttError};

/// Default STT model on Apple Silicon (Metal GPU).
pub const METAL_DEFAULT_MODEL_REPO: &str = "distil-whisper/distil-large-v3.5";

/// Default STT model on CPU-only hosts (Linux / non-macOS).
pub const CPU_DEFAULT_MODEL_REPO: &str = "distil-whisper/distil-medium.en";

/// Default HuggingFace repo ID for STT on this machine.
///
/// Uses `distil-whisper/distil-large-v3.5` on macOS (Metal GPU) and
/// `distil-whisper/distil-medium.en` on CPU-only hosts. Override with
/// `STT_MODEL`, e.g. `openai/whisper-large-v3` for multilingual.
#[cfg(target_os = "macos")]
pub const DEFAULT_MODEL_REPO: &str = METAL_DEFAULT_MODEL_REPO;

#[cfg(not(target_os = "macos"))]
pub const DEFAULT_MODEL_REPO: &str = CPU_DEFAULT_MODEL_REPO;

// Embedded data for zero-fetch init
const DISTIL_MEDIUM_EN_CONFIG: &str = include_str!("../data/distil_medium_en_config.json");
const DISTIL_MEDIUM_EN_TOKENIZER: &str = include_str!("../data/distil_medium_en_tokenizer.json");
const DISTIL_LARGE_V3_CONFIG: &str = include_str!("../data/distil_large_v3_config.json");
const DISTIL_LARGE_V3_TOKENIZER: &str = include_str!("../data/distil_large_v3_tokenizer.json");
const DISTIL_LARGE_V3_5_CONFIG: &str = include_str!("../data/distil_large_v3_5_config.json");
const DISTIL_LARGE_V3_5_TOKENIZER: &str = include_str!("../data/distil_large_v3_5_tokenizer.json");

/// Known model repo IDs and whether they are multilingual.
pub fn is_multilingual(repo_id: &str) -> bool {
    let en_only = [
        "openai/whisper-tiny.en",
        "openai/whisper-base.en",
        "openai/whisper-small.en",
        "openai/whisper-medium.en",
        "distil-whisper/distil-medium.en",
    ];
    !en_only.contains(&repo_id)
}

/// Get the embedded config for a repo ID, if available.
pub fn config_for_repo(repo_id: &str) -> Option<Result<voice_whisper::Config>> {
    let json = match repo_id {
        "distil-whisper/distil-medium.en" => DISTIL_MEDIUM_EN_CONFIG,
        "distil-whisper/distil-large-v3" => DISTIL_LARGE_V3_CONFIG,
        "distil-whisper/distil-large-v3.5" => DISTIL_LARGE_V3_5_CONFIG,
        _ => return None,
    };
    Some(serde_json::from_str(json).map_err(SttError::Json))
}

/// Get the embedded tokenizer for a repo ID, if available.
pub fn tokenizer_for_repo(repo_id: &str) -> Option<Result<tokenizers::Tokenizer>> {
    let json = match repo_id {
        "distil-whisper/distil-medium.en" => DISTIL_MEDIUM_EN_TOKENIZER,
        "distil-whisper/distil-large-v3" => DISTIL_LARGE_V3_TOKENIZER,
        "distil-whisper/distil-large-v3.5" => DISTIL_LARGE_V3_5_TOKENIZER,
        _ => return None,
    };
    Some(
        tokenizers::Tokenizer::from_bytes(json.as_bytes())
            .map_err(|e| SttError::Tokenizer(format!("embedded tokenizer: {e}"))),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Both platform default models must ship embedded, parseable metadata for
    /// zero-network startup. Guards future default changes.
    #[test]
    fn default_model_metadata_is_embedded_and_parses() {
        for repo in [
            DEFAULT_MODEL_REPO,
            METAL_DEFAULT_MODEL_REPO,
            CPU_DEFAULT_MODEL_REPO,
        ] {
            config_for_repo(repo)
                .unwrap_or_else(|| panic!("no embedded config for default {repo}"))
                .expect("default config parses");
            tokenizer_for_repo(repo)
                .unwrap_or_else(|| panic!("no embedded tokenizer for default {repo}"))
                .expect("default tokenizer parses");
        }
    }
}
