//! Streaming turn-endpoint state machine combining Silero VAD v5 (32 ms speech
//! frames) with Pipecat Smart Turn v3.2 (semantic end-of-turn classification).

use crate::silero::{SileroVad, SILERO_FRAME_SAMPLES, SILERO_SAMPLE_RATE};
use crate::smart_turn::{SmartTurnPrediction, SmartTurnV3, SMART_TURN_MAX_SAMPLES};
use crate::Result;
use std::collections::VecDeque;

/// Tunable parameters for neural VAD + semantic turn detection.
#[derive(Debug, Clone, Copy)]
pub struct EndpointConfig {
    /// Silero probability threshold to enter speech state (default: 0.50).
    pub speech_start_threshold: f32,
    /// Silero hysteresis threshold below which frames count as pause (default: 0.35).
    pub speech_end_threshold: f32,
    /// Consecutive speech frames required to confirm speech onset (default: 2 = 64 ms).
    pub min_speech_frames: usize,
    /// Pause duration after speech before invoking Smart Turn (default: 750 ms).
    ///
    /// Long enough for a natural inter-sentence breath (~400-600 ms) so
    /// multi-sentence replies aren't cut off, while still stopping twice as
    /// fast as a fixed 1.5s silence timer once the turn is finished.
    pub smart_turn_pause_ms: u64,
    /// Maximum pause duration after speech before forcing stop even if Smart Turn
    /// considers the thought incomplete (default: 2500 ms).
    pub max_pause_ms: u64,
    /// Minimum probability from Smart Turn v3 to treat the turn as finished (default: 0.50).
    pub turn_complete_threshold: f32,
    /// Re-check interval if Smart Turn predicted incomplete and silence continues (default: 400 ms).
    pub smart_turn_recheck_ms: u64,
}

impl Default for EndpointConfig {
    fn default() -> Self {
        Self {
            speech_start_threshold: 0.50,
            speech_end_threshold: 0.35,
            min_speech_frames: 2,
            smart_turn_pause_ms: 750,
            max_pause_ms: 2_500,
            turn_complete_threshold: 0.50,
            smart_turn_recheck_ms: 400,
        }
    }
}

/// Decision returned by [`TurnEndpointDetector::push_samples_16khz`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EndpointAction {
    /// Still waiting for speech onset.
    WaitingForSpeech,
    /// Speech just started (emitted once per utterance).
    SpeechStarted,
    /// Speech is ongoing or speaker paused mid-thought (keep recording).
    Continue {
        in_speech: bool,
        last_vad_prob: f32,
        last_turn_prob: Option<f32>,
    },
    /// Turn ended — stop recording and transcribe.
    TurnComplete {
        /// Silence duration in ms that triggered stop.
        pause_ms: u64,
        /// Smart Turn probability if Smart Turn made the decision (`None` on max-pause fallback).
        turn_probability: Option<f32>,
    },
}

/// Trait abstracting the VAD frame scorer so the state machine is unit-testable
/// without loading neural weights.
pub trait FrameVad {
    fn score_frame(&mut self, frame_512: &[f32]) -> Result<f32>;
    fn reset_state(&mut self) -> Result<()>;
}

/// Trait abstracting the semantic turn classifier for deterministic unit testing.
pub trait TurnClassifier {
    fn classify_turn(&self, audio_16khz: &[f32]) -> Result<SmartTurnPrediction>;
}

impl FrameVad for SileroVad {
    fn score_frame(&mut self, frame_512: &[f32]) -> Result<f32> {
        self.process_frame(frame_512)
    }

    fn reset_state(&mut self) -> Result<()> {
        self.reset()
    }
}

impl TurnClassifier for SmartTurnV3 {
    fn classify_turn(&self, audio_16khz: &[f32]) -> Result<SmartTurnPrediction> {
        self.predict_16khz(audio_16khz)
    }
}

/// Streaming endpoint detector combining frame-level VAD and semantic turn detection.
pub struct TurnEndpointDetector<V: FrameVad, T: TurnClassifier> {
    vad: V,
    turn: Option<T>,
    config: EndpointConfig,
    pending_16k: Vec<f32>,
    rolling_16k: VecDeque<f32>,
    speech_started: bool,
    announced_speech: bool,
    consecutive_speech_frames: usize,
    in_speech: bool,
    pause_frames: usize,
    frames_since_turn_check: usize,
    last_vad_prob: f32,
    last_turn_prob: Option<f32>,
}

impl TurnEndpointDetector<SileroVad, SmartTurnV3> {
    /// Load default Silero VAD v5 + Smart Turn v3.2 models.
    pub fn load_default(config: EndpointConfig) -> Result<Self> {
        let vad = SileroVad::load_default()?;
        let turn = SmartTurnV3::load_default()?;
        Ok(Self::new(vad, Some(turn), config))
    }
}

fn normalize_config(mut config: EndpointConfig, has_turn_classifier: bool) -> EndpointConfig {
    if has_turn_classifier && config.max_pause_ms < config.smart_turn_pause_ms {
        config.smart_turn_pause_ms = config.max_pause_ms;
    }
    config
}

impl<V: FrameVad, T: TurnClassifier> TurnEndpointDetector<V, T> {
    pub fn new(vad: V, turn: Option<T>, config: EndpointConfig) -> Self {
        let config = normalize_config(config, turn.is_some());
        Self {
            vad,
            turn,
            config,
            pending_16k: Vec::with_capacity(SILERO_FRAME_SAMPLES * 2),
            rolling_16k: VecDeque::with_capacity(SMART_TURN_MAX_SAMPLES),
            speech_started: false,
            announced_speech: false,
            consecutive_speech_frames: 0,
            in_speech: false,
            pause_frames: 0,
            frames_since_turn_check: 0,
            last_vad_prob: 0.0,
            last_turn_prob: None,
        }
    }

    /// Update the pause thresholds on an existing detector (e.g. per-call
    /// `silence_timeout_ms` in long-lived MCP / JSON-RPC sessions).
    pub fn set_pause_windows(&mut self, smart_turn_pause_ms: u64, max_pause_ms: u64) {
        self.config.smart_turn_pause_ms = smart_turn_pause_ms;
        self.config.max_pause_ms = max_pause_ms;
        self.config = normalize_config(self.config, self.turn.is_some());
    }

    pub fn vad_mut(&mut self) -> &mut V {
        &mut self.vad
    }

    pub fn speech_detected(&self) -> bool {
        self.speech_started
    }

    pub fn last_vad_prob(&self) -> f32 {
        self.last_vad_prob
    }

    pub fn reset(&mut self) -> Result<()> {
        self.vad.reset_state()?;
        self.pending_16k.clear();
        self.rolling_16k.clear();
        self.speech_started = false;
        self.announced_speech = false;
        self.consecutive_speech_frames = 0;
        self.in_speech = false;
        self.pause_frames = 0;
        self.frames_since_turn_check = 0;
        self.last_vad_prob = 0.0;
        self.last_turn_prob = None;
        Ok(())
    }

    /// Feed newly captured 16 kHz mono samples into the detector and return the
    /// latest turn-endpoint decision.
    pub fn push_samples_16khz(&mut self, samples: &[f32]) -> Result<EndpointAction> {
        self.pending_16k.extend_from_slice(samples);

        let frame_ms = (SILERO_FRAME_SAMPLES as u64 * 1_000) / SILERO_SAMPLE_RATE as u64; // 32 ms
        let smart_turn_pause_frames = self.config.smart_turn_pause_ms.div_ceil(frame_ms) as usize;
        let max_pause_frames = self.config.max_pause_ms.div_ceil(frame_ms) as usize;
        let recheck_frames = self.config.smart_turn_recheck_ms.div_ceil(frame_ms).max(1) as usize;

        let mut offset = 0;
        let mut just_started = false;

        while offset + SILERO_FRAME_SAMPLES <= self.pending_16k.len() {
            let frame = &self.pending_16k[offset..offset + SILERO_FRAME_SAMPLES];
            offset += SILERO_FRAME_SAMPLES;

            let prob = self.vad.score_frame(frame)?;
            self.last_vad_prob = prob;

            // Keep trailing <= 8s of 16 kHz audio for Smart Turn v3 context in an O(1) ring buffer.
            for &sample in frame {
                if self.rolling_16k.len() == SMART_TURN_MAX_SAMPLES {
                    self.rolling_16k.pop_front();
                }
                self.rolling_16k.push_back(sample);
            }

            // Hysteresis speech state update.
            let frame_is_speech = if self.in_speech {
                prob >= self.config.speech_end_threshold
            } else {
                prob >= self.config.speech_start_threshold
            };

            if frame_is_speech {
                self.in_speech = true;
                self.consecutive_speech_frames += 1;
                self.pause_frames = 0;
                self.frames_since_turn_check = 0;

                if !self.speech_started
                    && self.consecutive_speech_frames >= self.config.min_speech_frames
                {
                    self.speech_started = true;
                    if !self.announced_speech {
                        self.announced_speech = true;
                        just_started = true;
                    }
                }
            } else {
                self.in_speech = false;
                if !self.speech_started {
                    self.consecutive_speech_frames = 0;
                    continue;
                }

                self.pause_frames += 1;
                let pause_ms = self.pause_frames as u64 * frame_ms;

                // Semantic end-of-turn check via Smart Turn v3 once initial pause elapses.
                if let Some(turn) = &self.turn {
                    if self.pause_frames == smart_turn_pause_frames
                        || (self.pause_frames > smart_turn_pause_frames
                            && self.frames_since_turn_check >= recheck_frames)
                    {
                        self.frames_since_turn_check = 0;
                        let contiguous = self.rolling_16k.make_contiguous();
                        let pred = turn.classify_turn(contiguous)?;
                        self.last_turn_prob = Some(pred.probability);
                        if pred.probability >= self.config.turn_complete_threshold {
                            self.pending_16k.drain(..offset);
                            return Ok(EndpointAction::TurnComplete {
                                pause_ms,
                                turn_probability: Some(pred.probability),
                            });
                        }
                    } else if self.pause_frames > smart_turn_pause_frames {
                        self.frames_since_turn_check += 1;
                    }
                }

                // Hard upper bound on pause silence (`turn_probability: None` distinguishes
                // max-pause timeout from a positive Smart Turn completion verdict).
                if self.pause_frames >= max_pause_frames {
                    self.pending_16k.drain(..offset);
                    return Ok(EndpointAction::TurnComplete {
                        pause_ms,
                        turn_probability: None,
                    });
                }
            }
        }

        if offset > 0 {
            self.pending_16k.drain(..offset);
        }

        if just_started {
            Ok(EndpointAction::SpeechStarted)
        } else if !self.speech_started {
            Ok(EndpointAction::WaitingForSpeech)
        } else {
            Ok(EndpointAction::Continue {
                in_speech: self.in_speech,
                last_vad_prob: self.last_vad_prob,
                last_turn_prob: self.last_turn_prob,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    struct ScriptedVad {
        probs: Vec<f32>,
        idx: usize,
    }

    impl FrameVad for ScriptedVad {
        fn score_frame(&mut self, _frame_512: &[f32]) -> Result<f32> {
            let p = self.probs.get(self.idx).copied().unwrap_or(0.0);
            self.idx += 1;
            Ok(p)
        }
        fn reset_state(&mut self) -> Result<()> {
            self.idx = 0;
            Ok(())
        }
    }

    struct FixedTurn {
        prob: f32,
        calls: Cell<usize>,
    }

    impl TurnClassifier for FixedTurn {
        fn classify_turn(&self, _audio_16khz: &[f32]) -> Result<SmartTurnPrediction> {
            self.calls.set(self.calls.get() + 1);
            Ok(SmartTurnPrediction {
                probability: self.prob,
                is_complete: self.prob >= 0.5,
            })
        }
    }

    #[test]
    fn stops_fast_when_smart_turn_predicts_complete() {
        // 5 speech frames (160 ms) then 24 silence frames (768 ms).
        let mut probs = vec![0.9; 5];
        probs.extend(vec![0.05; 24]);
        let vad = ScriptedVad { probs, idx: 0 };
        let turn = FixedTurn {
            prob: 0.92,
            calls: Cell::new(0),
        };
        let mut det = TurnEndpointDetector::new(vad, Some(turn), EndpointConfig::default());

        let audio = vec![0.0f32; 29 * SILERO_FRAME_SAMPLES];
        let action = det.push_samples_16khz(&audio).unwrap();
        match action {
            EndpointAction::TurnComplete {
                pause_ms,
                turn_probability,
            } => {
                // 750 ms / 32 ms = 24 frames = 768 ms.
                assert_eq!(pause_ms, 768);
                assert_eq!(turn_probability, Some(0.92));
            }
            other => panic!("expected fast TurnComplete, got {other:?}"),
        }
    }

    #[test]
    fn holds_open_on_incomplete_turn_until_max_pause() {
        // 5 speech frames + 28 silence frames (896 ms < 2500 ms max_pause).
        let mut probs = vec![0.9; 5];
        probs.extend(vec![0.05; 28]);
        let vad = ScriptedVad { probs, idx: 0 };
        let turn = FixedTurn {
            prob: 0.12,
            calls: Cell::new(0),
        };
        let mut det = TurnEndpointDetector::new(vad, Some(turn), EndpointConfig::default());

        let speech = vec![0.0f32; 5 * SILERO_FRAME_SAMPLES];
        assert_eq!(
            det.push_samples_16khz(&speech).unwrap(),
            EndpointAction::SpeechStarted
        );

        let pause = vec![0.0f32; 28 * SILERO_FRAME_SAMPLES];
        let action = det.push_samples_16khz(&pause).unwrap();
        assert!(
            matches!(
                action,
                EndpointAction::Continue {
                    in_speech: false,
                    last_turn_prob: Some(p),
                    ..
                } if (p - 0.12).abs() < 1e-6
            ),
            "incomplete turn must hold mic open, got {action:?}"
        );

        // Feeding remaining silence past max_pause_ms (2500 ms = 79 frames) eventually stops
        // with `turn_probability: None` (distinguishing timeout from positive Smart Turn completion).
        let more_silence = vec![0.0f32; 60 * SILERO_FRAME_SAMPLES];
        let action = det.push_samples_16khz(&more_silence).unwrap();
        assert!(
            matches!(
                action,
                EndpointAction::TurnComplete {
                    turn_probability: None,
                    ..
                }
            ),
            "must stop with turn_probability: None once max_pause_ms elapses, got {action:?}"
        );
    }

    #[test]
    fn normalizes_when_max_pause_is_shorter_than_turn_pause() {
        let mut probs = vec![0.9; 5];
        probs.extend(vec![0.05; 15]);
        let vad = ScriptedVad { probs, idx: 0 };
        let turn = FixedTurn {
            prob: 0.95,
            calls: Cell::new(0),
        };
        let mut det = TurnEndpointDetector::new(
            vad,
            Some(turn),
            EndpointConfig {
                smart_turn_pause_ms: 750,
                max_pause_ms: 400,
                ..Default::default()
            },
        );

        let audio = vec![0.0f32; 20 * SILERO_FRAME_SAMPLES];
        let action = det.push_samples_16khz(&audio).unwrap();
        assert!(
            matches!(
                action,
                EndpointAction::TurnComplete {
                    turn_probability: Some(p),
                    ..
                } if (p - 0.95).abs() < 1e-6
            ),
            "Smart Turn must still run when max_pause_ms <= smart_turn_pause_ms, got {action:?}"
        );
    }

    #[test]
    fn ignores_single_frame_click_glitches() {
        // Single 32 ms click spike (0.8) surrounded by silence must not trigger speech_started.
        let probs = vec![0.02, 0.85, 0.02, 0.01, 0.01];
        let vad = ScriptedVad { probs, idx: 0 };
        let mut det =
            TurnEndpointDetector::new(vad, Option::<FixedTurn>::None, EndpointConfig::default());

        let audio = vec![0.0f32; 5 * SILERO_FRAME_SAMPLES];
        let action = det.push_samples_16khz(&audio).unwrap();
        assert_eq!(action, EndpointAction::WaitingForSpeech);
        assert!(!det.speech_detected());
    }
}
