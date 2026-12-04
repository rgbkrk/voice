//! Live model accuracy and latency validation for Silero VAD v5 and Pipecat Smart Turn v3.2.
//!
//! Run with: `cargo test -p voice-vad --release -- --ignored --nocapture`

use std::time::Instant;
use voice_vad::{
    default_turn_device, resample_to_16khz, EndpointAction, EndpointConfig, SileroVad, SmartTurnV3,
    TurnEndpointDetector, SILERO_FRAME_SAMPLES,
};

fn read_wav_16k(path: &str) -> Vec<f32> {
    let reader = hound::WavReader::open(path).expect("open wav");
    let spec = reader.spec();
    let samples: Vec<f32> = match spec.sample_format {
        hound::SampleFormat::Float => reader.into_samples::<f32>().map(|s| s.unwrap()).collect(),
        hound::SampleFormat::Int => {
            let max_val = (1u32 << (spec.bits_per_sample - 1)) as f32;
            reader
                .into_samples::<i32>()
                .map(|s| s.unwrap() as f32 / max_val)
                .collect()
        }
    };
    let mono: Vec<f32> = if spec.channels > 1 {
        samples
            .chunks(spec.channels as usize)
            .map(|c| c.iter().sum::<f32>() / spec.channels as f32)
            .collect()
    } else {
        samples
    };
    resample_to_16khz(&mono, spec.sample_rate)
}

#[test]
#[ignore = "downloads Silero VAD v5 and Smart Turn v3.2 from HuggingFace"]
fn live_silero_and_smart_turn_accuracy_and_speed() {
    let t0 = Instant::now();
    let mut silero = SileroVad::load_default().expect("load Silero VAD v5");
    println!(
        "Silero VAD v5 loaded in {:.1} ms",
        t0.elapsed().as_secs_f64() * 1000.0
    );

    // 1. Silence must score near 0.
    let silence = vec![0.0f32; 16_000];
    let t_s = Instant::now();
    let probs = silero.frame_probabilities(&silence).unwrap();
    let per_frame_ms = t_s.elapsed().as_secs_f64() * 1000.0 / probs.len() as f64;
    let max_silence_prob = probs.iter().copied().fold(0.0f32, f32::max);
    println!(
        "Silero on 1s silence: max_prob={max_silence_prob:.4}, {per_frame_ms:.3} ms/frame (32ms window)"
    );
    assert!(
        max_silence_prob < 0.15,
        "silence triggered Silero VAD: {max_silence_prob}"
    );

    // 2. Low-level ambient noise / hum (60 Hz) and pure 880 Hz ready-ding chime must stay below speech threshold.
    let hum: Vec<f32> = (0..16_000)
        .map(|i| {
            let t = i as f32 / 16_000.0;
            (2.0 * std::f32::consts::PI * 60.0 * t).sin() * 0.015
        })
        .collect();
    let hum_probs = silero.frame_probabilities(&hum).unwrap();
    let max_hum_prob = hum_probs.iter().copied().fold(0.0f32, f32::max);
    println!("Silero on 1s 60Hz hum: max_prob={max_hum_prob:.4}");
    assert!(
        max_hum_prob < 0.35,
        "60Hz hum triggered Silero VAD: {max_hum_prob}"
    );

    let ding_len = 16_000 * 150 / 1_000;
    let mut ding = vec![0.0f32; 8_000];
    for (i, s) in ding.iter_mut().take(ding_len).enumerate() {
        let t = i as f32 / 16_000.0;
        let env = (std::f32::consts::PI * i as f32 / ding_len as f32).sin() * 0.15;
        *s = (2.0 * std::f32::consts::PI * 880.0 * t).sin() * env;
    }
    let ding_probs = silero.frame_probabilities(&ding).unwrap();
    let max_ding_prob = ding_probs.iter().copied().fold(0.0f32, f32::max);
    println!("Silero on 880Hz ready ding: max_prob={max_ding_prob:.4}");
    assert!(
        max_ding_prob < 0.35,
        "880Hz ready ding triggered Silero VAD: {max_ding_prob}"
    );

    // 3. Load Smart Turn v3.2 on default device (Metal on macOS, CPU on Linux) and benchmark.
    let device = default_turn_device().expect("turn device");
    let t1 = Instant::now();
    let turn = SmartTurnV3::load_on_device(&device).expect("load Smart Turn v3.2");
    println!(
        "Smart Turn v3.2 loaded on {device:?} in {:.1} ms",
        t1.elapsed().as_secs_f64() * 1000.0
    );

    // Warmup + test any synthesized fixtures in /tmp/vad_fixtures if present.
    let fixtures = [
        ("/tmp/vad_fixtures/complete_1.wav", true),
        ("/tmp/vad_fixtures/complete_2.wav", true),
        ("/tmp/vad_fixtures/complete_3.wav", true),
        ("/tmp/vad_fixtures/incomplete_1.wav", false),
        ("/tmp/vad_fixtures/incomplete_2.wav", false),
        ("/tmp/vad_fixtures/incomplete_3.wav", false),
    ];

    for (path, expected_complete) in fixtures {
        if !std::path::Path::new(path).exists() {
            continue;
        }
        let samples = read_wav_16k(path);
        let vad_probs = silero.frame_probabilities(&samples).unwrap();
        let peak_vad = vad_probs.iter().copied().fold(0.0f32, f32::max);
        let speech_frames = vad_probs.iter().filter(|&&p| p >= 0.5).count();

        let ts = Instant::now();
        let pred = turn.predict_16khz(&samples).unwrap();
        let elapsed_ms = ts.elapsed().as_secs_f64() * 1000.0;

        println!(
            "  {path:38} expected={expected_complete:5}  silero_peak={peak_vad:.3} ({speech_frames:3} frames)  smart_turn={:.4} (complete={:5})  {elapsed_ms:.1} ms",
            pred.probability, pred.is_complete
        );

        assert!(
            peak_vad > 0.75,
            "Silero failed to detect speech in {path}: peak={peak_vad}"
        );
        assert!(
            samples.len() >= SILERO_FRAME_SAMPLES,
            "fixture too short: {path}"
        );
    }

    // 4. Verify CPU execution parity + latency (Linux CPU path).
    let t_cpu_load = Instant::now();
    let turn_cpu = SmartTurnV3::load_on_device(&candle_core::Device::Cpu).expect("CPU load");
    println!(
        "Smart Turn v3.2 loaded on Cpu in {:.1} ms",
        t_cpu_load.elapsed().as_secs_f64() * 1000.0
    );
    if std::path::Path::new("/tmp/vad_fixtures/complete_1.wav").exists() {
        let s1 = read_wav_16k("/tmp/vad_fixtures/complete_1.wav");
        let t_cpu = Instant::now();
        let cpu_pred = turn_cpu.predict_16khz(&s1).unwrap();
        let metal_pred = turn.predict_16khz(&s1).unwrap();
        println!(
            "  CPU vs default parity on complete_1: cpu={:.4} ({:.1} ms) vs default={:.4}",
            cpu_pred.probability,
            t_cpu.elapsed().as_secs_f64() * 1000.0,
            metal_pred.probability
        );
        assert!(
            (cpu_pred.probability - metal_pred.probability).abs() < 1e-3,
            "CPU vs Metal mismatch: {} vs {}",
            cpu_pred.probability,
            metal_pred.probability
        );
    }

    // 5. Simulated streaming microphone end-to-end test:
    //    (a) 1s ambient hum + click impulses -> WaitingForSpeech
    //    (b) complete_1 + silence -> fast TurnComplete (~320 ms)
    //    (c) incomplete_1 + 600 ms thinking pause -> holds open! -> complete_2 + silence -> TurnComplete!
    if std::path::Path::new("/tmp/vad_fixtures/complete_1.wav").exists()
        && std::path::Path::new("/tmp/vad_fixtures/incomplete_1.wav").exists()
        && std::path::Path::new("/tmp/vad_fixtures/complete_2.wav").exists()
    {
        let mut detector = TurnEndpointDetector::load_default(EndpointConfig::default()).unwrap();

        // (a) 1s hum + sharp 20ms click impulse must NOT trigger speech onset.
        let mut noise = vec![0.0f32; 16_000];
        for (i, s) in noise.iter_mut().enumerate() {
            let t = i as f32 / 16_000.0;
            *s = (2.0 * std::f32::consts::PI * 60.0 * t).sin() * 0.015;
            if (4000..4320).contains(&i) {
                *s += if i % 2 == 0 { 0.35 } else { -0.35 };
            }
        }
        for chunk in noise.chunks(400) {
            let act = detector.push_samples_16khz(chunk).unwrap();
            assert_eq!(
                act,
                EndpointAction::WaitingForSpeech,
                "ambient hum/click false-triggered VAD: {act:?}"
            );
        }

        // (b) Complete turn stops fast (~320 ms pause).
        let mut complete_stream = read_wav_16k("/tmp/vad_fixtures/complete_1.wav");
        complete_stream.extend(vec![0.0f32; 16_000]); // 1s trailing silence
        let mut saw_start = false;
        let mut completed_at: Option<(u64, Option<f32>)> = None;
        for chunk in complete_stream.chunks(400) {
            match detector.push_samples_16khz(chunk).unwrap() {
                EndpointAction::SpeechStarted => saw_start = true,
                EndpointAction::TurnComplete {
                    pause_ms,
                    turn_probability,
                } => {
                    completed_at = Some((pause_ms, turn_probability));
                    break;
                }
                _ => {}
            }
        }
        assert!(saw_start, "missed SpeechStarted on complete_1");
        let (pause_ms, prob) = completed_at.expect("complete_1 should trigger TurnComplete");
        println!("Streaming complete_1: stopped in {pause_ms} ms (p={prob:?})");
        assert!(
            pause_ms <= 500,
            "expected fast stop <= 500 ms on completed turn, got {pause_ms} ms"
        );
        assert!(prob.unwrap_or(0.0) > 0.8);

        // (c) Incomplete thought + 600 ms thinking pause MUST stay open, then finish on complete_2!
        detector.reset().unwrap();
        let mut thinking_stream = read_wav_16k("/tmp/vad_fixtures/incomplete_1.wav");
        thinking_stream.extend(vec![0.0f32; 9_600]); // 600 ms mid-thought pause
        for chunk in thinking_stream.chunks(400) {
            let act = detector.push_samples_16khz(chunk).unwrap();
            assert!(
                !matches!(act, EndpointAction::TurnComplete { .. }),
                "prematurely cut off mid-thought speaker during 600ms pause: {act:?}"
            );
        }
        println!("Streaming incomplete_1 + 600ms pause: correctly held mic open!");

        let mut finish_stream = read_wav_16k("/tmp/vad_fixtures/complete_2.wav");
        finish_stream.extend(vec![0.0f32; 16_000]);
        let mut finished = None;
        for chunk in finish_stream.chunks(400) {
            if let EndpointAction::TurnComplete {
                pause_ms,
                turn_probability,
            } = detector.push_samples_16khz(chunk).unwrap()
            {
                finished = Some((pause_ms, turn_probability));
                break;
            }
        }
        let (pause_ms, prob) = finished.expect("should finish after complete_2");
        println!("Streaming resumed complete_2: stopped in {pause_ms} ms (p={prob:?})");
        assert!(pause_ms <= 500);

        // (d) Silero speech_bounds trims 1.5s leading + 1.5s trailing silence cleanly.
        let speech = read_wav_16k("/tmp/vad_fixtures/complete_2.wav");
        let mut padded = vec![0.0f32; 24_000]; // 1.5s lead silence
        padded.extend_from_slice(&speech);
        padded.extend(vec![0.0f32; 24_000]); // 1.5s trail silence
        let (s, e) = detector
            .vad_mut()
            .speech_bounds(&padded, 16_000, 0.35, 200)
            .unwrap()
            .expect("speech bounds");
        let trimmed_s = (e - s) as f32 / 16_000.0;
        let orig_s = speech.len() as f32 / 16_000.0;
        println!(
            "Silero speech_bounds: padded {:.2}s -> trimmed {:.2}s (speech {:.2}s)",
            padded.len() as f32 / 16_000.0,
            trimmed_s,
            orig_s
        );
        assert!(trimmed_s < orig_s + 0.8 && trimmed_s > orig_s * 0.6);
    }
}
