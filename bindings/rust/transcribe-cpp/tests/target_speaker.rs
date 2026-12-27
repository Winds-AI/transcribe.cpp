//! Target-speaker transcription: argument checks on any model, and the full
//! path on a real cohere-transcribe-2.0-nano with a sidecar for it, named by
//! `TRANSCRIBE_COHERE_V2_GGUF` and `TRANSCRIBE_COHERE_V2_TS_GGUF` (the same
//! variables as the C++ test); skipped without them.

mod common;

use transcribe_cpp::{
    target_speaker_frames, Backend, CancelToken, Error, Model, ModelOptions, RunOptions, Session,
    SessionOptions, TargetSpeaker, TargetSpeakerOptions, TargetSpeakerResult,
};

fn cpu() -> ModelOptions {
    ModelOptions {
        backend: Backend::Cpu,
        ..Default::default()
    }
}

#[test]
fn frame_counts() {
    for (samples, frames) in [
        (0, 0),
        (159, 0),
        (160, 1),
        (1439, 1),
        (1440, 2),
        (480_000, 375),
    ] {
        assert_eq!(target_speaker_frames(samples), frames, "{samples}");
    }
}

#[test]
fn defaults() {
    let o = TargetSpeakerOptions::default();
    assert_eq!((o.activity_frame_ms, o.start_sample), (80, 0));
    let s = TargetSpeaker::default();
    assert!(s.activity.is_empty() && s.query.is_none() && s.neg_query.is_none());
}

/// Another family's model refuses every call instead of misreading it.
#[test]
fn other_family_is_refused() {
    let Some(path) = common::turn_toy_model("arch_smart_turn.gguf", "other_family_is_refused")
    else {
        return;
    };
    let model = Model::load_with(&path, &cpu()).unwrap();
    assert!(model.attach_target_speaker(&path, None).is_err());
    assert!(model.detach_target_speaker().is_err());
    assert!(model.target_speaker_info().is_err());
}

fn fixture(test: &str) -> Option<(Model, std::path::PathBuf, Vec<f32>)> {
    let var = |name| std::env::var_os(name).filter(|v| !v.is_empty());
    let (Some(model), Some(sidecar), Some(pcm)) = (
        var("TRANSCRIBE_COHERE_V2_GGUF"),
        var("TRANSCRIBE_COHERE_V2_TS_GGUF"),
        common::smoke_audio(),
    ) else {
        eprintln!("SKIP {test}: TRANSCRIBE_COHERE_V2_GGUF / TRANSCRIBE_COHERE_V2_TS_GGUF not set");
        return None;
    };
    let model = Model::load_with(model, &cpu()).unwrap();
    Some((model, sidecar.into(), pcm))
}

/// Rows of an untrained sidecar can talk until the cap; keep that short.
fn session(model: &Model) -> Session {
    model
        .session_with(&SessionOptions {
            n_ctx: 64,
            ..Default::default()
        })
        .unwrap()
}

fn speakers(n: usize, frames: usize, query: &[f32]) -> Vec<TargetSpeaker> {
    (0..n)
        .map(|g| TargetSpeaker {
            id: 40 - 3 * g as i32,
            activity: (0..frames)
                .map(|t| if (t / 9 + g) % 2 == 0 { 0.9 } else { 0.1 })
                .collect(),
            query: (g % 2 == 1).then(|| query.to_vec()),
            neg_query: None,
        })
        .collect()
}

fn ids(rows: &[TargetSpeakerResult]) -> Vec<i32> {
    rows.iter().map(|r| r.id).collect()
}

#[test]
fn attach_enroll_run_detach() {
    let Some((model, sidecar, pcm)) = fixture("attach_enroll_run_detach") else {
        return;
    };
    let clip = &pcm[..48_000];
    let options = TargetSpeakerOptions::default();
    let mut s = session(&model);
    let plain = |s: &mut Session| {
        let t = s.run(clip, &RunOptions::default()).unwrap();
        (t.text, t.tokens, t.words)
    };
    let stock = plain(&mut s);
    assert!(!stock.0.is_empty());

    // Without a sidecar.
    assert_eq!(model.target_speaker_info().unwrap(), None);
    assert!(s.target_speaker_embedding(clip).is_err());
    let frames = target_speaker_frames(clip.len());
    assert!(s
        .run_target_speakers(clip, &speakers(1, frames, &[]), &options)
        .is_err());

    // Refused sidecars leave the model alone.
    let missing = model.attach_target_speaker("no/such/file.gguf", None);
    assert!(matches!(missing, Err(Error::ModelFileNotFound(_))));
    let other = model.attach_target_speaker(&sidecar, Some(&"0".repeat(64)));
    assert!(matches!(other, Err(Error::InvalidArgument(_))), "{other:?}");
    assert!(model.attach_target_speaker(&sidecar, Some("a\0b")).is_err());
    assert_eq!(model.target_speaker_info().unwrap(), None);

    model.attach_target_speaker(&sidecar, None).unwrap();
    let info = model.target_speaker_info().unwrap().unwrap();
    assert!(!info.variant.is_empty() && !info.profile.is_empty());
    assert!([0, 4, 8, 12].contains(&info.fork_layer));
    assert_eq!(plain(&mut s), stock);

    let query = s.target_speaker_embedding(clip).unwrap();
    let norm = query.iter().map(|x| x * x).sum::<f32>().sqrt();
    assert!(query.len() == 768 && (norm - 1.0).abs() < 1e-3);
    let short = s.target_speaker_embedding(&clip[..3999]);
    assert!(matches!(short, Err(Error::InputTooShort(_))));

    // Rows come back in order, and the run repeats exactly after another one.
    let rows = speakers(3, frames, &query);
    let first = s.run_target_speakers(clip, &rows, &options).unwrap();
    assert_eq!(ids(&first), [40, 37, 34]);
    for r in &first {
        assert!((0.0..=1.0).contains(&r.presence_prob) && r.null_logit_margin.is_finite());
        assert!(r.null_logit_margin_min <= r.null_logit_margin);
        assert_eq!(
            [r.eos_hit, r.cap_hit, r.loop_hit]
                .map(u8::from)
                .iter()
                .sum::<u8>(),
            1
        );
        for t in &r.transcript.tokens {
            assert!(t.p > 0.0 && t.entropy >= 0.0 && t.margin >= 0.0);
        }
    }
    // A negative counts only with a query and a sidecar trained for it.
    let score = |r: &TargetSpeakerResult| r.presence_prob.to_bits();
    let mut negative = rows.clone();
    negative[0].neg_query = Some(query.clone());
    let same = s.run_target_speakers(clip, &negative, &options).unwrap();
    assert!(first.iter().map(score).eq(same.iter().map(score)));
    negative[1].neg_query = Some(query.iter().rev().copied().collect());
    let moved = s.run_target_speakers(clip, &negative, &options).unwrap();
    assert_eq!(score(&moved[1]) != score(&first[1]), info.neg_enroll);
    let half = target_speaker_frames(24_000);
    let two = s
        .run_target_speakers(&pcm[24_000..48_000], &speakers(2, half, &query), &options)
        .unwrap();
    assert_eq!(ids(&two), [40, 37]);
    // The full eight, with speakers at exactly 0 and 1, between the two.
    let mut eight = speakers(8, half, &query);
    eight[0].activity.fill(1.0);
    eight[1].activity.fill(1.0);
    eight[2].activity.fill(0.0);
    let eight = s
        .run_target_speakers(&pcm[24_000..48_000], &eight, &options)
        .unwrap();
    assert_eq!(ids(&eight), [40, 37, 34, 31, 28, 25, 22, 19]);
    for r in &eight {
        assert!(r.presence_prob.is_finite() && r.null_logit_margin_min.is_finite());
    }
    let again = s.run_target_speakers(clip, &rows, &options).unwrap();
    for (a, b) in first.iter().zip(&again) {
        assert_eq!(a.transcript.text, b.transcript.text);
        assert_eq!(a.transcript.tokens, b.transcript.tokens);
        assert_eq!(a.transcript.words, b.transcript.words);
        assert_eq!(a.presence_prob.to_bits(), b.presence_prob.to_bits());
        assert_eq!(a.null_logit_margin.to_bits(), b.null_logit_margin.to_bits());
    }

    // Times move with start_sample.
    let later = TargetSpeakerOptions {
        start_sample: 160_000,
        ..Default::default()
    };
    let moved = s.run_target_speakers(clip, &rows, &later).unwrap();
    for (a, b) in first.iter().zip(&moved) {
        for (x, y) in a.transcript.words.iter().zip(&b.transcript.words) {
            assert_eq!(x.t0_ms + 10_000, y.t0_ms);
        }
    }

    model.detach_target_speaker().unwrap();
    assert_eq!(model.target_speaker_info().unwrap(), None);
    assert_eq!(plain(&mut s), stock);
}

#[test]
fn bad_requests_and_cancel() {
    let Some((model, sidecar, pcm)) = fixture("bad_requests_and_cancel") else {
        return;
    };
    model.attach_target_speaker(&sidecar, None).unwrap();
    let mut s = session(&model);
    let options = TargetSpeakerOptions::default();
    let clip = &pcm[..32_000];
    let frames = target_speaker_frames(clip.len());
    let good = speakers(2, frames, &[]);
    let query: Vec<f32> = (0..768).map(|i| (i == 0) as u8 as f32).collect();
    let good: Vec<TargetSpeaker> = good
        .into_iter()
        .map(|t| TargetSpeaker {
            query: t.query.map(|_| query.clone()),
            ..t
        })
        .collect();
    let invalid = |r: transcribe_cpp::Result<Vec<TargetSpeakerResult>>| {
        assert!(matches!(r, Err(Error::InvalidArgument(_))), "{r:?}");
    };

    invalid(s.run_target_speakers(clip, &[], &options));
    invalid(s.run_target_speakers(clip, &speakers(9, frames, &query), &options));
    invalid(s.run_target_speakers(clip, &speakers(2, frames - 1, &query), &options));
    let mut rows = good.clone();
    rows[1].activity.pop();
    invalid(s.run_target_speakers(clip, &rows, &options));
    let mut rows = good.clone();
    rows[1].query = Some(vec![0.0; 767]);
    invalid(s.run_target_speakers(clip, &rows, &options));
    let mut rows = good.clone();
    rows[1].neg_query = Some(vec![0.0; 767]);
    invalid(s.run_target_speakers(clip, &rows, &options));
    rows[1].neg_query = Some(vec![0.5; 768]);
    invalid(s.run_target_speakers(clip, &rows, &options));
    let mut rows = good.clone();
    rows[1].id = rows[0].id;
    invalid(s.run_target_speakers(clip, &rows, &options));
    let long = vec![0f32; 480_001];
    let r = s.run_target_speakers(
        &long,
        &speakers(1, target_speaker_frames(long.len()), &query),
        &options,
    );
    assert!(matches!(r, Err(Error::InputTooLong(_))), "{r:?}");

    let token = CancelToken::new();
    s.set_cancel_token(&token);
    token.cancel();
    let r = s.run_target_speakers(clip, &good, &options);
    assert!(matches!(r, Err(Error::Aborted { .. })), "{r:?}");
    s.clear_cancel_token();
    assert_eq!(
        s.run_target_speakers(clip, &good, &options).unwrap().len(),
        2
    );
}
