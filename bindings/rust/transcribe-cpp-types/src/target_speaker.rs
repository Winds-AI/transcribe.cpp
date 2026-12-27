//! The plain data of target-speaker transcription: one recording, transcribed
//! once per speaker. The calls are on `transcribe_cpp::Model` (attach, detach)
//! and `transcribe_cpp::Session` (enrollment, run).

use crate::result::Transcript;
use crate::types::TimestampKind;

/// The sidecar attached to a model (`transcribe_cpp::Model::target_speaker_info`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TargetSpeakerInfo {
    /// `sub_kernel`, `sub_kernel_ln`, `cohere_ts` or `cohere_ts_v2`.
    pub variant: String,
    /// Storage of the weights: `f32`, `f16` or `q8_0`.
    pub profile: String,
    /// `raw` or `ema`.
    pub weights_source: String,
    /// Training step of the weights.
    pub step: u32,
    /// Encoder blocks that run once for all speakers: 0, 4, 8 or 12. More makes
    /// further speakers cheaper.
    pub fork_layer: u32,
    /// The sidecar makes use of [`TargetSpeaker::neg_query`].
    pub neg_enroll: bool,
}

/// One speaker to transcribe.
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(default)
)]
pub struct TargetSpeaker {
    /// Handed back in [`TargetSpeakerResult::id`]; different for every speaker
    /// of a run.
    pub id: i32,
    /// How probably this speaker talks in each frame, in `0..=1`: see
    /// [`TargetSpeakerOptions::activity_frame_ms`] for the frames.
    pub activity: Vec<f32>,
    /// The speaker's `transcribe_cpp::Session::target_speaker_embedding`;
    /// `None` without one.
    pub query: Option<Vec<f32>>,
    /// Whom this row is not: the embedding of another speaker of the recording,
    /// or of several, their mean scaled back to unit length. Used only with a
    /// `query` and a sidecar trained for it ([`TargetSpeakerInfo::neg_enroll`]),
    /// ignored otherwise.
    pub neg_query: Option<Vec<f32>>,
}

/// Settings for `transcribe_cpp::Session::run_target_speakers`.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(default)
)]
pub struct TargetSpeakerOptions {
    /// 80 (the default): `ceil(samples / 160 / 8)` frames, as
    /// `transcribe_cpp::target_speaker_frames` counts. 10: `samples / 160`
    /// frames, averaged by eights.
    pub activity_frame_ms: i32,
    /// Where the audio starts in the caller's recording; added to every time.
    pub start_sample: i64,
    /// As `RunOptions::timestamps`.
    pub timestamps: TimestampKind,
}

impl Default for TargetSpeakerOptions {
    fn default() -> Self {
        TargetSpeakerOptions {
            activity_frame_ms: 80,
            start_sample: 0,
            timestamps: TimestampKind::Auto,
        }
    }
}

/// What one speaker said.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TargetSpeakerResult {
    /// The speaker's [`TargetSpeaker::id`].
    pub id: i32,
    /// Text, words with times, and tokens with `p`, `entropy` and `margin`.
    pub transcript: Transcript,
    /// The model's probability that this speaker talks in the audio at all. A
    /// score, not a decision: pick the threshold.
    pub presence_prob: f32,
    /// How far the decoder prefers "nothing to transcribe" over the audio when
    /// it starts; higher means more likely silent. The mean of 32 attention
    /// heads.
    pub null_logit_margin: f32,
    /// The smallest of those 32: above 0, every head prefers "nothing".
    pub null_logit_margin_min: f32,
    /// The transcript ended by itself.
    pub eos_hit: bool,
    /// The transcript hit the length limit and is incomplete.
    pub cap_hit: bool,
    /// The transcript began to loop and was stopped there. The repeats are
    /// dropped, and whatever this speaker said after them is missing.
    pub loop_hit: bool,
}

impl TargetSpeakerResult {
    /// For the binding; the struct may grow.
    #[doc(hidden)]
    pub fn new(id: i32, transcript: Transcript) -> Self {
        TargetSpeakerResult {
            id,
            transcript,
            presence_prob: 0.0,
            null_logit_margin: 0.0,
            null_logit_margin_min: 0.0,
            eos_hit: false,
            cap_hit: false,
            loop_hit: false,
        }
    }
}
