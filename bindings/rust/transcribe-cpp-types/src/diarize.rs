//! The plain data of the DIARIZE role: info, options and stream updates.
//! Results are [`SpeakerSegment`](crate::SpeakerSegment)s. The
//! `transcribe_cpp::DiarizeSession` handle stays in transcribe-cpp.

use crate::family::DiarizeExtension;
use crate::result::SpeakerSegment;

/// Static facts about a diarization model (`transcribe_cpp::Model::diarize_info`).
///
/// `Default` is all zeros; outside this crate (it is `#[non_exhaustive]`),
/// build one from `default()` and set the fields.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DiarizeInfo {
    /// Input PCM rate (16000).
    pub sample_rate: i32,
    /// `speaker_id` is in `[1, max_speakers]`.
    pub max_speakers: i32,
    /// `transcribe_cpp::DiarizeSession::stream` is available.
    pub supports_streaming: bool,
}

/// Options for creating a diarization session.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(default)
)]
pub struct DiarizeSessionOptions {
    /// CPU threads for ops that run on CPU; 0 = library default.
    pub n_threads: i32,
}

/// Per-run diarization parameters.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(default)
)]
pub struct DiarizeOptions {
    /// Optional family-specific extension (e.g. the Sortformer preset).
    pub family: Option<DiarizeExtension>,
}

/// Per-frame speaker probabilities of the last run, feed or flush, before the
/// 0.5 cut that makes the segments (`transcribe_cpp::DiarizeSession::probs`).
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(default)
)]
pub struct DiarizeProbs {
    /// Row-major `[frame][speaker]`; column `s` is `speaker_id` `s + 1`.
    /// Speakers are scored independently: a row does not sum to 1.
    pub probs: Vec<f32>,
    /// Values per row.
    pub n_speakers: usize,
    /// Stream position of the first row, in frames: 0 after a run; for a feed
    /// or flush, the frames final before the call.
    pub first_frame: i64,
    /// Row `i` starts at `(first_frame + i) * frame_ms`.
    pub frame_ms: f64,
}

/// Every turn since a diarization stream began (`DiarizeStream::feed` / `flush`).
/// A turn with `t1_ms == processed_ms` is still open; the rest are final. After
/// `flush` all are closed and equal a run over the same audio.
#[derive(Debug, Clone, Default, PartialEq)]
#[non_exhaustive]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(default)
)]
pub struct DiarizeUpdate {
    /// Grouped by speaker, time-ordered within a speaker.
    pub segments: Vec<SpeakerSegment>,
    /// Audio covered by final output, in milliseconds.
    pub processed_ms: i64,
}
