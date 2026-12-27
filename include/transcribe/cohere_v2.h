/*
 * include/transcribe/cohere_v2.h - Cohere Transcribe 2 family surface:
 * target-speaker transcription through a sidecar.
 *
 * Includes transcribe.h; safe to include in C or C++ TUs.
 *
 * A target-speaker sidecar is a separate GGUF v3 file
 * (general.architecture = "cohere_v2_ts_adapter") attached to one loaded
 * cohere-transcribe-2.0-nano model. transcribe_cohere_v2_ts_run then
 * transcribes one recording once per speaker row: every row hears the same
 * audio and comes back with only what its own speaker said.
 *
 * transcribe_run and transcribe_run_batch never use the sidecar. With one
 * attached they build the same graphs and return the same bits as without.
 *
 * Every struct here starts with struct_size: call its _init function first.
 */

#ifndef TRANSCRIBE_COHERE_V2_H
#define TRANSCRIBE_COHERE_V2_H

#include "transcribe.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Speaker rows one run takes. */
#define TRANSCRIBE_COHERE_V2_TS_MAX_ROWS    8
/* Samples one run takes (30 s at 16 kHz). Longer audio is rejected, never cut. */
#define TRANSCRIBE_COHERE_V2_TS_MAX_SAMPLES 480000
/* Floats in one enrollment vector. */
#define TRANSCRIBE_COHERE_V2_TS_EMBED_DIM   768

struct transcribe_cohere_v2_ts_attach_params {
    uint64_t     struct_size;
    /* SHA-256 (64 lowercase hex digits) of the loaded model file, when the
     * caller has already verified it. NULL: the library reads and hashes the
     * file once per model, a few seconds for the Q8_0 nano. */
    const char * base_sha256;
};

/* What is attached. The strings live until the next attach or detach. */
struct transcribe_cohere_v2_ts_info {
    uint64_t     struct_size;
    bool         attached;
    uint32_t     step;           /* training step of the weights */
    const char * variant;        /* "sub_kernel", "sub_kernel_ln", "cohere_ts" or "cohere_ts_v2"; NULL = none */
    const char * profile;        /* "f32", "f16" or "q8_0"; NULL = none */
    const char * weights_source; /* "raw" or "ema"; NULL = none */
    /* Encoder blocks that run once for all rows, before any speaker
     * conditioning: 0, 4, 8 or 12. More makes further rows cheaper. */
    uint32_t     fork_layer;
    bool         neg_enroll; /* the sidecar makes use of neg_query */
};

/*
 * One recording and its speaker rows. Every pointer is borrowed for the call.
 * The rows share one audio clock: sample 0 is time 0 for all of them.
 */
struct transcribe_cohere_v2_ts_params {
    uint64_t                  struct_size;
    /* 16 kHz mono, 320 to TRANSCRIBE_COHERE_V2_TS_MAX_SAMPLES samples. */
    const float *             pcm;
    int32_t                   n_samples;
    int32_t                   n_rows; /* 1 to TRANSCRIBE_COHERE_V2_TS_MAX_ROWS */
    /* Where pcm[0] sits in the caller's recording: added to every time. */
    int64_t                   start_sample;
    /* n_rows different ids, handed back in the results. NULL = 0, 1, ... */
    const int32_t *           row_ids;
    /* Who speaks when: [n_rows][n_activity_frames], row after row, one
     * probability in [0, 1] per frame. Speakers are independent: a frame may
     * sum to 0 or to more than 1. */
    const float *             activity;
    int32_t                   n_activity_frames;
    /* 80: exactly transcribe_cohere_v2_ts_n_frames(n_samples) frames.
     * 10: exactly n_samples / 160 frames, averaged by eights into 80 ms ones
     * (a last partial group counts its missing frames as 0). */
    int32_t                   activity_frame_ms;
    /* Enrollment vectors [n_rows][TRANSCRIBE_COHERE_V2_TS_EMBED_DIM] from
     * transcribe_cohere_v2_ts_solo_embedding: unit length, or all zero for a
     * speaker without one. NULL = nobody has one. */
    const float *             query;
    /* "en" or NULL (= "en"): the only prompt the sidecars are trained on. */
    const char *              language;
    /* As transcribe_run_params::timestamps: AUTO gives words and token rows. */
    transcribe_timestamp_kind timestamps;
    /* Whom each row is NOT: vectors like `query`, one per row and all zero for
     * none, from another speaker of the recording (of several: their mean,
     * scaled back to unit length). A sidecar trained for it (info.neg_enroll)
     * subtracts a learned share of it from the row's query; a row without a
     * query, and any other sidecar, ignores it. NULL = none. */
    const float *             neg_query;
};

/* One row's result beyond its text. */
struct transcribe_cohere_v2_ts_row {
    uint64_t struct_size;
    int32_t  row_id;
    /* TRANSCRIBE_OK; TRANSCRIBE_ERR_OUTPUT_TRUNCATED when cap_hit; or
     * TRANSCRIBE_ERR_OUTPUT_REPETITION when the transcript began to loop. The
     * loop's repeats are then dropped, whatever this speaker said after it is
     * missing, and neither eos_hit nor cap_hit is set. */
    int32_t  status;
    /* The presence head's probability that this speaker talks in the clip.
     * A trained score, not a decision: the caller picks the threshold. */
    float    presence_prob;
    /* How far the decoder's first step prefers "nothing to transcribe" over
     * the audio: null score minus the log-sum-exp of the audio scores at the
     * last prompt token, averaged over the 32 cross-attention heads. */
    float    null_logit_margin;
    bool     eos_hit; /* the transcript ended by itself */
    bool     cap_hit; /* it hit the length limit first */
    /* The smallest of those 32 margins: the head that least prefers "nothing".
     * Above 0, every head prefers it. */
    float    null_logit_margin_min;
};

TRANSCRIBE_API void transcribe_cohere_v2_ts_attach_params_init(struct transcribe_cohere_v2_ts_attach_params * params);
TRANSCRIBE_API void transcribe_cohere_v2_ts_info_init(struct transcribe_cohere_v2_ts_info * out);
TRANSCRIBE_API void transcribe_cohere_v2_ts_params_init(struct transcribe_cohere_v2_ts_params * params);
TRANSCRIBE_API void transcribe_cohere_v2_ts_row_init(struct transcribe_cohere_v2_ts_row * out);

/*
 * Attach the sidecar at `path` (UTF-8) to `model`, replacing an attached one.
 * params may be NULL for defaults. The whole file is checked before anything
 * is allocated for it; on any failure the model keeps what it had and stays
 * usable. Runs already under way keep the sidecar they started with.
 *
 *   UNSUPPORTED_ARCH      the model is not cohere_v2
 *   FILE_NOT_FOUND        the file cannot be read
 *   GGUF                  damaged file, or tensors / metadata off the contract
 *   UNSUPPORTED_VARIANT   a variant, kernel norm or frame policy this library
 *                         does not run (e.g. the pilots' GroupNorm kernel)
 *   INVALID_ARG           bad arguments, or a sidecar for another base model
 */
TRANSCRIBE_API transcribe_status
transcribe_cohere_v2_ts_attach(struct transcribe_model *                            model,
                               const char *                                         path,
                               const struct transcribe_cohere_v2_ts_attach_params * params);

/* Drop the sidecar, if any. */
TRANSCRIBE_API transcribe_status transcribe_cohere_v2_ts_detach(struct transcribe_model * model);

TRANSCRIBE_API transcribe_status transcribe_cohere_v2_ts_get_info(const struct transcribe_model *       model,
                                                                  struct transcribe_cohere_v2_ts_info * out);

/* 80 ms frames in n_samples of audio: ceil((n_samples / 160) / 8), 0 below 160. */
TRANSCRIBE_API int transcribe_cohere_v2_ts_n_frames(int n_samples);

/*
 * Enrollment vector of a clip where only this speaker talks, away from the
 * audio to be transcribed. Runs the frontend and the first encoder block.
 * Needs an attached sidecar (it holds the training mean). At least 4,000
 * samples (0.25 s, else INPUT_TOO_SHORT); audio past 8 s is ignored. Writes
 * TRANSCRIBE_COHERE_V2_TS_EMBED_DIM floats. Does not touch the session's
 * results.
 */
TRANSCRIBE_API transcribe_status transcribe_cohere_v2_ts_solo_embedding(struct transcribe_session * session,
                                                                        const float *               pcm,
                                                                        int                         n_samples,
                                                                        float *                     out);

/*
 * Transcribe one recording once per speaker row, as one group. Afterwards
 * transcribe_batch_*(session, i) reads row i's text, segments, words, tokens
 * and timings, transcribe_cohere_v2_ts_get_row its other scores. The
 * single-result accessors stay empty.
 *
 * All or nothing: after an error or an abort the session holds no result. A
 * rejected argument leaves the previous result in place.
 *
 *   INVALID_ARG           also: no sidecar attached
 *   INPUT_TOO_SHORT       below 320 samples
 *   INPUT_TOO_LONG        above TRANSCRIBE_COHERE_V2_TS_MAX_SAMPLES
 *   UNSUPPORTED_LANGUAGE  anything but English
 */
TRANSCRIBE_API transcribe_status transcribe_cohere_v2_ts_run(struct transcribe_session *                   session,
                                                             const struct transcribe_cohere_v2_ts_params * params);

/* Row i of the last transcribe_cohere_v2_ts_run; INVALID_ARG when there is none. */
TRANSCRIBE_API transcribe_status transcribe_cohere_v2_ts_get_row(const struct transcribe_session *    session,
                                                                 int                                  i,
                                                                 struct transcribe_cohere_v2_ts_row * out);

#ifdef __cplusplus
}
#endif

#endif /* TRANSCRIBE_COHERE_V2_H */
