// arch/cohere_v2/ts_adapter.h - the attached target-speaker sidecar: its
// weights on the backend, the host-side request inputs, and the pieces it adds
// to the encoder graph.
//
// INTERNAL to src/arch/cohere_v2/. The conditioned encoder runs G speaker rows
// over the V = ceil(L / 8) valid frames only: the padding frame the stock graph
// masks everywhere is cut off after the subsampler, which changes no valid
// frame and leaves nothing to mask. Contract: "valid_v1".
//
// Two activity masks travel through the graph. `a` is the caller's and stays
// as given: it weighs the pooling and the presence features. The four STNO
// channels m = [(1-a)u, au, (1-a)(1-u), a(1-u)] (silence, target, non-target,
// overlap; u = nobody else speaks) start from `a` and are refined on the way
// up.
//
// Below the sidecar's fork layer there is one row, the audio, which no speaker
// touches; TsGraph::at_fork makes the G rows out of it.

#pragma once

#include "cohere_v2.h"
#include "ts_sidecar.h"

#include <array>
#include <functional>
#include <string>
#include <vector>

struct ggml_cgraph;

namespace transcribe::cohere_v2 {

constexpr int kTsHeads     = 32;                                // decoder layers x cross-attention heads
constexpr int kTsStnoChans = 4;
constexpr int kTsMaskTaps  = 5;                                 // width of the kernel's mask convolution
constexpr int kTsMaskIn    = kTsMaskTaps * (kTsStnoChans + 1);  // its inputs, unfolded: 5 taps x (STNO + delta)

// The weights of one attached sidecar. Immutable after ts_create_adapter;
// runs share it through a shared_ptr, so it outlives a detach mid-run.
struct TsAdapter {
    struct Linear {
        ggml_tensor * w = nullptr;
        ggml_tensor * b = nullptr;
    };

    struct Kernel {
        Linear audio_in, mask_in, solo_film, dw1, pw1, norm1, dw2, pw2, norm2, out_proj;
    };

    struct SoloInject {
        Linear fc1, fc2;
        float  scale = 0.0f;  // tanh(gate)
    };

    struct CrossSpeaker {
        Linear norm, q, k, v, out;
        float  scale = 0.0f;      // tanh(gate)
        Linear ffn_norm, ffn_gate, ffn_up, ffn_down;
        float  ffn_scale = 0.0f;  // tanh(gate)
    };

    struct Refiner {
        Linear norm, act, solo_k, enc_k;
        float  sim_scale = 0.0f;
        float  blend     = 0.0f;  // sigmoid(gate)
    };

    TsLayout    layout     = TsKind::K;
    float       neg_lambda = 0.0f;  // layout.contrast: share of the other speaker's vector to subtract
    std::string variant, profile, weights_source;
    uint32_t    step = 0;

    std::vector<float> solo_mean;  // [768], host
    Linear             presence1, presence2, null_bias1, null_bias2;
    Kernel             kernel;     // K, V

    // Per encoder layer, empty (null weights) where the layout has none.
    std::vector<ggml_tensor *> fddt;  // T, V: [4, 2 * 768], scale rows then shift rows
    std::vector<SoloInject>    solo;
    std::vector<CrossSpeaker>  cross;
    std::vector<Refiner>       refine;

    // Per decoder layer: the raw key and value every speaker's cross-attention
    // may turn to instead of the audio, [128, 1, 8].
    std::vector<ggml_tensor *>  null_k, null_v;
    std::array<float, kTsHeads> null_logit_bias{};  // [layer][head]

    ggml_context *        ctx    = nullptr;
    ggml_backend_buffer_t buffer = nullptr;

    TsAdapter() = default;
    ~TsAdapter();
    TsAdapter(const TsAdapter &)             = delete;
    TsAdapter & operator=(const TsAdapter &) = delete;
};

// Uploads a parsed sidecar. promote_f16: store F16 matrices as F32, as the
// base model's are on the CPU. Null when out of memory.
std::shared_ptr<const TsAdapter> ts_create_adapter(const TsSidecar & file, ggml_backend_t backend, bool promote_f16);

// ---------------------------------------------------------------------------
// Request inputs
// ---------------------------------------------------------------------------

// 80 ms frames of n mel frames (= n_samples / 160).
inline int ts_n_frames(int n_mel_valid) {
    return (n_mel_valid + 7) / 8;
}

// 10 ms values -> [n80] means of eight, missing ones counted as 0.
void ts_activity_to_80ms(const float * a10, int n10, int n80, float * a80);

// How surely nobody but row g speaks: u[g] is the product of 1 - a over the
// other rows, as prefix times suffix. No division by 1 - a[g], so rows at
// exactly 1 are exact zeros for the others and stay finite. a, u: [G][V].
void ts_others_silent(const float * a, int G, int V, float * u);

// The same in a graph, from 1 - a: [1, V, G] in and out.
ggml_tensor * ts_others_silent(ggml_context * ctx, ggml_tensor * not_a);

// Per 80 ms frame, how much of it the enrollment recipe (nano_block0_vad_v1)
// hears speech in.
std::vector<float> ts_solo_weights(const float * pcm, size_t n_samples);

// The enrollment the network sees: `query` less neg_lambda times `neg`, or zero
// where `query` is. Both [G][768]; rows of zeros stand for "no such vector".
// Without layout.contrast, or without `neg` (null), `query` stays as it is.
void ts_apply_contrast(const TsAdapter & ad, int G, const float * neg, float * query);

// The host-side inputs of one conditioned encoder run.
struct TsInputs {
    int                G = 0;
    int                V = 0;
    std::vector<float> stno;      // [G][V][4]
    std::vector<float> mask_in;   // [G][V][25]
    std::vector<float> query;     // [G][768]
    std::vector<float> enrolled;  // [G]: 1 where the query is not zero
    std::vector<float> pool;      // [G][V]: weights summing to 1
    std::vector<float> stats;     // [G][4]: mean, max, share above 0.3, |query|

    // activity [G][V] in [0, 1]; query [G][768], after ts_apply_contrast.
    TsInputs(int G, int V, const float * activity, const float * query);
};

// ---------------------------------------------------------------------------
// Encoder graph
// ---------------------------------------------------------------------------

struct TsGraph {
    using Keep = std::function<void(ggml_tensor *, const std::string &)>;

    // Creates the graph inputs. `keep` receives the parity dumps (may be null).
    TsGraph(ggml_context * ctx, const TsAdapter & ad, int G, int V, Keep keep);

    // x [768, V, G] throughout.
    ggml_tensor * at_fork(ggml_tensor * x);  // G equal rows, before block fork_layer
    // Around the blocks from fork_layer up.
    ggml_tensor * before_block(int il, ggml_tensor * x);
    ggml_tensor * after_block(int il, ggml_tensor * x);
    // From the final norm's output: presence logits [1, G] and null-bias
    // deltas [32, G].
    void          readouts(ggml_tensor * fin);

    void upload(const TsInputs & in) const;

    ggml_tensor * presence = nullptr;
    ggml_tensor * delta    = nullptr;

  private:
    ggml_tensor * linear(ggml_tensor * x, const TsAdapter::Linear & l) const;
    ggml_tensor * layer_norm(ggml_tensor * x, const TsAdapter::Linear & l) const;
    ggml_tensor * dw_conv(ggml_tensor * x, const TsAdapter::Linear & l) const;
    ggml_tensor * cross_speaker(ggml_tensor * x, const TsAdapter::CrossSpeaker & c) const;
    ggml_tensor * stno_of(ggml_tensor * a) const;
    void          dump(ggml_tensor * t, const std::string & name) const;

    ggml_context *    ctx_;
    const TsAdapter & ad_;
    int64_t           G_, V_;
    Keep              keep_;
    ggml_tensor *     stno_;  // the current mask, [4, V, G]
    // Inputs.
    ggml_tensor *     in_stno_     = nullptr;
    ggml_tensor *     in_mask_     = nullptr;  // [25, V, G]
    ggml_tensor *     in_query_    = nullptr;  // [768, G]
    ggml_tensor *     in_enrolled_ = nullptr;  // [1, 1, G], for the refiners
    ggml_tensor *     in_pool_     = nullptr;  // [V, 1, G]
    ggml_tensor *     in_stats_    = nullptr;  // [4, G]
};

}  // namespace transcribe::cohere_v2
