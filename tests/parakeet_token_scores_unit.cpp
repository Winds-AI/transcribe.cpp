// parakeet_token_scores_unit.cpp - p, entropy and margin on the tokens each
// Parakeet decoder emits. The heads are toys wired so that a frame of encoder
// output IS that step's token logits, so every score has a known answer.

#include "arch/parakeet/decoder.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace pk = transcribe::parakeet;

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

constexpr int V     = 5;  // four tokens + blank
constexpr int BLANK = V - 1;

struct Want {
    int    id;
    int    frame;  // whose logits the token is scored on
    double prob;
    double entropy;
    double margin;
};

Want want(const std::vector<float> & enc, int frame, int id) {
    const float * x = enc.data() + static_cast<size_t>(frame) * V;
    double        z = 0.0, h = 0.0, other = -1e30;
    for (int i = 0; i < V; ++i) {
        z += std::exp(static_cast<double>(x[i]));
        other = i == id ? other : std::max(other, static_cast<double>(x[i]));
    }
    for (int i = 0; i < V; ++i) {
        const double q = std::exp(static_cast<double>(x[i])) / z;
        h -= q * std::log(q);
    }
    return { id, frame, std::exp(static_cast<double>(x[id])) / z, h, x[id] - other };
}

void check_tokens(const std::vector<pk::TdtToken> & got, const std::vector<Want> & wanted, bool ctc) {
    CHECK(got.size() == wanted.size());
    for (size_t i = 0; i < std::min(got.size(), wanted.size()); ++i) {
        const pk::TdtToken & t = got[i];
        const Want &         w = wanted[i];
        CHECK(t.id == w.id);
        CHECK(std::fabs(t.entropy - w.entropy) < 1e-5);
        CHECK(std::fabs(t.margin - w.margin) < 1e-5);
        // The transducers' p is the same entropy, scaled to [0, 1].
        CHECK(std::fabs(t.p - (ctc ? w.prob : 1.0 - w.entropy / std::log(static_cast<double>(V)))) < 1e-5);
    }
}

ggml_tensor * filled(ggml_context * ctx, int64_t ne0, int64_t ne1) {
    return ne1 > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1) : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
}

// A predictor that always outputs 0 and a joint that passes the encoder frame
// through (relu, so test logits are kept >= 0). n_dur extra outputs stay 0.
void make_transducer(pk::HostDecoderWeights & w, pk::HostHeadKind kind, const std::vector<int32_t> & durations) {
    constexpr int H       = 2;
    const int     joint_n = V + static_cast<int>(durations.size());
    w.head_kind           = kind;
    w.tdt_durations       = durations;
    w.tdt_max_symbols     = 1;  // one token per frame
    w.blank_id            = BLANK;
    w.n_vocab             = V - 1;

    const auto alloc = [](ggml_context *& ctx, ggml_backend_t & be) {
        be = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        ggml_init_params ip{};
        ip.mem_size = ggml_tensor_overhead() * 8;
        ip.no_alloc = true;
        ctx         = ggml_init(ip);
    };

    pk::HostPredictor & p = w.predictor;
    p.pred_hidden         = H;
    p.pred_vocab          = V;
    p.embed_w.assign(static_cast<size_t>(V) * H, 0.0f);
    p.lstm.resize(1);
    alloc(p.lstm_w_ctx, p.lstm_w_backend);
    p.lstm[0].g_Wx = filled(p.lstm_w_ctx, H, 4 * H);
    p.lstm[0].g_Wh = filled(p.lstm_w_ctx, H, 4 * H);
    p.lstm[0].g_b  = filled(p.lstm_w_ctx, 4 * H, 0);
    p.lstm_w_buf   = ggml_backend_alloc_ctx_tensors(p.lstm_w_ctx, p.lstm_w_backend);
    ggml_backend_buffer_clear(p.lstm_w_buf, 0);
    p.lstm_ready = true;

    pk::HostJoint & j = w.joint;
    j.d_enc           = V;
    j.pred_hidden     = H;
    j.joint_h         = V;
    j.joint_n         = joint_n;
    j.activation      = "relu";
    alloc(j.w_ctx, j.w_backend);
    j.g_enc_w  = filled(j.w_ctx, V, V);
    j.g_enc_b  = filled(j.w_ctx, V, 0);
    j.g_pred_w = filled(j.w_ctx, H, V);
    j.g_pred_b = filled(j.w_ctx, V, 0);
    j.gw_w     = filled(j.w_ctx, V, joint_n);
    j.gw_b     = filled(j.w_ctx, joint_n, 0);
    j.w_buf    = ggml_backend_alloc_ctx_tensors(j.w_ctx, j.w_backend);
    ggml_backend_buffer_clear(j.w_buf, 0);
    const float one = 1.0f;
    for (size_t i = 0; i < V; ++i) {
        ggml_backend_tensor_set(j.g_enc_w, &one, i * (V + 1) * sizeof(float), sizeof(float));
        ggml_backend_tensor_set(j.gw_w, &one, i * (V + 1) * sizeof(float), sizeof(float));
    }
    j.w_ready = true;
}

// Sure of 1; blank; 2 with 3 close behind; 0 with blank close behind.
const std::vector<float> k_frames = {
    0.0f, 9.0f, 0.5f, 0.0f, 1.0f,  //
    1.0f, 0.0f, 0.0f, 0.0f, 6.0f,  //
    0.0f, 0.0f, 3.0f, 2.9f, 1.0f,  //
    4.0f, 0.0f, 0.0f, 0.0f, 3.5f,  //
};

void test_transducers() {
    const std::vector<Want> wanted = { want(k_frames, 0, 1), want(k_frames, 2, 2), want(k_frames, 3, 0) };
    {
        pk::HostDecoderWeights w;
        make_transducer(w, pk::HostHeadKind::TDT, { 1 });
        std::vector<pk::TdtToken> out;
        CHECK(pk::decode_tdt_greedy(w, k_frames.data(), 4, V, 1, out) == TRANSCRIBE_OK);
        check_tokens(out, wanted, false);
    }
    pk::HostDecoderWeights w;
    make_transducer(w, pk::HostHeadKind::RNNT, {});
    std::vector<pk::TdtToken> out;
    CHECK(pk::decode_rnnt_greedy(w, k_frames.data(), 4, V, 1, out) == TRANSCRIBE_OK);
    check_tokens(out, wanted, false);

    // Streaming, two frames at a time.
    out.clear();
    pk::LstmState state;
    state.reset(1, 2);
    int last = -1;
    for (int t = 0; t < 4; t += 2) {
        CHECK(pk::decode_rnnt_greedy_streaming(w, k_frames.data() + static_cast<size_t>(t) * V, 2, V, state, last, t, 1,
                                               out) == TRANSCRIBE_OK);
    }
    check_tokens(out, wanted, false);
}

// Token 1 is held for three frames and scored on the middle, surest one.
void test_ctc() {
    const std::vector<float> enc = {
        0.0f, 2.0f, 1.0f, 0.0f, 1.5f,  //
        0.0f, 7.0f, 1.0f, 0.0f, 0.0f,  //
        0.0f, 3.0f, 2.5f, 0.0f, 0.0f,  //
        0.0f, 0.0f, 0.0f, 0.0f, 5.0f,  //
        0.0f, 0.0f, 0.2f, 1.0f, 0.9f,  //
    };
    pk::HostDecoderWeights w;
    w.head_kind          = pk::HostHeadKind::CTC;
    w.blank_id           = BLANK;
    w.ctc_head.n_classes = V;
    w.ctc_head.blank_id  = BLANK;
    w.ctc_head.d_enc     = V;
    w.ctc_head.weight.assign(static_cast<size_t>(V) * V, 0.0f);
    w.ctc_head.bias.assign(V, 0.0f);
    for (size_t i = 0; i < V; ++i) {
        w.ctc_head.weight[i * (V + 1)] = 1.0f;
    }
    std::vector<pk::TdtToken> out;
    CHECK(pk::decode_ctc_greedy(w, enc.data(), 5, V, 1, out) == TRANSCRIBE_OK);
    check_tokens(out, { want(enc, 1, 1), want(enc, 4, 3) }, true);
    CHECK(!out.empty() && out[0].step_at_emit == 0);
}

}  // namespace

int main() {
    test_transducers();
    test_ctc();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return EXIT_FAILURE;
    }
    std::printf("parakeet_token_scores_unit: OK\n");
    return EXIT_SUCCESS;
}
