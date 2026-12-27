// arch/cohere_v2/ts_adapter.cpp - see ts_adapter.h. "P" cites the PyTorch
// reference the weights are trained with (class names of its CohereTSV2).

#include "ts_adapter.h"

#include "transcribe-debug.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace transcribe::cohere_v2 {

namespace {

constexpr int   kD       = 768;
constexpr int   kHidden  = 256;    // layer-0 kernel
constexpr int   kCsaHd   = 96;     // 8 heads
constexpr int   kSimDim  = 64;
constexpr float kNormEps = 1e-5f;  // torch LayerNorm
constexpr float kNoQuery = 1e-3f;  // a shorter enrollment vector counts as none

double norm768(const float * x) {
    double sq = 0.0;
    for (int d = 0; d < kD; ++d) {
        sq += static_cast<double>(x[d]) * x[d];
    }
    return std::sqrt(sq);
}

}  // namespace

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

TsAdapter::~TsAdapter() {
    if (buffer != nullptr) {
        safe_buffer_free(buffer);
    }
    if (ctx != nullptr) {
        ggml_free(ctx);
    }
}

std::shared_ptr<const TsAdapter> ts_create_adapter(const TsSidecar & file, ggml_backend_t backend, bool promote_f16) {
    auto ad            = std::make_shared<TsAdapter>();
    ad->layout         = file.layout;
    ad->variant        = file.variant;
    ad->profile        = file.profile_name;
    ad->weights_source = file.weights_source;
    ad->step           = file.step;

    ggml_init_params ip{};
    ip.mem_size = (file.tensors.size() + 1) * ggml_tensor_overhead() + 256;
    ip.no_alloc = true;
    ad->ctx     = ggml_init(ip);
    if (ad->ctx == nullptr) {
        return nullptr;
    }

    // Declare first, then allocate one buffer, then fill.
    std::vector<std::pair<ggml_tensor *, std::string>> uploads;
    auto tensor = [&](const std::string & name, std::initializer_list<int64_t> ne) {
        ggml_type type = file.at(name).spec.type;
        if (type == GGML_TYPE_F16 && promote_f16) {
            type = GGML_TYPE_F32;
        }
        ggml_tensor * t = ggml_new_tensor(ad->ctx, type, static_cast<int>(ne.size()), ne.begin());
        ggml_set_name(t, name.c_str());
        uploads.emplace_back(t, name);
        return t;
    };
    // A weight [in, out] and its bias [out]. Singleton convolution axes are
    // dropped: a kernel-1 conv is a matmul, and [taps, 1, C] is ssm_conv's
    // [taps, C].
    auto linear = [&](const std::string & stem, int64_t in, int64_t out) {
        TsAdapter::Linear l;
        l.w = tensor(stem + ".weight", { in, out });
        l.b = tensor(stem + ".bias", { out });
        return l;
    };
    auto norm = [&](const std::string & stem, int64_t n) {
        TsAdapter::Linear l;
        l.w = tensor(stem + ".weight", { n });
        l.b = tensor(stem + ".bias", { n });
        return l;
    };
    auto host = [&](const std::string & name) {
        const auto &       t = file.at(name);
        std::vector<float> v(t.nbytes / sizeof(float));  // F32 in every profile
        std::memcpy(v.data(), t.data, t.nbytes);
        return v;
    };

    ad->solo_mean  = host("enc.ts.solo_emb_mean");
    ad->presence1  = linear("enc.ts.presence.fc1", 1540, 192);
    ad->presence2  = linear("enc.ts.presence.fc2", 192, 1);
    ad->null_bias1 = linear("enc.ts.null_bias.fc1", 1537, 128);
    ad->null_bias2 = linear("enc.ts.null_bias.fc2", 128, kTsHeads);
    for (int j = 0; j < 4; ++j) {
        const std::string p = "dec.ts.null_kv." + std::to_string(j) + ".";
        ad->null_k.push_back(tensor(p + "null_k", { 128, 1, 8 }));
        ad->null_v.push_back(tensor(p + "null_v", { 128, 1, 8 }));
        const auto b = host(p + "null_logit_bias");
        std::copy(b.begin(), b.end(), ad->null_logit_bias.begin() + 8 * j);
    }
    if (ad->layout.contrast) {
        ad->neg_lambda = 1.0f / (1.0f + std::exp(-host("enc.ts.enr_contrast.raw_lambda")[0]));
    }
    if (ad->layout.kind != TsKind::T) {
        const std::string   p = "enc.ts.sub_kernel.";
        TsAdapter::Kernel & k = ad->kernel;
        k.audio_in            = linear(p + "audio_in", kD, kHidden);
        k.mask_in             = linear(p + "mask_in", kTsMaskIn, kHidden);
        k.solo_film           = linear(p + "solo_film", kD, 2 * kHidden);
        k.dw1                 = linear(p + "dw1", 7, kHidden);
        k.pw1                 = linear(p + "pw1", kHidden, kHidden);
        k.norm1               = norm(p + "norm1", kHidden);
        k.dw2                 = linear(p + "dw2", 7, kHidden);
        k.pw2                 = linear(p + "pw2", kHidden, kHidden);
        k.norm2               = norm(p + "norm2", kHidden);
        k.out_proj            = linear(p + "out_proj", kHidden, 2 * kD);
    }
    if (ad->layout.kind != TsKind::K) {
        ad->fddt.resize(24);
        ad->solo.resize(24);
        ad->cross.resize(24);
        ad->refine.resize(24);
        for (int i = ad->layout.fork_layer; i < 24; ++i) {
            ad->fddt[i] = ggml_new_tensor_2d(ad->ctx, GGML_TYPE_F32, kTsStnoChans, 2 * kD);
        }
        for (int i : ts_solo_layers(ad->layout)) {
            const std::string       p = "enc.ts.solo_inj." + std::to_string(i) + ".";
            TsAdapter::SoloInject & s = ad->solo[i];
            s.fc1                     = linear(p + "fc1", kD, 256);
            s.fc2                     = linear(p + "fc2", 256, 2 * kD);
            s.scale                   = std::tanh(host(p + "gate")[0]);
        }
        for (int i : ts_csa_layers(ad->layout)) {
            const std::string         p = "enc.ts.cross." + std::to_string(i) + ".";
            const std::string         f = "enc.ts.cross_ffn." + std::to_string(i) + ".";
            TsAdapter::CrossSpeaker & c = ad->cross[i];
            c.norm                      = norm(p + "norm", kD);
            c.q                         = linear(p + "q", kD, kD);
            c.k                         = linear(p + "k", kD, kD);
            c.v                         = linear(p + "v", kD, kD);
            c.out                       = linear(p + "out", kD, kD);
            c.scale                     = std::tanh(host(p + "gate")[0]);
            c.ffn_norm                  = norm(f + "norm", kD);
            c.ffn_gate                  = linear(f + "gate_proj", kD, 1024);
            c.ffn_up                    = linear(f + "up_proj", kD, 1024);
            c.ffn_down                  = linear(f + "down_proj", 1024, kD);
            c.ffn_scale                 = std::tanh(host(f + "gate")[0]);
        }
        for (int i : ts_ref_layers(ad->layout)) {
            const std::string    p = "enc.ts.refine." + std::to_string(i) + ".";
            TsAdapter::Refiner & r = ad->refine[i];
            r.norm                 = norm(p + "norm", kD);
            r.act                  = linear(p + "act", kD, 1);
            r.solo_k               = linear(p + "solo_k", kD, kSimDim);
            r.enc_k                = linear(p + "enc_k", kD, kSimDim);
            r.sim_scale            = host(p + "sim_scale")[0];
            r.blend                = 1.0f / (1.0f + std::exp(-host(p + "gate")[0]));
        }
    }

    ad->buffer = ggml_backend_alloc_ctx_tensors(ad->ctx, backend);
    if (ad->buffer == nullptr) {
        return nullptr;
    }
    ggml_backend_buffer_set_usage(ad->buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<float> f32;
    for (const auto & [t, name] : uploads) {
        const auto & src = file.at(name);
        if (src.spec.type == t->type) {
            ggml_backend_tensor_set(t, src.data, 0, src.nbytes);
            continue;
        }
        std::vector<ggml_fp16_t> f16(src.nbytes / sizeof(ggml_fp16_t));
        std::memcpy(f16.data(), src.data, src.nbytes);
        f32.resize(f16.size());
        ggml_fp16_to_fp32_row(f16.data(), f32.data(), static_cast<int64_t>(f16.size()));
        ggml_backend_tensor_set(t, f32.data(), 0, f32.size() * sizeof(float));
    }
    // FDDT tables are stored channel by channel ([768, 4]); the graph wants
    // the four channels of one feature side by side.
    for (size_t i = static_cast<size_t>(ad->layout.fork_layer); i < ad->fddt.size(); ++i) {
        const std::string p = "enc.ts.fddt." + std::to_string(i) + ".";
        const auto        w = host(p + "weight");
        const auto        b = host(p + "bias");
        f32.resize(static_cast<size_t>(kTsStnoChans) * 2 * kD);
        for (int c = 0; c < kTsStnoChans; ++c) {
            for (int d = 0; d < kD; ++d) {
                f32[d * kTsStnoChans + c]        = w[c * kD + d];
                f32[(kD + d) * kTsStnoChans + c] = b[c * kD + d];
            }
        }
        ggml_backend_tensor_set(ad->fddt[i], f32.data(), 0, f32.size() * sizeof(float));
    }
    return ad;
}

// ---------------------------------------------------------------------------
// Request inputs
// ---------------------------------------------------------------------------

void ts_activity_to_80ms(const float * a10, int n10, int n80, float * a80) {
    for (int t = 0; t < n80; ++t) {
        float x[8] = {};
        for (int i = 8 * t; i < std::min(8 * t + 8, n10); ++i) {
            x[i - 8 * t] = a10[i];
        }
        // Added in pairs, as numpy's mean does for the training masks.
        a80[t] = (((x[0] + x[1]) + (x[2] + x[3])) + ((x[4] + x[5]) + (x[6] + x[7]))) / 8.0f;
    }
}

void ts_others_silent(const float * a, int G, int V, float * u) {
    const size_t n = static_cast<size_t>(V);
    for (size_t t = 0; t < n; ++t) {
        float before = 1.0f, after = 1.0f;
        for (size_t g = 0; g < static_cast<size_t>(G); ++g) {
            u[g * n + t] = before;
            before *= 1.0f - a[g * n + t];
        }
        for (size_t g = static_cast<size_t>(G); g-- > 0;) {
            u[g * n + t] *= after;
            after *= 1.0f - a[g * n + t];
        }
    }
}

ggml_tensor * ts_others_silent(ggml_context * ctx, ggml_tensor * not_a) {
    const int64_t V = not_a->ne[1], G = not_a->ne[2];
    if (G == 1) {
        return ggml_scale_bias(ctx, not_a, 0.0f, 1.0f);
    }
    auto row = [&](int64_t g) {
        return ggml_view_2d(ctx, not_a, 1, V, not_a->nb[1], static_cast<size_t>(g) * not_a->nb[2]);
    };
    // Null stands for an empty product.
    auto times = [&](ggml_tensor * p, ggml_tensor * q) {
        return p == nullptr ? q : q == nullptr ? p : ggml_mul(ctx, p, q);
    };
    std::vector<ggml_tensor *> after(static_cast<size_t>(G), nullptr);
    for (int64_t g = G - 1; g > 0; --g) {
        after[static_cast<size_t>(g - 1)] = times(after[static_cast<size_t>(g)], row(g));
    }
    ggml_tensor * before = nullptr;
    ggml_tensor * u      = nullptr;
    for (int64_t g = 0; g < G; ++g) {
        ggml_tensor * ug = times(before, after[static_cast<size_t>(g)]);
        u                = u == nullptr ? ug : ggml_concat(ctx, u, ug, 2);
        before           = g + 1 < G ? times(before, row(g)) : nullptr;
    }
    return u;
}

std::vector<float> ts_solo_weights(const float * pcm, size_t n_samples) {
    const int          n = static_cast<int>(n_samples / 160);
    std::vector<float> rms(n), e(n), kept;
    for (int i = 0; i < n; ++i) {
        double sum = 0.0;
        for (int k = 0; k < 160; ++k) {
            const double x = pcm[160 * i + k];
            sum += x * x;
        }
        rms[i] = static_cast<float>(std::sqrt(sum / 160.0 + 1e-12));
    }
    // Centered moving sums with zeros past the edges.
    auto window = [n](const std::vector<float> & x, int half, int i) {
        double sum = 0.0;
        for (int k = std::max(0, i - half); k <= std::min(n - 1, i + half); ++k) {
            sum += x[k];
        }
        return sum;
    };
    for (int i = 0; i < n; ++i) {
        e[i] = static_cast<float>(window(rms, 2, i) / 5.0);
        if (e[i] > 1e-4f) {
            kept.push_back(e[i]);
        }
    }
    std::vector<float> loud(n, 0.0f), speech(n, 0.0f);
    if (!kept.empty()) {
        std::sort(kept.begin(), kept.end());
        const double pos = 0.9 * static_cast<double>(kept.size() - 1);  // linear 90th percentile
        const size_t lo  = static_cast<size_t>(pos);
        const size_t hi  = std::min(lo + 1, kept.size() - 1);
        const double p90 = kept[lo] + (pos - static_cast<double>(lo)) * (static_cast<double>(kept[hi]) - kept[lo]);
        const float  thr = static_cast<float>(std::max(0.08 * p90, 2e-4));
        for (int i = 0; i < n; ++i) {
            loud[i] = e[i] > thr ? 1.0f : 0.0f;
        }
        for (int i = 0; i < n; ++i) {
            speech[i] = window(loud, 7, i) > 1.5 ? 1.0f : 0.0f;
        }
    }
    std::vector<float> out(static_cast<size_t>(ts_n_frames(n)));
    ts_activity_to_80ms(speech.data(), n, static_cast<int>(out.size()), out.data());
    return out;
}

// P PosNegEnrollmentContrast.
void ts_apply_contrast(const TsAdapter & ad, int G, const float * neg, float * query) {
    if (!ad.layout.contrast) {
        return;
    }
    for (int g = 0; g < G; ++g) {
        float *       q = query + static_cast<size_t>(g) * kD;
        const float * n = neg == nullptr ? nullptr : neg + static_cast<size_t>(g) * kD;
        if (!(norm768(q) > kNoQuery)) {
            std::fill_n(q, kD, 0.0f);
        } else if (n != nullptr && norm768(n) > kNoQuery) {
            for (int d = 0; d < kD; ++d) {
                q[d] -= ad.neg_lambda * n[d];
            }
        }
    }
}

TsInputs::TsInputs(int G_, int V_, const float * activity, const float * query_) :
    G(G_),
    V(V_),
    stno(static_cast<size_t>(G_) * V_ * kTsStnoChans),
    mask_in(static_cast<size_t>(G_) * V_ * kTsMaskIn),
    query(query_, query_ + static_cast<size_t>(G_) * kD),
    enrolled(G_),
    pool(static_cast<size_t>(G_) * V_),
    stats(static_cast<size_t>(G_) * 4) {
    std::vector<float> silent(pool.size());
    ts_others_silent(activity, G, V, silent.data());
    for (int g = 0; g < G; ++g) {
        const float * a = activity + static_cast<size_t>(g) * V;
        float *       m = stno.data() + static_cast<size_t>(g) * V * kTsStnoChans;
        for (int t = 0; t < V; ++t) {
            const float u = silent[static_cast<size_t>(g) * V + t];
            m[4 * t]      = (1.0f - a[t]) * u;
            m[4 * t + 1]  = a[t] * u;
            m[4 * t + 2]  = (1.0f - a[t]) * (1.0f - u);
            m[4 * t + 3]  = a[t] * (1.0f - u);
        }
        // The kernel's 5-tap mask convolution as a matmul: channel c, tap k
        // at [c * 5 + k], zeros outside the clip. Channel 4 is the change of
        // the activity since the previous frame.
        float * taps = mask_in.data() + static_cast<size_t>(g) * V * kTsMaskIn;
        for (int t = 0; t < V; ++t) {
            for (int k = 0; k < kTsMaskTaps; ++k) {
                const int s = t + k - kTsMaskTaps / 2;
                if (s < 0 || s >= V) {
                    continue;
                }
                float * at = taps + static_cast<size_t>(t) * kTsMaskIn + k;
                for (int c = 0; c < kTsStnoChans; ++c) {
                    at[c * kTsMaskTaps] = m[4 * s + c];
                }
                at[kTsStnoChans * kTsMaskTaps] = s > 0 ? a[s] - a[s - 1] : 0.0f;
            }
        }
        double sum = 0.0, above = 0.0;
        float  peak = 0.0f;
        for (int t = 0; t < V; ++t) {
            sum += a[t];
            above += a[t] > 0.3f;
            peak = std::max(peak, a[t]);
        }
        for (int t = 0; t < V; ++t) {
            pool[static_cast<size_t>(g) * V + t] = static_cast<float>(sum > 0.5 ? a[t] / sum : 1.0 / V);
        }
        stats[4 * g]     = static_cast<float>(sum / V);
        stats[4 * g + 1] = peak;
        stats[4 * g + 2] = static_cast<float>(above / V);
        stats[4 * g + 3] = static_cast<float>(norm768(query.data() + static_cast<size_t>(g) * kD));
        enrolled[g]      = stats[4 * g + 3] > kNoQuery ? 1.0f : 0.0f;
    }
}

// ---------------------------------------------------------------------------
// Encoder graph
// ---------------------------------------------------------------------------

TsGraph::TsGraph(ggml_context * ctx, const TsAdapter & ad, int G, int V, Keep keep) :
    ctx_(ctx),
    ad_(ad),
    G_(G),
    V_(V),
    keep_(std::move(keep)) {
    auto input = [&](const char * name, int64_t n0, int64_t n1, int64_t n2) {
        ggml_tensor * t = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n0, n1, n2);
        ggml_set_name(t, name);
        ggml_set_input(t);
        return t;
    };
    in_query_ = input("ts.query", kD, G, 1);
    in_pool_  = input("ts.pool", V, 1, G);
    in_stats_ = input("ts.stats", 4, G, 1);
    if (ad.layout.kind != TsKind::T) {
        in_mask_ = input("ts.mask_in", kTsMaskIn, V, G);
    }
    if (ad.layout.kind != TsKind::K) {
        in_stno_ = input("ts.stno", kTsStnoChans, V, G);
        if (ad.layout.refiners) {
            in_enrolled_ = input("ts.enrolled", 1, 1, G);
        }
    }
    stno_ = in_stno_;
}

void TsGraph::upload(const TsInputs & in) const {
    auto set = [](ggml_tensor * t, const std::vector<float> & v) {
        if (t != nullptr) {
            ggml_backend_tensor_set(t, v.data(), 0, v.size() * sizeof(float));
        }
    };
    set(in_stno_, in.stno);
    set(in_mask_, in.mask_in);
    set(in_query_, in.query);
    set(in_enrolled_, in.enrolled);
    set(in_pool_, in.pool);
    set(in_stats_, in.stats);
}

void TsGraph::dump(ggml_tensor * t, const std::string & name) const {
    if (keep_) {
        keep_(t, name);
    }
}

ggml_tensor * TsGraph::linear(ggml_tensor * x, const TsAdapter::Linear & l) const {
    return ggml_add(ctx_, ggml_mul_mat(ctx_, l.w, x), l.b);
}

ggml_tensor * TsGraph::layer_norm(ggml_tensor * x, const TsAdapter::Linear & l) const {
    return ggml_add(ctx_, ggml_mul(ctx_, ggml_norm(ctx_, x, kNormEps), l.w), l.b);
}

// Depthwise conv over time, kernel 7, zeros outside the clip: x [256, V, G].
ggml_tensor * TsGraph::dw_conv(ggml_tensor * x, const TsAdapter::Linear & l) const {
    ggml_tensor * xt = ggml_cont(ctx_, ggml_transpose(ctx_, x));  // [V, 256, G]
    xt               = ggml_pad_ext(ctx_, xt, 3, 3, 0, 0, 0, 0, 0, 0);
    return ggml_add(ctx_, ggml_ssm_conv(ctx_, xt, l.w), l.b);     // [256, V, G]
}

// P SubsamplingSpeakerKernelV2: shift and scale the shared audio stream (the
// subsampler's, or a later block's) by who speaks when and by the enrollment.
ggml_tensor * TsGraph::at_fork(ggml_tensor * x) {
    if (ad_.layout.kind == TsKind::T) {
        return x;
    }
    const TsAdapter::Kernel & k  = ad_.kernel;
    // The audio is the same for every row: project it once.
    ggml_tensor *             h0 = ggml_view_2d(ctx_, x, kD, V_, x->nb[1], 0);
    ggml_tensor *             z  = ggml_add(ctx_, linear(in_mask_, k.mask_in), linear(h0, k.audio_in));  // [256, V, G]
    ggml_tensor *             gb = linear(in_query_, k.solo_film);                                       // [512, G]
    ggml_tensor *             g  = ggml_view_3d(ctx_, gb, kHidden, 1, G_, gb->nb[1], gb->nb[1], 0);
    ggml_tensor *             b  = ggml_view_3d(ctx_, gb, kHidden, 1, G_, gb->nb[1], gb->nb[1], kHidden * gb->nb[0]);
    g                            = ggml_scale_bias(ctx_, ggml_tanh(ctx_, ggml_cont(ctx_, g)), 0.1f, 1.0f);
    z                            = ggml_add(ctx_, ggml_mul(ctx_, z, g), ggml_scale(ctx_, ggml_cont(ctx_, b), 0.1f));
    z                            = ggml_silu(ctx_, z);
    dump(z, "ts.kernel.film");
    for (const auto & [dw, norm, pw] : {
             std::array<const TsAdapter::Linear *, 3>{ &k.dw1, &k.norm1, &k.pw1 },
             std::array<const TsAdapter::Linear *, 3>{ &k.dw2, &k.norm2, &k.pw2 }
    }) {
        ggml_tensor * r = ggml_silu(ctx_, layer_norm(dw_conv(z, *dw), *norm));
        z               = ggml_add(ctx_, linear(r, *pw), z);
    }
    dump(z, "ts.kernel.res");
    ggml_tensor * o     = linear(z, k.out_proj);  // [1536, V, G]
    ggml_tensor * gamma = ggml_view_3d(ctx_, o, kD, V_, G_, o->nb[1], o->nb[2], 0);
    ggml_tensor * beta  = ggml_view_3d(ctx_, o, kD, V_, G_, o->nb[1], o->nb[2], kD * o->nb[0]);
    x                   = ggml_add(ctx_, ggml_add(ctx_, x, ggml_mul(ctx_, x, gamma)), beta);
    dump(x, "ts.kernel.out");
    return x;
}

ggml_tensor * TsGraph::before_block(int il, ggml_tensor * x) {
    if (ad_.layout.kind == TsKind::K) {
        return x;
    }
    const std::string id = std::to_string(il);
    // P IdentitySTNOFDDT: x * (m W) + m B, one table per block.
    {
        ggml_tensor * t = ggml_mul_mat(ctx_, ad_.fddt[il], stno_);  // [1536, V, G]
        ggml_tensor * w = ggml_view_3d(ctx_, t, kD, V_, G_, t->nb[1], t->nb[2], 0);
        ggml_tensor * b = ggml_view_3d(ctx_, t, kD, V_, G_, t->nb[1], t->nb[2], kD * t->nb[0]);
        x               = ggml_add(ctx_, ggml_mul(ctx_, x, w), b);
        dump(x, "ts.fddt." + id);
    }
    // P SoloQueryInject: x * (1 + s g) + s b with s = tanh(gate).
    const TsAdapter::SoloInject & s = ad_.solo[il];
    if (s.fc1.w != nullptr) {
        ggml_tensor * gb = linear(ggml_silu(ctx_, linear(in_query_, s.fc1)), s.fc2);  // [1536, G]
        gb               = ggml_scale(ctx_, gb, s.scale);
        ggml_tensor * g  = ggml_view_3d(ctx_, gb, kD, 1, G_, gb->nb[1], gb->nb[1], 0);
        ggml_tensor * b  = ggml_view_3d(ctx_, gb, kD, 1, G_, gb->nb[1], gb->nb[1], kD * gb->nb[0]);
        x                = ggml_add(ctx_, ggml_add(ctx_, x, ggml_mul(ctx_, x, g)), b);
        dump(x, "ts.solo." + id);
    }
    return x;
}

// P GatedCrossSpeakerAttnV2 + GatedSpeakerFFN.
ggml_tensor * TsGraph::cross_speaker(ggml_tensor * x, const TsAdapter::CrossSpeaker & c) const {
    ggml_tensor * n = layer_norm(x, c.norm);
    ggml_tensor * v = linear(n, c.v);
    ggml_tensor * o = v;  // one row attends to itself alone
    if (G_ > 1) {
        // Each frame on its own: the rows are the sequence. No position.
        auto heads = [&](ggml_tensor * t) {
            return ggml_reshape_4d(ctx_, t, kCsaHd, 8, V_, G_);
        };
        // [96, 8, V, G] -> [96, G, 8, V]; the value transposed, [G, 96, 8, V].
        ggml_tensor * Q  = ggml_cont(ctx_, ggml_permute(ctx_, heads(linear(n, c.q)), 0, 2, 3, 1));
        ggml_tensor * K  = ggml_cont(ctx_, ggml_permute(ctx_, heads(linear(n, c.k)), 0, 2, 3, 1));
        ggml_tensor * Vt = ggml_cont(ctx_, ggml_permute(ctx_, heads(v), 1, 2, 3, 0));
        ggml_tensor * kq = ggml_mul_mat(ctx_, K, Q);  // [G, G, 8, V]
        ggml_prec_set_acc(kq, GGML_PREC_F32);
        kq = ggml_soft_max_ext(ctx_, kq, nullptr, 1.0f / std::sqrt(static_cast<float>(kCsaHd)), 0.0f);
        o  = ggml_mul_mat(ctx_, Vt, kq);  // [96, G, 8, V]
        o  = ggml_cont(ctx_, ggml_permute(ctx_, o, 0, 3, 1, 2));
        o  = ggml_reshape_3d(ctx_, o, kD, V_, G_);
    }
    x                = ggml_add(ctx_, x, ggml_scale(ctx_, linear(o, c.out), c.scale));
    n                = layer_norm(x, c.ffn_norm);
    ggml_tensor * sw = ggml_swiglu_split(ctx_, linear(n, c.ffn_gate), linear(n, c.ffn_up));
    return ggml_add(ctx_, x, ggml_scale(ctx_, linear(sw, c.ffn_down), c.ffn_scale));
}

// The four STNO channels of activities a [1, V, G]: [4, V, G].
ggml_tensor * TsGraph::stno_of(ggml_tensor * a) const {
    ggml_tensor * na = ggml_scale_bias(ctx_, a, -1.0f, 1.0f);
    ggml_tensor * u  = ts_others_silent(ctx_, na);
    ggml_tensor * nu = ggml_scale_bias(ctx_, u, -1.0f, 1.0f);
    ggml_tensor * lo = ggml_concat(ctx_, ggml_mul(ctx_, na, u), ggml_mul(ctx_, a, u), 0);
    ggml_tensor * hi = ggml_concat(ctx_, ggml_mul(ctx_, na, nu), ggml_mul(ctx_, a, nu), 0);
    return ggml_concat(ctx_, lo, hi, 0);
}

ggml_tensor * TsGraph::after_block(int il, ggml_tensor * x) {
    if (ad_.layout.kind == TsKind::K) {
        return x;
    }
    const std::string id = std::to_string(il);
    if (ad_.cross[il].norm.w != nullptr) {
        x = cross_speaker(x, ad_.cross[il]);
        dump(x, "ts.cross." + id);
    }
    // P SoloAwareMaskRefinerV2: re-estimate who speaks from the hidden state
    // and its likeness to the enrollment, and blend that into the mask.
    const TsAdapter::Refiner & r = ad_.refine[il];
    if (r.norm.w != nullptr) {
        ggml_tensor * n     = layer_norm(x, r.norm);
        ggml_tensor * logit = linear(n, r.act);                                                   // [1, V, G]
        ggml_tensor * sk    = ggml_l2_norm(ctx_, linear(in_query_, r.solo_k), 1e-12f);            // [64, G]
        ggml_tensor * ek    = ggml_l2_norm(ctx_, linear(n, r.enc_k), 1e-12f);                     // [64, V, G]
        ggml_tensor * sim   = ggml_mul_mat(ctx_, ggml_reshape_3d(ctx_, sk, kSimDim, 1, G_), ek);  // [1, V, G]
        sim                 = ggml_mul(ctx_, sim, ggml_scale(ctx_, in_enrolled_, r.sim_scale));
        logit               = ggml_add(ctx_, logit, sim);
        dump(logit, "ts.refine." + id + ".logit");
        ggml_tensor * fresh = stno_of(ggml_sigmoid(ctx_, logit));
        stno_               = ggml_add(ctx_, ggml_scale(ctx_, stno_, 1.0f - r.blend), ggml_scale(ctx_, fresh, r.blend));
        dump(stno_, "ts.refine." + id + ".stno");
    }
    return x;
}

// P mask_weighted_pool, TargetPresenceHead, DynamicNullBiasHead.
void TsGraph::readouts(ggml_tensor * fin) {
    ggml_tensor * ft   = ggml_cont(ctx_, ggml_transpose(ctx_, fin));                          // [V, 768, G]
    ggml_tensor * pool = ggml_reshape_2d(ctx_, ggml_mul_mat(ctx_, ft, in_pool_), kD, G_);     // [768, G]
    dump(pool, "ts.pool");
    ggml_tensor * base = ggml_concat(ctx_, pool, in_query_, 0);                               // [1536, G]
    ggml_tensor * f    = ggml_silu(ctx_, linear(ggml_concat(ctx_, base, in_stats_, 0), ad_.presence1));
    presence           = linear(f, ad_.presence2);                                            // [1, G]
    f                  = ggml_concat(ctx_, base, ggml_sigmoid(ctx_, presence), 0);
    delta              = linear(ggml_silu(ctx_, linear(f, ad_.null_bias1)), ad_.null_bias2);  // [32, G]
    ggml_set_output(presence);
    ggml_set_output(delta);
    dump(presence, "ts.presence");
    dump(delta, "ts.delta");
}

}  // namespace transcribe::cohere_v2
