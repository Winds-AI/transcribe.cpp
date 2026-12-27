// cohere_v2_ts_e2e.cpp - real-model gated test of target-speaker
// transcription through the public C ABI:
//
//   - a model with a sidecar attached, used, and detached again returns the
//     same bits from the ordinary runs as one that never had one;
//   - a refused sidecar changes nothing, whether or not one was attached;
//   - a run depends on its own request only: A, B, A gives A's bits twice,
//     also when the number of rows changes in between;
//   - 1 to 8 rows run, also with rows at exactly 0 and 1;
//   - row ids stay with their rows, also when rows end at different steps;
//   - out-of-contract requests are refused and leave the last result alone;
//   - length cap, abort, 10 ms activity, time offset, enrollment vector;
//   - a negative enrollment counts only where the sidecar and the row take one;
//   - a run finishes on its sidecar even when that is detached meanwhile.
//
// Gating: built with TRANSCRIBE_BUILD_REAL_MODEL_TESTS. At run time needs
//   TRANSCRIBE_COHERE_V2_GGUF      cohere-transcribe-2.0-nano
//   TRANSCRIBE_COHERE_V2_TS_GGUF   a sidecar exported for exactly that file
// and exits 77 (CTest "skipped") without them. Audio is samples/jfk.wav. What
// the rows say depends on the sidecar, so the text itself is not judged.

#include "transcribe/cohere_v2.h"
#include "wav.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#ifndef TRANSCRIBE_TEST_SAMPLES_DIR
#    define TRANSCRIBE_TEST_SAMPLES_DIR "samples"
#endif

namespace {

int g_checks   = 0;
int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

constexpr int kDim = TRANSCRIBE_COHERE_V2_TS_EMBED_DIM;

template <typename T> void add_bits(std::string & out, const T & x) {
    out.append(reinterpret_cast<const char *>(&x), sizeof(x));
}

// Everything a caller can read of result i, floats as their bits.
std::string snapshot(const transcribe_session * s, int i) {
    std::string out = transcribe_batch_full_text(s, i);
    out += '\0';
    add_bits(out, static_cast<int>(transcribe_batch_status(s, i)));
    for (int k = 0; k < transcribe_batch_n_words(s, i); ++k) {
        transcribe_word w;
        transcribe_word_init(&w);
        CHECK(transcribe_batch_get_word(s, i, k, &w) == TRANSCRIBE_OK);
        out += w.text;
        add_bits(out, w.t0_ms);
        add_bits(out, w.t1_ms);
        add_bits(out, w.align_p);
    }
    for (int k = 0; k < transcribe_batch_n_tokens(s, i); ++k) {
        transcribe_token t;
        transcribe_token_init(&t);
        CHECK(transcribe_batch_get_token(s, i, k, &t) == TRANSCRIBE_OK);
        CHECK(t.p > 0.0f && t.p <= 1.0f && t.entropy >= 0.0f && t.margin >= 0.0f);
        add_bits(out, t.id);
        add_bits(out, t.p);
        add_bits(out, t.entropy);
        add_bits(out, t.margin);
    }
    return out;
}

transcribe_cohere_v2_ts_row row_of(const transcribe_session * s, int i) {
    transcribe_cohere_v2_ts_row r;
    transcribe_cohere_v2_ts_row_init(&r);
    CHECK(transcribe_cohere_v2_ts_get_row(s, i, &r) == TRANSCRIBE_OK);
    return r;
}

std::string snapshot_rows(const transcribe_session * s) {
    std::string out;
    for (int i = 0; i < transcribe_batch_n_results(s); ++i) {
        const auto r = row_of(s, i);
        out += snapshot(s, i);
        add_bits(out, r.row_id);
        add_bits(out, r.status);
        add_bits(out, r.presence_prob);
        add_bits(out, r.null_logit_margin);
        add_bits(out, r.null_logit_margin_min);
        out += static_cast<char>(r.eos_hit + 2 * r.cap_hit);
    }
    return out;
}

// One request that owns its arrays.
struct Request {
    std::vector<float>             pcm, activity, query;
    std::vector<int32_t>           ids;
    transcribe_cohere_v2_ts_params p;

    // Rows take turns of about a second, softened at the edges, with 0.02 to
    // 0.95 around them; odd rows have an enrollment vector.
    Request(const std::vector<float> & audio,
            size_t                     start,
            int                        n_samples,
            int                        n_rows,
            const std::vector<float> & solo) {
        transcribe_cohere_v2_ts_params_init(&p);
        pcm.assign(audio.begin() + static_cast<std::ptrdiff_t>(start),
                   audio.begin() + static_cast<std::ptrdiff_t>(start) + n_samples);
        const int V = transcribe_cohere_v2_ts_n_frames(n_samples);
        for (int g = 0; g < n_rows; ++g) {
            ids.push_back(1000 - 7 * g);
            for (int t = 0; t < V; ++t) {
                const float x = std::sin(0.25f * static_cast<float>(t) + 1.7f * static_cast<float>(g));
                activity.push_back(0.485f + 0.465f * std::tanh(3.0f * x));
            }
            for (int i = 0; i < kDim; ++i) {
                query.push_back(g % 2 == 1 ? solo[static_cast<size_t>(i)] : 0.0f);
            }
        }
        p.n_samples         = n_samples;
        p.n_rows            = n_rows;
        p.n_activity_frames = V;
        p.activity_frame_ms = 80;
    }

    transcribe_status run(transcribe_session * s) {
        p.pcm      = pcm.data();
        p.activity = activity.data();
        p.query    = query.data();
        p.row_ids  = ids.data();
        return transcribe_cohere_v2_ts_run(s, &p);
    }
};

std::string stock_run(transcribe_session * s, const std::vector<float> & pcm) {
    transcribe_run_params rp;
    transcribe_run_params_init(&rp);
    rp.language = "en";
    CHECK(transcribe_run(s, pcm.data(), static_cast<int>(pcm.size()), &rp) == TRANSCRIBE_OK);
    CHECK(std::strlen(transcribe_full_text(s)) > 0);
    transcribe_cohere_v2_ts_row r;
    transcribe_cohere_v2_ts_row_init(&r);
    CHECK(transcribe_cohere_v2_ts_get_row(s, 0, &r) == TRANSCRIBE_ERR_INVALID_ARG);
    return snapshot(s, 0);
}

std::string stock_batch(transcribe_session * s, const std::vector<float> & pcm) {
    transcribe_run_params rp;
    transcribe_run_params_init(&rp);
    rp.language          = "en";
    const float * ptr[2] = { pcm.data(), pcm.data() + 1600 };
    const int     n[2]   = { static_cast<int>(pcm.size()), static_cast<int>(pcm.size()) - 1600 };
    CHECK(transcribe_run_batch(s, ptr, n, 2, &rp) == TRANSCRIBE_OK);
    return snapshot(s, 0) + snapshot(s, 1);
}

transcribe_cohere_v2_ts_info info_of(const transcribe_model * m) {
    transcribe_cohere_v2_ts_info info;
    transcribe_cohere_v2_ts_info_init(&info);
    CHECK(transcribe_cohere_v2_ts_get_info(m, &info) == TRANSCRIBE_OK);
    return info;
}

std::vector<char> read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    return { std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>() };
}

void write_file(const std::string & path, const std::vector<char> & b) {
    std::ofstream(path, std::ios::binary).write(b.data(), static_cast<std::streamsize>(b.size()));
}

// Every way to get a sidecar wrong. The caller checks nothing moved.
void refused_attaches(transcribe_model * model, const std::string & sidecar) {
    const std::string tmp  = "cohere_v2_ts_e2e_bad.gguf";
    const auto        good = read_file(sidecar);
    CHECK(transcribe_cohere_v2_ts_attach(model, "no/such/file.gguf", nullptr) == TRANSCRIBE_ERR_FILE_NOT_FOUND);
    CHECK(transcribe_cohere_v2_ts_attach(model, nullptr, nullptr) == TRANSCRIBE_ERR_INVALID_ARG);

    write_file(tmp, std::vector<char>(good.begin(), good.end() - 64));  // cut short
    CHECK(transcribe_cohere_v2_ts_attach(model, tmp.c_str(), nullptr) == TRANSCRIBE_ERR_GGUF);

    auto b = good;  // a NaN in the last tensor (F32 in every profile)
    std::memset(b.data() + b.size() - 64, 0xff, 64);
    write_file(tmp, b);
    CHECK(transcribe_cohere_v2_ts_attach(model, tmp.c_str(), nullptr) == TRANSCRIBE_ERR_GGUF);

    b                       = good;  // the pilots' frame policy, spelled as long
    const std::string valid = "valid_v1", pilot = "pilot_k1";
    for (size_t i = 0; i + valid.size() < 8192; ++i) {
        if (std::memcmp(b.data() + i, valid.data(), valid.size()) == 0) {
            std::memcpy(b.data() + i, pilot.data(), pilot.size());
        }
    }
    write_file(tmp, b);
    CHECK(transcribe_cohere_v2_ts_attach(model, tmp.c_str(), nullptr) == TRANSCRIBE_ERR_UNSUPPORTED_VARIANT);
    std::remove(tmp.c_str());

    transcribe_cohere_v2_ts_attach_params ap;
    transcribe_cohere_v2_ts_attach_params_init(&ap);
    const std::string other(64, '0');
    ap.base_sha256 = other.c_str();  // another base model
    CHECK(transcribe_cohere_v2_ts_attach(model, sidecar.c_str(), &ap) == TRANSCRIBE_ERR_INVALID_ARG);
    ap.base_sha256 = "abc";
    CHECK(transcribe_cohere_v2_ts_attach(model, sidecar.c_str(), &ap) == TRANSCRIBE_ERR_INVALID_ARG);
    ap.struct_size = 4;
    CHECK(transcribe_cohere_v2_ts_attach(model, sidecar.c_str(), &ap) == TRANSCRIBE_ERR_BAD_STRUCT_SIZE);
}

void refused_requests(transcribe_session *       s,
                      const std::vector<float> & audio,
                      const std::vector<float> & solo,
                      const std::string &        last) {
    const auto refuse = [&](transcribe_status want, auto && edit) {
        Request r(audio, 0, 32000, 2, solo);
        edit(r);
        CHECK(r.run(s) == want);
        CHECK(snapshot_rows(s) == last);
    };
    const auto  bad = TRANSCRIBE_ERR_INVALID_ARG;
    const float nan = std::numeric_limits<float>::quiet_NaN();
    refuse(TRANSCRIBE_ERR_INPUT_TOO_LONG, [](Request & r) {
        r.pcm.assign(480001, 0.0f);
        r.p.n_samples         = 480001;
        r.p.n_activity_frames = transcribe_cohere_v2_ts_n_frames(480001);
        r.activity.assign(static_cast<size_t>(2 * r.p.n_activity_frames), 0.5f);
    });
    refuse(TRANSCRIBE_ERR_INPUT_TOO_LONG, [](Request & r) {
        r.pcm.assign(560001, 0.0f);
        r.p.n_samples         = 560001;
        r.p.n_activity_frames = transcribe_cohere_v2_ts_n_frames(560001);
        r.activity.assign(static_cast<size_t>(2 * r.p.n_activity_frames), 0.5f);
    });
    refuse(TRANSCRIBE_ERR_INPUT_TOO_SHORT, [](Request & r) { r.p.n_samples = 319; });
    refuse(bad, [](Request & r) { r.p.n_samples = 0; });
    refuse(bad, [](Request & r) { r.p.n_rows = 0; });
    refuse(bad, [](Request & r) { r.p.n_rows = -1; });
    refuse(bad, [](Request & r) { r.p.n_rows = TRANSCRIBE_COHERE_V2_TS_MAX_ROWS + 1; });
    refuse(bad, [](Request & r) { r.p.n_activity_frames -= 1; });
    refuse(bad, [](Request & r) { r.p.activity_frame_ms = 20; });
    refuse(bad, [](Request & r) { r.p.start_sample = -1; });
    refuse(bad, [](Request & r) { r.ids[1] = r.ids[0]; });
    refuse(bad, [&](Request & r) { r.pcm[77] = nan; });
    refuse(bad, [&](Request & r) { r.activity[3] = nan; });
    refuse(bad, [](Request & r) { r.activity[3] = -0.01f; });
    refuse(bad, [](Request & r) { r.activity[3] = 1.01f; });
    refuse(bad, [&](Request & r) { r.query[0] = nan; });
    refuse(bad, [](Request & r) { r.query[0] = 0.5f; });
    refuse(TRANSCRIBE_ERR_UNSUPPORTED_LANGUAGE, [](Request & r) { r.p.language = "de"; });
    refuse(TRANSCRIBE_ERR_UNSUPPORTED_TIMESTAMPS, [](Request & r) { r.p.timestamps = TRANSCRIBE_TIMESTAMPS_TOKEN; });
    refuse(TRANSCRIBE_ERR_BAD_STRUCT_SIZE, [](Request & r) { r.p.struct_size = 8; });
    refuse(TRANSCRIBE_ERR_BAD_STRUCT_SIZE, [](Request & r) { r.p.struct_size = 0; });
}

// A row ends in exactly one way, and its status says which. (An untrained
// sidecar can loop, so all three happen here.)
bool ended_once(const transcribe_cohere_v2_ts_row & r) {
    switch (r.status) {
        case TRANSCRIBE_OK:
            return r.eos_hit && !r.cap_hit;
        case TRANSCRIBE_ERR_OUTPUT_TRUNCATED:
            return !r.eos_hit && r.cap_hit;
        case TRANSCRIBE_ERR_OUTPUT_REPETITION:
            return !r.eos_hit && !r.cap_hit;
        default:
            return false;
    }
}

// Every row of a finished group of G is complete and in its place.
void check_group(const transcribe_session * s, const Request & r, int G) {
    CHECK(transcribe_batch_n_results(s) == G);
    for (int g = 0; g < G; ++g) {
        const auto row = row_of(s, g);
        CHECK(row.row_id == r.ids[static_cast<size_t>(g)]);
        CHECK(row.presence_prob >= 0.0f && row.presence_prob <= 1.0f);
        CHECK(std::isfinite(row.null_logit_margin) && std::isfinite(row.null_logit_margin_min));
        CHECK(row.null_logit_margin_min <= row.null_logit_margin);
        CHECK(ended_once(row));
        CHECK(transcribe_batch_status(s, g) == row.status);
    }
    transcribe_cohere_v2_ts_row none;
    transcribe_cohere_v2_ts_row_init(&none);
    CHECK(transcribe_cohere_v2_ts_get_row(s, G, &none) == TRANSCRIBE_ERR_INVALID_ARG);
}

// neg_query: zeros, a caller whose struct ends before it, and a row without a
// query change nothing; elsewhere it moves its own row exactly when the sidecar
// has learned a weight for it.
void negative_enrollment(transcribe_session *       s,
                         const std::vector<float> & audio,
                         const std::vector<float> & solo,
                         bool                       used) {
    Request r(audio, 0, 40123, 3, solo);  // row 1 has a query
    CHECK(r.run(s) == TRANSCRIBE_OK);
    const std::string  without = snapshot_rows(s);
    std::vector<float> neg(3 * static_cast<size_t>(kDim), 0.0f);
    r.p.neg_query = neg.data();
    CHECK(r.run(s) == TRANSCRIBE_OK);
    CHECK(snapshot_rows(s) == without);

    std::copy(solo.rbegin(), solo.rend(), neg.begin());  // row 0 has no query
    CHECK(r.run(s) == TRANSCRIBE_OK);
    CHECK(snapshot_rows(s) == without);

    std::copy(solo.rbegin(), solo.rend(), neg.begin() + kDim);
    r.p.struct_size = offsetof(transcribe_cohere_v2_ts_params, neg_query);
    CHECK(r.run(s) == TRANSCRIBE_OK);
    CHECK(snapshot_rows(s) == without);
    transcribe_cohere_v2_ts_params_init(&r.p);
    r.p.n_samples         = 40123;
    r.p.n_rows            = 3;
    r.p.n_activity_frames = transcribe_cohere_v2_ts_n_frames(40123);
    r.p.neg_query         = neg.data();
    CHECK(r.run(s) == TRANSCRIBE_OK);
    CHECK((snapshot_rows(s) != without) == used);

    const std::string last = snapshot_rows(s);
    neg[kDim] += 0.5f;  // no longer unit length
    CHECK(r.run(s) == TRANSCRIBE_ERR_INVALID_ARG);
    neg[kDim] = std::numeric_limits<float>::quiet_NaN();
    CHECK(r.run(s) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(snapshot_rows(s) == last);
}

// Up to eight rows: all sizes, sizes following each other on one session, and
// activities at exactly 0 and 1. `fresh` opens a session nothing ran on.
template <typename Fresh>
void many_rows(transcribe_session *       s,
               const std::vector<float> & audio,
               const std::vector<float> & solo,
               const std::vector<float> & clip,
               const std::string &        stock,
               Fresh &&                   fresh) {
    constexpr int            kMax = TRANSCRIBE_COHERE_V2_TS_MAX_ROWS;
    std::vector<Request>     sized;  // sized[G - 1] has G rows, each size its own audio
    std::vector<std::string> alone;
    for (int G = 1; G <= kMax; ++G) {
        sized.emplace_back(audio, static_cast<size_t>(8000 * G), 16000 + 1700 * G, G, solo);
        transcribe_session * one = fresh();
        CHECK(sized.back().run(one) == TRANSCRIBE_OK);
        check_group(one, sized.back(), G);
        alone.push_back(snapshot_rows(one));
        transcribe_session_free(one);
    }
    // 8, 2, ordinary, 6, 8 and on: each as if it were the session's first run.
    for (int G : { 8, 2, 0, 6, 8, 1, 0, 8, 4, 7, 3, 5, 8 }) {
        if (G == 0) {
            CHECK(stock_run(s, clip) == stock);
            continue;
        }
        Request & r = sized[static_cast<size_t>(G - 1)];
        CHECK(r.run(s) == TRANSCRIBE_OK);
        CHECK(snapshot_rows(s) == alone[static_cast<size_t>(G - 1)]);
    }

    // A caller that knows only the fields up to cap_hit gets only those.
    transcribe_cohere_v2_ts_row old;
    transcribe_cohere_v2_ts_row_init(&old);
    old.struct_size           = offsetof(transcribe_cohere_v2_ts_row, null_logit_margin_min);
    old.null_logit_margin_min = 77.0f;
    CHECK(transcribe_cohere_v2_ts_get_row(s, 7, &old) == TRANSCRIBE_OK);
    CHECK(old.row_id == 1000 - 7 * 7 && old.null_logit_margin_min == 77.0f);

    // Eight rows in reverse are the same rows, to the rounding of the sums.
    const Request &          eight = sized[kMax - 1];
    std::vector<float>       presence, margin;
    std::vector<std::string> texts;
    for (int g = 0; g < kMax; ++g) {
        presence.push_back(row_of(s, g).presence_prob);
        margin.push_back(row_of(s, g).null_logit_margin);
        texts.push_back(transcribe_batch_full_text(s, g));
    }
    Request   turned = eight;
    const int V      = eight.p.n_activity_frames;
    for (int g = 0; g < kMax; ++g) {
        const int from                     = kMax - 1 - g;
        turned.ids[static_cast<size_t>(g)] = eight.ids[static_cast<size_t>(from)];
        std::copy_n(eight.activity.begin() + from * V, V, turned.activity.begin() + g * V);
        std::copy_n(eight.query.begin() + from * kDim, kDim, turned.query.begin() + g * kDim);
    }
    CHECK(turned.run(s) == TRANSCRIBE_OK);
    check_group(s, turned, kMax);
    for (int g = 0; g < kMax; ++g) {
        const size_t from = static_cast<size_t>(kMax - 1 - g);
        CHECK(std::fabs(row_of(s, g).presence_prob - presence[from]) < 5e-3f);
        CHECK(std::fabs(row_of(s, g).null_logit_margin - margin[from]) < 5e-2f);
        std::fprintf(stderr, "  id %d: \"%s\" / \"%s\"\n", turned.ids[static_cast<size_t>(g)], texts[from].c_str(),
                     transcribe_batch_full_text(s, g));
    }

    // One, two and all eight rows at exactly 1 throughout, the rest at exactly
    // 0; then nobody at all.
    for (int full : { 1, 2, 8, 0 }) {
        Request r = eight;
        for (int g = 0; g < kMax; ++g) {
            std::fill_n(r.activity.begin() + g * V, V, g < full ? 1.0f : 0.0f);
        }
        CHECK(r.run(s) == TRANSCRIBE_OK);
        check_group(s, r, kMax);
        snapshot_rows(s);  // checks every token's scores
    }
}

}  // namespace

int main() {
    const char * model_path = std::getenv("TRANSCRIBE_COHERE_V2_GGUF");
    const char * sidecar    = std::getenv("TRANSCRIBE_COHERE_V2_TS_GGUF");
    if (model_path == nullptr || *model_path == '\0' || sidecar == nullptr || *sidecar == '\0') {
        std::fprintf(stderr,
                     "cohere_v2_ts_e2e: TRANSCRIBE_COHERE_V2_GGUF / TRANSCRIBE_COHERE_V2_TS_GGUF not set. Skipping.\n");
        return 77;
    }
    std::vector<float> audio;
    std::string        err;
    if (!transcribe_cli::load_wav_mono_16k(std::string(TRANSCRIBE_TEST_SAMPLES_DIR) + "/jfk.wav", audio, err)) {
        std::fprintf(stderr, "cohere_v2_ts_e2e: %s\n", err.c_str());
        return EXIT_FAILURE;
    }
    const std::vector<float> clip(audio.begin(), audio.begin() + 56000);  // 3.5 s

    transcribe_model_load_params mp;
    transcribe_model_load_params_init(&mp);
    mp.backend               = TRANSCRIBE_BACKEND_CPU;
    transcribe_model * model = nullptr;
    mp.metadata_only         = true;  // no weights to condition
    CHECK(transcribe_model_load_file(model_path, &mp, &model) == TRANSCRIBE_OK);
    CHECK(transcribe_cohere_v2_ts_attach(model, sidecar, nullptr) == TRANSCRIBE_ERR_INVALID_ARG);
    transcribe_model_free(model);
    mp.metadata_only = false;
    model            = nullptr;
    if (transcribe_model_load_file(model_path, &mp, &model) != TRANSCRIBE_OK) {
        std::fprintf(stderr, "cohere_v2_ts_e2e: cannot load %s\n", model_path);
        return EXIT_FAILURE;
    }
    auto session = [&](int n_ctx) {
        transcribe_session_params sp;
        transcribe_session_params_init(&sp);
        sp.n_threads           = 4;
        sp.n_ctx               = n_ctx;
        transcribe_session * s = nullptr;
        CHECK(transcribe_session_init(model, &sp, &s) == TRANSCRIBE_OK);
        return s;
    };
    // Rows of an untrained sidecar can talk until the cap; keep that short.
    transcribe_session * s = session(80);

    // ---- nothing attached ----
    std::vector<float> solo(kDim, 0.0f);
    solo[5]                 = 1.0f;  // any unit vector, until there is a real one
    const std::string stock = stock_run(s, clip), batch = stock_batch(s, clip);
    CHECK(!info_of(model).attached);
    CHECK(Request(audio, 0, 32000, 1, solo).run(s) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_cohere_v2_ts_solo_embedding(s, audio.data(), 48000, solo.data()) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_cohere_v2_ts_detach(model) == TRANSCRIBE_OK);
    refused_attaches(model, sidecar);
    CHECK(!info_of(model).attached);
    CHECK(stock_run(s, clip) == stock);

    // ---- attached ----
    if (transcribe_cohere_v2_ts_attach(model, sidecar, nullptr) != TRANSCRIBE_OK) {
        std::fprintf(stderr, "cohere_v2_ts_e2e: cannot attach %s\n", sidecar);
        return EXIT_FAILURE;
    }
    auto info = info_of(model);
    CHECK(info.attached && info.variant != nullptr && info.profile != nullptr && info.weights_source != nullptr);
    CHECK(info.fork_layer % 4 == 0 && info.fork_layer <= 12);
    std::fprintf(stderr, "cohere_v2_ts_e2e: %s %s step %u fork %u neg %d\n", info.variant, info.profile, info.step,
                 info.fork_layer, info.neg_enroll);
    // A caller that knows only the fields up to weights_source gets only those.
    transcribe_cohere_v2_ts_info old;
    transcribe_cohere_v2_ts_info_init(&old);
    old.struct_size = offsetof(transcribe_cohere_v2_ts_info, fork_layer);
    old.fork_layer  = 77;
    CHECK(transcribe_cohere_v2_ts_get_info(model, &old) == TRANSCRIBE_OK);
    CHECK(old.attached && old.fork_layer == 77);
    CHECK(stock_run(s, clip) == stock);
    CHECK(stock_batch(s, clip) == batch);

    // Enrollment vector.
    CHECK(transcribe_cohere_v2_ts_solo_embedding(s, audio.data(), 3999, solo.data()) == TRANSCRIBE_ERR_INPUT_TOO_SHORT);
    CHECK(transcribe_cohere_v2_ts_solo_embedding(s, audio.data(), 48000, solo.data()) == TRANSCRIBE_OK);
    double sq = 0.0;
    for (float x : solo) {
        sq += static_cast<double>(x) * x;
    }
    CHECK(std::fabs(std::sqrt(sq) - 1.0) < 1e-3);
    std::vector<float> again(kDim);
    CHECK(transcribe_cohere_v2_ts_solo_embedding(s, audio.data(), 48000, again.data()) == TRANSCRIBE_OK);
    CHECK(again == solo);

    // A, B, A: B has another length, another number of rows, other speakers.
    Request a(audio, 0, 40123, 3, solo), b(audio, 60000, 64000, 2, solo);
    CHECK(a.run(s) == TRANSCRIBE_OK || transcribe_was_truncated(s));
    const std::string first = snapshot_rows(s);
    CHECK(transcribe_batch_n_results(s) == 3);
    CHECK(transcribe_full_text(s)[0] == '\0' && transcribe_n_words(s) == 0);
    for (int g = 0; g < 3; ++g) {
        const auto r = row_of(s, g);
        CHECK(r.row_id == 1000 - 7 * g);
        CHECK(r.presence_prob >= 0.0f && r.presence_prob <= 1.0f && std::isfinite(r.null_logit_margin));
        CHECK(ended_once(r));
        CHECK(transcribe_batch_status(s, g) == r.status);
    }
    transcribe_cohere_v2_ts_row none;
    transcribe_cohere_v2_ts_row_init(&none);
    CHECK(transcribe_cohere_v2_ts_get_row(s, 3, &none) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_cohere_v2_ts_get_row(s, -1, &none) == TRANSCRIBE_ERR_INVALID_ARG);
    b.run(s);
    const std::string second = snapshot_rows(s);
    CHECK(transcribe_batch_n_results(s) == 2 && second != first);
    a.run(s);
    CHECK(snapshot_rows(s) == first);
    CHECK(stock_run(s, clip) == stock);
    CHECK(stock_batch(s, clip) == batch);
    a.run(s);
    CHECK(snapshot_rows(s) == first);

    many_rows(s, audio, solo, clip, stock, [&] { return session(80); });
    negative_enrollment(s, audio, solo, info.neg_enroll);
    a.run(s);
    CHECK(snapshot_rows(s) == first);

    // The enrollment helper and refused requests leave the last result alone.
    CHECK(transcribe_cohere_v2_ts_solo_embedding(s, audio.data(), 48000, again.data()) == TRANSCRIBE_OK);
    CHECK(snapshot_rows(s) == first);
    refused_requests(s, audio, solo, first);

    // A refused sidecar leaves the attached one in place.
    refused_attaches(model, sidecar);
    CHECK(info_of(model).attached);
    a.run(s);
    CHECK(snapshot_rows(s) == first);

    // Rows in another order are the same rows (the sums over speakers may
    // round differently, so scores get a tolerance).
    std::vector<std::string> texts;
    std::vector<float>       presence;
    for (int g = 0; g < 3; ++g) {
        texts.push_back(transcribe_batch_full_text(s, g));
        presence.push_back(row_of(s, g).presence_prob);
    }
    Request   turned = a;
    const int V      = a.p.n_activity_frames;
    for (int g = 0; g < 3; ++g) {
        const int from                     = (g + 1) % 3;
        turned.ids[static_cast<size_t>(g)] = a.ids[static_cast<size_t>(from)];
        std::copy_n(a.activity.begin() + from * V, V, turned.activity.begin() + g * V);
        std::copy_n(a.query.begin() + from * kDim, kDim, turned.query.begin() + g * kDim);
    }
    turned.run(s);
    for (int g = 0; g < 3; ++g) {
        const size_t from = static_cast<size_t>((g + 1) % 3);
        CHECK(row_of(s, g).row_id == a.ids[from]);
        CHECK(std::fabs(row_of(s, g).presence_prob - presence[from]) < 5e-3f);
        std::fprintf(stderr, "  id %d: \"%s\" / \"%s\"\n", a.ids[from], texts[from].c_str(),
                     transcribe_batch_full_text(s, g));
    }

    // 10 ms activity, averaged by eights, is the same request.
    Request   fine = a;
    const int L    = a.p.n_samples / 160;
    fine.activity.assign(static_cast<size_t>(3 * L), 0.0f);
    for (int g = 0; g < 3; ++g) {
        for (int t = 0; t < V; ++t) {
            // The last group is partial: its missing frames count as 0.
            const int   n = std::min(8, L - 8 * t);
            const float x = a.activity[static_cast<size_t>(g * V + t)] =
                std::min(0.5f, a.activity[static_cast<size_t>(g * V + t)]);
            for (int k = 0; k < n; ++k) {
                fine.activity[static_cast<size_t>(g * L + 8 * t + k)] = x;
            }
            if (n < 8) {
                a.activity[static_cast<size_t>(g * V + t)] = x * static_cast<float>(n) / 8.0f;
            }
        }
    }
    a.run(s);
    const std::string coarse = snapshot_rows(s);
    fine.p.activity_frame_ms = 10;
    fine.p.n_activity_frames = L;
    fine.run(s);
    CHECK(snapshot_rows(s) == coarse);

    // start_sample moves every time by the same amount.
    std::vector<int64_t> t0;
    for (int k = 0; k < transcribe_batch_n_words(s, 1); ++k) {
        transcribe_word w;
        transcribe_word_init(&w);
        transcribe_batch_get_word(s, 1, k, &w);
        t0.push_back(w.t0_ms);
    }
    fine.p.start_sample = 16000 * 3600;
    fine.run(s);
    CHECK(transcribe_batch_n_words(s, 1) == static_cast<int>(t0.size()));
    for (int k = 0; k < transcribe_batch_n_words(s, 1); ++k) {
        transcribe_word w;
        transcribe_word_init(&w);
        transcribe_batch_get_word(s, 1, k, &w);
        CHECK(w.t0_ms == t0[static_cast<size_t>(k)] + 3600000);
    }

    // An abort empties the whole group; the session goes on. The fourth poll is
    // in the decode, unless every row ends on its first token: then the last.
    struct Polls {
        int n  = 0;
        int at = 0;
    } polls;

    auto poll = [](void * p) {
        Polls & c = *static_cast<Polls *>(p);
        return ++c.n == c.at;
    };
    transcribe_set_abort_callback(s, poll, &polls);
    b.run(s);
    CHECK(polls.n > 0 && snapshot_rows(s) == second);
    polls = { 0, std::min(4, polls.n) };
    CHECK(b.run(s) == TRANSCRIBE_ERR_ABORTED);
    CHECK(transcribe_was_aborted(s) && transcribe_batch_n_results(s) == 0);
    CHECK(transcribe_cohere_v2_ts_get_row(s, 0, &none) == TRANSCRIBE_ERR_INVALID_ARG);
    transcribe_set_abort_callback(s, nullptr, nullptr);
    b.run(s);
    CHECK(snapshot_rows(s) == second);

    // The length cap: six prompt tokens and room for two.
    transcribe_session * tiny = session(8);
    const auto           st   = b.run(tiny);
    bool                 any  = false;
    CHECK(st == TRANSCRIBE_OK);
    for (int g = 0; g < 2; ++g) {
        const auto r = row_of(tiny, g);
        CHECK(r.status == (r.cap_hit ? TRANSCRIBE_ERR_OUTPUT_TRUNCATED : TRANSCRIBE_OK));
        any = any || r.cap_hit;
    }
    CHECK(any == transcribe_was_truncated(tiny));

    // The longest run, its neighbour and the shortest are accepted.
    std::vector<float> loop;
    while (loop.size() < 480000) {
        loop.insert(loop.end(), audio.begin(), audio.end());
    }
    for (int n : { 480000, 479999, 320 }) {
        Request r(loop, 0, n, 1, solo);
        CHECK(r.run(tiny) == TRANSCRIBE_OK);
        CHECK(transcribe_batch_n_results(tiny) == 1);
    }
    transcribe_session_free(tiny);

    // Detached in the middle of a run, which finishes on what it started with.
    transcribe_set_abort_callback(
        s,
        [](void * m) {
            CHECK(transcribe_cohere_v2_ts_detach(static_cast<transcribe_model *>(m)) == TRANSCRIBE_OK);
            return false;
        },
        model);
    a.run(s);
    CHECK(snapshot_rows(s) == coarse);
    transcribe_set_abort_callback(s, nullptr, nullptr);

    // ---- detached ----
    CHECK(!info_of(model).attached);
    CHECK(b.run(s) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(stock_run(s, clip) == stock);
    CHECK(stock_batch(s, clip) == batch);

    transcribe_session_free(s);
    transcribe_model_free(model);
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
