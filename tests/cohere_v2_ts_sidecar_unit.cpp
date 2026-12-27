// cohere_v2_ts_sidecar_unit.cpp - the target-speaker sidecar contract: every
// layout in three profiles is accepted, and every single deviation
// from them is refused before anything is allocated. Files are written byte
// by byte here, so a malformed one can say exactly what it is meant to.
// Also the speaker mask of 1 to 8 rows, on the host and in a graph. Needs no
// model.

#include "arch/cohere_v2/ts_adapter.h"
#include "arch/cohere_v2/ts_sidecar.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"
#include "transcribe-sha256.h"
#include "transcribe/cohere_v2.h"

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace transcribe::cohere_v2;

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

using Bytes = std::vector<uint8_t>;

void le(Bytes & b, uint64_t v, int n) {
    for (int i = 0; i < n; ++i) {
        b.push_back(static_cast<uint8_t>(v >> (8 * i)));
    }
}

void put(Bytes & b, const std::string & s) {
    le(b, s.size(), 8);
    b.insert(b.end(), s.begin(), s.end());
}

enum : uint32_t { kU32 = 4, kF32 = 6, kString = 8, kArray = 9, kI32 = 5 };

struct Kv {
    std::string key;
    uint32_t    type;
    Bytes       value;
};

Kv str(const std::string & key, const std::string & v) {
    Kv kv{ key, kString, {} };
    put(kv.value, v);
    return kv;
}

Kv u32(const std::string & key, uint32_t v) {
    Kv kv{ key, kU32, {} };
    le(kv.value, v, 4);
    return kv;
}

Kv i32s(const std::string & key, const std::vector<int> & v) {
    Kv kv{ key, kArray, {} };
    le(kv.value, kI32, 4);
    le(kv.value, v.size(), 8);
    for (int x : v) {
        le(kv.value, static_cast<uint32_t>(x), 4);
    }
    return kv;
}

size_t data_size(const TsTensorSpec & t) {
    size_t n = ggml_row_size(t.type, t.ne[0]);
    for (size_t d = 1; d < t.ne.size(); ++d) {
        n *= static_cast<size_t>(t.ne[d]);
    }
    return n;
}

const std::string P = "stt.cohere_v2.ts.";

// A sidecar as its parts, so a test changes one and writes the file.
struct File {
    uint32_t                  version = 3;
    std::vector<Kv>           kv;
    std::vector<TsTensorSpec> tensors;
    size_t                    offset_shift = 0;  // added to the second tensor's offset
    size_t                    cut          = 0;  // bytes dropped from the end
    Bytes                     tail;              // bytes added after it
    std::string               poison;            // tensor whose first value becomes `poison_with`
    Bytes                     poison_with;

    File(const std::string & variant, const TsLayout & l, const std::string & profile, TsProfile p) {
        const bool k = l.kind == TsKind::K, t = l.kind == TsKind::T;
        tensors = ts_expected_tensors(l, p);
        kv      = {
                 str("general.architecture", "cohere_v2_ts_adapter"),
                 str("general.name", "Cohere-TS v2 Target-Speaker Adapter"),
                 u32("general.file_type", p == TsProfile::F32 ? 0 :
                                          p == TsProfile::F16 ? 1 :
                                                                7),
                 u32(P + "version", 2),
                 str(P + "variant", variant),
                 str(P + "kernel_norm", t ? "none" : "ln256"),
                 str(P + "frame_policy", "valid_v1"),
                 str(P + "profile", profile),
                 str(P + "weights_source", "ema"),
                 str(P + "base_model_id", "CohereLabs/cohere-transcribe-2.0-nano"),
                 str(P + "base_revision", "main"),
                 str(P + "base_sha256", std::string(64, 'a')),
                 str(P + "schema_sha256", ts_schema_sha256(tensors)),
                 str(P + "query_recipe", "nano_block0_vad_v1"),
                 i32s(P + "prompt_ids", { 13764, 7, 4, 5, 221, 62 }),
                 u32(P + "pad_id", 2),
                 u32(P + "eos_id", 3),
                 u32(P + "enc_d_model", 768),
                 u32(P + "dec_d_model", 1024),
                 u32(P + "enc_n_layers", 24),
                 u32(P + "dec_n_layers", 4),
                 u32(P + "enc_n_heads", 8),
                 u32(P + "dec_n_heads", 8),
                 u32(P + "solo_emb_layer", 0),
                 u32(P + "has_null_kv", 1),
                 u32(P + "has_sub_kernel", t ? 0 : 1),
                 u32(P + "step", 1234),
        };
        if (!k) {
            kv.push_back(i32s(P + "csa_layers", ts_csa_layers(l)));
            if (l.refiners) {  // the exporter leaves an empty list out
                kv.push_back(i32s(P + "ref_layers", ts_ref_layers(l)));
            }
            kv.push_back(i32s(P + "solo_layers", ts_solo_layers(l)));
        }
        if (l.fork_layer != 0) {
            kv.push_back(u32(P + "fork_layer", static_cast<uint32_t>(l.fork_layer)));
        }
        if (l.contrast) {
            kv.push_back(u32(P + "enable_neg_enroll", 1));
        }
    }

    // Replaces the entry with the same key, or adds one.
    void set(Kv v) {
        for (Kv & e : kv) {
            if (e.key == v.key) {
                e = std::move(v);
                return;
            }
        }
        kv.push_back(std::move(v));
    }

    void drop(const std::string & key) {
        for (size_t i = 0; i < kv.size(); ++i) {
            if (kv[i].key == key) {
                kv.erase(kv.begin() + static_cast<std::ptrdiff_t>(i));
                return;
            }
        }
        CHECK(!"key to drop exists");
    }

    TsTensorSpec & tensor(const std::string & name) {
        for (auto & t : tensors) {
            if (t.name == name) {
                return t;
            }
        }
        CHECK(!"tensor exists");
        return tensors[0];
    }

    // The digest of the table as it now is, so only the table itself is off.
    void redigest() { set(str(P + "schema_sha256", ts_schema_sha256(tensors))); }

    Bytes write() const {
        Bytes b = { 'G', 'G', 'U', 'F' };
        le(b, version, 4);
        le(b, tensors.size(), 8);
        le(b, kv.size(), 8);
        for (const Kv & e : kv) {
            put(b, e.key);
            le(b, e.type, 4);
            b.insert(b.end(), e.value.begin(), e.value.end());
        }
        auto pad = [](size_t n) {
            return (n + 31) / 32 * 32;
        };
        size_t              at = 0;
        std::vector<size_t> offs;
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto & t = tensors[i];
            put(b, t.name);
            le(b, t.ne.size(), 4);
            for (int64_t n : t.ne) {
                le(b, static_cast<uint64_t>(n), 8);
            }
            le(b, static_cast<uint32_t>(t.type), 4);
            const size_t off = at + (i == 1 ? offset_shift : 0);
            le(b, off, 8);
            offs.push_back(at);
            at = pad(at + data_size(t));
        }
        const size_t base = pad(b.size());
        b.resize(base + at, 0);
        for (size_t i = 0; i < tensors.size(); ++i) {
            if (tensors[i].name == poison) {
                std::memcpy(b.data() + base + offs[i], poison_with.data(), poison_with.size());
            }
        }
        b.resize(b.size() - cut);
        b.insert(b.end(), tail.begin(), tail.end());
        return b;
    }
};

File kernel_q8() {
    return { "sub_kernel_ln", TsKind::K, "q8_0", TsProfile::Q8_0 };
}

Bytes f32_bytes(float x) {
    Bytes b(4);
    std::memcpy(b.data(), &x, 4);
    return b;
}

// One change to an otherwise valid file must give `status` and a message
// containing `needle`.
void refuse(const char * what, const File & f, const char * needle, transcribe_status status = TRANSCRIBE_ERR_GGUF) {
    TsSidecar   out;
    std::string why;
    const Bytes b   = f.write();
    const auto  got = ts_parse_sidecar(b, out, why);
    ++g_checks;
    if (got != status || why.find(needle) == std::string::npos) {
        std::fprintf(stderr, "FAIL %s: status %d (want %d), message '%s' (want '%s')\n", what, static_cast<int>(got),
                     static_cast<int>(status), why.c_str(), needle);
        ++g_failures;
    }
}

void change(const char *                        what,
            const std::function<void(File &)> & edit,
            const char *                        needle,
            transcribe_status                   status = TRANSCRIBE_ERR_GGUF) {
    File f = kernel_q8();
    edit(f);
    refuse(what, f, needle, status);
}

// The digests the exporter and this reader agreed on.
void test_layouts() {
    struct Row {
        const char * variant;
        TsKind       kind;
        TsProfile    profile;
        const char * profile_name;
        const char * digest;
    };

    const Row rows[] = {
        { "sub_kernel_ln", TsKind::K, TsProfile::F32,  "f32",
         "20507dc8c0f52fe04cbb620c58257948813a393f66d9cf38b2ab7ccb42f22988" },
        { "sub_kernel_ln", TsKind::K, TsProfile::F16,  "f16",
         "945cb50a226e39703675febae1553c114a126fece8ca0546e9f0ae831a928c50" },
        { "sub_kernel",    TsKind::K, TsProfile::Q8_0, "q8_0",
         "e31c320cb9d26c1b3483558e22208e67dcde111b522658664e5604747a5902b2" },
        { "cohere_ts",     TsKind::T, TsProfile::F32,  "f32",
         "6f1f23dbb617ca08274c5a87835f878c2e4ed5f7d2c594a9292678d25d69affa" },
        { "cohere_ts",     TsKind::T, TsProfile::F16,  "f16",
         "81a9020dd030d82f5ff7cece0b4e33e7d966e978660ba74ab40ebe7ddad623ee" },
        { "cohere_ts",     TsKind::T, TsProfile::Q8_0, "q8_0",
         "b6704f3ff9aad7c09ff89cfd6cc826d807236319b68c4b9be076b8d826cfc929" },
        { "cohere_ts_v2",  TsKind::V, TsProfile::F32,  "f32",
         "0243f2c581a164be068a35d70d5690ff58964b2be219c03698450769779a7489" },
        { "cohere_ts_v2",  TsKind::V, TsProfile::F16,  "f16",
         "cb03ecde7526170bcf4c0f3cde8047b37739cfd445e9b6cdd9e76e0a8a81c2ce" },
        { "cohere_ts_v2",  TsKind::V, TsProfile::Q8_0, "q8_0",
         "5f385ecee7c29e9a8a856dfc66679bd48dd09a37f4d904230b6d51e2740a93d3" },
    };
    for (const Row & r : rows) {
        const auto want = ts_expected_tensors(r.kind, r.profile);
        CHECK(ts_schema_sha256(want) == r.digest);
        const Bytes b = File(r.variant, r.kind, r.profile_name, r.profile).write();
        TsSidecar   s;
        std::string why;
        CHECK(ts_parse_sidecar(b, s, why) == TRANSCRIBE_OK);
        CHECK(why.empty());
        CHECK(s.layout.fork_layer == 0 && s.layout.refiners && !s.layout.contrast);
        CHECK(s.layout.kind == r.kind && s.profile == r.profile && s.variant == r.variant);
        CHECK(s.step == 1234 && s.weights_source == "ema" && s.pad_id == 2 && s.eos_id == 3);
        CHECK(s.prompt_ids == std::vector<int32_t>({ 13764, 7, 4, 5, 221, 62 }));
        CHECK(s.tensors.size() == want.size());
        for (const auto & t : want) {
            CHECK(s.at(t.name).nbytes == data_size(t));
        }
    }
}

// Fork layer, no refiners, negative enrollment. The digests are the exporter's
// for the Stage-3 network, cohere_ts_v2 without refiners and with contrast.
void test_later_layouts() {
    struct Row {
        int          fork;
        const char * digest[3];
    };

    const Row rows[] = {
        { 0,
         { "a981e3886815c7bf0b642bf94a93e79f648343ba8ed1f60bf196dd9eb32c4d65",
            "3706180ed140fdcaea6b8cccb48c6023d49253cea9248d964f4cbe6731a4dd1f",
            "dc4e1beb22cb2fcc425ea4c289e8861eef102b990c072f4345e670325b433ecc" } },
        { 4,
         { "ce646b7410cc26da8a9ba04807a30ae40fe8e74c00ed6f49694a4eab2dcd3aed",
            "57f1f42845649adbbf2b9ed65b6982316cc27cdd3e1cf39f4f5019e4d638689e",
            "21ebb26c4edbe8d8cd4a88920fe30d63517505f4e44290c4071e5a5427344e54" } },
        { 8,
         { "e603f80623dc8235db72ae3f7ad3dc66ee5fc23e9dc4807d5e356eb77361c5cd",
            "2079f14dc0622b36bbef9e47e6de6d37ab0f2c81f297941afb415342ae8db02d",
            "a461383f49a2d6f7003760e72f92d107c4a21475a027c6f8e1b4efeebb428ef8" } },
        { 12,
         { "ab555717d534769da69ced134df9dbdcd767b4053ed5d5e1b1c3ebb60b8c5475",
            "4b5a43ffe55cd87eb30bfae4402e4dcee43a06ba8fd01cb20c2328593f3b77d2",
            "9240da8a423faa2c16d5f5582c4be670ff445e803d56bffa1ed59a8e46c65541" } },
    };
    const TsProfile    profiles[] = { TsProfile::F32, TsProfile::F16, TsProfile::Q8_0 };
    const char * const names[]    = { "f32", "f16", "q8_0" };
    for (const Row & r : rows) {
        const TsLayout l(TsKind::V, r.fork, false, true);
        for (int p = 0; p < 3; ++p) {
            CHECK(ts_schema_sha256(ts_expected_tensors(l, profiles[p])) == r.digest[p]);
        }
    }
    // Every combination parses back to itself, and nothing sits below the fork.
    for (TsKind kind : { TsKind::K, TsKind::T, TsKind::V }) {
        const char * variant = kind == TsKind::K ? "sub_kernel_ln" : kind == TsKind::T ? "cohere_ts" : "cohere_ts_v2";
        for (int fork : { 0, 4, 8, 12 }) {
            for (int bits = 0; bits < 4; ++bits) {
                const TsLayout l(kind, fork, (bits & 1) != 0, (bits & 2) != 0);
                for (int p = 0; p < 3; ++p) {
                    const Bytes b = File(variant, l, names[p], profiles[p]).write();
                    TsSidecar   s;
                    std::string why;
                    CHECK(ts_parse_sidecar(b, s, why) == TRANSCRIBE_OK);
                    CHECK(s.layout.kind == kind && s.layout.fork_layer == fork && s.layout.contrast == l.contrast);
                    CHECK(kind == TsKind::K || s.layout.refiners == l.refiners);
                }
                for (const auto & layers : { ts_csa_layers(l), ts_ref_layers(l), ts_solo_layers(l) }) {
                    for (int i : layers) {
                        CHECK(i >= fork && i < 24);
                    }
                }
                CHECK(ts_ref_layers(l).empty() == (kind == TsKind::K || !l.refiners));
            }
        }
    }

    const TsLayout l(TsKind::V, 8, false, true);
    const File     ok("cohere_ts_v2", l, "q8_0", TsProfile::Q8_0);
    // An empty list written out says the same as no list.
    File           f = ok;
    f.set(i32s(P + "ref_layers", {}));
    TsSidecar   s;
    std::string why;
    CHECK(ts_parse_sidecar(f.write(), s, why) == TRANSCRIBE_OK && !s.layout.refiners);
    f = ok;
    f.set(i32s(P + "ref_layers", { 11, 15, 19 }));
    refuse("refiners named, tensors absent", f, "missing tensor 'enc.ts.refine.11");
    f = File("cohere_ts_v2", TsLayout(TsKind::V, 8, true, true), "q8_0", TsProfile::Q8_0);
    f.drop(P + "ref_layers");
    refuse("refiner tensors, none named", f, "unexpected tensor 'enc.ts.refine.11");
    for (uint32_t fork : { 1u, 7u, 16u, 24u, 0x80000000u }) {
        f = ok;
        f.set(u32(P + "fork_layer", fork));
        refuse("fork layer", f, "fork_layer");
    }
    f = ok;
    f.set(u32(P + "fork_layer", 12));
    refuse("another fork's layers", f, "csa_layers");
    f = ok;
    f.drop(P + "fork_layer");
    refuse("fork layer dropped", f, "csa_layers");
    f = ok;
    f.set(u32(P + "enable_neg_enroll", 2));
    refuse("contrast flag", f, "enable_neg_enroll");
    f = ok;
    f.drop(P + "enable_neg_enroll");
    refuse("weight without its flag", f, "unexpected tensor 'enc.ts.enr_contrast.raw_lambda'");
    f = File("cohere_ts_v2", TsLayout(TsKind::V, 8, false, false), "q8_0", TsProfile::Q8_0);
    f.set(u32(P + "enable_neg_enroll", 1));
    refuse("flag without its weight", f, "missing tensor 'enc.ts.enr_contrast.raw_lambda'");
    for (const char * key : { "fork_layer", "enable_neg_enroll" }) {
        f = ok;
        f.set(str(P + key, "8"));
        refuse("mistyped", f, "wrong type");
    }
}

// Own enrollment less a share of the other's, on the host.
void test_contrast() {
    constexpr size_t   d = TRANSCRIBE_COHERE_V2_TS_EMBED_DIM;
    std::vector<float> query(4 * d, 0.0f), neg(4 * d, 0.0f);
    query[0]         = 1.0f;  // row 0: both
    neg[1]           = 1.0f;
    query[d]         = 1.0f;  // row 1: no other speaker
    neg[2 * d]       = 1.0f;  // row 2: only the other speaker
    query[3 * d + 5] = 0.6f;  // row 3: they overlap
    query[3 * d + 6] = 0.8f;
    neg[3 * d + 5]   = 1.0f;
    const auto given = query;
    TsAdapter  ad;
    ad.neg_lambda = 0.25f;
    ts_apply_contrast(ad, 4, neg.data(), query.data());
    CHECK(query == given);  // not a sidecar with contrast
    ad.layout.contrast = true;
    ts_apply_contrast(ad, 4, nullptr, query.data());
    CHECK(query == given);
    ts_apply_contrast(ad, 4, neg.data(), query.data());
    auto want       = given;
    want[1]         = -0.25f;
    want[3 * d + 5] = 0.6f - 0.25f;
    CHECK(query == want);
}

void test_header() {
    TsSidecar   s;
    std::string why;
    CHECK(ts_parse_sidecar({}, s, why) == TRANSCRIBE_ERR_GGUF);
    CHECK(ts_parse_sidecar({ 'G', 'G', 'U', 'F' }, s, why) == TRANSCRIBE_ERR_GGUF);
    Bytes b = kernel_q8().write();
    b[0]    = 'g';
    CHECK(ts_parse_sidecar(b, s, why) == TRANSCRIBE_ERR_GGUF);
    change("GGUF v2", [](File & f) { f.version = 2; }, "version");
    change("big-endian", [](File & f) { f.version = 0x03000000; }, "version");

    // Every shorter prefix of the header and tables, and a few of the data.
    b                  = kernel_q8().write();
    size_t       n_bad = 0, n_cut = 0;
    const size_t dense = 9000;  // well past the metadata, into the tensor table
    for (size_t n = 0; n < b.size(); n += n < dense ? 1 : 65537) {
        const Bytes cut(b.begin(), b.begin() + static_cast<std::ptrdiff_t>(n));
        n_bad += ts_parse_sidecar(cut, s, why) != TRANSCRIBE_ERR_GGUF;
        ++n_cut;
    }
    CHECK(n_cut > dense);
    CHECK(n_bad == 0);

    // Counts and lengths that would overflow or allocate the machine away.
    for (size_t at : { size_t{ 8 }, size_t{ 16 }, size_t{ 24 } }) {
        for (uint64_t v : { uint64_t{ 1 } << 62, ~uint64_t{ 0 } }) {
            Bytes x = b;
            for (int i = 0; i < 8; ++i) {
                x[at + static_cast<size_t>(i)] = static_cast<uint8_t>(v >> (8 * i));
            }
            CHECK(ts_parse_sidecar(x, s, why) == TRANSCRIBE_ERR_GGUF);
        }
    }
}

void test_metadata() {
    const auto V = TRANSCRIBE_ERR_UNSUPPORTED_VARIANT;
    change("other architecture", [](File & f) { f.set(str("general.architecture", "cohere_v2")); }, "not a cohere_v2");
    change("other name", [](File & f) { f.set(str("general.name", "x")); }, "general.name");
    change("alignment 64", [](File & f) { f.set(u32("general.alignment", 64)); }, "alignment");
    change("pilot kernel norm", [](File & f) { f.set(str(P + "kernel_norm", "gn8_time")); }, "gn8_time", V);
    change("unknown kernel norm", [](File & f) { f.set(str(P + "kernel_norm", "none")); }, "needs kernel_norm", V);
    for (const char * policy : { "pilot_k", "pilot_t", "valid_v2", "" }) {
        change("frame policy", [&](File & f) { f.set(str(P + "frame_policy", policy)); }, "frame_policy", V);
    }
    change("unknown variant", [](File & f) { f.set(str(P + "variant", "cohere_ts_v3")); }, "variant", V);
    change(
        "variant of other tensors",
        [](File & f) {
            f.set(str(P + "variant", "cohere_ts"));
            f.set(str(P + "kernel_norm", "none"));
        },
        "has_sub_kernel");
    change("profile name", [](File & f) { f.set(str(P + "profile", "q4_0")); }, "profile");
    change("profile vs file_type", [](File & f) { f.set(str(P + "profile", "f16")); }, "file_type");
    change("format version", [](File & f) { f.set(u32(P + "version", 1)); }, "version");
    change("large model width", [](File & f) { f.set(u32(P + "enc_d_model", 1280)); }, "enc_d_model");
    change("no null key/value", [](File & f) { f.set(u32(P + "has_null_kv", 0)); }, "has_null_kv");
    change("other base model", [](File & f) { f.set(str(P + "base_model_id", "a/b")); }, "base_model_id");
    change("empty revision", [](File & f) { f.set(str(P + "base_revision", "")); }, "base_revision");
    change("other query recipe", [](File & f) { f.set(str(P + "query_recipe", "x")); }, "query_recipe");
    change("weights source", [](File & f) { f.set(str(P + "weights_source", "swa")); }, "weights_source");
    change("short base hash", [](File & f) { f.set(str(P + "base_sha256", "abc")); }, "base_sha256");
    change("uppercase base hash", [](File & f) { f.set(str(P + "base_sha256", std::string(64, 'A'))); }, "base_sha256");
    change("wrong digest", [](File & f) { f.set(str(P + "schema_sha256", std::string(64, 'b'))); }, "schema_sha256");
    change("unknown key", [](File & f) { f.set(u32(P + "extra", 1)); }, "unknown metadata key");
    change("foreign key", [](File & f) { f.set(u32("tokenizer.x", 1)); }, "unexpected metadata key");
    change("duplicate key", [](File & f) { f.kv.push_back(f.kv.back()); }, "duplicate metadata key");
    change("NUL in a key", [](File & f) { f.kv.back().key += std::string(1, '\0'); }, "malformed metadata");
    change("unknown value type", [](File & f) { f.kv.back().type = 99; }, "malformed metadata");

    // Every key is required, in its type.
    const File ok = kernel_q8();
    for (const Kv & e : ok.kv) {
        File f = ok;
        f.drop(e.key);
        TsSidecar   s;
        std::string why;
        CHECK(ts_parse_sidecar(f.write(), s, why) == TRANSCRIBE_ERR_GGUF);
        f = ok;
        Kv wrong{ e.key, kF32, Bytes(4, 0) };
        f.set(wrong);
        CHECK(ts_parse_sidecar(f.write(), s, why) == TRANSCRIBE_ERR_GGUF);
    }
    // The layer lists are part of the T and V contracts.
    for (const char * key : { "csa_layers", "ref_layers", "solo_layers" }) {
        File f("cohere_ts", TsKind::T, "q8_0", TsProfile::Q8_0);
        f.set(i32s(P + key, { 1, 2 }));
        refuse(key, f, key);
        f.drop(P + key);
        // Without ref_layers the file claims to have no refiners.
        refuse(key, f, std::strcmp(key, "ref_layers") == 0 ? "unexpected tensor 'enc.ts.refine" : key);
    }
}

void test_tensors() {
    change(
        "missing tensor",
        [](File & f) {
            f.tensors.erase(f.tensors.begin() + 5);
            f.redigest();
        },
        "missing tensor");
    change(
        "missing last tensor",
        [](File & f) {
            f.tensors.pop_back();
            f.redigest();
        },
        "missing tensor");
    change(
        "extra tensor",
        [](File & f) {
            f.tensors.push_back({ "zzz", GGML_TYPE_F32, { 1 } });
            f.redigest();
        },
        "unexpected tensor 'zzz'");
    change(
        "extra tensor inside",
        [](File & f) {
            f.tensors.insert(f.tensors.begin(), { "a", GGML_TYPE_F32, { 1 } });
            f.redigest();
        },
        "unexpected tensor 'a'");
    change(
        "duplicate tensor",
        [](File & f) {
            f.tensors.insert(f.tensors.begin(), f.tensors[0]);
            f.redigest();
        },
        "duplicate tensor");
    change(
        "unsorted tensors",
        [](File & f) {
            std::swap(f.tensors[2], f.tensors[3]);
            f.redigest();
        },
        "not sorted");
    change(
        "no tensors",
        [](File & f) {
            f.tensors.clear();
            f.redigest();
        },
        "missing tensor");
    change(
        "wrong shape",
        [](File & f) {
            f.tensor("enc.ts.presence.fc1.weight").ne = { 192, 1540 };
            f.redigest();
        },
        "has shape");
    change(
        "dropped singleton",
        [](File & f) {
            f.tensor("dec.ts.null_kv.0.null_k").ne = { 128, 1, 8 };
            f.redigest();
        },
        "has shape");
    change(
        "five dimensions", [](File & f) { f.tensor("dec.ts.null_kv.0.null_k").ne = { 128, 1, 8, 1, 1 }; },
        "tensor table");
    change("zero dimension", [](File & f) { f.tensor("enc.ts.solo_emb_mean").ne = { 0 }; }, "tensor table");
    change(
        "huge dimension",
        [](File & f) {
            f.tensors.resize(1);
            f.tensors[0].ne = { 1 << 21 };
        },
        "tensor table");
    change(
        "f16 where q8_0 belongs",
        [](File & f) {
            f.tensor("enc.ts.null_bias.fc2.weight").type = GGML_TYPE_F16;
            f.redigest();
        },
        "is f16, need q8_0");
    change(
        "type off the contract",
        [](File & f) {
            f.tensor("enc.ts.null_bias.fc2.weight").type = GGML_TYPE_Q4_0;
            f.redigest();
        },
        "is unsupported, need q8_0");
    change(
        "digest of another table",
        [](File & f) {
            f.set(str(P + "schema_sha256", ts_schema_sha256(ts_expected_tensors(TsKind::K, TsProfile::F32))));
        },
        "schema_sha256 does not match");
}

void test_data() {
    change("overlapping tensors", [](File & f) { f.offset_shift = static_cast<size_t>(-32); }, "32-byte boundary");
    change("gap between tensors", [](File & f) { f.offset_shift = 32; }, "32-byte boundary");
    change("unaligned tensor", [](File & f) { f.offset_shift = 4; }, "32-byte boundary");
    change("truncated data", [](File & f) { f.cut = 4096; }, "file ends inside");
    change("trailing bytes", [](File & f) { f.tail = Bytes(1, 0); }, "trailing bytes");

    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    for (float x : { inf, -inf, nan }) {
        change(
            "non-finite f32",
            [&](File & f) {
                f.poison      = "dec.ts.null_kv.3.null_v";
                f.poison_with = f32_bytes(x);
            },
            "dec.ts.null_kv.3.null_v' holds NaN");
        change(
            "non-finite f16",
            [&](File & f) {
                const ggml_fp16_t h = ggml_fp32_to_fp16(x);
                f.poison            = "enc.ts.presence.fc1.weight";
                f.poison_with       = { static_cast<uint8_t>(h), static_cast<uint8_t>(h >> 8) };
            },
            "enc.ts.presence.fc1.weight' holds NaN");
        // A Q8_0 block starts with its scale, an f16.
        change(
            "non-finite q8_0 scale",
            [&](File & f) {
                const ggml_fp16_t h = ggml_fp32_to_fp16(x);
                f.poison            = "enc.ts.sub_kernel.solo_film.weight";
                f.poison_with       = { static_cast<uint8_t>(h), static_cast<uint8_t>(h >> 8) };
            },
            "enc.ts.sub_kernel.solo_film.weight' holds NaN");
    }
}

void test_files_and_hash() {
    auto sha = [](const std::string & text) {
        transcribe::Sha256 h;
        h.update(text.data(), text.size());
        return h.hex();
    };
    CHECK(sha("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    CHECK(sha("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    CHECK(sha("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
          "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");

    Bytes       b;
    std::string why;
    CHECK(ts_read_file("no/such/file.gguf", b, why) == TRANSCRIBE_ERR_FILE_NOT_FOUND);
    CHECK(ts_file_sha256("no/such/file.gguf").empty());
}

// ts_others_silent's graph on the CPU, from activities [G][V].
std::vector<float> others_silent_graph(const std::vector<float> & a, int G, int V) {
    std::vector<float> u(a.size());
    ggml_backend_t     cpu = ggml_backend_cpu_init();
    ggml_init_params   ip{};
    ip.mem_size          = 256 * ggml_tensor_overhead() + ggml_graph_overhead();
    ip.no_alloc          = true;
    ggml_context * ctx   = ggml_init(ip);
    ggml_tensor *  in    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, V, G);
    ggml_tensor *  out   = ts_others_silent(ctx, ggml_scale_bias(ctx, in, -1.0f, 1.0f));
    ggml_cgraph *  graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    CHECK(out->ne[0] == 1 && out->ne[1] == V && out->ne[2] == G && ggml_nelements(out) == ggml_nelements(in));
    ggml_backend_tensor_set(in, a.data(), 0, a.size() * sizeof(float));
    CHECK(ggml_backend_graph_compute(cpu, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(out, u.data(), 0, u.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    return u;
}

// "Nobody else speaks" for 1 to 8 rows, against the plain product in f64. The
// frames hold random activities, then every subset of rows at exactly 1 with
// the others random, at exactly 0, or one f32 step below 1. Seven of the last
// kind multiply to 2^-168, which f32 rounds to 0: hence FLT_MIN.
void test_speaker_mask() {
    std::mt19937                          rng(8);
    std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
    const float                           below = std::nextafter(1.0f, 0.0f);
    for (int G = 1; G <= TRANSCRIBE_COHERE_V2_TS_MAX_ROWS; ++G) {
        const int          subsets = 1 << G, V = 64 + 3 * subsets;
        std::vector<float> a(static_cast<size_t>(G * V));
        for (int g = 0; g < G; ++g) {
            for (int t = 0; t < V; ++t) {
                const int s = t - 64, rest = s < 0 ? 0 : s / subsets;
                a[static_cast<size_t>(g * V + t)] = s >= 0 && ((s % subsets) >> g & 1) != 0 ? 1.0f :
                                                    rest == 0                               ? uniform(rng) :
                                                    rest == 1                               ? 0.0f :
                                                                                              below;
            }
        }
        std::vector<float> host(a.size());
        ts_others_silent(a.data(), G, V, host.data());
        const std::vector<float> graph = others_silent_graph(a, G, V);
        const TsInputs           in(G, V, a.data(), std::vector<float>(static_cast<size_t>(G) * 768).data());
        bool                     close = true, exact = true, simplex = true;
        for (int g = 0; g < G; ++g) {
            for (int t = 0; t < V; ++t) {
                const size_t i    = static_cast<size_t>(g * V + t);
                double       want = 1.0;
                bool         busy = false;  // another row at exactly 1
                for (int o = 0; o < G; ++o) {
                    const float x = a[static_cast<size_t>(o * V + t)];
                    want *= o == g ? 1.0 : 1.0 - static_cast<double>(x);
                    busy = busy || (o != g && x == 1.0f);
                }
                for (const float u : { host[i], graph[i] }) {
                    close = close && std::fabs(u - want) <= 1e-6 * want + FLT_MIN;  // false for NaN
                    exact = exact && (busy ? u == 0.0f : u > 0.0f || want < FLT_MIN);
                }
                // Silence, target, non-target, overlap: shares of one frame.
                const float * m   = in.stno.data() + 4 * i;
                double        sum = 0.0;
                for (int c = 0; c < 4; ++c) {
                    simplex = simplex && m[c] >= 0.0f && m[c] <= 1.0f;
                    sum += m[c];
                }
                simplex = simplex && std::fabs(sum - 1.0) < 1e-6;
                if (a[i] == 1.0f) {
                    exact = exact && m[0] == 0.0f && m[1] == host[i] && m[2] == 0.0f && m[3] == 1.0f - host[i];
                }
            }
        }
        CHECK(close);
        CHECK(exact);
        CHECK(simplex);
    }
}

// What the C API answers without any model.
void test_api_guards() {
    transcribe_cohere_v2_ts_attach_params ap;
    transcribe_cohere_v2_ts_attach_params_init(&ap);
    CHECK(ap.struct_size == sizeof(ap) && ap.base_sha256 == nullptr);
    transcribe_cohere_v2_ts_info info;
    transcribe_cohere_v2_ts_info_init(&info);
    CHECK(info.struct_size == sizeof(info) && !info.attached && info.variant == nullptr);
    transcribe_cohere_v2_ts_params rp;
    transcribe_cohere_v2_ts_params_init(&rp);
    CHECK(rp.struct_size == sizeof(rp) && rp.pcm == nullptr && rp.activity_frame_ms == 80);
    transcribe_cohere_v2_ts_row row;
    transcribe_cohere_v2_ts_row_init(&row);
    CHECK(row.struct_size == sizeof(row) && !row.eos_hit && !row.cap_hit);
    // The min margin was appended: nothing before it moved.
    static_assert(offsetof(transcribe_cohere_v2_ts_row, null_logit_margin) == 20 &&
                  offsetof(transcribe_cohere_v2_ts_row, eos_hit) == 24 &&
                  offsetof(transcribe_cohere_v2_ts_row, cap_hit) == 25 &&
                  offsetof(transcribe_cohere_v2_ts_row, null_logit_margin_min) == 28);
    // So were the negative vectors, and what get_info says of newer sidecars.
    static_assert(offsetof(transcribe_cohere_v2_ts_params, timestamps) == 72 &&
                  offsetof(transcribe_cohere_v2_ts_params, neg_query) == 80 &&
                  offsetof(transcribe_cohere_v2_ts_info, weights_source) == 32 &&
                  offsetof(transcribe_cohere_v2_ts_info, fork_layer) == 40);
    CHECK(rp.neg_query == nullptr && info.fork_layer == 0 && !info.neg_enroll);
    transcribe_cohere_v2_ts_attach_params_init(nullptr);
    transcribe_cohere_v2_ts_info_init(nullptr);
    transcribe_cohere_v2_ts_params_init(nullptr);
    transcribe_cohere_v2_ts_row_init(nullptr);

    float out[TRANSCRIBE_COHERE_V2_TS_EMBED_DIM];
    float pcm[320] = {};
    CHECK(transcribe_cohere_v2_ts_attach(nullptr, "x", &ap) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_cohere_v2_ts_detach(nullptr) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_cohere_v2_ts_get_info(nullptr, &info) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_cohere_v2_ts_solo_embedding(nullptr, pcm, 320, out) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_cohere_v2_ts_run(nullptr, &rp) == TRANSCRIBE_ERR_INVALID_ARG);
    CHECK(transcribe_cohere_v2_ts_get_row(nullptr, 0, &row) == TRANSCRIBE_ERR_INVALID_ARG);

    // ceil((L + 1 mel frames, the last one invalid) / 8) counts L = n / 160 only.
    const int n_frames[][2] = {
        { -1,     0   },
        { 0,      0   },
        { 159,    0   },
        { 160,    1   },
        { 1439,   1   },
        { 1440,   2   },
        { 224000, 175 },
        { 479999, 375 },
        { 480000, 375 },
    };
    for (const auto & r : n_frames) {
        CHECK(transcribe_cohere_v2_ts_n_frames(r[0]) == r[1]);
    }
}

}  // namespace

int main() {
    test_layouts();
    test_later_layouts();
    test_contrast();
    test_header();
    test_metadata();
    test_tensors();
    test_data();
    test_files_and_hash();
    test_speaker_mask();
    test_api_guards();
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
