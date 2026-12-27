// arch/cohere_v2/ts_sidecar.cpp - the strict sidecar reader (ts_sidecar.h).

#include "ts_sidecar.h"

#include "transcribe-load-common.h"
#include "transcribe-path.h"
#include "transcribe-sha256.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <map>
#include <stdexcept>

namespace transcribe::cohere_v2 {

namespace {

constexpr uint64_t kAlign        = 32;
// The largest layout (V in F32) is under 96 MB.
constexpr uint64_t kMaxFileBytes = 256ull << 20;
constexpr size_t   kMaxKv        = 256;
constexpr size_t   kMaxString    = 4096;
constexpr size_t   kMaxArray     = 4096;

const char * const kPrefix = "stt.cohere_v2.ts.";

// GGUF v3 value types.
enum : uint32_t { kU8 = 0, kI8, kU16, kI16, kU32, kI32, kF32, kBool, kString, kArray, kU64, kI64, kF64 };

size_t scalar_size(uint32_t type) {
    switch (type) {
        case kU8:
        case kI8:
        case kBool:
            return 1;
        case kU16:
        case kI16:
            return 2;
        case kU32:
        case kI32:
        case kF32:
            return 4;
        case kU64:
        case kI64:
        case kF64:
            return 8;
        default:
            return 0;
    }
}

// Little-endian reads that never leave the buffer.
class Cursor {
  public:
    Cursor(const uint8_t * p, size_t n) : p_(p), n_(n) {}

    size_t pos() const { return i_; }

    bool skip(uint64_t n) {
        if (n > n_ - i_) {
            return false;
        }
        i_ += static_cast<size_t>(n);
        return true;
    }

    bool u32(uint32_t & v) {
        uint64_t w = 0;
        if (!le(4, w)) {
            return false;
        }
        v = static_cast<uint32_t>(w);
        return true;
    }

    bool u64(uint64_t & v) { return le(8, v); }

    bool str(std::string & s, size_t max) {
        uint64_t n = 0;
        if (!u64(n) || n > max || n > n_ - i_) {
            return false;
        }
        s.assign(reinterpret_cast<const char *>(p_ + i_), static_cast<size_t>(n));
        i_ += static_cast<size_t>(n);
        return s.find('\0') == std::string::npos;
    }

  private:
    bool le(size_t n, uint64_t & v) {
        if (n > n_ - i_) {
            return false;
        }
        v = 0;
        for (size_t k = 0; k < n; ++k) {
            v |= uint64_t{ p_[i_ + k] } << (8 * k);
        }
        i_ += n;
        return true;
    }

    const uint8_t * p_;
    size_t          n_;
    size_t          i_ = 0;
};

struct Value {
    uint32_t             type = 0;
    uint32_t             elem = 0;  // arrays: value type and length
    uint64_t             n    = 0;
    uint32_t             u32  = 0;
    std::string          str;
    std::vector<int32_t> i32s;
};

uint64_t padded(uint64_t n) {
    return (n + kAlign - 1) / kAlign * kAlign;
}

bool is_hex64(const std::string & s) {
    return s.size() == 64 && s.find_first_not_of("0123456789abcdef") == std::string::npos;
}

const char * type_name(ggml_type t) {
    return t == GGML_TYPE_F32 ? "f32" : t == GGML_TYPE_F16 ? "f16" : t == GGML_TYPE_Q8_0 ? "q8_0" : "unsupported";
}

std::string shape_text(const std::vector<int64_t> & ne) {
    std::string s;
    for (size_t i = 0; i < ne.size(); ++i) {
        s += (i == 0 ? "" : ",") + std::to_string(ne[i]);
    }
    return s;
}

}  // namespace

// Where the modules sit for each fork layer (the trainer's FORK_LAYOUT_24L).
std::vector<int> ts_csa_layers(const TsLayout & l) {
    if (l.kind == TsKind::K) {
        return {};
    }
    switch (l.fork_layer) {
        case 4:
            return { 6, 10, 15, 20 };
        case 8:
            return { 9, 13, 17, 21 };
        case 12:
            return { 13, 16, 19, 22 };
        default:
            return { 3, 7, 13, 19 };
    }
}

std::vector<int> ts_ref_layers(const TsLayout & l) {
    if (l.kind == TsKind::K || !l.refiners) {
        return {};
    }
    switch (l.fork_layer) {
        case 4:
            return { 9, 14, 19 };
        case 8:
            return { 11, 15, 19 };
        case 12:
            return { 15, 19, 22 };
        default:
            return { 7, 13, 19 };
    }
}

std::vector<int> ts_solo_layers(const TsLayout & l) {
    if (l.kind == TsKind::K) {
        return {};
    }
    switch (l.fork_layer) {
        case 4:
            return { 4, 8, 12, 16, 20 };
        case 8:
            return { 8, 11, 15, 19 };
        case 12:
            return { 12, 15, 19, 22 };
        default:
            return l.kind == TsKind::T ? std::vector<int>{ 0, 3, 7, 13 } : std::vector<int>{ 0, 3, 7, 13, 19 };
    }
}

std::vector<TsTensorSpec> ts_expected_tensors(const TsLayout & l, TsProfile profile) {
    // H: the two matrices whose width is no multiple of Q8_0's 32-weight
    // block stay F16 in the Q8_0 profile. M: the large matrices.
    const ggml_type F = GGML_TYPE_F32;
    const ggml_type H = profile == TsProfile::F32 ? F : GGML_TYPE_F16;
    const ggml_type M = profile == TsProfile::Q8_0 ? GGML_TYPE_Q8_0 : H;

    std::vector<TsTensorSpec> out;
    auto                      add = [&](const std::string & name, ggml_type type, std::vector<int64_t> ne) {
        out.push_back({ name, type, std::move(ne) });
    };
    auto affine = [&](const std::string & stem, ggml_type type, std::vector<int64_t> w, std::vector<int64_t> b) {
        add(stem + ".weight", type, std::move(w));
        add(stem + ".bias", F, std::move(b));
    };

    add("enc.ts.solo_emb_mean", F, { 768 });
    affine("enc.ts.presence.fc1", H, { 1540, 192 }, { 192 });
    affine("enc.ts.presence.fc2", F, { 192, 1 }, { 1 });
    affine("enc.ts.null_bias.fc1", H, { 1537, 128 }, { 128 });
    affine("enc.ts.null_bias.fc2", M, { 128, 32 }, { 32 });
    for (int j = 0; j < 4; ++j) {
        const std::string p = "dec.ts.null_kv." + std::to_string(j) + ".";
        add(p + "null_k", F, { 128, 1, 8, 1 });
        add(p + "null_v", F, { 128, 1, 8, 1 });
        add(p + "null_logit_bias", F, { 1, 1, 8, 1 });
    }
    if (l.contrast) {
        add("enc.ts.enr_contrast.raw_lambda", F, { 1 });
    }
    if (l.kind != TsKind::T) {
        const std::string p = "enc.ts.sub_kernel.";
        affine(p + "audio_in", F, { 1, 768, 256 }, { 256 });
        affine(p + "mask_in", F, { 5, 5, 256 }, { 256 });
        affine(p + "solo_film", M, { 768, 512 }, { 512 });
        for (const char * n : { "1", "2" }) {
            affine(p + "dw" + n, F, { 7, 1, 256 }, { 256 });
            affine(p + "pw" + n, F, { 1, 256, 256 }, { 256 });
            affine(p + "norm" + n, F, { 256 }, { 256 });
        }
        affine(p + "out_proj", F, { 1, 256, 1536 }, { 1536 });
    }
    if (l.kind != TsKind::K) {
        // One table per block, the unused ones below the fork included.
        for (int i = 0; i < 24; ++i) {
            affine("enc.ts.fddt." + std::to_string(i), F, { 768, 4 }, { 768, 4 });
        }
        for (int i : ts_solo_layers(l)) {
            const std::string p = "enc.ts.solo_inj." + std::to_string(i) + ".";
            affine(p + "fc1", M, { 768, 256 }, { 256 });
            affine(p + "fc2", M, { 256, 1536 }, { 1536 });
            add(p + "gate", F, { 1 });
        }
        for (int i : ts_csa_layers(l)) {
            const std::string p = "enc.ts.cross." + std::to_string(i) + ".";
            affine(p + "norm", F, { 768 }, { 768 });
            for (const char * n : { "q", "k", "v", "out" }) {
                affine(p + n, M, { 768, 768 }, { 768 });
            }
            add(p + "gate", F, { 1 });
            const std::string f = "enc.ts.cross_ffn." + std::to_string(i) + ".";
            affine(f + "norm", F, { 768 }, { 768 });
            affine(f + "gate_proj", F, { 768, 1024 }, { 1024 });
            affine(f + "up_proj", M, { 768, 1024 }, { 1024 });
            affine(f + "down_proj", M, { 1024, 768 }, { 768 });
            add(f + "gate", F, { 1 });
        }
        for (int i : ts_ref_layers(l)) {
            const std::string p = "enc.ts.refine." + std::to_string(i) + ".";
            affine(p + "norm", F, { 768 }, { 768 });
            affine(p + "act", F, { 768, 1 }, { 1 });
            affine(p + "solo_k", M, { 768, 64 }, { 64 });
            affine(p + "enc_k", M, { 768, 64 }, { 64 });
            add(p + "sim_scale", F, { 1 });
            add(p + "gate", F, { 1 });
        }
    }
    std::sort(out.begin(), out.end(), [](const auto & a, const auto & b) { return a.name < b.name; });
    return out;
}

std::string ts_schema_sha256(const std::vector<TsTensorSpec> & tensors) {
    Sha256 h;
    for (const auto & t : tensors) {
        const std::string line = t.name + " " + type_name(t.type) + " " + shape_text(t.ne) + "\n";
        h.update(line.data(), line.size());
    }
    return h.hex();
}

const TsSidecar::Tensor & TsSidecar::at(const std::string & name) const {
    const auto it = std::lower_bound(tensors.begin(), tensors.end(), name,
                                     [](const Tensor & t, const std::string & n) { return t.spec.name < n; });
    if (it == tensors.end() || it->spec.name != name) {
        throw std::logic_error("cohere_v2: no sidecar tensor " + name);
    }
    return *it;
}

transcribe_status ts_parse_sidecar(const std::vector<uint8_t> & bytes, TsSidecar & out, std::string & why) {
    auto bad = [&](const std::string & msg, transcribe_status st = TRANSCRIBE_ERR_GGUF) {
        why = msg;
        return st;
    };

    // ---- header ----
    Cursor c(bytes.data(), bytes.size());
    if (bytes.size() < 24 || std::memcmp(bytes.data(), "GGUF", 4) != 0) {
        return bad("not a GGUF file");
    }
    c.skip(4);
    uint32_t version   = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    c.u32(version);
    c.u64(n_tensors);
    c.u64(n_kv);
    if (version != 3) {
        return bad("GGUF version " + std::to_string(version) + ", need little-endian 3");
    }
    if (n_kv > kMaxKv || n_tensors > 1024) {
        return bad("implausible GGUF header counts");
    }

    // ---- metadata ----
    std::map<std::string, Value> kv;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        Value       v;
        if (!c.str(key, kMaxString) || !c.u32(v.type)) {
            return bad("truncated or malformed metadata");
        }
        bool ok = true;
        if (v.type == kString) {
            ok = c.str(v.str, kMaxString);
        } else if (v.type == kArray) {
            ok = c.u32(v.elem) && c.u64(v.n) && v.n <= kMaxArray;
            for (uint64_t k = 0; ok && k < v.n; ++k) {
                std::string s;
                uint32_t    w = 0;
                if (v.elem == kI32) {
                    ok = c.u32(w);
                    v.i32s.push_back(static_cast<int32_t>(w));
                } else if (v.elem == kString) {
                    ok = c.str(s, kMaxString);
                } else {
                    ok = scalar_size(v.elem) != 0 && c.skip(scalar_size(v.elem));
                }
            }
        } else if (v.type == kU32) {
            ok = c.u32(v.u32);
        } else {
            ok = scalar_size(v.type) != 0 && c.skip(scalar_size(v.type));
        }
        if (!ok) {
            return bad("truncated or malformed metadata value for '" + key + "'");
        }
        if (key.rfind("general.", 0) != 0 && key.rfind(kPrefix, 0) != 0) {
            return bad("unexpected metadata key '" + key + "'");
        }
        if (!kv.emplace(key, std::move(v)).second) {
            return bad("duplicate metadata key '" + key + "'");
        }
    }

    std::string missing;  // the first key that is absent or of another type
    size_t      n_used = 0;
    auto        find   = [&](const std::string & key, uint32_t type) -> const Value * {
        const auto it = kv.find(key);
        if (it == kv.end() || it->second.type != type || (type == kArray && it->second.elem != kI32)) {
            missing = missing.empty() ? key : missing;
            return nullptr;
        }
        n_used += key.rfind(kPrefix, 0) == 0;
        return &it->second;
    };
    auto str = [&](const char * key) {
        const Value * v = find(kPrefix + std::string(key), kString);
        return v != nullptr ? v->str : std::string();
    };
    auto u32 = [&](const char * key) {
        const Value * v = find(kPrefix + std::string(key), kU32);
        return v != nullptr ? v->u32 : 0u;
    };

    // Added after the first files: absent means 0.
    auto opt_u32 = [&](const char * key) {
        return kv.count(kPrefix + std::string(key)) != 0 ? u32(key) : 0u;
    };

    const Value * arch = find("general.architecture", kString);
    if (arch == nullptr || arch->str != "cohere_v2_ts_adapter") {
        return bad("not a cohere_v2 target-speaker sidecar (general.architecture is '" +
                   (arch != nullptr ? arch->str : std::string("missing")) + "')");
    }
    const Value * name = find("general.name", kString);
    if (name == nullptr || name->str != "Cohere-TS v2 Target-Speaker Adapter") {
        return bad("unexpected general.name");
    }
    if (kv.count("general.alignment") != 0) {
        const Value * a = find("general.alignment", kU32);
        if (a == nullptr || a->u32 != kAlign) {
            return bad("general.alignment must be 32");
        }
    }

    // Which network. Names first: they give the clearest rejection.
    out.variant                    = str("variant");
    const std::string kernel_norm  = str("kernel_norm");
    const std::string frame_policy = str("frame_policy");
    if (!missing.empty()) {
        return bad("metadata '" + missing + "' is missing or has the wrong type");
    }
    if (kernel_norm == "gn8_time") {
        return bad("kernel_norm 'gn8_time' (the pilots' GroupNorm over time) is not supported; retrain with 'ln256'",
                   TRANSCRIBE_ERR_UNSUPPORTED_VARIANT);
    }
    if (frame_policy != "valid_v1") {
        return bad("frame_policy '" + frame_policy + "' is not supported (need 'valid_v1')",
                   TRANSCRIBE_ERR_UNSUPPORTED_VARIANT);
    }
    const char * want_norm = "ln256";
    if (out.variant == "sub_kernel" || out.variant == "sub_kernel_ln") {
        out.layout = TsKind::K;
    } else if (out.variant == "cohere_ts") {
        out.layout = TsKind::T;
        want_norm  = "none";
    } else if (out.variant == "cohere_ts_v2") {
        out.layout = TsKind::V;
    } else {
        return bad("variant '" + out.variant + "' is not supported", TRANSCRIBE_ERR_UNSUPPORTED_VARIANT);
    }
    if (kernel_norm != want_norm) {
        return bad("variant '" + out.variant + "' needs kernel_norm '" + want_norm + "', not '" + kernel_norm + "'",
                   TRANSCRIBE_ERR_UNSUPPORTED_VARIANT);
    }

    out.profile_name   = str("profile");
    uint32_t file_type = 0;
    if (out.profile_name == "f32") {
        out.profile = TsProfile::F32;
    } else if (out.profile_name == "f16") {
        out.profile = TsProfile::F16;
        file_type   = 1;
    } else if (out.profile_name == "q8_0") {
        out.profile = TsProfile::Q8_0;
        file_type   = 7;
    } else {
        return bad("profile '" + out.profile_name + "' is not one of f32, f16, q8_0");
    }
    const Value * ft = find("general.file_type", kU32);
    if (ft == nullptr || ft->u32 != file_type) {
        return bad("general.file_type does not match profile '" + out.profile_name + "'");
    }

    struct Fixed {
        const char * key;
        uint32_t     want;
    };

    for (const Fixed & f : {
             Fixed{ "version",        2                                      },
             Fixed{ "enc_d_model",    768                                    },
             Fixed{ "dec_d_model",    1024                                   },
             Fixed{ "enc_n_layers",   24                                     },
             Fixed{ "dec_n_layers",   4                                      },
             Fixed{ "enc_n_heads",    8                                      },
             Fixed{ "dec_n_heads",    8                                      },
             Fixed{ "solo_emb_layer", 0                                      },
             Fixed{ "has_null_kv",    1                                      },
             Fixed{ "has_sub_kernel", out.layout.kind == TsKind::T ? 0u : 1u }
    }) {
        const uint32_t got = u32(f.key);
        if (missing.empty() && got != f.want) {
            return bad(std::string("metadata '") + kPrefix + f.key + "' is " + std::to_string(got) + ", need " +
                       std::to_string(f.want));
        }
    }
    const uint32_t fork = opt_u32("fork_layer");
    if (fork != 0 && fork != 4 && fork != 8 && fork != 12) {
        return bad(std::string("metadata '") + kPrefix + "fork_layer' is " + std::to_string(fork) +
                   ", need 0, 4, 8 or 12");
    }
    const uint32_t contrast = opt_u32("enable_neg_enroll");
    if (contrast > 1) {
        return bad(std::string("metadata '") + kPrefix + "enable_neg_enroll' is not 0 or 1");
    }
    if (!missing.empty()) {
        return bad("metadata '" + missing + "' is missing or has the wrong type");
    }
    out.layout.fork_layer           = static_cast<int>(fork);
    out.layout.contrast             = contrast == 1;
    out.step                        = u32("step");
    out.pad_id                      = static_cast<int32_t>(u32("pad_id"));
    out.eos_id                      = static_cast<int32_t>(u32("eos_id"));
    out.weights_source              = str("weights_source");
    out.base_sha256                 = str("base_sha256");
    const std::string base_model_id = str("base_model_id");
    const std::string base_revision = str("base_revision");
    const std::string query_recipe  = str("query_recipe");
    const std::string schema_sha256 = str("schema_sha256");
    if (const Value * v = find(std::string(kPrefix) + "prompt_ids", kArray); v != nullptr) {
        out.prompt_ids = v->i32s;
    }
    if (out.layout.kind != TsKind::K) {
        // A file without refiners has an empty ref_layers, which gguf's Python
        // writer leaves out altogether. The tensor table has to agree.
        const auto refs     = kv.find(std::string(kPrefix) + "ref_layers");
        const bool empty    = refs != kv.end() && refs->second.type == kArray && refs->second.n == 0;
        out.layout.refiners = refs != kv.end() && !empty;
        n_used += empty;

        struct Layers {
            const char *     key;
            std::vector<int> want;
        };

        for (const Layers & l : {
                 Layers{ "csa_layers",  ts_csa_layers(out.layout)  },
                 Layers{ "ref_layers",  ts_ref_layers(out.layout)  },
                 Layers{ "solo_layers", ts_solo_layers(out.layout) }
        }) {
            if (l.want.empty()) {
                continue;
            }
            const Value * v = find(std::string(kPrefix) + l.key, kArray);
            if (v != nullptr && !std::equal(v->i32s.begin(), v->i32s.end(), l.want.begin(), l.want.end())) {
                return bad(std::string("metadata '") + kPrefix + l.key + "' does not list the layers of variant '" +
                           out.variant + "' at fork_layer " + std::to_string(fork));
            }
        }
    }
    if (!missing.empty()) {
        return bad("metadata '" + missing + "' is missing or has the wrong type");
    }
    if (base_model_id != "CohereLabs/cohere-transcribe-2.0-nano") {
        return bad("base_model_id '" + base_model_id + "' is not the nano model");
    }
    if (base_revision.empty()) {
        return bad("base_revision is empty");
    }
    if (query_recipe != "nano_block0_vad_v1") {
        return bad("query_recipe '" + query_recipe + "' is not 'nano_block0_vad_v1'");
    }
    if (out.weights_source != "raw" && out.weights_source != "ema") {
        return bad("weights_source '" + out.weights_source + "' is not 'raw' or 'ema'");
    }
    if (!is_hex64(out.base_sha256) || !is_hex64(schema_sha256)) {
        return bad("base_sha256 / schema_sha256 must be 64 lowercase hex digits");
    }
    // Every key of ours was read above, so a surplus one is unknown.
    if (n_used != static_cast<size_t>(std::count_if(kv.begin(), kv.end(),
                                                    [](const auto & e) { return e.first.rfind(kPrefix, 0) == 0; }))) {
        return bad(std::string("unknown metadata key under '") + kPrefix + "'");
    }

    // ---- tensor table ----
    const std::vector<TsTensorSpec> want = ts_expected_tensors(out.layout, out.profile);
    std::vector<TsTensorSpec>       got;
    std::vector<uint64_t>           offsets;
    for (uint64_t i = 0; i < n_tensors; ++i) {
        TsTensorSpec t;
        uint32_t     rank = 0, type = 0;
        uint64_t     offset = 0;
        bool         ok     = c.str(t.name, kMaxString) && c.u32(rank) && rank >= 1 && rank <= 4;
        for (uint32_t d = 0; ok && d < rank; ++d) {
            uint64_t n = 0;
            ok         = c.u64(n) && n >= 1 && n <= (1u << 20);
            t.ne.push_back(static_cast<int64_t>(n));
        }
        if (!ok || !c.u32(type) || !c.u64(offset)) {
            return bad("truncated or malformed tensor table (entry " + std::to_string(i) + ")");
        }
        t.type = type < GGML_TYPE_COUNT ? static_cast<ggml_type>(type) : GGML_TYPE_COUNT;
        if (!got.empty() && !(got.back().name < t.name)) {
            return bad(got.back().name == t.name ? "duplicate tensor '" + t.name + "'" :
                                                   "tensors are not sorted by name at '" + t.name + "'");
        }
        got.push_back(std::move(t));
        offsets.push_back(offset);
    }
    for (size_t i = 0; i < std::max(got.size(), want.size()); ++i) {
        if (i >= want.size() || (i < got.size() && got[i].name < want[i].name)) {
            return bad("unexpected tensor '" + got[i].name + "' for variant '" + out.variant + "'");
        }
        if (i >= got.size() || got[i].name != want[i].name) {
            return bad("missing tensor '" + want[i].name + "' for variant '" + out.variant + "'");
        }
        if (got[i].ne != want[i].ne) {
            return bad("tensor '" + want[i].name + "' has shape [" + shape_text(got[i].ne) + "], need [" +
                       shape_text(want[i].ne) + "]");
        }
        if (got[i].type != want[i].type) {
            return bad("tensor '" + want[i].name + "' is " + type_name(got[i].type) + ", need " +
                       type_name(want[i].type) + " in profile '" + out.profile_name + "'");
        }
    }
    if (ts_schema_sha256(got) != schema_sha256) {
        return bad("schema_sha256 does not match the tensor table");
    }

    // ---- data ----
    const uint64_t data = padded(c.pos());
    uint64_t       end  = 0;  // of the tensors so far, relative to `data`
    out.tensors.clear();
    for (size_t i = 0; i < got.size(); ++i) {
        uint64_t rows = 1;
        for (size_t d = 1; d < got[i].ne.size(); ++d) {
            rows *= static_cast<uint64_t>(got[i].ne[d]);
        }
        const uint64_t nbytes = ggml_row_size(got[i].type, got[i].ne[0]) * rows;
        if (offsets[i] != padded(end)) {
            return bad("tensor '" + got[i].name + "' is not at the next 32-byte boundary");
        }
        end = offsets[i] + nbytes;
        if (data + end > bytes.size()) {
            return bad("file ends inside tensor '" + got[i].name + "'");
        }
        const uint8_t * p = bytes.data() + data + offsets[i];
        if (!ggml_validate_row_data(got[i].type, p, static_cast<size_t>(nbytes))) {
            return bad("tensor '" + got[i].name + "' holds NaN or infinite values");
        }
        out.tensors.push_back({ std::move(got[i]), p, static_cast<size_t>(nbytes) });
    }
    if (bytes.size() > data + padded(end)) {
        return bad("trailing bytes after the last tensor");
    }
    return TRANSCRIBE_OK;
}

transcribe_status ts_read_file(const std::string & path, std::vector<uint8_t> & bytes, std::string & why) {
    std::error_code         ec;
    const auto              n = std::filesystem::file_size(path_from_utf8(path), ec);
    load_common::BinaryFile f;
    if (ec || !f.open(path)) {
        why = "cannot open the file";
        return TRANSCRIBE_ERR_FILE_NOT_FOUND;
    }
    if (n > kMaxFileBytes) {
        why = "the file is far larger than any sidecar";
        return TRANSCRIBE_ERR_GGUF;
    }
    bytes.resize(static_cast<size_t>(n));
    if (n > 0 && !f.read_at(0, bytes.data(), bytes.size())) {
        why = "cannot read the file";
        return TRANSCRIBE_ERR_FILE_NOT_FOUND;
    }
    return TRANSCRIBE_OK;
}

std::string ts_file_sha256(const std::string & path) {
    std::error_code         ec;
    const uint64_t          n = std::filesystem::file_size(path_from_utf8(path), ec);
    load_common::BinaryFile f;
    if (ec || !f.open(path)) {
        return {};
    }
    Sha256               h;
    std::vector<uint8_t> buf(4u << 20);
    for (uint64_t at = 0; at < n; at += buf.size()) {
        const size_t k = static_cast<size_t>(std::min<uint64_t>(buf.size(), n - at));
        if (!f.read_at(at, buf.data(), k)) {
            return {};
        }
        h.update(buf.data(), k);
    }
    return h.hex();
}

}  // namespace transcribe::cohere_v2
