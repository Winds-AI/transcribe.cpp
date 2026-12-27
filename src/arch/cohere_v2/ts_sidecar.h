// arch/cohere_v2/ts_sidecar.h - the target-speaker sidecar file: a strict
// reader for its GGUF v3 layout.
//
// INTERNAL to src/arch/cohere_v2/. The reader works on the raw bytes, not on
// gguf_context: ggml drops trailing singleton dimensions, and the layout
// digest covers every tensor's rank as written. It allocates no backend
// memory and accepts a closed set of layouts (TsLayout) in three storage
// profiles.

#pragma once

#include "ggml.h"
#include "transcribe.h"

#include <cstdint>
#include <string>
#include <vector>

namespace transcribe::cohere_v2 {

// The network behind a variant name: K = the layer-0 speaker kernel alone,
// T = conditioned encoder blocks alone, V = both. All three carry the null
// key/value and the presence and null-bias heads.
enum class TsKind { K, T, V };
enum class TsProfile { F32, F16, Q8_0 };

// Which modules a sidecar has and where they sit. The defaults are the first
// generation of files, whose metadata names only the variant.
struct TsLayout {
    TsKind kind;
    // The first `fork_layer` encoder blocks run once, for all speakers and
    // without any conditioning. The speaker kernel follows them and every other
    // module sits at or above this block. 0, 4, 8 or 12.
    int    fork_layer = 0;
    bool   refiners   = true;   // T, V: re-estimate the speaker mask on the way up
    bool   contrast   = false;  // a learned weight for subtracting another speaker's enrollment

    TsLayout(TsKind k) : kind(k) {}

    TsLayout(TsKind k, int fork, bool refine, bool contrast_) :
        kind(k),
        fork_layer(fork),
        refiners(refine),
        contrast(contrast_) {}
};

struct TsTensorSpec {
    std::string          name;
    ggml_type            type;
    std::vector<int64_t> ne;  // as in the file: ne0 first, singletons kept
};

// Zero-based encoder layers carrying each module (empty for K).
std::vector<int> ts_csa_layers(const TsLayout & l);
std::vector<int> ts_ref_layers(const TsLayout & l);  // also empty without refiners
std::vector<int> ts_solo_layers(const TsLayout & l);

// The one tensor list a file of this layout and profile may hold, by name.
std::vector<TsTensorSpec> ts_expected_tensors(const TsLayout & l, TsProfile profile);

// SHA-256 over "name type ne0,ne1,...\n" lines.
std::string ts_schema_sha256(const std::vector<TsTensorSpec> & tensors);

struct TsSidecar {
    TsLayout             layout  = TsKind::K;
    TsProfile            profile = TsProfile::F32;
    std::string          variant;
    std::string          profile_name;
    std::string          weights_source;
    std::string          base_sha256;
    uint32_t             step = 0;
    std::vector<int32_t> prompt_ids;
    int32_t              pad_id = 0;
    int32_t              eos_id = 0;

    struct Tensor {
        TsTensorSpec    spec;
        const uint8_t * data   = nullptr;  // into the parsed bytes
        size_t          nbytes = 0;
    };

    std::vector<Tensor> tensors;  // in ts_expected_tensors order

    // The named tensor; it exists for every name of the layout's list.
    const Tensor & at(const std::string & name) const;
};

// Checks everything about the file: header, metadata, tensor names, ranks,
// shapes, types, extents, layout digest and finite values. `out` points into
// `bytes`. On failure `why` says what is wrong and `out` is unspecified.
transcribe_status ts_parse_sidecar(const std::vector<uint8_t> & bytes, TsSidecar & out, std::string & why);

// Reads a whole file that a sidecar can be. FILE_NOT_FOUND / GGUF (too big).
transcribe_status ts_read_file(const std::string & path, std::vector<uint8_t> & bytes, std::string & why);

// Hex SHA-256 of a file of any size; empty when it cannot be read.
std::string ts_file_sha256(const std::string & path);

}  // namespace transcribe::cohere_v2
