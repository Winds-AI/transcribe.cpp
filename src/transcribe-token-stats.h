// transcribe-token-stats.h - how sure a decoder was of one emitted token:
// transcribe_token::p, entropy and margin from the step's logits.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace transcribe {

struct TokenStats {
    float p       = NAN;  // softmax probability of the emitted token
    float entropy = NAN;  // Shannon entropy of the softmax, nats
    float margin  = NAN;  // its logit minus the best other token's
};

// The logit of `id` minus the best other one. `id` must be in range.
inline float token_margin(const float * logits, size_t n, int32_t id) {
    const size_t k     = static_cast<size_t>(id);
    float        other = -INFINITY;
    for (size_t i = 0; i < n; ++i) {
        other = i != k && logits[i] > other ? logits[i] : other;
    }
    return logits[k] - other;
}

// `id` is the emitted token's index into the n logits. All NaN when the row
// cannot be scored (id out of range, n < 2, or a non-finite emitted logit).
inline TokenStats token_stats(const float * logits, size_t n, int32_t id) {
    TokenStats out;
    if (logits == nullptr || n < 2 || id < 0 || static_cast<size_t>(id) >= n || !std::isfinite(logits[id])) {
        return out;
    }
    const size_t k     = static_cast<size_t>(id);
    float        other = -INFINITY;
    for (size_t i = 0; i < n; ++i) {
        other = i != k && logits[i] > other ? logits[i] : other;
    }
    const float max = std::max(logits[k], other);
    // With d = x - max: H = log(sum e^d) - sum(d e^d) / sum(e^d). Masked
    // (-inf) and vanishing terms add nothing.
    double      sum = 0.0, weighted = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const float d = logits[i] - max;
        if (d > -80.0f) {
            const double e = std::exp(d);
            sum += e;
            weighted += e * d;
        }
    }
    out.p       = static_cast<float>(std::exp(static_cast<double>(logits[k] - max)) / sum);
    out.entropy = static_cast<float>(std::max(0.0, std::log(sum) - weighted / sum));
    out.margin  = logits[k] - other;
    return out;
}

}  // namespace transcribe
