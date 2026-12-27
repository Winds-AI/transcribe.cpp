// Stop rule for greedy autoregressive decoders stuck repeating themselves.
//
// Greedy argmax has no way out of a self-reinforcing state: once the likeliest
// continuation of a phrase is the phrase itself, it repeats until the decode
// budget runs out. The guard works on token ids only, so it fits decoders that
// read back a device-side argmax, and leaves output that never loops unchanged.
//
// Two bars. Stopping early cuts off whatever the audio said after the loop, so
// it needs strong evidence: many copies. A decode that already hit its budget
// has failed anyway, so dropping a repeating tail needs less.

#pragma once

#include "transcribe-env.h"
#include "transcribe-log.h"
#include "transcribe.h"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace transcribe {

// When a block repeating at the tail counts as a loop. The evidence is how
// many tokens repeat verbatim, so a block needs `copies` copies spanning at
// least `min_tokens`, but once that span passes `max_tokens` it only has to
// cover `max_tokens`, with at least `min_copies` copies. Short blocks need many
// more copies (a 1-token block needs 64 to stop), so emphatic and sung
// repetition survives; a paragraph-length loop stops before the budget.
struct RepeatBar {
    int max_block;   // longest block looked for
    int copies;      // copies a block needs...
    int min_tokens;  // ...spanning at least this many tokens...
    int max_tokens;  // ...or at most this many...
    int min_copies;  // ...in no fewer than this many copies
};

// Stop mid-decode: 8 copies of a block up to 27 tokens, tapering to 4 copies
// of a 48-128-token block (192-512 tokens), which fits the decode budgets.
constexpr RepeatBar k_stop_bar        = { 128, 8, 64, 192, 4 };
// Trim at a budget stop: 3 copies spanning at least 32 tokens (max_tokens
// never binds). The trim runs once per decode, so it looks for longer blocks.
constexpr RepeatBar k_budget_trim_bar = { 256, 3, 32, 256 * 3, 3 };

// Copies of a `block`-token block that make a loop under `bar`.
constexpr int repeat_copies_needed(const RepeatBar & bar, int block) {
    const int span = std::min(std::max(bar.copies * block, bar.min_tokens), bar.max_tokens);
    return std::max(bar.min_copies, (span + block - 1) / block);
}

// Length of the block repeating at the end of ids[0, n), or 0.
inline int repeating_tail_block(const int32_t * ids, int n, const RepeatBar & bar = k_stop_bar) {
    for (int block = 1; block <= bar.max_block; ++block) {
        const int copies = repeat_copies_needed(bar, block);
        const int span   = block * copies;
        if (span > n) {
            continue;
        }
        bool periodic = true;
        for (int i = n - 1; i >= n - span + block; --i) {
            if (ids[i] != ids[i - block]) {
                periodic = false;
                break;
            }
        }
        if (periodic) {
            return block;
        }
    }
    return 0;
}

// Length of ids[0, n) with every copy of the tail block but the first dropped.
inline int trim_repeating_tail(const int32_t * ids, int n, int block) {
    while (block > 0 && n >= 2 * block && std::equal(ids + n - block, ids + n, ids + n - 2 * block)) {
        n -= block;
    }
    return n;
}

// Loops that drift. A loop need not repeat verbatim: it can drop a token now and
// then ("make it to make it make it to make it") or slide from one cycle into
// the next, and the blocks above match late or never. Such a tail lacks variety,
// so this bar counts its distinct runs of three tokens: a tail is a loop when
// each of them comes up `copies` times on average. Exact loops qualify too. The
// numbers are k_stop_bar's, and other text is nowhere near them: over 64,000
// tokens of transcripts without a loop, short stutters included, the
// lowest-variety 64 tokens still held 31 distinct runs. A loop holds at most 8.
struct DriftBar {
    int min_tokens;  // shortest tail looked at
    int max_tokens;  // longest tail looked at
    int copies;      // average copies of each run of three
};

constexpr DriftBar k_drift_bar = { 64, 256, 8 };

// Length of the shortest tail of ids[0, n) that is a loop under k_drift_bar, or
// 0. Gives up at the first run too many, so ordinary text costs a few dozen
// comparisons of short lists.
inline int drifting_tail(const int32_t * ids, int n) {
    constexpr int   k_max_runs = k_drift_bar.max_tokens / k_drift_bar.copies;
    const int32_t * runs[k_max_runs];
    int             n_runs = 0;
    for (int len = 3; len <= std::min(n, k_drift_bar.max_tokens); ++len) {
        const int32_t * run  = ids + n - len;
        const auto      same = [run](const int32_t * r) {
            return std::equal(r, r + 3, run);
        };
        if (std::none_of(runs, runs + n_runs, same)) {
            if (n_runs == k_max_runs) {
                return 0;
            }
            runs[n_runs++] = run;
        }
        if (len >= k_drift_bar.min_tokens && n_runs * k_drift_bar.copies <= len) {
            return len;
        }
    }
    return 0;
}

// Length of ids[0, n) with the loop in its last `len` tokens cut after the
// first round: where a run of three tokens first comes back.
inline int trim_drifting_tail(const int32_t * ids, int n, int len) {
    for (int i = n - len + 1; i + 3 <= n; ++i) {
        for (int j = n - len; j < i; ++j) {
            if (std::equal(ids + i, ids + i + 3, ids + j)) {
                return i;
            }
        }
    }
    return n;
}

// TRANSCRIBE_NO_REPETITION_GUARD=1 turns the guard off (reference parity).
inline bool repetition_guard_enabled() {
    static const bool enabled = !env::flag("TRANSCRIBE_NO_REPETITION_GUARD");
    return enabled;
}

// Call after appending a token. On a loop, trims `ids` to one copy, logs at
// `level` (a WARN unless the decode is an interim one) tagged `who`, and
// returns true: the caller stops decoding and reports
// TRANSCRIBE_ERR_OUTPUT_REPETITION, since whatever the audio said after the
// loop was never decoded.
inline bool stop_on_repetition(std::vector<int32_t> & ids,
                               const char *           who,
                               transcribe_log_level   level = TRANSCRIBE_LOG_LEVEL_WARN) {
    if (!repetition_guard_enabled()) {
        return false;
    }
    const int n     = static_cast<int>(ids.size());
    const int block = repeating_tail_block(ids.data(), n);
    if (block == 0) {
        return false;
    }
    ids.resize(static_cast<size_t>(trim_repeating_tail(ids.data(), n, block)));
    log_msg(level,
            "%s: output began repeating a %d-token block; decode stopped with the repeats dropped (%d tokens "
            "kept). The transcript may be incomplete.",
            who, block, static_cast<int>(ids.size()));
    return true;
}

// stop_on_repetition for decoders whose loops drift: the verbatim bar first,
// then k_drift_bar.
inline bool stop_on_drifting_repetition(std::vector<int32_t> & ids,
                                        const char *           who,
                                        transcribe_log_level   level = TRANSCRIBE_LOG_LEVEL_WARN) {
    if (stop_on_repetition(ids, who, level)) {
        return true;
    }
    const int n   = static_cast<int>(ids.size());
    const int len = repetition_guard_enabled() ? drifting_tail(ids.data(), n) : 0;
    if (len == 0) {
        return false;
    }
    ids.resize(static_cast<size_t>(trim_drifting_tail(ids.data(), n, len)));
    log_msg(level,
            "%s: the last %d tokens of the output were a loop; decode stopped with the repeats dropped (%d tokens "
            "kept). The transcript may be incomplete.",
            who, len, static_cast<int>(ids.size()));
    return true;
}

// Call once when a decode stopped at its budget or context window before eos.
// Drops the repeats of a block repeating at the tail, at the lower budget-stop
// bar, and logs what it dropped at `level`.
inline void trim_repetition_at_budget_stop(std::vector<int32_t> & ids,
                                           const char *           who,
                                           transcribe_log_level   level = TRANSCRIBE_LOG_LEVEL_WARN) {
    if (!repetition_guard_enabled()) {
        return;
    }
    const int n     = static_cast<int>(ids.size());
    const int block = repeating_tail_block(ids.data(), n, k_budget_trim_bar);
    if (block == 0) {
        return;
    }
    ids.resize(static_cast<size_t>(trim_repeating_tail(ids.data(), n, block)));
    log_msg(level, "%s: dropped %d tokens of a repeating %d-token block at the budget stop", who,
            n - static_cast<int>(ids.size()), block);
}

// Why a batched decode row stopped, as reported through a shared step loop's
// stop_out. Non-zero means the row never reached eos.
enum DecodeStop : char {
    k_stop_eos        = 0,
    k_stop_budget     = 1,  // generation budget or context window
    k_stop_repetition = 2,  // stop_on_repetition
};

inline transcribe_status decode_stop_status(char stop) {
    switch (stop) {
        case k_stop_eos:
            return TRANSCRIBE_OK;
        case k_stop_repetition:
            return TRANSCRIBE_ERR_OUTPUT_REPETITION;
        default:
            return TRANSCRIBE_ERR_OUTPUT_TRUNCATED;
    }
}

}  // namespace transcribe
