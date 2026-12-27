// Word times of a cohere_v2 piece whose text does not fit its audio
// (src/arch/cohere_v2/align.cpp): real words followed by a decoder loop. Parity
// of ordinary alignments with the reference is scripts/check_cohere_v2_align.py.

#include "arch/cohere_v2/align.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace cv2 = transcribe::cohere_v2;

namespace {

int g_checks   = 0;
int g_failures = 0;

#define CHECK(expr)                                                         \
    do {                                                                    \
        ++g_checks;                                                         \
        if (!(expr)) {                                                      \
            ++g_failures;                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
        }                                                                   \
    } while (0)

constexpr int C     = 40;     // classes, blank last
constexpr int BLANK = C - 1;
constexpr int SUB   = 8;

// A row whose CTC head hears label `l` on frames [at, at + 2) for every
// {l, at}, and blank elsewhere; the boundary head has no opinion.
struct Row {
    int                n_mel;
    std::vector<float> ctc, wbh;

    Row(int n_mel_valid, const std::vector<std::pair<int, int>> & heard) :
        n_mel(n_mel_valid),
        ctc(static_cast<size_t>((n_mel_valid + SUB - 1) / SUB) * C, 0.0f),
        wbh(static_cast<size_t>(n_mel_valid) * 2, 0.0f) {
        const int T = (n_mel + SUB - 1) / SUB;
        for (int t = 0; t < T; ++t) {
            ctc[static_cast<size_t>(t) * C + BLANK] = 12.0f;
        }
        for (const auto & h : heard) {
            for (int t = h.second; t < h.second + 2 && t < T; ++t) {
                ctc[static_cast<size_t>(t) * C + BLANK]                          = 0.0f;
                ctc[static_cast<size_t>(t) * C + static_cast<size_t>(h.first)] = 12.0f;
            }
        }
    }

    cv2::AlignOutput align(const std::vector<cv2::CtcWord> & words, bool label_error = false) const {
        return cv2::align_row(words, label_error, ctc.data(), static_cast<int>(ctc.size()) / C, C, BLANK, wbh.data(),
                              n_mel, cv2::AlignParams{});
    }
};

cv2::CtcWord word(const std::string & text, std::vector<int32_t> labels) {
    cv2::CtcWord w;
    w.text   = text;
    w.labels = std::move(labels);
    return w;
}

// Every labelled word is there, in order, inside the row, and marked.
void check_estimated(const cv2::AlignOutput & r, size_t n_words, int n_mel) {
    CHECK(!r.error.empty());
    CHECK(r.words.size() == n_words);
    CHECK(r.frame_labels.empty() && r.anchors.empty());
    int  from    = 0;
    bool ordered = true, lasting = true, marked = true, scored = true;
    for (const auto & w : r.words) {
        ordered = ordered && w.start_frame >= from && w.end_frame >= w.start_frame && w.end_frame <= n_mel;
        lasting = lasting && w.end_frame > w.start_frame;
        marked  = marked && w.estimated;
        scored  = scored && w.align_p >= 0.0f && w.align_p <= 1.0f;
        from    = w.end_frame;
    }
    CHECK(ordered && marked && scored);
    CHECK(lasting || n_words > static_cast<size_t>(n_mel));
}

const std::vector<std::pair<int, int>> k_heard = {
    { 1, 10 },
    { 2, 14 },
    { 3, 40 },
    { 4, 90 }
};

std::vector<cv2::CtcWord> speech() {
    return { word("one", { 1, 2 }), word("two", { 3 }), word(",", {}), word("three", { 4 }) };
}

void test_ordinary_row_is_not_estimated() {
    const cv2::AlignOutput r = Row(2000, k_heard).align(speech());
    CHECK(r.error.empty());
    CHECK(r.words.size() == 3);
    CHECK(static_cast<int>(r.frame_labels.size()) == 250);
    for (const auto & w : r.words) {
        CHECK(!w.estimated);
    }
    CHECK(r.anchors.size() == 3 && r.anchors[0] == std::make_pair(10 * SUB, 16 * SUB));
}

// The failure this exists for: 250 frames, a few real words, then 500 more.
void test_words_before_a_loop_keep_their_place() {
    const Row row(2000, k_heard);
    for (const bool same : { true, false }) {  // "um um um ..." and "to make it to make it ..."
        std::vector<cv2::CtcWord> words = speech();
        for (int i = 0; i < 500; ++i) {
            words.push_back(word("loop", { same ? 7 : 7 + i % 3 }));
        }
        const cv2::AlignOutput r = row.align(words);
        check_estimated(r, 503, 2000);
        const int want[3][2] = {
            { 10 * SUB, 16 * SUB },
            { 40 * SUB, 42 * SUB },
            { 90 * SUB, 92 * SUB }
        };
        for (size_t i = 0; i < 3 && i < r.words.size(); ++i) {
            CHECK(std::abs(r.words[i].start_frame - want[i][0]) <= SUB);
            // A loop label may take the word's last slots: no audio supports it anywhere.
            CHECK(r.words[i].end_frame <= want[i][1]);
            CHECK(r.words[i].align_p > 0.9f);
        }
        CHECK(r.words.size() == 503 && r.words[3].source == 4 && r.words[400].align_p < 0.1f);
    }
}

void test_extremes() {
    std::vector<cv2::CtcWord> many;
    for (int i = 0; i < 600; ++i) {
        many.push_back(word("a", { 1 + i % 2 }));
    }
    for (const int n_mel : { 1, 7, 8, 9, 100, 599, 600, 601 }) {
        check_estimated(Row(n_mel, {}).align(many), 600, n_mel);
    }
    // One label too many, one frame short: the first size that needs the grid.
    check_estimated(Row(16, {}).align({ word("a", { 1, 1 }) }), 1, 16);
    CHECK(Row(24, {}).align({ word("a", { 1, 1 }) }).error.empty());
}

void test_rows_without_words() {
    const Row row(800, {});
    CHECK(row.align({}).error.empty() && row.align({}).words.empty());
    CHECK(row.align({ word("...", {}) }).words.empty());
    const cv2::AlignOutput bad = row.align({ word("a", { 1 }) }, /*label_error=*/true);
    CHECK(!bad.error.empty() && bad.words.empty());
    const cv2::AlignOutput none = Row(0, {}).align({ word("a", { 1 }) });
    CHECK(!none.error.empty() && none.words.empty());
}

}  // namespace

int main() {
    test_ordinary_row_is_not_estimated();
    test_words_before_a_loop_keep_their_place();
    test_extremes();
    test_rows_without_words();
    std::printf("%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
