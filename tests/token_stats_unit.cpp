// token_stats_unit.cpp - decoder uncertainty: the arithmetic behind
// transcribe_token::p / entropy / margin, and the append-only ABI of the
// fields added to transcribe_token and transcribe_word.

#include "transcribe-session.h"
#include "transcribe-token-stats.h"
#include "transcribe.h"

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

bool near(double a, double b, double eps = 1e-5) {
    return std::fabs(a - b) <= eps;
}

void test_known_rows() {
    // Uniform: no preference at all.
    const std::vector<float> flat(1024, 3.5f);
    transcribe::TokenStats   s = transcribe::token_stats(flat.data(), flat.size(), 7);
    CHECK(near(s.p, 1.0 / 1024) && near(s.entropy, std::log(1024.0)) && s.margin == 0.0f);

    // Two live tokens at 3:1, the rest masked.
    const float inf   = std::numeric_limits<float>::infinity();
    const float row[] = { -inf, std::log(3.0f), -inf, 0.0f };
    s                 = transcribe::token_stats(row, 4, 1);
    CHECK(near(s.p, 0.75) && near(s.margin, std::log(3.0)));
    CHECK(near(s.entropy, -(0.75 * std::log(0.75) + 0.25 * std::log(0.25))));
    // The runner-up instead: a token the argmax did not pick.
    s = transcribe::token_stats(row, 4, 3);
    CHECK(near(s.p, 0.25) && near(s.margin, -std::log(3.0)));

    // Certain, at magnitudes where a plain exp overflows.
    const float sure[] = { 900.0f, 100.0f, -900.0f };
    s                  = transcribe::token_stats(sure, 3, 0);
    CHECK(s.p == 1.0f && s.entropy == 0.0f && s.margin == 800.0f);
}

void test_unscorable_rows() {
    const float inf   = std::numeric_limits<float>::infinity();
    const float row[] = { 1.0f, -inf };
    for (const auto & s : { transcribe::token_stats(nullptr, 2, 0), transcribe::token_stats(row, 1, 0),
                            transcribe::token_stats(row, 2, -1), transcribe::token_stats(row, 2, 2),
                            transcribe::token_stats(row, 2, 1) }) {
        CHECK(std::isnan(s.p) && std::isnan(s.entropy) && std::isnan(s.margin));
    }
}

void test_against_plain_softmax() {
    std::mt19937                    rng(17);
    std::normal_distribution<float> dist(0.0f, 6.0f);
    for (int trial = 0; trial < 20; ++trial) {
        std::vector<float> x(16384);
        for (float & v : x) {
            v = dist(rng);
        }
        const int32_t id = trial * 700;
        double        z = 0.0, h = 0.0, other = -1e30;
        for (size_t i = 0; i < x.size(); ++i) {
            z += std::exp(static_cast<double>(x[i]));
            if (static_cast<int32_t>(i) != id) {
                other = std::max(other, static_cast<double>(x[i]));
            }
        }
        for (float v : x) {
            const double p = std::exp(static_cast<double>(v)) / z;
            h -= p > 0.0 ? p * std::log(p) : 0.0;
        }
        const transcribe::TokenStats s = transcribe::token_stats(x.data(), x.size(), id);
        CHECK(near(s.p, std::exp(static_cast<double>(x[static_cast<size_t>(id)])) / z, 1e-6));
        CHECK(near(s.entropy, h, 1e-4) && near(s.margin, x[static_cast<size_t>(id)] - other, 1e-4));
    }
}

// A caller built before the fields existed passes the old size: the row is
// filled and nothing past that size is touched.
void test_rows_and_old_callers() {
    transcribe_session s;
    s.has_result = true;
    transcribe_session::TokenEntry te;
    te.id   = 5;
    te.text = "five";
    te.p    = 0.5f;
    s.tokens.push_back(te);
    te.entropy = 1.25f;
    te.margin  = 2.5f;
    s.tokens.push_back(te);
    transcribe_session::WordEntry we;
    we.text = "five";
    s.words.push_back(we);
    we.align_p = 0.75f;
    s.words.push_back(we);

    transcribe_token tok;
    transcribe_token_init(&tok);
    CHECK(transcribe_get_token(&s, 0, &tok) == TRANSCRIBE_OK);
    CHECK(tok.p == 0.5f && std::isnan(tok.entropy) && std::isnan(tok.margin));  // family reports neither
    CHECK(transcribe_get_token(&s, 1, &tok) == TRANSCRIBE_OK);
    CHECK(tok.entropy == 1.25f && tok.margin == 2.5f);
    CHECK(transcribe_batch_get_token(&s, 0, 1, &tok) == TRANSCRIBE_OK && tok.margin == 2.5f);
    CHECK(transcribe_get_token(&s, 2, &tok) == TRANSCRIBE_OK);  // out of range: zeroed
    CHECK(tok.text == nullptr && tok.entropy == 0.0f && tok.margin == 0.0f);

    transcribe_word w;
    transcribe_word_init(&w);
    CHECK(transcribe_get_word(&s, 0, &w) == TRANSCRIBE_OK && std::isnan(w.align_p));
    CHECK(transcribe_get_word(&s, 1, &w) == TRANSCRIBE_OK && w.align_p == 0.75f);
    CHECK(transcribe_batch_get_word(&s, 0, 1, &w) == TRANSCRIBE_OK && w.align_p == 0.75f);

    const size_t old_token = offsetof(transcribe_token, entropy);
    std::memset(&tok, 0xAB, sizeof(tok));
    tok.struct_size = old_token;
    CHECK(transcribe_get_token(&s, 1, &tok) == TRANSCRIBE_OK && tok.id == 5 && tok.struct_size == old_token);
    const size_t old_word = offsetof(transcribe_word, align_p);
    std::memset(&w, 0xAB, sizeof(w));
    w.struct_size = old_word;
    CHECK(transcribe_get_word(&s, 1, &w) == TRANSCRIBE_OK && std::strcmp(w.text, "five") == 0);
    const std::vector<unsigned char> want(sizeof(tok), 0xAB);
    CHECK(std::memcmp(reinterpret_cast<const char *>(&tok) + old_token, want.data(), sizeof(tok) - old_token) == 0);
    CHECK(std::memcmp(reinterpret_cast<const char *>(&w) + old_word, want.data(), sizeof(w) - old_word) == 0);
}

}  // namespace

int main() {
    test_known_rows();
    test_unscorable_rows();
    test_against_plain_softmax();
    test_rows_and_old_callers();
    if (g_failures != 0) {
        std::fprintf(stderr, "%d failure(s)\n", g_failures);
        return EXIT_FAILURE;
    }
    std::printf("token_stats_unit: OK\n");
    return EXIT_SUCCESS;
}
