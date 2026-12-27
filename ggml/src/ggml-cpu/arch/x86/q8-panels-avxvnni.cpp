// Built with -mavxvnni -mfma -mf16c in every configuration, so nothing here may
// run before q8-panels.cpp has checked the CPU. Everything but the entry point is
// static and no library templates are used: the linker could otherwise pick this
// file's copy of a shared inline function for code that runs on older CPUs.

#include "q8-panels.h"

#include <immintrin.h>
#include <string.h>

#if defined(_MSC_VER) && !defined(__clang__)
#    define Q8_INLINE   static __forceinline
#    define Q8_NOINLINE static __declspec(noinline)
#else
#    define Q8_INLINE   static inline __attribute__((always_inline))
#    define Q8_NOINLINE static __attribute__((noinline))
#endif

#define ROWS GGML_Q8_PANELS_ROWS
#define COLS GGML_Q8_PANELS_COLS

typedef struct ggml_q8_panels_a panel_a;
typedef struct ggml_q8_panels_b panel_b;

// block_q8_0
struct block {
    uint16_t d;
    int8_t   qs[32];
};

static_assert(sizeof(block) == 34, "wrong Q8_0 block size");
static_assert(sizeof(panel_a) == 320, "wrong panel size");

// Interleave one block of eight rows: an 8x8 transpose of 32-bit words.
Q8_INLINE void pack_a(panel_a * p, const block * src, int64_t lda) {
    __m256i x[8];
    __m256i u[8];
    __m256i v[8];
    for (int i = 0; i < 8; i++) {
        x[i] = _mm256_loadu_si256((const __m256i *) src[i * lda].qs);
    }
    for (int i = 0; i < 8; i += 2) {
        u[i]     = _mm256_unpacklo_epi32(x[i], x[i + 1]);
        u[i + 1] = _mm256_unpackhi_epi32(x[i], x[i + 1]);
    }
    for (int i = 0; i < 8; i += 4) {
        v[i]     = _mm256_unpacklo_epi64(u[i], u[i + 2]);
        v[i + 1] = _mm256_unpackhi_epi64(u[i], u[i + 2]);
        v[i + 2] = _mm256_unpacklo_epi64(u[i + 1], u[i + 3]);
        v[i + 3] = _mm256_unpackhi_epi64(u[i + 1], u[i + 3]);
    }

    const __m256i ones = _mm256_set1_epi8(1);
    __m256i       sum  = _mm256_setzero_si256();
    for (int i = 0; i < 4; i++) {
        const __m256i lo = _mm256_permute2x128_si256(v[i], v[i + 4], 0x20);
        const __m256i hi = _mm256_permute2x128_si256(v[i], v[i + 4], 0x31);
        _mm256_store_si256((__m256i *) p->v[i], lo);
        _mm256_store_si256((__m256i *) p->v[i + 4], hi);
        sum = _mm256_dpbusd_avx_epi32(sum, ones, lo);
        sum = _mm256_dpbusd_avx_epi32(sum, ones, hi);
    }

    // dpbusd wants one unsigned operand: (b + 128) * a - 128 * a = b * a
    _mm256_store_si256((__m256i *) p->bias, _mm256_sub_epi32(_mm256_setzero_si256(), _mm256_slli_epi32(sum, 7)));

    const __m128i d = _mm_setr_epi16((short) src[0].d, (short) src[lda].d, (short) src[2 * lda].d,
                                     (short) src[3 * lda].d, (short) src[4 * lda].d, (short) src[5 * lda].d,
                                     (short) src[6 * lda].d, (short) src[7 * lda].d);
    _mm256_store_ps(p->d, _mm256_cvtph_ps(d));
}

// Interleave one block of up to five columns; missing columns become zero.
Q8_INLINE void pack_b(panel_b * p, const block * src, int64_t ldb, int64_t cols) {
    for (int r = 0; r < COLS; r++) {
        if (r >= cols) {
            p->d[r] = 0.0f;
            for (int i = 0; i < 8; i++) {
                p->v[i][r] = 0;
            }
            continue;
        }
        const block * x = src + r * ldb;
        p->d[r]         = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(x->d)));
        for (int i = 0; i < 8; i++) {
            uint32_t word;
            memcpy(&word, x->qs + 4 * i, 4);
            p->v[i][r] = word ^ 0x80808080u;
        }
    }
}

// Eight rows times one group of columns, of which cols are written.
Q8_INLINE void mul(const panel_a * a, const panel_b * b, int64_t k, float * c, int64_t ldc, int64_t cols) {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = s0;
    __m256 s2 = s0;
    __m256 s3 = s0;
    __m256 s4 = s0;

    for (int64_t l = 0; l < k; l++) {
        __m256i q0 = _mm256_load_si256((const __m256i *) a[l].bias);
        __m256i q1 = q0;
        __m256i q2 = q0;
        __m256i q3 = q0;
        __m256i q4 = q0;

#define STEP(i)                                                                            \
    do {                                                                                   \
        const __m256i w = _mm256_load_si256((const __m256i *) a[l].v[i]);                  \
        q0              = _mm256_dpbusd_avx_epi32(q0, _mm256_set1_epi32((int) b[l].v[i][0]), w); \
        q1              = _mm256_dpbusd_avx_epi32(q1, _mm256_set1_epi32((int) b[l].v[i][1]), w); \
        q2              = _mm256_dpbusd_avx_epi32(q2, _mm256_set1_epi32((int) b[l].v[i][2]), w); \
        q3              = _mm256_dpbusd_avx_epi32(q3, _mm256_set1_epi32((int) b[l].v[i][3]), w); \
        q4              = _mm256_dpbusd_avx_epi32(q4, _mm256_set1_epi32((int) b[l].v[i][4]), w); \
    } while (0)
        STEP(0);
        STEP(1);
        STEP(2);
        STEP(3);
        STEP(4);
        STEP(5);
        STEP(6);
        STEP(7);
#undef STEP

        const __m256 d = _mm256_load_ps(a[l].d);
        s0 = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_set1_ps(b[l].d[0])), _mm256_cvtepi32_ps(q0), s0);
        s1 = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_set1_ps(b[l].d[1])), _mm256_cvtepi32_ps(q1), s1);
        s2 = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_set1_ps(b[l].d[2])), _mm256_cvtepi32_ps(q2), s2);
        s3 = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_set1_ps(b[l].d[3])), _mm256_cvtepi32_ps(q3), s3);
        s4 = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_set1_ps(b[l].d[4])), _mm256_cvtepi32_ps(q4), s4);
    }

    _mm256_storeu_ps(c, s0);
    if (cols > 1) {
        _mm256_storeu_ps(c + ldc, s1);
    }
    if (cols > 2) {
        _mm256_storeu_ps(c + 2 * ldc, s2);
    }
    if (cols > 3) {
        _mm256_storeu_ps(c + 3 * ldc, s3);
    }
    if (cols > 4) {
        _mm256_storeu_ps(c + 4 * ldc, s4);
    }
}

Q8_NOINLINE void mul_panel(const panel_a * wa,
                           int64_t         tiles,
                           const panel_b * wb,
                           int64_t         n,
                           int64_t         k,
                           float *         c,
                           int64_t         ldc) {
    // groups of columns that stay in cache while the panel's rows go by
    const int64_t width = COLS * (k <= 32 ? 48 : 19);
    for (int64_t j0 = 0; j0 < n; j0 += width) {
        const int64_t j1 = j0 + width < n ? j0 + width : n;
        for (int64_t t = 0; t < tiles; t++) {
            for (int64_t j = j0; j < j1; j += COLS) {
                mul(wa + t * k, wb + j / COLS * k, k, c + j * ldc + t * ROWS, ldc, n - j);
            }
        }
    }
}

void ggml_q8_panels_kernel_avxvnni(int64_t                   row0,
                                   int64_t                   row1,
                                   int64_t                   n,
                                   int64_t                   k,
                                   const void *              a,
                                   int64_t                   lda,
                                   const void *              b,
                                   int64_t                   ldb,
                                   float *                   c,
                                   int64_t                   ldc,
                                   struct ggml_q8_panels_a * wa,
                                   int64_t                   panel,
                                   struct ggml_q8_panels_b * wb) {
    const block * rows    = (const block *) a;
    const block * columns = (const block *) b;

    for (int64_t j = 0; j < n; j += COLS) {
        for (int64_t l = 0; l < k; l++) {
            pack_b(wb + j / COLS * k + l, columns + j * ldb + l, ldb, n - j);
        }
    }

    for (int64_t i = row0; i < row1; i += panel * ROWS) {
        const int64_t left  = (row1 - i) / ROWS;
        const int64_t tiles = left < panel ? left : panel;
        for (int64_t t = 0; t < tiles; t++) {
            for (int64_t l = 0; l < k; l++) {
                pack_a(wa + t * k + l, rows + (i + t * ROWS) * lda + l, lda);
            }
        }
        mul_panel(wa, tiles, wb, n, k, c + i, ldc);
    }
}
