#include "q8-panels.h"

#include "ggml-impl.h"

#include <algorithm>

#if defined(_MSC_VER)
#    include <intrin.h>
#else
#    include <cpuid.h>
#endif

namespace {

// Columns of B handled at a time. This bounds the workspace, so long and
// batched inputs take the same path as short ones.
constexpr int64_t MAX_COLS = 510;
static_assert(MAX_COLS % GGML_Q8_PANELS_COLS == 0, "column groups must be full");

// Interleaved rows of A kept at a time, sized to stay in L2.
constexpr int64_t PANEL_BYTES = 144 * 1024;

void cpuid(uint32_t leaf, uint32_t subleaf, uint32_t regs[4]) {
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, (int) leaf, (int) subleaf);
    for (int i = 0; i < 4; i++) {
        regs[i] = (uint32_t) r[i];
    }
#else
    __cpuid_count(leaf, subleaf, regs[0], regs[1], regs[2], regs[3]);
#endif
}

uint64_t xgetbv0() {
#if defined(_MSC_VER) && !defined(__clang__)
    return _xgetbv(0);
#else
    // inline asm rather than the intrinsic, so this builds without -mxsave
    uint32_t eax, edx;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return ((uint64_t) edx << 32) | eax;
#endif
}

// Asks the CPU, unlike ggml_cpu_has_avx_vnni(), which reports what the backend
// was compiled for.
bool detect_avx_vnni() {
    uint32_t r[4];
    cpuid(0, 0, r);
    if (r[0] < 7) {
        return false;
    }

    cpuid(1, 0, r);
    const uint32_t need_1_ecx = (1u << 12) | (1u << 27) | (1u << 28) | (1u << 29);  // FMA, OSXSAVE, AVX, F16C
    if ((r[2] & need_1_ecx) != need_1_ecx || (xgetbv0() & 0x6) != 0x6) {  // the OS saves XMM and YMM
        return false;
    }

    cpuid(7, 0, r);
    if (r[0] < 1 || !(r[1] & (1u << 5))) {  // AVX2
        return false;
    }

    cpuid(7, 1, r);
    return r[0] & (1u << 4);  // AVX-VNNI
}

// Grows to the largest matmul a thread has seen and is freed with the thread.
struct workspace {
    void * data = nullptr;
    size_t size = 0;

    void * reserve(size_t need) {
        if (need > size) {
            ggml_aligned_free(data, size);
            data = ggml_aligned_malloc(need);
            GGML_ASSERT(data != nullptr);
            size = need;
        }
        return data;
    }

    ~workspace() { ggml_aligned_free(data, size); }
};

}  // namespace

bool ggml_q8_panels_matmul(int64_t      m,
                           int64_t      n,
                           int64_t      k,
                           const void * a,
                           int64_t      lda,
                           const void * b,
                           int64_t      ldb,
                           float *      c,
                           int64_t      ldc,
                           int          ith,
                           int          nth) {
    // Interleaving has to pay for itself: leave narrow inputs, such as the
    // single columns of a decoder step, to the caller's kernel.
    if (n < 16 || m < 128 || m % GGML_Q8_PANELS_ROWS != 0 || k < 4 || k > 256) {
        return false;
    }

    static const bool supported = detect_avx_vnni();
    if (!supported) {
        return false;
    }

    const int64_t tiles = m / GGML_Q8_PANELS_ROWS;
    const int64_t row0  = tiles * ith / nth * GGML_Q8_PANELS_ROWS;
    const int64_t row1  = tiles * (ith + 1) / nth * GGML_Q8_PANELS_ROWS;
    if (row0 == row1) {
        return true;
    }

    const int64_t panel  = std::max<int64_t>(1, PANEL_BYTES / (int64_t) (sizeof(ggml_q8_panels_a) * k));
    const int64_t groups = (std::min(n, MAX_COLS) + GGML_Q8_PANELS_COLS - 1) / GGML_Q8_PANELS_COLS;
    const size_t  size_a = sizeof(ggml_q8_panels_a) * panel * k;
    const size_t  size_b = sizeof(ggml_q8_panels_b) * groups * k;

    static thread_local workspace ws;
    char *                        data = (char *) ws.reserve(size_a + size_b);

    const char * columns = (const char *) b;
    const size_t stride  = ggml_type_size(GGML_TYPE_Q8_0) * ldb;
    for (int64_t j = 0; j < n; j += MAX_COLS) {
        ggml_q8_panels_kernel_avxvnni(row0, row1, std::min(n - j, MAX_COLS), k, a, lda, columns + j * stride, ldb,
                                      c + j * ldc, ldc, (ggml_q8_panels_a *) data, panel,
                                      (ggml_q8_panels_b *) (data + size_a));
    }
    return true;
}
