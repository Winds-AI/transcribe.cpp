// q8_matmul_unit.cpp - Q8_0 x Q8_0 matmuls against a double-precision reference.
//
// On x86 CPUs with AVX-VNNI, ggml-cpu hands these to its own kernel
// (ggml/src/ggml-cpu/arch/x86/q8-panels.cpp) when the shape allows, which
// depends on the row count, the width and the number of columns. The shapes
// below sit on both sides of each limit, leave partial column groups, and
// cross the size at which the columns are split. On other CPUs they check the
// kernel that is used there.

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int QK = 32;

struct Block {
    ggml_fp16_t d;
    int8_t      qs[QK];
};

static_assert(sizeof(Block) == 34, "wrong Q8_0 block size");

int g_failures = 0;

std::vector<Block> random_blocks(size_t n, std::mt19937 & rng) {
    std::vector<Block> out(n);
    for (Block & b : out) {
        b.d = ggml_fp32_to_fp16(1e-5f + 1e-5f * static_cast<float>(rng() % 400));
        for (int8_t & q : b.qs) {
            q = static_cast<int8_t>(static_cast<int>(rng() % 255) - 127);
        }
    }
    return out;
}

void set_threads(ggml_backend_t backend, int n) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto *             fn  = reinterpret_cast<ggml_backend_set_n_threads_t>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads"));
    if (fn != nullptr) {
        fn(backend, n);
    }
}

// m rows, n columns, k blocks per row, batch independent products
void check(ggml_backend_t backend, int m, int n, int k, int batch, int threads) {
    std::mt19937             rng(static_cast<unsigned>(928 + 8 * m + n + 31 * k));
    const std::vector<Block> a = random_blocks(static_cast<size_t>(m) * k, rng);
    const std::vector<Block> b = random_blocks(static_cast<size_t>(n) * k * batch, rng);

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * 8 + ggml_graph_overhead();
    ip.no_alloc = true;
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_tensor *    ta = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, k * QK, m);
    ggml_tensor *    tb = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q8_0, k * QK, n, batch);
    ggml_tensor *    tc = ggml_mul_mat(ctx.get(), ta, tb);
    ggml_cgraph *    gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, tc);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    ggml_backend_tensor_set(ta, a.data(), 0, ggml_nbytes(ta));
    ggml_backend_tensor_set(tb, b.data(), 0, ggml_nbytes(tb));
    set_threads(backend, threads);
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "FAIL %dx%dx%d: compute\n", m, n, k);
        ++g_failures;
        return;
    }
    std::vector<float> c(static_cast<size_t>(m) * n * batch);
    ggml_backend_tensor_get(tc, c.data(), 0, ggml_nbytes(tc));

    double se = 0.0;
    double ss = 0.0;
    for (int j = 0; j < n * batch; ++j) {
        for (int i = 0; i < m; ++i) {
            double ref = 0.0;
            for (int l = 0; l < k; ++l) {
                const Block & x   = a[static_cast<size_t>(i) * k + l];
                const Block & y   = b[static_cast<size_t>(j) * k + l];
                int           sum = 0;
                for (int q = 0; q < QK; ++q) {
                    sum += x.qs[q] * y.qs[q];
                }
                ref += static_cast<double>(sum) * ggml_fp16_to_fp32(x.d) * ggml_fp16_to_fp32(y.d);
            }
            const double err = c[static_cast<size_t>(j) * m + i] - ref;
            se += err * err;
            ss += ref * ref;
        }
    }
    const double rms = std::sqrt(se / ss);
    if (!(rms <= 1e-6)) {
        std::fprintf(stderr, "FAIL %d rows, %d columns, %d blocks, %d products, %d threads: relative rms %g\n", m, n, k,
                     batch, threads, rms);
        ++g_failures;
    }
}

}  // namespace

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (backend == nullptr) {
        std::fprintf(stderr, "no CPU backend\n");
        return 77;
    }

    int checks = 0;

    // columns: below the limit, partial groups of five, around the split at 510
    for (int n : { 1, 15, 16, 17, 20, 171, 509, 510, 511, 1021 }) {
        for (int threads : { 1, 2, 3 }) {
            check(backend.get(), 136, n, 11, 1, threads);
            ++checks;
        }
    }
    // rows: below the limit, not a multiple of eight, fewer panels than threads
    for (int m : { 120, 128, 132, 1024 }) {
        check(backend.get(), m, 37, 24, 1, 2);
        check(backend.get(), m, 37, 24, 1, 20);
        checks += 2;
    }
    // width: below, at and above the limits
    for (int k : { 3, 4, 32, 33, 72, 256, 257 }) {
        check(backend.get(), 128, 33, k, 1, 2);
        ++checks;
    }
    // several products in one node, as with one lane per speaker
    check(backend.get(), 256, 70, 24, 8, 2);
    ++checks;

    if (g_failures != 0) {
        std::fprintf(stderr, "%d of %d matmuls failed\n", g_failures, checks);
        return EXIT_FAILURE;
    }
    std::printf("%d matmuls match the reference\n", checks);
    return EXIT_SUCCESS;
}
