#pragma once

// Q8_0 x Q8_0 -> F32 matmul for x86 CPUs with AVX-VNNI.
//
// llamafile's Q8_0 kernel converts eight partial sums to float for every pair
// of blocks and adds them up at the end. Here eight rows of A are interleaved
// four bytes at a time, so a register holds one running integer sum per row and
// each pair of blocks is converted to float once.
//
// q8-panels.cpp decides whether the kernel can run and owns its workspace. It
// is built like the rest of the backend. q8-panels-avxvnni.cpp is the only file
// built with -mavxvnni and is entered only after the CPU check has passed.

#include <stddef.h>
#include <stdint.h>

#define GGML_Q8_PANELS_ROWS 8  // rows of A per panel
#define GGML_Q8_PANELS_COLS 5  // columns of B per group

// one block column of eight interleaved rows of A
struct ggml_q8_panels_a {
    int32_t bias[GGML_Q8_PANELS_ROWS];  // -128 * sum of the block, see the kernel
    float   d[GGML_Q8_PANELS_ROWS];
    int32_t v[8][GGML_Q8_PANELS_ROWS];  // four consecutive bytes of each row
};

// one block of five columns of B, offset by 128 to be unsigned
struct ggml_q8_panels_b {
    uint32_t v[8][GGML_Q8_PANELS_COLS];
    float    d[GGML_Q8_PANELS_COLS];
};

// Computes thread ith's share of C, or returns false without touching C if this
// CPU or this shape is not covered. The answer is the same for every thread.
// Sizes and strides are those of llamafile_sgemm(): k, lda and ldb in blocks.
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
                           int          nth);

// Rows of A [row0, row1), both multiples of 8, times n columns of B.
//   wa: k * panel elements aligned to 32 bytes, wb: k * ceil(n / 5) elements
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
                                   struct ggml_q8_panels_b * wb);
