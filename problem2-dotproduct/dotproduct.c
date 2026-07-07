/*
 * Problem 2: Dot Product
 *
 * Implement SIMD-optimized dot product: result = sum(A[i] * B[i])
 *
 * Your task:
 * 1. Implement dotproduct_simd() using AVX2 or AVX-512 intrinsics
 * 2. (Bonus) Implement dotproduct_simd_fma() using FMA instructions
 *
 * Useful intrinsics:
 *
 *   AVX2 (8 floats per vector):
 *     __m256 _mm256_load_ps(float const *mem)     - Load 8 floats
 *     __m256 _mm256_mul_ps(__m256 a, __m256 b)    - Multiply vectors
 *     __m256 _mm256_add_ps(__m256 a, __m256 b)    - Add vectors
 *     __m256 _mm256_fmadd_ps(__m256 a, __m256 b, __m256 c) - a*b + c
 *     __m256 _mm256_setzero_ps(void)              - Zero vector
 *
 *   AVX2 horizontal reduction (8 floats -> 1 float):
 *     __m128 _mm256_castps256_ps128(__m256)       - Extract lower 128 bits
 *     __m128 _mm256_extractf128_ps(__m256, 1)     - Extract upper 128 bits
 *     __m128 _mm_add_ps(__m128 a, __m128 b)       - Add 128-bit vectors
 *     __m128 _mm_hadd_ps(__m128 a, __m128 b)      - Horizontal add
 *     float _mm_cvtss_f32(__m128)                 - Extract lowest float
 *
 *   AVX-512 (16 floats per vector):
 *     __m512 _mm512_load_ps(float const *mem)     - Load 16 floats
 *     __m512 _mm512_mul_ps(__m512 a, __m512 b)    - Multiply vectors
 *     __m512 _mm512_add_ps(__m512 a, __m512 b)    - Add vectors
 *     __m512 _mm512_fmadd_ps(__m512 a, __m512 b, __m512 c) - a*b + c
 *     float _mm512_reduce_add_ps(__m512)          - Reduce to scalar
 *
 * Compiler flags:
 *   AVX2:    gcc -O3 -mavx2 -mfma -o dotproduct dotproduct.c
 *   AVX-512: gcc -O3 -mavx512f -mavx512dq -mfma -o dotproduct dotproduct.c
 */

#include <stdio.h>
#include <stdlib.h>
#include <immintrin.h>
#include "../common/timing.h"
#include "../common/verify.h"

#define N (1 << 20)

static float *A, *B;

/* =================================================================
 * SCALAR VERSION (Reference - DO NOT MODIFY)
 * ================================================================= */
float dotproduct_scalar(const float *A, const float *B, size_t n) {
    float sum = 0.0f;
    for (size_t i = 0; i < n; i++) {
        sum += A[i] * B[i];
    }
    return sum;
}

/* =================================================================
 * TODO: Implement SIMD version
 * ================================================================= */
float dotproduct_simd(const float *A, const float *B, size_t n) {
    size_t i = 0;
    __m256 vsum = _mm256_setzero_ps();  /* Accumulator for partial sums */
    
    /* Process 8 floats at a time */
    for (i = 0; i + 7 < n; i += 8) {
        __m256 va = _mm256_load_ps(&A[i]);
        __m256 vb = _mm256_load_ps(&B[i]);
        __m256 vprod = _mm256_mul_ps(va, vb);
        vsum = _mm256_add_ps(vsum, vprod);
    }
    
    /* Horizontal reduction: sum all 8 lanes */
    __m128 vlow = _mm256_castps256_ps128(vsum);         /* Lower 4 floats */
    __m128 vhigh = _mm256_extractf128_ps(vsum, 1);      /* Upper 4 floats */
    vlow = _mm_add_ps(vlow, vhigh);                     /* Add upper to lower */
    vlow = _mm_hadd_ps(vlow, vlow);                     /* Horizontal add */
    vlow = _mm_hadd_ps(vlow, vlow);                     /* Horizontal add again */
    float sum = _mm_cvtss_f32(vlow);                    /* Extract result */
    
    /* Handle remaining elements */
    for (; i < n; i++) {
        sum += A[i] * B[i];
    }
    
    return sum;
}

/* =================================================================
 * BONUS: Implement SIMD with FMA
 * ================================================================= */
float dotproduct_simd_fma(const float *A, const float *B, size_t n) {
    size_t i = 0;
    __m256 vsum = _mm256_setzero_ps();
    
    /* Process 8 floats at a time using FMA */
    for (i = 0; i + 7 < n; i += 8) {
        __m256 va = _mm256_load_ps(&A[i]);
        __m256 vb = _mm256_load_ps(&B[i]);
        vsum = _mm256_fmadd_ps(va, vb, vsum);  /* vsum = va * vb + vsum */
    }
    
    /* Horizontal reduction */
    __m128 vlow = _mm256_castps256_ps128(vsum);
    __m128 vhigh = _mm256_extractf128_ps(vsum, 1);
    vlow = _mm_add_ps(vlow, vhigh);
    vlow = _mm_hadd_ps(vlow, vlow);
    vlow = _mm_hadd_ps(vlow, vlow);
    float sum = _mm_cvtss_f32(vlow);
    
    /* Handle remaining elements */
    for (; i < n; i++) {
        sum += A[i] * B[i];
    }
    
    return sum;
}

/* Wrapper functions for benchmarking */
static float result_scalar, result_simd, result_fma;

static double bench_scalar(void) {
    result_scalar = dotproduct_scalar(A, B, N);
    return result_scalar;
}

static double bench_simd(void) {
    result_simd = dotproduct_simd(A, B, N);
    return result_simd;
}

static double bench_simd_fma(void) {
    result_fma = dotproduct_simd_fma(A, B, N);
    return result_fma;
}

int main(int argc, char *argv[]) {
    printf("=== Problem 2: Dot Product ===\n");
    printf("Array size: %d elements (%.2f MB per array)\n\n",
           N, (double)N * sizeof(float) / (1024 * 1024));

    A = alloc_aligned(N);
    B = alloc_aligned(N);

    srand(42);
    init_random(A, N);
    init_random(B, N);

    result_scalar = dotproduct_scalar(A, B, N);

    printf("--- Correctness Tests ---\n");
    result_simd = dotproduct_simd(A, B, N);
    verify_scalar(result_scalar, result_simd, "dotproduct_simd");

    result_fma = dotproduct_simd_fma(A, B, N);
    verify_scalar(result_scalar, result_fma, "dotproduct_simd_fma");
    printf("\n");

    printf("--- Performance Benchmarks ---\n");
    size_t flops = 2 * (size_t)N;  /* 1 mul + 1 add per element */
    double t_scalar = benchmark_gflops(bench_scalar, "scalar", flops);
    double t_simd = benchmark_gflops(bench_simd, "SIMD", flops);
    double t_fma = benchmark_gflops(bench_simd_fma, "SIMD+FMA", flops);
    printf("\n");

    printf("--- Speedup Summary ---\n");
    print_speedup(t_scalar, t_simd, "scalar", "SIMD");
    print_speedup(t_scalar, t_fma, "scalar", "SIMD+FMA");

    free(A);
    free(B);

    return 0;
}
