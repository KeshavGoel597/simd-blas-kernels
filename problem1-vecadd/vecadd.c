/*
 * Problem 1: Vector Addition
 *
 * Implement SIMD-optimized vector addition: C[i] = A[i] + B[i]
 *
 * Your task:
 * 1. Implement vecadd_simd() using AVX2 or AVX-512 intrinsics
 * 2. (Bonus) Implement vecadd_simd_unrolled() with loop unrolling
 *
 * Useful intrinsics:
 *
 *   AVX2 (8 floats per vector):
 *     __m256 _mm256_load_ps(float const *mem)    - Load 8 floats
 *     __m256 _mm256_store_ps(float *mem, __m256) - Store 8 floats
 *     __m256 _mm256_add_ps(__m256 a, __m256 b)   - Add vectors
 *
 *   AVX-512 (16 floats per vector):
 *     __m512 _mm512_load_ps(float const *mem)    - Load 16 floats
 *     __m512 _mm512_store_ps(float *mem, __m512) - Store 16 floats
 *     __m512 _mm512_add_ps(__m512 a, __m512 b)   - Add vectors
 *
 * Compiler flags:
 *   AVX2:    gcc -O3 -mavx2 -mfma -o vecadd vecadd.c
 *   AVX-512: gcc -O3 -mavx512f -mavx512dq -mfma -o vecadd vecadd.c
 */

#include <stdio.h>
#include <stdlib.h>
#include <immintrin.h>
#include "../common/timing.h"
#include "../common/verify.h"

#define N (1 << 20)  /* 1M elements */

static float *A, *B, *C_scalar, *C_simd;

/* =================================================================
 * SCALAR VERSION (Reference - DO NOT MODIFY)
 * ================================================================= */
void vecadd_scalar(const float *A, const float *B, float *C, size_t n) {
    for (size_t i = 0; i < n; i++) {
        C[i] = A[i] + B[i];
    }
}

/* =================================================================
 * TODO: Implement SIMD version
 * ================================================================= */
void vecadd_simd(const float *A, const float *B, float *C, size_t n) {
    size_t i = 0;
    
    /* Process 8 floats at a time using AVX2 */
    for (i = 0; i + 7 < n; i += 8) {
        __m256 va = _mm256_load_ps(&A[i]);  /* Load 8 floats from A */
        __m256 vb = _mm256_load_ps(&B[i]);  /* Load 8 floats from B */
        __m256 vc = _mm256_add_ps(va, vb);  /* Add vectors */
        _mm256_store_ps(&C[i], vc);         /* Store result */
    }
    
    /* Handle remaining elements */
    for (; i < n; i++) {
        C[i] = A[i] + B[i];
    }
}

/* =================================================================
 * BONUS: Implement SIMD with loop unrolling
 * ================================================================= */
void vecadd_simd_unrolled(const float *A, const float *B, float *C, size_t n) {
    size_t i = 0;
    
    /* Process 32 floats at a time (4x unroll of 8 floats) */
    for (i = 0; i + 31 < n; i += 32) {
        __m256 va0 = _mm256_load_ps(&A[i]);
        __m256 vb0 = _mm256_load_ps(&B[i]);
        __m256 vc0 = _mm256_add_ps(va0, vb0);
        _mm256_store_ps(&C[i], vc0);
        
        __m256 va1 = _mm256_load_ps(&A[i + 8]);
        __m256 vb1 = _mm256_load_ps(&B[i + 8]);
        __m256 vc1 = _mm256_add_ps(va1, vb1);
        _mm256_store_ps(&C[i + 8], vc1);
        
        __m256 va2 = _mm256_load_ps(&A[i + 16]);
        __m256 vb2 = _mm256_load_ps(&B[i + 16]);
        __m256 vc2 = _mm256_add_ps(va2, vb2);
        _mm256_store_ps(&C[i + 16], vc2);
        
        __m256 va3 = _mm256_load_ps(&A[i + 24]);
        __m256 vb3 = _mm256_load_ps(&B[i + 24]);
        __m256 vc3 = _mm256_add_ps(va3, vb3);
        _mm256_store_ps(&C[i + 24], vc3);
    }
    
    /* Process remaining 8-element chunks */
    for (; i + 7 < n; i += 8) {
        __m256 va = _mm256_load_ps(&A[i]);
        __m256 vb = _mm256_load_ps(&B[i]);
        __m256 vc = _mm256_add_ps(va, vb);
        _mm256_store_ps(&C[i], vc);
    }
    
    /* Handle remaining elements */
    for (; i < n; i++) {
        C[i] = A[i] + B[i];
    }
}

/* Wrapper functions for benchmarking */
static double bench_scalar(void) {
    vecadd_scalar(A, B, C_scalar, N);
    return C_scalar[0];
}

static double bench_simd(void) {
    vecadd_simd(A, B, C_simd, N);
    return C_simd[0];
}

static double bench_simd_unrolled(void) {
    vecadd_simd_unrolled(A, B, C_simd, N);
    return C_simd[0];
}

int main(int argc, char *argv[]) 
{
    printf("=== Problem 1: Vector Addition ===\n");
    printf("Array size: %d elements (%.2f MB per array)\n\n",
           N, (double)N * sizeof(float) / (1024 * 1024));

    A = alloc_aligned(N);
    B = alloc_aligned(N);
    C_scalar = alloc_aligned(N);
    C_simd = alloc_aligned(N);

    srand(42);
    init_random(A, N);
    init_random(B, N);

    printf("--- Correctness Tests ---\n");
    vecadd_scalar(A, B, C_scalar, N);

    vecadd_simd(A, B, C_simd, N);
    verify_arrays(C_scalar, C_simd, N, "vecadd_simd");

    vecadd_simd_unrolled(A, B, C_simd, N);
    verify_arrays(C_scalar, C_simd, N, "vecadd_simd_unrolled");
    printf("\n");

    printf("--- Performance Benchmarks ---\n");
    size_t flops = N;  /* 1 add per element */
    double t_scalar = benchmark_gflops(bench_scalar, "scalar", flops);
    double t_simd = benchmark_gflops(bench_simd, "SIMD", flops);
    double t_simd_unrolled = benchmark_gflops(bench_simd_unrolled, "SIMD unrolled", flops);
    printf("\n");

    printf("--- Speedup Summary ---\n");
    print_speedup(t_scalar, t_simd, "scalar", "SIMD");
    print_speedup(t_scalar, t_simd_unrolled, "scalar", "SIMD unrolled");

    free(A);
    free(B);
    free(C_scalar);
    free(C_simd);

    return 0;
}
