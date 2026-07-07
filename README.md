# ⚡ SIMD BLAS Kernels — AVX2/FMA Optimizations

Four SIMD-optimized BLAS (Basic Linear Algebra Subprograms) kernels implemented in C using AVX2 and FMA intrinsics, with scalar baselines, correctness verification, and performance benchmarking.

## Overview

This project implements optimized versions of fundamental linear algebra operations, progressing from simple to complex:

| Problem | Operation | Optimizations |
|---------|-----------|---------------|
| **1. Vector Addition** | `C[i] = A[i] + B[i]` | AVX2 SIMD, 4× loop unrolling |
| **2. Dot Product** | `result = Σ A[i]·B[i]` | AVX2 SIMD, FMA, horizontal reduction |
| **3. AXPY** | `Y[i] = α·X[i] + Y[i]` | AVX2 SIMD, FMA (fused multiply-add) |
| **4. Sparse Dot Product** | `result = Σ values[i]·dense[indices[i]]` | AVX2 gather instructions, FMA |

Each problem includes:
- ✅ **Scalar reference** implementation
- ✅ **SIMD-optimized** version (AVX2)
- ✅ **Bonus FMA/unrolled** variant
- ✅ **Automated correctness verification** against scalar baseline
- ✅ **GFLOPS benchmarking** with warmup and median timing

## Build & Run

```bash
# Compile individual problems
cd problem1-vecadd
gcc -O3 -mavx2 -mfma -o vecadd vecadd.c

cd problem2-dotproduct
gcc -O3 -mavx2 -mfma -o dotproduct dotproduct.c

cd problem3-axpy
gcc -O3 -mavx2 -mfma -o axpy axpy.c

cd problem4-sparse-dot
gcc -O3 -mavx2 -mfma -o sparse_dot sparse_dot.c
```

### Prerequisites

- GCC with AVX2/FMA support
- CPU with AVX2 + FMA (Intel Haswell+ / AMD Zen+)
- Linux (uses `posix_memalign`)

## Project Structure

```
├── common/
│   ├── timing.h            # High-resolution benchmarking (CLOCK_MONOTONIC, GFLOPS)
│   └── verify.h            # Correctness verification, aligned allocation helpers
├── problem1-vecadd/
│   └── vecadd.c            # Vector addition: scalar, SIMD, SIMD+unrolled
├── problem2-dotproduct/
│   └── dotproduct.c        # Dot product: scalar, SIMD, SIMD+FMA
├── problem3-axpy/
│   └── axpy.c              # AXPY: scalar, SIMD, SIMD+FMA
├── problem4-sparse-dot/
│   └── sparse_dot.c        # Sparse dot: scalar, SIMD+gather, SIMD+gather+FMA
└── report.pdf              # Performance analysis report
```

## Implementation Highlights

### Problem 1: Vector Addition
```c
// 4× unrolled AVX2 — processes 32 floats per iteration
for (i = 0; i + 31 < n; i += 32) {
    _mm256_store_ps(&C[i],    _mm256_add_ps(_mm256_load_ps(&A[i]),    _mm256_load_ps(&B[i])));
    _mm256_store_ps(&C[i+8],  _mm256_add_ps(_mm256_load_ps(&A[i+8]),  _mm256_load_ps(&B[i+8])));
    _mm256_store_ps(&C[i+16], _mm256_add_ps(_mm256_load_ps(&A[i+16]), _mm256_load_ps(&B[i+16])));
    _mm256_store_ps(&C[i+24], _mm256_add_ps(_mm256_load_ps(&A[i+24]), _mm256_load_ps(&B[i+24])));
}
```

### Problem 2: Dot Product — Horizontal Reduction
```c
// 8-lane → 1 scalar reduction using hadd
__m128 vlow  = _mm256_castps256_ps128(vsum);
__m128 vhigh = _mm256_extractf128_ps(vsum, 1);
vlow = _mm_hadd_ps(_mm_add_ps(vlow, vhigh), _mm_add_ps(vlow, vhigh));
float result = _mm_cvtss_f32(_mm_hadd_ps(vlow, vlow));
```

### Problem 3: AXPY — FMA
```c
// Single instruction: Y = α·X + Y
vsum = _mm256_fmadd_ps(va, vx, vy);  // Fused multiply-add
```

### Problem 4: Sparse Dot — Gather Instructions
```c
// Gather: load 8 non-contiguous floats using index vector
__m256 vdense = _mm256_i32gather_ps(dense, vindices, 4);
vsum = _mm256_fmadd_ps(vvalues, vdense, vsum);
```

## Benchmarking Framework

The `common/timing.h` module provides:
- **CLOCK_MONOTONIC** high-resolution timing
- **Warmup runs** (2) to eliminate cold-start effects
- **Median of 5 runs** for stable measurements
- **GFLOPS reporting** for each kernel variant
- **Speedup comparison** between scalar and SIMD variants

## Test Parameters

| Parameter | Value |
|-----------|-------|
| Array size | 1M elements (2²⁰) |
| Data type | `float` (32-bit) |
| Sparse density | 25% (2¹⁸ non-zeros in 2²⁰ dense) |
| Alignment | 64-byte (cache-line aligned) |

## License

Academic project — IIIT Hyderabad, Software Systems for Programmers (SPP), Spring 2026.
