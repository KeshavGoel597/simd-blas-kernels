#ifndef VERIFY_H
#define VERIFY_H

#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define TOLERANCE 1e-5f

/* Verify two arrays are equal within tolerance */
static inline int verify_arrays(const float *expected, const float *actual,
                                 size_t n, const char *test_name) {
    for (size_t i = 0; i < n; i++) {
        float diff = fabsf(expected[i] - actual[i]);
        if (diff > TOLERANCE) {
            printf("FAIL: %s - mismatch at index %zu: expected %.7g, got %.7g (diff=%.2e)\n",
                   test_name, i, expected[i], actual[i], diff);
            return 0;
        }
    }
    printf("PASS: %s\n", test_name);
    return 1;
}

/* Verify two scalar values are equal within tolerance */
static inline int verify_scalar(float expected, float actual, const char *test_name) {
    float diff = fabsf(expected - actual);
    float rel_diff = diff / (fabsf(expected) + 1e-7f);
    if (rel_diff > TOLERANCE && diff > TOLERANCE) {
        printf("FAIL: %s - expected %.7g, got %.7g (diff=%.2e, rel=%.2e)\n",
               test_name, expected, actual, diff, rel_diff);
        return 0;
    }
    printf("PASS: %s\n", test_name);
    return 1;
}

/* Allocate aligned memory for floats */
static inline float* alloc_aligned(size_t n) {
    float *ptr;
    if (posix_memalign((void**)&ptr, 64, n * sizeof(float)) != 0) {
        fprintf(stderr, "Error: Failed to allocate aligned memory\n");
        exit(1);
    }
    return ptr;
}

/* Allocate aligned memory for integers (for indices) */
static inline int* alloc_aligned_int(size_t n) {
    int *ptr;
    if (posix_memalign((void**)&ptr, 64, n * sizeof(int)) != 0) {
        fprintf(stderr, "Error: Failed to allocate aligned memory\n");
        exit(1);
    }
    return ptr;
}

/* Initialize array with random values */
static inline void init_random(float *arr, size_t n) {
    for (size_t i = 0; i < n; i++) {
        arr[i] = (float)rand() / RAND_MAX * 2.0f - 1.0f;
    }
}

/* Initialize array with zeros */
static inline void init_zero(float *arr, size_t n) {
    for (size_t i = 0; i < n; i++) {
        arr[i] = 0.0f;
    }
}

/* Copy array */
static inline void copy_array(const float *src, float *dst, size_t n) {
    for (size_t i = 0; i < n; i++) {
        dst[i] = src[i];
    }
}

#endif /* VERIFY_H */
