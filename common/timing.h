#ifndef TIMING_H
#define TIMING_H

#include <time.h>
#include <stdio.h>

/* High-resolution timing using CLOCK_MONOTONIC */
static inline double get_time_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec / 1e9;
}

/* Benchmark a function with warmup and multiple runs */
#define WARMUP_RUNS 2
#define BENCHMARK_RUNS 5

typedef double (*benchmark_func_t)(void);

static inline double benchmark(benchmark_func_t func, const char *name) {
    double times[BENCHMARK_RUNS];

    /* Warmup runs */
    for (int i = 0; i < WARMUP_RUNS; i++) {
        func();
    }

    /* Timed runs */
    for (int i = 0; i < BENCHMARK_RUNS; i++) {
        double start = get_time_sec();
        func();
        double end = get_time_sec();
        times[i] = end - start;
    }

    /* Find median (simple sort for 5 elements) */
    for (int i = 0; i < BENCHMARK_RUNS - 1; i++) {
        for (int j = i + 1; j < BENCHMARK_RUNS; j++) {
            if (times[j] < times[i]) {
                double tmp = times[i];
                times[i] = times[j];
                times[j] = tmp;
            }
        }
    }

    double median = times[BENCHMARK_RUNS / 2];
    printf("%-20s: %.6f sec\n", name, median);
    return median;
}

/* Benchmark with GFLOPS reporting
 * flops = total floating-point operations in the kernel
 */
static inline double benchmark_gflops(benchmark_func_t func, const char *name, size_t flops) {
    double times[BENCHMARK_RUNS];

    for (int i = 0; i < WARMUP_RUNS; i++) {
        func();
    }

    for (int i = 0; i < BENCHMARK_RUNS; i++) {
        double start = get_time_sec();
        func();
        double end = get_time_sec();
        times[i] = end - start;
    }

    for (int i = 0; i < BENCHMARK_RUNS - 1; i++) {
        for (int j = i + 1; j < BENCHMARK_RUNS; j++) {
            if (times[j] < times[i]) {
                double tmp = times[i];
                times[i] = times[j];
                times[j] = tmp;
            }
        }
    }

    double median = times[BENCHMARK_RUNS / 2];
    double gflops = (flops / 1e9) / median;
    printf("%-20s: %.6f sec  %.2f GFLOPS\n", name, median, gflops);
    return median;
}

/* Print speedup comparison */
static inline void print_speedup(double baseline, double optimized,
                                  const char *baseline_name, const char *optimized_name) {
    double speedup = baseline / optimized;
    printf("Speedup (%s vs %s): %.2fx\n", optimized_name, baseline_name, speedup);
}

#endif /* TIMING_H */
