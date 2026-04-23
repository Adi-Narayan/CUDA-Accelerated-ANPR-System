#pragma once

#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>

// ---------------------------------------------------------------------------
// CUDA_CHECK: wrap every CUDA call with this. If something goes wrong it tells
// you exactly which file and line blew up — much better than a cryptic code.
// ---------------------------------------------------------------------------
#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _err = (call);                                              \
        if (_err != cudaSuccess) {                                              \
            fprintf(stderr, "[CUDA ERROR] %s at %s:%d\n",                      \
                    cudaGetErrorString(_err), __FILE__, __LINE__);              \
            exit(EXIT_FAILURE);                                                 \
        }                                                                       \
    } while (0)

// ---------------------------------------------------------------------------
// Timer: thin wrapper around CUDA events for measuring kernel execution time.
// We use events (not clock()) because events measure GPU time properly —
// CPU timers include driver overhead and scheduling jitter.
// ---------------------------------------------------------------------------
struct Timer {
    cudaEvent_t start;
    cudaEvent_t stop;
};

void timer_create(Timer &t);
void timer_destroy(Timer &t);
void timer_start(Timer &t);
float timer_stop(Timer &t);   // returns milliseconds, blocks until kernel done

// ---------------------------------------------------------------------------
// Image I/O helpers: load a grayscale image off disk into a host byte array,
// and write one back. Both use OpenCV internally so they handle PNG/JPG/BMP.
// Caller is responsible for free()ing the returned pointer from load_image.
// ---------------------------------------------------------------------------
unsigned char *load_image(const char *path, int *width, int *height);
void           save_image(const char *path, const unsigned char *data,
                          int width, int height);
