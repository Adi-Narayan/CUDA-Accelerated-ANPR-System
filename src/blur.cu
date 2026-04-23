#include "blur.cuh"
#include "utils.cuh"
#include <cuda_runtime.h>

// The Gaussian weights for a 5x5 kernel (sigma ≈ 1.0).
// Stored in constant memory so every thread in a warp reads it from a single
// broadcast — constant cache is much faster than global for this use case.
__constant__ float c_gauss[5][5] = {
    { 1.f,  4.f,  7.f,  4.f, 1.f},
    { 4.f, 16.f, 26.f, 16.f, 4.f},
    { 7.f, 26.f, 41.f, 26.f, 7.f},
    { 4.f, 16.f, 26.f, 16.f, 4.f},
    { 1.f,  4.f,  7.f,  4.f, 1.f},
};
#define GAUSS_NORM 273.0f  // sum of all weights above — #define so it's visible in device code

// Tile dimensions. The shared memory tile is TILE + 2*RADIUS wide/tall,
// giving us the halo pixels we need for the border threads.
#define TILE_W  16
#define TILE_H  16
#define RADIUS  2
#define SMEM_W  (TILE_W + 2 * RADIUS)   // 20
#define SMEM_H  (TILE_H + 2 * RADIUS)   // 20

__global__ void gaussian_blur_kernel(const unsigned char *in, unsigned char *out,
                                     int width, int height)
{
    // Each thread handles one output pixel.
    int x = blockIdx.x * TILE_W + threadIdx.x;
    int y = blockIdx.y * TILE_H + threadIdx.y;

    // Shared memory tile including the halo.
    __shared__ float smem[SMEM_H][SMEM_W];

    // We have TILE_W * TILE_H = 256 threads but need to load SMEM_W * SMEM_H = 400
    // pixels into shared memory. Use a strided loop so every pixel gets covered.
    int tid    = threadIdx.y * TILE_W + threadIdx.x;
    int nTotal = SMEM_W * SMEM_H;

    // Top-left global coordinate of this tile's shared memory region.
    int smem_x0 = blockIdx.x * TILE_W - RADIUS;
    int smem_y0 = blockIdx.y * TILE_H - RADIUS;

    for (int i = tid; i < nTotal; i += TILE_W * TILE_H) {
        int sx = i % SMEM_W;
        int sy = i / SMEM_W;
        // Clamp to edge instead of zero-padding — avoids a dark border artifact
        // where the edge pixels pull the convolution result down artificially.
        int gx = max(0, min(width  - 1, smem_x0 + sx));
        int gy = max(0, min(height - 1, smem_y0 + sy));
        smem[sy][sx] = (float)in[gy * width + gx];
    }
    __syncthreads();

    // Threads outside the image still participate in the shared memory load
    // above (cheaper than branching them out), but they skip the output write.
    if (x >= width || y >= height) return;

    // Now do the convolution — reads come from shared memory (L1-speed).
    float sum = 0.0f;
    for (int ky = 0; ky < 5; ++ky) {
        for (int kx = 0; kx < 5; ++kx) {
            // Offset into shared memory: thread's local tile position + halo offset.
            int sx = threadIdx.x + kx;   // kx in [0,4], threadIdx.x in [0,15] -> sx in [0,19]
            int sy = threadIdx.y + ky;
            sum += c_gauss[ky][kx] * smem[sy][sx];
        }
    }

    out[y * width + x] = (unsigned char)(sum / GAUSS_NORM + 0.5f);
}

void launch_gaussian_blur(const unsigned char *d_in, unsigned char *d_out,
                          int width, int height)
{
    dim3 block(TILE_W, TILE_H);
    dim3 grid((width  + TILE_W - 1) / TILE_W,
              (height + TILE_H - 1) / TILE_H);

    gaussian_blur_kernel<<<grid, block>>>(d_in, d_out, width, height);
    CUDA_CHECK(cudaGetLastError());
}
