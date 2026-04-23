#include "morphology.cuh"
#include "utils.cuh"
#include <cuda_runtime.h>

// Both dilation and erosion use the same 3x3 flat structuring element and the
// same kernel shape. The only difference is whether we take the max or the min.
// We run dilate then erode — that's a morphological close operation. It joins
// broken plate edges while keeping the overall shape intact.

__global__ void dilate_kernel(const unsigned char *in, unsigned char *out,
                              int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    unsigned char best = 0;
    for (int ky = -1; ky <= 1; ++ky) {
        for (int kx = -1; kx <= 1; ++kx) {
            int nx = max(0, min(width  - 1, x + kx));
            int ny = max(0, min(height - 1, y + ky));
            best = max(best, in[ny * width + nx]);
        }
    }
    out[y * width + x] = best;
}

__global__ void erode_kernel(const unsigned char *in, unsigned char *out,
                             int width, int height)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    unsigned char best = 255;
    for (int ky = -1; ky <= 1; ++ky) {
        for (int kx = -1; kx <= 1; ++kx) {
            int nx = max(0, min(width  - 1, x + kx));
            int ny = max(0, min(height - 1, y + ky));
            best = min(best, in[ny * width + nx]);
        }
    }
    out[y * width + x] = best;
}

void launch_dilate(const unsigned char *d_in, unsigned char *d_out,
                   int width, int height)
{
    dim3 block(16, 16);
    dim3 grid((width  + 15) / 16,
              (height + 15) / 16);

    dilate_kernel<<<grid, block>>>(d_in, d_out, width, height);
    CUDA_CHECK(cudaGetLastError());
}

void launch_erode(const unsigned char *d_in, unsigned char *d_out,
                  int width, int height)
{
    dim3 block(16, 16);
    dim3 grid((width  + 15) / 16,
              (height + 15) / 16);

    erode_kernel<<<grid, block>>>(d_in, d_out, width, height);
    CUDA_CHECK(cudaGetLastError());
}
