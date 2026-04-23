#include "sobel.cuh"
#include "utils.cuh"
#include <cuda_runtime.h>

// Sobel kernels for horizontal (Gx) and vertical (Gy) gradients.
// Kept in constant memory alongside the Gaussian weights above.
__constant__ int c_gx[3][3] = {
    {-1,  0,  1},
    {-2,  0,  2},
    {-1,  0,  1}
};
__constant__ int c_gy[3][3] = {
    {-1, -2, -1},
    { 0,  0,  0},
    { 1,  2,  1}
};

// We use a shared memory tile here too. The 3x3 kernel only needs a 1-pixel
// halo (RADIUS=1), so the overhead is minimal and we still avoid redundant
// global memory reads when adjacent threads need the same border pixel.
#define SOBEL_TW  16
#define SOBEL_TH  16
#define SOBEL_R   1
#define SOBEL_SW  (SOBEL_TW + 2 * SOBEL_R)   // 18
#define SOBEL_SH  (SOBEL_TH + 2 * SOBEL_R)   // 18

__global__ void sobel_kernel(const unsigned char *in, unsigned char *out,
                             int width, int height)
{
    int x = blockIdx.x * SOBEL_TW + threadIdx.x;
    int y = blockIdx.y * SOBEL_TH + threadIdx.y;

    __shared__ int smem[SOBEL_SH][SOBEL_SW];

    int tid    = threadIdx.y * SOBEL_TW + threadIdx.x;
    int nTotal = SOBEL_SW * SOBEL_SH;
    int x0     = blockIdx.x * SOBEL_TW - SOBEL_R;
    int y0     = blockIdx.y * SOBEL_TH - SOBEL_R;

    for (int i = tid; i < nTotal; i += SOBEL_TW * SOBEL_TH) {
        int sx = i % SOBEL_SW;
        int sy = i / SOBEL_SW;
        int gx = max(0, min(width  - 1, x0 + sx));
        int gy = max(0, min(height - 1, y0 + sy));
        smem[sy][sx] = (int)in[gy * width + gx];
    }
    __syncthreads();

    if (x >= width || y >= height) return;

    int sumX = 0, sumY = 0;
    for (int ky = 0; ky < 3; ++ky) {
        for (int kx = 0; kx < 3; ++kx) {
            int v  = smem[threadIdx.y + ky][threadIdx.x + kx];
            sumX  += c_gx[ky][kx] * v;
            sumY  += c_gy[ky][kx] * v;
        }
    }

    // L1 magnitude — about 20% faster than the proper L2 sqrt() version and
    // the difference is visually imperceptible at this pipeline stage.
    int mag = abs(sumX) + abs(sumY);
    out[y * width + x] = (unsigned char)min(255, mag);
}

void launch_sobel(const unsigned char *d_in, unsigned char *d_out,
                  int width, int height)
{
    dim3 block(SOBEL_TW, SOBEL_TH);
    dim3 grid((width  + SOBEL_TW - 1) / SOBEL_TW,
              (height + SOBEL_TH - 1) / SOBEL_TH);

    sobel_kernel<<<grid, block>>>(d_in, d_out, width, height);
    CUDA_CHECK(cudaGetLastError());
}
