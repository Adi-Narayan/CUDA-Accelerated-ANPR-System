#include "threshold.cuh"
#include "utils.cuh"
#include <cuda_runtime.h>
#include <cstring>

// The Otsu algorithm picks the threshold that maximises between-class variance.
// It only needs 256 histogram bins, so the reduction is tiny — not worth
// launching a kernel. We stay on the CPU and let the GPU handle binarisation.
unsigned char compute_otsu_threshold(const unsigned char *h_data,
                                     int width, int height)
{
    int hist[256] = {};
    int total = width * height;

    for (int i = 0; i < total; ++i)
        hist[h_data[i]]++;

    // Compute mean of the whole image.
    float sum_all = 0.0f;
    for (int i = 0; i < 256; ++i)
        sum_all += (float)i * hist[i];

    float sum_bg = 0.0f;
    int   cnt_bg = 0;
    float best_var = 0.0f;
    unsigned char best_t = 0;

    for (int t = 0; t < 256; ++t) {
        cnt_bg += hist[t];
        if (cnt_bg == 0) continue;

        int cnt_fg = total - cnt_bg;
        if (cnt_fg == 0) break;

        sum_bg += (float)t * hist[t];

        float mean_bg = sum_bg / cnt_bg;
        float mean_fg = (sum_all - sum_bg) / cnt_fg;

        float w_bg = (float)cnt_bg / total;
        float w_fg = (float)cnt_fg / total;

        // Between-class variance — Otsu's criterion.
        float diff = mean_bg - mean_fg;
        float var  = w_bg * w_fg * diff * diff;

        if (var > best_var) {
            best_var = var;
            best_t   = (unsigned char)t;
        }
    }

    return best_t;
}

// On the GPU the binarisation is trivially parallel — each thread handles
// one pixel independently with no data dependencies.
__global__ void threshold_kernel(const unsigned char *in, unsigned char *out,
                                 int width, int height, unsigned char thresh)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    int idx    = y * width + x;
    out[idx]   = (in[idx] > thresh) ? 255 : 0;
}

void launch_threshold(const unsigned char *d_in, unsigned char *d_out,
                      int width, int height, unsigned char thresh)
{
    dim3 block(16, 16);
    dim3 grid((width  + 15) / 16,
              (height + 15) / 16);

    threshold_kernel<<<grid, block>>>(d_in, d_out, width, height, thresh);
    CUDA_CHECK(cudaGetLastError());
}
