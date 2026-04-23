#pragma once

// Launch the Gaussian blur kernel on device memory.
// Input and output must already be allocated on GPU (cudaMalloc'd).
// Both buffers are single-channel (grayscale), row-major, 1 byte per pixel.
void launch_gaussian_blur(const unsigned char *d_in, unsigned char *d_out,
                          int width, int height);
