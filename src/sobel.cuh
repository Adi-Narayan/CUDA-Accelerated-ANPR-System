#pragma once

// Launch the Sobel edge-detection kernel on device memory.
// Produces a gradient-magnitude image (0–255) in d_out.
void launch_sobel(const unsigned char *d_in, unsigned char *d_out,
                  int width, int height);
