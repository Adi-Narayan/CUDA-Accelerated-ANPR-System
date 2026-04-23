#pragma once

// Compute the Otsu threshold from host (CPU-side) pixel data.
// Returns the threshold byte value (0–255).
unsigned char compute_otsu_threshold(const unsigned char *h_data,
                                     int width, int height);

// Binarise the image on the GPU: pixels above thresh → 255, below → 0.
void launch_threshold(const unsigned char *d_in, unsigned char *d_out,
                      int width, int height, unsigned char thresh);
