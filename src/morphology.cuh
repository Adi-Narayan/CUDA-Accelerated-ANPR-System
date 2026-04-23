#pragma once

// Both kernels use a flat 3×3 structuring element.
// Run dilate first, then erode — that's a morphological close, which joins
// broken edges and fills small holes in the plate region.

void launch_dilate(const unsigned char *d_in, unsigned char *d_out,
                   int width, int height);

void launch_erode(const unsigned char *d_in, unsigned char *d_out,
                  int width, int height);
