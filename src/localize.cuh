#pragma once

// Find the license plate region in a binary (0/255) image.
// Uses OpenCV connected-component analysis on the CPU.
// Returns true if a plausible plate candidate was found, false otherwise.
// px/py = top-left corner, pw/ph = width and height of the bounding box.
bool find_plate(const unsigned char *h_binary,
                int width, int height,
                int *px, int *py, int *pw, int *ph);
