#pragma once
#include <string>

// Load the 36 character templates from a directory.
// Expected filenames: 00_0.pgm, 01_1.pgm … 35_Z.pgm (A-Z are indices 10-35).
// Must be called once before recognize_plate().
void load_templates(const char *templates_dir);

// Segment characters from the plate ROI and match each against the 36
// templates using Normalised Cross-Correlation. Returns the recognised string.
// plate_data is a raw host byte array (grayscale, row-major).
std::string recognize_plate(const unsigned char *plate_data,
                             int width, int height);
