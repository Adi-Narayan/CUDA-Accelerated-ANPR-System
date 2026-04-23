#include "localize.cuh"
#include <cstdio>
#include <opencv2/opencv.hpp>

// Aspect ratio range for a typical license plate.
// Most plates worldwide are roughly 2:1 to 6:1 (wider than tall).
static const float MIN_ASPECT = 2.0f;
static const float MAX_ASPECT = 6.0f;

// Anything smaller than this is almost certainly noise or a small stray blob,
// not a plate — 500 pixels is roughly a 25x20 patch at standard resolutions.
static const int   MIN_AREA   = 500;

bool find_plate(const unsigned char *h_binary,
                int width, int height,
                int *px, int *py, int *pw, int *ph)
{
    // Wrap the raw buffer in a cv::Mat header — zero-copy, just a view.
    cv::Mat bin(height, width, CV_8UC1, const_cast<unsigned char *>(h_binary));

    cv::Mat labels, stats, centroids;
    int nLabels = cv::connectedComponentsWithStats(bin, labels, stats, centroids);

    // Label 0 is always the background — skip it and start from 1.
    int   best_label = -1;
    float best_score = -1.0f;

    for (int i = 1; i < nLabels; ++i) {
        int area = stats.at<int>(i, cv::CC_STAT_AREA);
        int w    = stats.at<int>(i, cv::CC_STAT_WIDTH);
        int h    = stats.at<int>(i, cv::CC_STAT_HEIGHT);

        if (area < MIN_AREA) continue;
        if (h == 0) continue;

        float aspect = (float)w / h;
        if (aspect < MIN_ASPECT || aspect > MAX_ASPECT) continue;

        // Among all candidates, prefer the one with the most pixels — this
        // tends to be the plate rather than a random reflective surface.
        float score = (float)area;
        if (score > best_score) {
            best_score = score;
            best_label = i;
        }
    }

    if (best_label < 0) {
        fprintf(stderr, "[LOCALIZE] No plate candidate found.\n");
        return false;
    }

    *px = stats.at<int>(best_label, cv::CC_STAT_LEFT);
    *py = stats.at<int>(best_label, cv::CC_STAT_TOP);
    *pw = stats.at<int>(best_label, cv::CC_STAT_WIDTH);
    *ph = stats.at<int>(best_label, cv::CC_STAT_HEIGHT);

    printf("[LOCALIZE] Plate candidate at (%d,%d) size %dx%d\n",
           *px, *py, *pw, *ph);
    return true;
}
