#include "utils.cuh"
#include <cstdlib>
#include <cstring>
#include <opencv2/opencv.hpp>

// ---- Timer ------------------------------------------------------------------

void timer_create(Timer &t) {
    CUDA_CHECK(cudaEventCreate(&t.start));
    CUDA_CHECK(cudaEventCreate(&t.stop));
}

void timer_destroy(Timer &t) {
    cudaEventDestroy(t.start);
    cudaEventDestroy(t.stop);
}

void timer_start(Timer &t) {
    // Record into the default stream so it serialises with kernel launches.
    CUDA_CHECK(cudaEventRecord(t.start, 0));
}

float timer_stop(Timer &t) {
    CUDA_CHECK(cudaEventRecord(t.stop, 0));
    // This sync is intentional — we want to block until the GPU is done.
    CUDA_CHECK(cudaEventSynchronize(t.stop));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, t.start, t.stop));
    return ms;
}

// ---- Image I/O --------------------------------------------------------------

unsigned char *load_image(const char *path, int *width, int *height) {
    // IMREAD_GRAYSCALE does the colour conversion for us — no need to call
    // cvtColor afterwards, which saves an extra allocation and copy.
    cv::Mat img = cv::imread(path, cv::IMREAD_GRAYSCALE);
    if (img.empty()) {
        fprintf(stderr, "[ERROR] Could not open image: %s\n", path);
        exit(EXIT_FAILURE);
    }

    *width  = img.cols;
    *height = img.rows;

    // Make sure the data is contiguous — img.isContinuous() is almost always
    // true for images loaded straight from disk, but it's cheap to check.
    size_t bytes = (size_t)img.cols * img.rows;
    unsigned char *buf = (unsigned char *)malloc(bytes);
    if (!buf) {
        fprintf(stderr, "[ERROR] malloc failed for image buffer\n");
        exit(EXIT_FAILURE);
    }

    if (img.isContinuous()) {
        memcpy(buf, img.data, bytes);
    } else {
        // Non-contiguous case: copy row by row.
        for (int r = 0; r < img.rows; ++r)
            memcpy(buf + r * img.cols, img.ptr(r), img.cols);
    }

    return buf;
}

void save_image(const char *path, const unsigned char *data,
                int width, int height) {
    // Wrap our raw buffer in a cv::Mat header — no copy, just a view.
    cv::Mat img(height, width, CV_8UC1, const_cast<unsigned char *>(data));
    if (!cv::imwrite(path, img)) {
        fprintf(stderr, "[WARNING] Could not write image: %s\n", path);
    }
}
