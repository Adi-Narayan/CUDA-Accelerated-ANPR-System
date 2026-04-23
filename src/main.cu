#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>

#include "utils.cuh"
#include "blur.cuh"
#include "sobel.cuh"
#include "threshold.cuh"
#include "morphology.cuh"
#include "localize.cuh"
#include "ocr.cuh"

// Where to find the character templates relative to the executable.
// You can override this at compile time: -DTEMPLATES_DIR="C:/my/path"
#ifndef TEMPLATES_DIR
#define TEMPLATES_DIR "templates"
#endif

// All output images (debug stages + final annotated result) land here.
#define RESULTS_DIR "results"

namespace fs = std::filesystem;

// ---- Helpers ----------------------------------------------------------------

// Make sure the results directory exists before we try writing into it.
static void ensure_results_dir() {
    fs::create_directories(RESULTS_DIR);
}

// Copies a GPU buffer to host and writes it to results/<name>.png.
// Only does anything when ANPR_DEBUG is set — keeps the output folder clean
// during normal runs and only populates it when you explicitly want the
// intermediate images.
static void save_stage(const char *name,
                       const unsigned char *d_buf, int w, int h)
{
    if (!getenv("ANPR_DEBUG")) return;

    size_t bytes = (size_t)w * h;
    unsigned char *h_buf = (unsigned char *)malloc(bytes);
    cudaMemcpy(h_buf, d_buf, bytes, cudaMemcpyDeviceToHost);

    char path[512];
    snprintf(path, sizeof(path), RESULTS_DIR "/%s.png", name);
    save_image(path, h_buf, w, h);
    free(h_buf);
}

// ---- Main -------------------------------------------------------------------

int main(int argc, char *argv[])
{
    if (argc < 2) {
        fprintf(stderr, "Usage: anpr.exe <image_path>\n");
        fprintf(stderr, "  Set ANPR_DEBUG=1 to also save intermediate stage images.\n");
        return EXIT_FAILURE;
    }

    // Create results/ directory once at startup so every code path below
    // can safely write into it without checking again.
    ensure_results_dir();

    const char *img_path = argv[1];
    printf("=== CUDA ANPR Pipeline ===\n");
    printf("Input : %s\n\n", img_path);

    // -------------------------------------------------------------------------
    // STAGE 0 — Load image
    // -------------------------------------------------------------------------
    int width = 0, height = 0;
    unsigned char *h_img = load_image(img_path, &width, &height);
    printf("Image size : %d x %d pixels\n\n", width, height);

    size_t img_bytes = (size_t)width * height;

    // -------------------------------------------------------------------------
    // GPU memory — allocate once up front, reuse across stages.
    // Two ping-pong buffers so kernels never read and write the same allocation.
    // -------------------------------------------------------------------------
    unsigned char *d_a = nullptr, *d_b = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, img_bytes));
    CUDA_CHECK(cudaMalloc(&d_b, img_bytes));

    CUDA_CHECK(cudaMemcpy(d_a, h_img, img_bytes, cudaMemcpyHostToDevice));

    // -------------------------------------------------------------------------
    // Timing table
    // -------------------------------------------------------------------------
    printf("%-20s %10s\n", "Stage", "Time (ms)");
    printf("%-20s %10s\n", "--------------------", "----------");

    Timer t;
    timer_create(t);

    // -------------------------------------------------------------------------
    // STAGE 1 — Gaussian Blur
    // -------------------------------------------------------------------------
    timer_start(t);
    launch_gaussian_blur(d_a, d_b, width, height);
    float ms_blur = timer_stop(t);
    printf("%-20s %10.3f\n", "Gaussian Blur", ms_blur);
    save_stage("stage1_blur", d_b, width, height);

    // -------------------------------------------------------------------------
    // STAGE 2 — Sobel Edge Detection
    // -------------------------------------------------------------------------
    timer_start(t);
    launch_sobel(d_b, d_a, width, height);
    float ms_sobel = timer_stop(t);
    printf("%-20s %10.3f\n", "Sobel Edges", ms_sobel);
    save_stage("stage2_sobel", d_a, width, height);

    // -------------------------------------------------------------------------
    // STAGE 3 — Otsu Thresholding
    // -------------------------------------------------------------------------
    unsigned char *h_sobel = (unsigned char *)malloc(img_bytes);
    CUDA_CHECK(cudaMemcpy(h_sobel, d_a, img_bytes, cudaMemcpyDeviceToHost));

    timer_start(t);
    unsigned char thresh = compute_otsu_threshold(h_sobel, width, height);
    launch_threshold(d_a, d_b, width, height, thresh);
    float ms_thresh = timer_stop(t);
    printf("%-20s %10.3f  (thresh=%d)\n", "Otsu Threshold", ms_thresh, (int)thresh);
    save_stage("stage3_threshold", d_b, width, height);
    free(h_sobel);

    // -------------------------------------------------------------------------
    // STAGE 4 — Morphological Close (dilate → erode)
    // -------------------------------------------------------------------------
    timer_start(t);
    launch_dilate(d_b, d_a, width, height);
    launch_erode(d_a, d_b, width, height);
    float ms_morph = timer_stop(t);
    printf("%-20s %10.3f\n", "Morphological Close", ms_morph);
    save_stage("stage4_morphology", d_b, width, height);

    // -------------------------------------------------------------------------
    // STAGE 5 — Plate Localisation (CPU via OpenCV CCA)
    // -------------------------------------------------------------------------
    unsigned char *h_binary = (unsigned char *)malloc(img_bytes);
    CUDA_CHECK(cudaMemcpy(h_binary, d_b, img_bytes, cudaMemcpyDeviceToHost));

    int px = 0, py = 0, pw = 0, ph = 0;
    timer_start(t);
    bool found = find_plate(h_binary, width, height, &px, &py, &pw, &ph);
    float ms_local = timer_stop(t);
    printf("%-20s %10.3f\n", "Plate Localise", ms_local);

    if (!found) {
        printf("\n+--------------------------------------------------+\n");
        printf("|  No license plate detected in this image.        |\n");
        printf("+--------------------------------------------------+\n");
        free(h_binary);
        free(h_img);
        CUDA_CHECK(cudaFree(d_a));
        CUDA_CHECK(cudaFree(d_b));
        timer_destroy(t);
        return EXIT_SUCCESS;
    }

    // -------------------------------------------------------------------------
    // STAGE 6 — OCR
    // We crop from the *original* grayscale image and run a fresh Otsu pass on
    // just the plate ROI — this gives cleaner per-character boundaries than
    // reusing the whole-image threshold.
    // -------------------------------------------------------------------------
    load_templates(TEMPLATES_DIR);

    unsigned char *h_plate = (unsigned char *)malloc((size_t)pw * ph);
    for (int row = 0; row < ph; ++row)
        memcpy(h_plate + row * pw,
               h_img + (py + row) * width + px, pw);

    unsigned char plate_thresh = compute_otsu_threshold(h_plate, pw, ph);
    for (int i = 0; i < pw * ph; ++i)
        h_plate[i] = (h_plate[i] > plate_thresh) ? 255 : 0;

    // Save the binarised plate crop so it's easy to see what the OCR is working
    // with — useful for diagnosing recognition errors on new plates.
    if (getenv("ANPR_DEBUG"))
        save_image(RESULTS_DIR "/stage5_plate_crop.png", h_plate, pw, ph);

    timer_start(t);
    std::string plate_text = recognize_plate(h_plate, pw, ph);
    float ms_ocr = timer_stop(t);
    printf("%-20s %10.3f\n", "OCR", ms_ocr);

    // -------------------------------------------------------------------------
    // Timing summary
    // -------------------------------------------------------------------------
    float total = ms_blur + ms_sobel + ms_thresh + ms_morph + ms_local + ms_ocr;
    printf("%-20s %10s\n", "--------------------", "----------");
    printf("%-20s %10.3f ms\n\n", "TOTAL", total);

    // -------------------------------------------------------------------------
    // Post-process: Indian plate format heuristics (LL-NN-LL-NNNN).
    // Oval-shaped glyphs like O/0, I/1, Z/2, S/5 are easy to confuse via NCC.
    // When the plate is exactly 10 chars, digit positions are unambiguous.
    // -------------------------------------------------------------------------
    auto fix_digit = [](char c) -> char {
        if (c == 'O') return '0';
        if (c == 'I') return '1';
        if (c == 'Z') return '2';
        if (c == 'S') return '5';
        return c;
    };
    if (plate_text.size() == 10) {
        for (int i : {2, 3, 6, 7, 8, 9})
            plate_text[i] = fix_digit(plate_text[i]);
    }

    // -------------------------------------------------------------------------
    // Print the final result — prominently, so it stands out in the terminal.
    // -------------------------------------------------------------------------
    int box_w = (int)plate_text.size() + 20;  // padding either side
    std::string bar(box_w, '=');
    printf("+%s+\n", bar.c_str());
    printf("|  DETECTED PLATE : %-*s  |\n", (int)plate_text.size(), plate_text.c_str());
    printf("+%s+\n\n", bar.c_str());

    // -------------------------------------------------------------------------
    // Save annotated output to results/ — always (not just in debug mode).
    // -------------------------------------------------------------------------
    cv::Mat annotated = cv::imread(img_path, cv::IMREAD_COLOR);
    if (!annotated.empty()) {
        cv::rectangle(annotated, cv::Rect(px, py, pw, ph),
                      cv::Scalar(0, 220, 60), 3);
        // Shadow text so it's readable over both dark and light backgrounds.
        cv::putText(annotated, plate_text,
                    cv::Point(px + 2, py - 10),
                    cv::FONT_HERSHEY_SIMPLEX, 1.2,
                    cv::Scalar(0, 0, 0), 4);
        cv::putText(annotated, plate_text,
                    cv::Point(px, py - 12),
                    cv::FONT_HERSHEY_SIMPLEX, 1.2,
                    cv::Scalar(0, 220, 60), 2);
        std::string out_path = std::string(RESULTS_DIR) + "/result.png";
        cv::imwrite(out_path, annotated);
        printf("Annotated image saved to : %s\n", out_path.c_str());
    }

    // ---- Cleanup ------------------------------------------------------------
    free(h_plate);
    free(h_binary);
    free(h_img);
    CUDA_CHECK(cudaFree(d_a));
    CUDA_CHECK(cudaFree(d_b));
    timer_destroy(t);

    return EXIT_SUCCESS;
}
