#include "ocr.cuh"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <opencv2/opencv.hpp>

// Template dimensions — must match what generate_templates.py produces.
#define TMPL_W  28
#define TMPL_H  28
#define N_CHARS 36

// The 36 characters in index order: 0-9 first, then A-Z.
// This must exactly match the filenames that generate_templates.py creates.
static const char CHARSET[] = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";

// All 36 templates stored as normalised floats (zero-mean, unit variance).
// Pre-normalised at load time so we only do it once, not for every comparison.
struct Template {
    float data[TMPL_W * TMPL_H];
    float mean;
};

static Template g_templates[N_CHARS];
static bool     g_loaded = false;

// ---- Tight bounding-box helper ---------------------------------------------

// Finds the smallest rectangle that encloses all white (>128) pixels.
// The margin parameter adds a small padding on all sides.
// If the image is entirely dark (empty patch), returns the full image rect.
static cv::Rect tight_bbox(const cv::Mat &img, int margin = 2) {
    int top = img.rows, bot = -1, lft = img.cols, rgt = -1;
    for (int y = 0; y < img.rows; ++y) {
        for (int x = 0; x < img.cols; ++x) {
            if (img.at<uchar>(y, x) > 128) {
                if (y < top) top = y;
                if (y > bot) bot = y;
                if (x < lft) lft = x;
                if (x > rgt) rgt = x;
            }
        }
    }
    if (bot < 0)  // no white pixels found
        return cv::Rect(0, 0, img.cols, img.rows);

    top = std::max(0, top - margin);
    bot = std::min(img.rows - 1, bot + margin);
    lft = std::max(0, lft - margin);
    rgt = std::min(img.cols - 1, rgt + margin);
    return cv::Rect(lft, top, rgt - lft + 1, bot - top + 1);
}

// ---- Template loading -------------------------------------------------------

// Tight-crop the template to just its character content, then resize to
// the canonical 28x28 size. This removes the blank border that surrounds
// each Arial Bold glyph and ensures the character fills the whole frame —
// which is crucial so that when we compare against patches (also tight-cropped)
// the shapes land at the same scale.
static void normalise_template(Template &tmpl, const cv::Mat &src) {
    cv::Rect bbox = tight_bbox(src);
    cv::Mat  cropped = src(bbox);
    cv::Mat  resized;
    // INTER_AREA gives the sharpest result when shrinking.
    cv::resize(cropped, resized, cv::Size(TMPL_W, TMPL_H), 0, 0, cv::INTER_AREA);

    float sum = 0.0f;
    for (int i = 0; i < TMPL_W * TMPL_H; ++i)
        sum += resized.data[i];
    tmpl.mean = sum / (TMPL_W * TMPL_H);

    for (int i = 0; i < TMPL_W * TMPL_H; ++i)
        tmpl.data[i] = (float)resized.data[i] - tmpl.mean;
}

void load_templates(const char *templates_dir) {
    for (int idx = 0; idx < N_CHARS; ++idx) {
        char path[512];
        snprintf(path, sizeof(path), "%s/%02d_%c.pgm",
                 templates_dir, idx, CHARSET[idx]);

        cv::Mat img = cv::imread(path, cv::IMREAD_GRAYSCALE);
        if (img.empty()) {
            fprintf(stderr, "[OCR] Missing template: %s\n", path);
            exit(EXIT_FAILURE);
        }

        // Force to canonical size first in case the PGM dimensions drift.
        cv::Mat canonical;
        cv::resize(img, canonical, cv::Size(TMPL_W, TMPL_H));
        normalise_template(g_templates[idx], canonical);
    }
    g_loaded = true;
    printf("[OCR] Loaded %d character templates from %s\n", N_CHARS, templates_dir);
}

// ---- NCC matching -----------------------------------------------------------

// Normalised cross-correlation between two zero-mean signals.
// Score in [-1, 1] — 1.0 means perfect shape match.
static float ncc(const float *tmpl_data, const float *patch_data, int n) {
    float dot = 0.0f, norm_t = 0.0f, norm_p = 0.0f;
    for (int i = 0; i < n; ++i) {
        dot    += tmpl_data[i] * patch_data[i];
        norm_t += tmpl_data[i] * tmpl_data[i];
        norm_p += patch_data[i] * patch_data[i];
    }
    float denom = sqrtf(norm_t * norm_p);
    if (denom < 1e-6f) return 0.0f;   // flat patch, skip
    return dot / denom;
}

static char match_character(const unsigned char *patch_raw, int pw, int ph) {
    cv::Mat patch_img(ph, pw, CV_8UC1, const_cast<unsigned char *>(patch_raw));

    // Tight-crop to just the character ink. This strips off the vertical margins
    // that come from using the full plate height as the patch height — on a
    // plate with 40px top/bottom margins, a naive resize would devote half its
    // 28 rows to empty space and crush the actual character into a thin band.
    cv::Rect bbox = tight_bbox(patch_img);
    cv::Mat  cropped = patch_img(bbox);
    cv::Mat  resized;
    cv::resize(cropped, resized, cv::Size(TMPL_W, TMPL_H), 0, 0, cv::INTER_AREA);

    // Build a zero-mean float representation of the patch.
    float patch_float[TMPL_W * TMPL_H];
    float psum = 0.0f;
    for (int i = 0; i < TMPL_W * TMPL_H; ++i) psum += resized.data[i];
    float pmean = psum / (TMPL_W * TMPL_H);
    for (int i = 0; i < TMPL_W * TMPL_H; ++i)
        patch_float[i] = (float)resized.data[i] - pmean;

    // Compare against every template and take the best score.
    // We track top-3 so we can spot near-ties (e.g. '0' vs 'O').
    float scores[N_CHARS];
    for (int t = 0; t < N_CHARS; ++t)
        scores[t] = ncc(g_templates[t].data, patch_float, TMPL_W * TMPL_H);

    // Find top-3 matches with a single pass (O(36) comparisons).
    int   ranked[3]     = {0, 0, 0};
    float top_scores[3] = {-9.9f, -9.9f, -9.9f};
    for (int t = 0; t < N_CHARS; ++t) {
        if (scores[t] > top_scores[0]) {
            top_scores[2] = top_scores[1]; ranked[2] = ranked[1];
            top_scores[1] = top_scores[0]; ranked[1] = ranked[0];
            top_scores[0] = scores[t];     ranked[0] = t;
        } else if (scores[t] > top_scores[1]) {
            top_scores[2] = top_scores[1]; ranked[2] = ranked[1];
            top_scores[1] = scores[t];     ranked[1] = t;
        } else if (scores[t] > top_scores[2]) {
            top_scores[2] = scores[t];     ranked[2] = t;
        }
    }
    int   best_idx   = ranked[0];
    float best_score = top_scores[0];

    if (getenv("ANPR_DEBUG")) {
        printf("[OCR]   -> '%c' (%.3f)  2nd: '%c' (%.3f)  3rd: '%c' (%.3f)\n",
               CHARSET[ranked[0]], top_scores[0],
               CHARSET[ranked[1]], top_scores[1],
               CHARSET[ranked[2]], top_scores[2]);
    } else {
        printf("[OCR]   -> '%c' (score %.3f)\n", CHARSET[best_idx], best_score);
    }

    // A negative NCC means no template matched at all — likely a logo, emblem,
    // or noise blob that shouldn't appear in the plate text.  Skip it.
    if (best_score < 0.0f) {
        if (getenv("ANPR_DEBUG"))
            printf("[OCR]      (skipped — negative score, not alphanumeric)\n");
        return '\0';   // sentinel: caller ignores '\0'
    }
    return CHARSET[best_idx];
}

// ---- Character segmentation via vertical projection -------------------------

std::string recognize_plate(const unsigned char *plate_data,
                             int width, int height)
{
    if (!g_loaded) {
        fprintf(stderr, "[OCR] Templates not loaded — call load_templates() first.\n");
        exit(EXIT_FAILURE);
    }

    // Detect plate polarity: white-background plates (IND style) have dark
    // characters on a white field. After Otsu binarisation that gives us black
    // chars on white — the vertical projection has no gaps, so we invert.
    // Rule: if more than 55% of pixels are white, we're looking at a
    // white-background plate and need to flip before projecting.
    int white_count = 0;
    int total_px    = width * height;
    for (int i = 0; i < total_px; ++i)
        if (plate_data[i] > 128) white_count++;

    bool inverted = (white_count * 100 / total_px) > 55;
    if (inverted)
        printf("[OCR] White-background plate detected — inverting binary image.\n");

    // Vertical projection: count WHITE pixels per column.
    // After potential inversion, white = character ink, black = background.
    std::vector<int> proj(width, 0);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            unsigned char px = plate_data[y * width + x];
            if (inverted) px = 255 - px;
            if (px > 128) proj[x]++;
        }
    }

    // Gap threshold: a column is a "gap" if fewer than 10% of its pixels are
    // white (character ink). 10% tolerates thin plate borders that run along
    // the top/bottom edge without swallowing the inter-character gaps.
    // We use 10% instead of a hard zero so that screw holes and minor plate-
    // frame artefacts don't break up individual characters.
    int gap_thresh = std::max(1, height * 10 / 100);

    // Minimum character width: we keep this deliberately low (~2% of plate
    // width) so we don't accidentally drop narrow glyphs like "1" or "I".
    int min_char_w = std::max(2, width / 50);

    printf("[OCR] gap_thresh=%d  min_char_w=%d\n", gap_thresh, min_char_w);

    std::vector<std::pair<int,int>> chars;  // (start_col, end_col)

    bool in_char   = false;
    int  char_start = 0;
    for (int x = 0; x < width; ++x) {
        bool is_gap = (proj[x] < gap_thresh);
        if (!in_char && !is_gap) {
            in_char    = true;
            char_start = x;
        } else if (in_char && is_gap) {
            in_char = false;
            int cw = x - char_start;
            if (cw >= min_char_w)
                chars.push_back({char_start, x});
        }
    }
    // Catch any run that reaches the right edge.
    if (in_char) {
        int cw = width - char_start;
        if (cw >= min_char_w)
            chars.push_back({char_start, width});
    }

    printf("[OCR] Found %d character candidates in plate.\n", (int)chars.size());

    std::string result;
    for (auto &seg : chars) {
        int cx = seg.first;
        int cw = seg.second - seg.first;

        // Extract the character column strip at full plate height, then let
        // match_character tight-crop it to just the ink before doing NCC.
        // If we inverted for projection, apply the same inversion to the patch
        // so NCC sees white-on-black (which matches how templates are stored).
        std::vector<unsigned char> patch(cw * height);
        for (int y = 0; y < height; ++y) {
            const unsigned char *src = plate_data + y * width + cx;
            unsigned char       *dst = patch.data() + y * cw;
            if (inverted) {
                for (int i = 0; i < cw; ++i) dst[i] = 255 - src[i];
            } else {
                memcpy(dst, src, cw);
            }
        }

        char ch = match_character(patch.data(), cw, height);
        if (ch != '\0') result += ch;
    }

    return result;
}
