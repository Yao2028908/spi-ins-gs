// image_io.cpp
#include "image_io.h"

#include <cmath>
#include <cstdio>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define STBI_WINDOWS_UTF8
#endif

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#define STBI_ONLY_TGA
#include "stb_image.h"

bool load_image_rgb(const std::string& path, int& W, int& H, std::vector<float>& rgb, std::string* err) {
    int w = 0, h = 0, comp = 0;
    unsigned char* data = stbi_load(path.c_str(), &w, &h, &comp, 3);
    if (!data) {
        if (err) *err = std::string("stb_image failed: ") + (stbi_failure_reason() ? stbi_failure_reason() : "unknown") + " (" + path + ")";
        return false;
    }
    W = w; H = h;
    rgb.resize((size_t)w * h * 3);
    const float inv = 1.f / 255.f;
    for (size_t i = 0; i < (size_t)w * h * 3; i++) rgb[i] = (float)data[i] * inv;
    stbi_image_free(data);
    return true;
}

void resize_bilinear(const std::vector<float>& src, int sw, int sh, std::vector<float>& dst, int dw, int dh) {
    dst.assign((size_t)dw * dh * 3, 0.f);
    if (sw == dw && sh == dh) { dst = src; return; }
    const float sx = (float)sw / (float)dw, sy = (float)sh / (float)dh;
    for (int y = 0; y < dh; y++) {
        float fy = (y + 0.5f) * sy - 0.5f;
        int y0 = (int)std::floor(fy);
        float ty = fy - (float)y0;
        int y1 = y0 + 1;
        if (y0 < 0) { y0 = 0; ty = 0.f; }
        if (y1 > sh - 1) { y1 = sh - 1; }
        if (y0 > sh - 1) y0 = sh - 1;
        for (int x = 0; x < dw; x++) {
            float fx = (x + 0.5f) * sx - 0.5f;
            int x0 = (int)std::floor(fx);
            float tx = fx - (float)x0;
            int x1 = x0 + 1;
            if (x0 < 0) { x0 = 0; tx = 0.f; }
            if (x1 > sw - 1) x1 = sw - 1;
            if (x0 > sw - 1) x0 = sw - 1;
            for (int c = 0; c < 3; c++) {
                const float v00 = src[((size_t)y0 * sw + x0) * 3 + c];
                const float v01 = src[((size_t)y0 * sw + x1) * 3 + c];
                const float v10 = src[((size_t)y1 * sw + x0) * 3 + c];
                const float v11 = src[((size_t)y1 * sw + x1) * 3 + c];
                dst[((size_t)y * dw + x) * 3 + c] = (1 - ty) * ((1 - tx) * v00 + tx * v01) + ty * ((1 - tx) * v10 + tx * v11);
            }
        }
    }
}