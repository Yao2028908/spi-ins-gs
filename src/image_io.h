// image_io.h — image loading via stb_image (public domain) + bilinear resize
#pragma once
#include <string>
#include <vector>

bool load_image_rgb(const std::string& path, int& W, int& H, std::vector<float>& rgb, std::string* err);
// bilinear resample (src [sw,sh,3] -> dst [dw,dh,3]); src/dst values are 0..1
void resize_bilinear(const std::vector<float>& src, int sw, int sh, std::vector<float>& dst, int dw, int dh);