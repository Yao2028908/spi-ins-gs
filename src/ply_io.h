// ply_io.h — write a 3DGS-compatible binary little-endian PLY (viewable by SuperSplat / InstantGS / gsplat viewers)
#pragma once
#include <string>
#include "igs.h"

bool write_gaussian_ply(const Gaussians& g, const std::string& path, std::string* err);
// Read a binary_little_endian PLY written by write_gaussian_ply (or by standard 3DGS / gsplat
// exporters — any property order, f_rest_0..R with R in {0,9,24,45}). SH degree is inferred from R.
bool read_gaussian_ply(const std::string& path, Gaussians& g, std::string* err);
// simple binary PPM (P6) for eyeballing renders
bool write_ppm(const std::string& path, const float* img, int W, int H, std::string* err);