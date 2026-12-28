// colmap_io.h — minimal COLMAP binary model readers (cameras.bin / images.bin / points3D.bin)
#pragma once
#include <string>
#include <vector>
#include "igs.h"

struct ColmapCamera {
    int id = 0, model = 0;
    int width = 0, height = 0;
    float fx = 0, fy = 0, cx = 0, cy = 0;
    float k[4] = {0, 0, 0, 0};   // OPENCV_FISHEYE k1..k4
};

struct ColmapImage {
    int id = 0, camera_id = 0;
    std::string name;
    float R[9];   // world -> camera (row-major)
    float t[3];   // world -> camera translation
};

struct ColmapPoint {
    float xyz[3];
    float rgb[3];  // 0..255
};

bool read_cameras_bin(const std::string& path, std::vector<ColmapCamera>& out, std::string* err);
bool read_images_bin(const std::string& path, std::vector<ColmapImage>& out, std::string* err);
bool read_points3d_bin(const std::string& path, std::vector<ColmapPoint>& out, std::string* err);

// Look for the sparse model under a scene directory: sparse/0, sparse, colmap/sparse/0, colmap/sparse, or the dir itself.
std::string find_sparse_dir(const std::string& scene_dir);