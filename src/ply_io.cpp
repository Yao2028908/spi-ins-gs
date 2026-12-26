// ply_io.cpp — 3DGS binary PLY writer (with f_rest for SH degree > 0) + PPM writer
#include "ply_io.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "win_utf8.h"

bool write_gaussian_ply(const Gaussians& g, const std::string& path, std::string* err) {
    FILE* f = igs_fopen(path.c_str(), "wb");
    if (!f) { if (err) *err = "cannot open for writing: " + path; return false; }
    const int rest = g.rest_count();
    std::string header;
    header += "ply\n";
    header += "format binary_little_endian 1.0\n";
    header += "element vertex " + std::to_string(g.n) + "\n";
    header += "property float x\nproperty float y\nproperty float z\n";
    header += "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n";
    for (int k = 0; k < rest; k++) header += "property float f_rest_" + std::to_string(k) + "\n";
    header += "property float opacity\n";
    header += "property float scale_0\nproperty float scale_1\nproperty float scale_2\n";
    header += "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n";
    header += "end_header\n";
    if (std::fwrite(header.data(), 1, header.size(), f) != header.size()) {
        std::fclose(f);
        if (err) *err = "short write (header): " + path;
        return false;
    }

    std::vector<float> row((size_t)(14 + rest));
    for (int i = 0; i < g.n; i++) {
        row[0] = g.mean[(size_t)i * 3 + 0];
        row[1] = g.mean[(size_t)i * 3 + 1];
        row[2] = g.mean[(size_t)i * 3 + 2];
        row[3] = g.f_dc[(size_t)i * 3 + 0];
        row[4] = g.f_dc[(size_t)i * 3 + 1];
        row[5] = g.f_dc[(size_t)i * 3 + 2];
        for (int k = 0; k < rest; k++) row[6 + k] = g.f_rest[(size_t)i * rest + k];
        row[6 + rest] = g.opacity_logit[i];
        row[7 + rest] = g.log_scale[(size_t)i * 3 + 0];
        row[8 + rest] = g.log_scale[(size_t)i * 3 + 1];
        row[9 + rest] = g.log_scale[(size_t)i * 3 + 2];
        // write a NORMALIZED quaternion (3DGS convention: rot_0..3 unit w,x,y,z)
        float q0 = g.quat[(size_t)i * 4 + 0], q1 = g.quat[(size_t)i * 4 + 1],
              q2 = g.quat[(size_t)i * 4 + 2], q3 = g.quat[(size_t)i * 4 + 3];
        float n = std::sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        if (n < 1e-12f) { q0 = 1.f; q1 = q2 = q3 = 0.f; n = 1.f; }
        row[10 + rest] = q0 / n;
        row[11 + rest] = q1 / n;
        row[12 + rest] = q2 / n;
        row[13 + rest] = q3 / n;
        if (std::fwrite(row.data(), sizeof(float), row.size(), f) != row.size()) {
            std::fclose(f);
            if (err) *err = "short write: " + path;
            return false;
        }
    }
    std::fclose(f);
    return true;
}

// ---------------------------------------------------------------------------
// Reader: binary_little_endian PLY with float vertex properties in any order.
// ---------------------------------------------------------------------------
bool read_gaussian_ply(const std::string& path, Gaussians& g, std::string* err) {
    FILE* f = igs_fopen(path.c_str(), "rb");
    if (!f) { if (err) *err = "cannot open for reading: " + path; return false; }
    struct Closer { FILE* f; ~Closer() { if (f) std::fclose(f); } } closer{f};

    // ---- header ----
    std::string header;
    char line[512];
    bool got_end = false;
    while (std::fgets(line, sizeof(line), f)) {
        header += line;
        if (std::strncmp(line, "end_header", 10) == 0) { got_end = true; break; }
        if (header.size() > 1 << 20) break;
    }
    if (!got_end) { if (err) *err = "PLY header too large or missing end_header: " + path; return false; }

    bool le = false, saw_ply = false;
    long long nvert = -1;
    std::vector<std::string> props;
    {
        size_t pos = 0;
        while (pos < header.size()) {
            size_t eol = header.find('\n', pos);
            if (eol == std::string::npos) eol = header.size();
            std::string ln = header.substr(pos, eol - pos);
            if (!ln.empty() && ln.back() == '\r') ln.pop_back();
            pos = eol + 1;
            if (ln == "ply") { saw_ply = true; continue; }
            if (ln.rfind("comment", 0) == 0 || ln.rfind("obj_info", 0) == 0) continue;
            if (ln.rfind("format ", 0) == 0) {
                if (ln.find("binary_little_endian") != std::string::npos) le = true;
                else { if (err) *err = "unsupported PLY format (need binary_little_endian): " + ln; return false; }
                continue;
            }
            if (ln.rfind("element ", 0) == 0) {
                char name[128];
                long long cnt = 0;
                if (std::sscanf(ln.c_str(), "element %127s %lld", name, &cnt) == 2) {
                    if (std::strcmp(name, "vertex") == 0) { nvert = cnt; continue; }
                }
                if (nvert >= 0) { if (err) *err = "unsupported extra PLY element after vertex: " + ln; return false; }
                continue;
            }
            if (ln.rfind("property ", 0) == 0 && nvert >= 0) {
                char ty[64], name[128];
                if (std::sscanf(ln.c_str(), "property %63s %127s", ty, name) == 2) {
                    if (std::strcmp(ty, "float") != 0) {
                        if (err) *err = "unsupported PLY vertex property type (need float): " + ln;
                        return false;
                    }
                    props.push_back(name);
                }
            }
        }
    }
    if (!saw_ply || !le || nvert < 0 || props.empty()) {
        if (err) *err = "invalid PLY header: " + path;
        return false;
    }

    // ---- column map ----
    auto find = [&](const std::string& nm) -> int {
        for (size_t i = 0; i < props.size(); i++)
            if (props[i] == nm) return (int)i;
        return -1;
    };
    const int cx = find("x"), cy = find("y"), cz = find("z");
    const int cop = find("opacity");
    const int cdc[3] = {find("f_dc_0"), find("f_dc_1"), find("f_dc_2")};
    const int csc[3] = {find("scale_0"), find("scale_1"), find("scale_2")};
    const int crot[4] = {find("rot_0"), find("rot_1"), find("rot_2"), find("rot_3")};
    if (cx < 0 || cy < 0 || cz < 0 || cop < 0 || cdc[0] < 0 || cdc[1] < 0 || cdc[2] < 0 || csc[0] < 0 ||
        csc[1] < 0 || csc[2] < 0 || crot[0] < 0 || crot[1] < 0 || crot[2] < 0 || crot[3] < 0) {
        if (err) *err = "PLY is missing required 3DGS properties (x/y/z/f_dc/opacity/scale/rot)";
        return false;
    }
    int rest_cols = 0;
    for (size_t i = 0; i < props.size(); i++)
        if (props[i].rfind("f_rest_", 0) == 0) rest_cols++;
    int deg = -1;
    if (rest_cols == 0) deg = 0;
    else if (rest_cols == 9) deg = 1;
    else if (rest_cols == 24) deg = 2;
    else if (rest_cols == 45) deg = 3;
    else { if (err) *err = "unsupported f_rest count " + std::to_string(rest_cols) + " (need 0/9/24/45)"; return false; }
    std::vector<int> crest(rest_cols);
    for (int k = 0; k < rest_cols; k++) {
        crest[k] = find("f_rest_" + std::to_string(k));
        if (crest[k] < 0) { if (err) *err = "non-contiguous f_rest columns"; return false; }
    }

    // ---- payload ----
    const int nprop = (int)props.size();
    const int N = (int)nvert;
    std::vector<float> buf((size_t)nprop);
    g.alloc(N, deg);
    for (int i = 0; i < N; i++) {
        if (std::fread(buf.data(), sizeof(float), (size_t)nprop, f) != (size_t)nprop) {
            if (err) *err = "truncated PLY payload at vertex " + std::to_string(i);
            return false;
        }
        g.mean[(size_t)i * 3 + 0] = buf[cx];
        g.mean[(size_t)i * 3 + 1] = buf[cy];
        g.mean[(size_t)i * 3 + 2] = buf[cz];
        for (int c = 0; c < 3; c++) g.f_dc[(size_t)i * 3 + c] = buf[cdc[c]];
        for (int k = 0; k < rest_cols; k++) g.f_rest[(size_t)i * rest_cols + k] = buf[crest[k]];
        g.opacity_logit[i] = buf[cop];
        for (int k = 0; k < 3; k++) g.log_scale[(size_t)i * 3 + k] = buf[csc[k]];
        for (int k = 0; k < 4; k++) g.quat[(size_t)i * 4 + k] = buf[crot[k]];
    }
    return true;
}

bool write_ppm(const std::string& path, const float* img, int W, int H, std::string* err) {
    FILE* f = igs_fopen(path.c_str(), "wb");
    if (!f) { if (err) *err = "cannot open for writing: " + path; return false; }
    std::fprintf(f, "P6\n%d %d\n255\n", W, H);
    for (int i = 0; i < W * H * 3; i++) {
        float v = img[i];
        if (!(v >= 0.f)) v = 0.f;
        if (v > 1.f) v = 1.f;
        unsigned char c = (unsigned char)(v * 255.f + 0.5f);
        std::fputc(c, f);
    }
    std::fclose(f);
    return true;
}