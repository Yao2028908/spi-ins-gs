// sh.h — real spherical-harmonics basis (degrees 0..3, 3DGS convention) + exact d/d(direction)
#pragma once
#include <cmath>

// Evaluate the SH basis for unit direction (x,y,z) = normalize(point - camera_center).
// `out` receives sh_coeffs(degree) values Y_0..Y_{N-1} (N=(degree+1)^2).
// Convention matches 3DGS eval_sh so that exported PLY files are directly interpretable.
static inline void sh_basis(const float d[3], int degree, float* out) {
    const float x = d[0], y = d[1], z = d[2];
    out[0] = 0.28209479177387814f;
    if (degree == 0) return;
    const float C1 = 0.4886025119029199f;
    out[1] = -C1 * y;
    out[2] = C1 * z;
    out[3] = -C1 * x;
    if (degree == 1) return;
    const float C2_0 = 1.0925484305920792f, C2_1 = -1.0925484305920792f, C2_2 = 0.31539156525252005f,
                C2_3 = -1.0925484305920792f, C2_4 = 0.5462742152960396f;
    const float xx = x * x, yy = y * y, zz = z * z;
    out[4] = C2_0 * x * y;
    out[5] = C2_1 * y * z;
    out[6] = C2_2 * (2.f * zz - xx - yy);
    out[7] = C2_3 * x * z;
    out[8] = C2_4 * (xx - yy);
    if (degree == 2) return;
    const float C3_0 = -0.5900435899266435f, C3_1 = 2.890611442640554f, C3_2 = -0.4570457994644658f,
                C3_3 = 0.3731763325901154f, C3_4 = -0.4570457994644658f, C3_5 = 1.445305721320277f,
                C3_6 = -0.5900435899266435f;
    out[9] = C3_0 * y * (3.f * xx - yy);
    out[10] = C3_1 * x * y * z;
    out[11] = C3_2 * y * (4.f * zz - xx - yy);
    out[12] = C3_3 * z * (2.f * zz - 3.f * xx - 3.f * yy);
    out[13] = C3_4 * x * (4.f * zz - xx - yy);
    out[14] = C3_5 * z * (xx - yy);
    out[15] = C3_6 * x * (xx - 3.f * yy);
}

// Basis values and their derivatives w.r.t. the unit direction components: dY[k*3 + c] = dY_k/dd_c.
static inline void sh_basis_grad(const float d[3], int degree, float* out, float* dY) {
    const float x = d[0], y = d[1], z = d[2];
    for (int k = 0; k < 16 * 3; k++) dY[k] = 0.f;
    sh_basis(d, degree, out);
    if (degree == 0) return;
    const float C1 = 0.4886025119029199f;
    dY[1 * 3 + 1] = -C1;
    dY[2 * 3 + 2] = C1;
    dY[3 * 3 + 0] = -C1;
    if (degree == 1) return;
    const float C2_0 = 1.0925484305920792f, C2_1 = -1.0925484305920792f, C2_2 = 0.31539156525252005f,
                C2_3 = -1.0925484305920792f, C2_4 = 0.5462742152960396f;
    dY[4 * 3 + 0] = C2_0 * y; dY[4 * 3 + 1] = C2_0 * x;
    dY[5 * 3 + 1] = C2_1 * z; dY[5 * 3 + 2] = C2_1 * y;
    dY[6 * 3 + 0] = -2.f * C2_2 * x; dY[6 * 3 + 1] = -2.f * C2_2 * y; dY[6 * 3 + 2] = 4.f * C2_2 * z;
    dY[7 * 3 + 0] = C2_3 * z; dY[7 * 3 + 2] = C2_3 * x;
    dY[8 * 3 + 0] = 2.f * C2_4 * x; dY[8 * 3 + 1] = -2.f * C2_4 * y;
    if (degree == 2) return;
    const float C3_0 = -0.5900435899266435f, C3_1 = 2.890611442640554f, C3_2 = -0.4570457994644658f,
                C3_3 = 0.3731763325901154f, C3_4 = -0.4570457994644658f, C3_5 = 1.445305721320277f,
                C3_6 = -0.5900435899266435f;
    const float xx = x * x, yy = y * y, zz = z * z;
    // Y9 = C3_0 * y * (3x^2 - y^2)
    dY[9 * 3 + 0] = 6.f * C3_0 * x * y;
    dY[9 * 3 + 1] = 3.f * C3_0 * (xx - yy);
    // Y10 = C3_1 * x y z
    dY[10 * 3 + 0] = C3_1 * y * z; dY[10 * 3 + 1] = C3_1 * x * z; dY[10 * 3 + 2] = C3_1 * x * y;
    // Y11 = C3_2 * y * (4z^2 - x^2 - y^2)
    dY[11 * 3 + 0] = -2.f * C3_2 * x * y;
    dY[11 * 3 + 1] = C3_2 * (4.f * zz - xx - 3.f * yy);
    dY[11 * 3 + 2] = 8.f * C3_2 * y * z;
    // Y12 = C3_3 * z * (2z^2 - 3x^2 - 3y^2)
    dY[12 * 3 + 0] = -6.f * C3_3 * x * z;
    dY[12 * 3 + 1] = -6.f * C3_3 * y * z;
    dY[12 * 3 + 2] = C3_3 * (6.f * zz - 3.f * xx - 3.f * yy);
    // Y13 = C3_4 * x * (4z^2 - x^2 - y^2)
    dY[13 * 3 + 0] = C3_4 * (4.f * zz - 3.f * xx - yy);
    dY[13 * 3 + 1] = -2.f * C3_4 * x * y;
    dY[13 * 3 + 2] = 8.f * C3_4 * x * z;
    // Y14 = C3_5 * z * (x^2 - y^2)
    dY[14 * 3 + 0] = 2.f * C3_5 * x * z;
    dY[14 * 3 + 1] = -2.f * C3_5 * y * z;
    dY[14 * 3 + 2] = C3_5 * (xx - yy);
    // Y15 = C3_6 * x * (x^2 - 3y^2)
    dY[15 * 3 + 0] = 3.f * C3_6 * (xx - yy);
    dY[15 * 3 + 1] = -6.f * C3_6 * x * y;
}