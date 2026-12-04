#include "math_inpaint_ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace mangaflow::pipeline::math_inpaint {

namespace {

inline int clampi(int v, int lo, int hi) noexcept {
    return std::max(lo, std::min(hi, v));
}

inline uint8_t rgbToLuma(uint8_t r, uint8_t g, uint8_t b) noexcept {
    return static_cast<uint8_t>((77 * static_cast<int>(r) +
                                 150 * static_cast<int>(g) +
                                 29 * static_cast<int>(b)) >> 8);
}

inline float computeExteriorCoherence(
    const uint8_t* gray,
    const uint8_t* valid,
    int w,
    int h) noexcept {
    double sum_c = 0.0;
    int cnt = 0;
    for (int y = 2; y + 2 < h; ++y) {
        const size_t rc = static_cast<size_t>(y) * static_cast<size_t>(w);
        for (int x = 2; x + 2 < w; ++x) {
            const size_t idx = rc + static_cast<size_t>(x);
            if (!valid[idx]) continue;
            // Local 3x3 structure tensor over valid neighbors
            double jxx = 0.0, jyy = 0.0, jxy = 0.0;
            int n_ok = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                const size_t r0 = static_cast<size_t>(y + dy - 1) * static_cast<size_t>(w);
                const size_t r1 = static_cast<size_t>(y + dy) * static_cast<size_t>(w);
                const size_t r2 = static_cast<size_t>(y + dy + 1) * static_cast<size_t>(w);
                for (int dx = -1; dx <= 1; ++dx) {
                    const int nx = x + dx;
                    const size_t nidx = r1 + static_cast<size_t>(nx);
                    if (!valid[nidx]) continue;
                    const double gx = 0.5 * (static_cast<double>(gray[r1 + static_cast<size_t>(nx + 1)]) -
                                             static_cast<double>(gray[r1 + static_cast<size_t>(nx - 1)]));
                    const double gy = 0.5 * (static_cast<double>(gray[r2 + static_cast<size_t>(nx)]) -
                                             static_cast<double>(gray[r0 + static_cast<size_t>(nx)]));
                    jxx += gx * gx;
                    jyy += gy * gy;
                    jxy += gx * gy;
                    ++n_ok;
                }
            }
            if (n_ok < 5) continue;
            const double tr = jxx + jyy;
            if (tr < 200.0) continue;  // Skip flat regions
            const double diff = jxx - jyy;
            const double disc = std::sqrt(diff * diff + 4.0 * jxy * jxy);
            const double ratio = disc / (tr + 1e-3);
            sum_c += ratio * ratio;
            ++cnt;
        }
    }
    return (cnt >= 16) ? static_cast<float>(sum_c / static_cast<double>(cnt)) : 0.0f;
}

}  // namespace

// =============================================================================
// #4B â€” Discrete Screened Poisson Blending via Red-Black SOR
// =============================================================================

bool poissonBlendRegionSOR(
    uint8_t* dst_rgb,
    const uint8_t* src_rgb,
    const uint8_t* mask,
    int width,
    int height,
    int roi_x1,
    int roi_y1,
    int roi_x2,
    int roi_y2,
    float omega,
    int max_iters,
    float tol) {
    if (!dst_rgb || !src_rgb || !mask || width <= 2 || height <= 2) {
        return false;
    }

    roi_x1 = clampi(roi_x1, 0, width);
    roi_y1 = clampi(roi_y1, 0, height);
    roi_x2 = clampi(roi_x2, roi_x1, width);
    roi_y2 = clampi(roi_y2, roi_y1, height);

    // Find tight bounding box of active mask pixels inside ROI.
    int mx1 = roi_x2, my1 = roi_y2, mx2 = roi_x1, my2 = roi_y1;
    int active_cnt = 0;
    for (int y = roi_y1; y < roi_y2; ++y) {
        const uint8_t* mrow = mask + static_cast<size_t>(y) * static_cast<size_t>(width);
        for (int x = roi_x1; x < roi_x2; ++x) {
            if (mrow[x] > 0) {
                if (x < mx1) mx1 = x;
                if (x + 1 > mx2) mx2 = x + 1;
                if (y < my1) my1 = y;
                if (y + 1 > my2) my2 = y + 1;
                ++active_cnt;
            }
        }
    }
    if (active_cnt == 0) return false;

    const int tight_w = mx2 - mx1;
    const int tight_h = my2 - my1;
    if (tight_w > 512 || tight_h > 512) {
        return false;  // Guard: only run Poisson SOR on patches <= 512x512
    }

    // Expand by 1px for Dirichlet boundary f|_{dOmega} = dst_rgb|_{dOmega}.
    const int bx0 = std::max(0, mx1 - 1);
    const int by0 = std::max(0, my1 - 1);
    const int bx1 = std::min(width, mx2 + 1);
    const int by1 = std::min(height, my2 + 1);
    const int bw = bx1 - bx0;
    const int bh = by1 - by0;
    if (bw < 3 || bh < 3) return false;

    const size_t btotal = static_cast<size_t>(bw) * static_cast<size_t>(bh);
    std::vector<uint8_t> local_mask(btotal, 0);
    for (int ly = 0; ly < bh; ++ly) {
        const int gy = by0 + ly;
        const uint8_t* mrow = mask + static_cast<size_t>(gy) * static_cast<size_t>(width);
        uint8_t* lrow = local_mask.data() + static_cast<size_t>(ly) * static_cast<size_t>(bw);
        for (int lx = 0; lx < bw; ++lx) {
            const int gx = bx0 + lx;
            // Pixels touching outer image border stay Dirichlet-fixed to prevent out-of-bounds stencil
            if (ly > 0 && ly + 1 < bh && lx > 0 && lx + 1 < bw && mrow[gx] > 0) {
                lrow[lx] = 1;
            }
        }
    }

    std::vector<float> f(btotal, 0.0f);
    std::vector<float> div_v(btotal, 0.0f);
    const float safe_omega = std::clamp(omega, 1.0f, 1.92f);
    const float abs_tol = std::max(1e-4f, tol) * 255.0f;

    for (int ch = 0; ch < 3; ++ch) {
        // Initialize f and precompute guidance divergence div(v) = 4*g - sum(g_nb) from src_rgb
        for (int ly = 0; ly < bh; ++ly) {
            const int gy = by0 + ly;
            const size_t prow = static_cast<size_t>(gy) * static_cast<size_t>(width);
            const size_t lrow = static_cast<size_t>(ly) * static_cast<size_t>(bw);
            for (int lx = 0; lx < bw; ++lx) {
                const int gx = bx0 + lx;
                const size_t pidx = (prow + static_cast<size_t>(gx)) * 3ULL + static_cast<size_t>(ch);
                const size_t lidx = lrow + static_cast<size_t>(lx);
                f[lidx] = local_mask[lidx]
                    ? static_cast<float>(src_rgb[pidx])
                    : static_cast<float>(dst_rgb[pidx]);
            }
        }

        for (int ly = 1; ly + 1 < bh; ++ly) {
            const int gy = by0 + ly;
            const size_t pr_u = static_cast<size_t>(gy - 1) * static_cast<size_t>(width);
            const size_t pr_c = static_cast<size_t>(gy) * static_cast<size_t>(width);
            const size_t pr_d = static_cast<size_t>(gy + 1) * static_cast<size_t>(width);
            const size_t lrow = static_cast<size_t>(ly) * static_cast<size_t>(bw);
            for (int lx = 1; lx + 1 < bw; ++lx) {
                const size_t lidx = lrow + static_cast<size_t>(lx);
                if (!local_mask[lidx]) continue;
                const int gx = bx0 + lx;
                const float gc = static_cast<float>(src_rgb[(pr_c + static_cast<size_t>(gx)) * 3ULL + static_cast<size_t>(ch)]);
                const float gl = static_cast<float>(src_rgb[(pr_c + static_cast<size_t>(gx - 1)) * 3ULL + static_cast<size_t>(ch)]);
                const float gr = static_cast<float>(src_rgb[(pr_c + static_cast<size_t>(gx + 1)) * 3ULL + static_cast<size_t>(ch)]);
                const float gu = static_cast<float>(src_rgb[(pr_u + static_cast<size_t>(gx)) * 3ULL + static_cast<size_t>(ch)]);
                const float gd = static_cast<float>(src_rgb[(pr_d + static_cast<size_t>(gx)) * 3ULL + static_cast<size_t>(ch)]);
                div_v[lidx] = 4.0f * gc - gl - gr - gu - gd;
            }
        }

        // Red-Black SOR iterations
        for (int iter = 0; iter < max_iters; ++iter) {
            float max_delta = 0.0f;
            for (int color = 0; color < 2; ++color) {
                for (int ly = 1; ly + 1 < bh; ++ly) {
                    const size_t lrow = static_cast<size_t>(ly) * static_cast<size_t>(bw);
                    const int start_x = 1 + ((ly + color) & 1);
                    for (int lx = start_x; lx + 1 < bw; lx += 2) {
                        const size_t lidx = lrow + static_cast<size_t>(lx);
                        if (!local_mask[lidx]) continue;
                        const float gs = 0.25f * (
                            f[lidx - 1] + f[lidx + 1] +
                            f[lidx - static_cast<size_t>(bw)] + f[lidx + static_cast<size_t>(bw)] +
                            div_v[lidx]);
                        const float delta = safe_omega * (gs - f[lidx]);
                        f[lidx] += delta;
                        const float ad = std::abs(delta);
                        if (ad > max_delta) max_delta = ad;
                    }
                }
            }
            if (max_delta < abs_tol) {
                break;
            }
        }

        // Write blended channel back to dst_rgb strictly inside active mask
        for (int ly = 1; ly + 1 < bh; ++ly) {
            const int gy = by0 + ly;
            const size_t prow = static_cast<size_t>(gy) * static_cast<size_t>(width);
            const size_t lrow = static_cast<size_t>(ly) * static_cast<size_t>(bw);
            for (int lx = 1; lx + 1 < bw; ++lx) {
                const size_t lidx = lrow + static_cast<size_t>(lx);
                if (!local_mask[lidx]) continue;
                const int gx = bx0 + lx;
                const size_t pidx = (prow + static_cast<size_t>(gx)) * 3ULL + static_cast<size_t>(ch);
                dst_rgb[pidx] = static_cast<uint8_t>(clampi(static_cast<int>(std::lround(f[lidx])), 0, 255));
            }
        }
    }

    return true;
}

// =============================================================================
// #21 â€” Hasler-Susstrunk Colorfulness + Fast Luminance SSIM
// =============================================================================

float computeHaslerSusstrunkColorfulness(
    const uint8_t* rgb,
    int width,
    int height,
    int stride) noexcept {
    if (!rgb || width <= 0 || height <= 0) return 0.0f;
    const int step = std::max(1, stride);

    double sum_rg = 0.0, sum_rg2 = 0.0;
    double sum_yb = 0.0, sum_yb2 = 0.0;
    size_t cnt = 0;

    for (int y = 0; y < height; y += step) {
        const size_t row = static_cast<size_t>(y) * static_cast<size_t>(width) * 3ULL;
        for (int x = 0; x < width; x += step) {
            const uint8_t* px = rgb + row + static_cast<size_t>(x) * 3ULL;
            const double r = static_cast<double>(px[0]);
            const double g = static_cast<double>(px[1]);
            const double b = static_cast<double>(px[2]);
            const double rg = r - g;
            const double yb = 0.5 * (r + g) - b;
            sum_rg += rg;
            sum_rg2 += rg * rg;
            sum_yb += yb;
            sum_yb2 += yb * yb;
            ++cnt;
        }
    }
    if (cnt == 0) return 0.0f;

    const double inv = 1.0 / static_cast<double>(cnt);
    const double mu_rg = sum_rg * inv;
    const double mu_yb = sum_yb * inv;
    const double var_rg = std::max(0.0, sum_rg2 * inv - mu_rg * mu_rg);
    const double var_yb = std::max(0.0, sum_yb2 * inv - mu_yb * mu_yb);

    const double sigma_rgyb = std::sqrt(var_rg + var_yb);
    const double mu_rgyb = std::sqrt(mu_rg * mu_rg + mu_yb * mu_yb);
    return static_cast<float>(sigma_rgyb + 0.3 * mu_rgyb);
}

void rgbToGray8(
    const uint8_t* rgb,
    int width,
    int height,
    std::vector<uint8_t>& out_gray) {
    if (!rgb || width <= 0 || height <= 0) {
        out_gray.clear();
        return;
    }
    const size_t n = static_cast<size_t>(width) * static_cast<size_t>(height);
    out_gray.resize(n);
    for (size_t i = 0; i < n; ++i) {
        const uint8_t* px = rgb + i * 3ULL;
        out_gray[i] = rgbToLuma(px[0], px[1], px[2]);
    }
}

float computeFastLuminanceSSIM(
    const uint8_t* ref_gray,
    const uint8_t* test_gray,
    int width,
    int height) noexcept {
    if (!ref_gray || !test_gray || width < 8 || height < 8) return 1.0f;

    // Sample 8x8 blocks across the image (stepped so <= ~512 blocks are evaluated -> < 0.5 ms).
    const int ds = std::max(1, std::max(width, height) / 256);
    const int blk_stride = 8 * ds;
    constexpr double kC1 = (0.01 * 255.0) * (0.01 * 255.0);
    constexpr double kC2 = (0.03 * 255.0) * (0.03 * 255.0);

    double sum_ssim = 0.0;
    int blocks = 0;

    for (int y = 0; y + 8 <= height; y += blk_stride) {
        for (int x = 0; x + 8 <= width; x += blk_stride) {
            double sx = 0.0, sy = 0.0, sx2 = 0.0, sy2 = 0.0, sxy = 0.0;
            for (int dy = 0; dy < 8; ++dy) {
                const size_t row = static_cast<size_t>(y + dy) * static_cast<size_t>(width) + static_cast<size_t>(x);
                for (int dx = 0; dx < 8; ++dx) {
                    const double vx = static_cast<double>(ref_gray[row + static_cast<size_t>(dx)]);
                    const double vy = static_cast<double>(test_gray[row + static_cast<size_t>(dx)]);
                    sx += vx;
                    sy += vy;
                    sx2 += vx * vx;
                    sy2 += vy * vy;
                    sxy += vx * vy;
                }
            }
            constexpr double inv64 = 1.0 / 64.0;
            const double mx = sx * inv64;
            const double my = sy * inv64;
            const double vx = std::max(0.0, sx2 * inv64 - mx * mx);
            const double vy = std::max(0.0, sy2 * inv64 - my * my);
            const double vxy = sxy * inv64 - mx * my;

            const double num = (2.0 * mx * my + kC1) * (2.0 * vxy + kC2);
            const double den = (mx * mx + my * my + kC1) * (vx + vy + kC2);
            sum_ssim += (den > 1e-12) ? (num / den) : 1.0;
            ++blocks;
        }
    }

    return (blocks > 0) ? static_cast<float>(std::clamp(sum_ssim / static_cast<double>(blocks), 0.0, 1.0)) : 1.0f;
}

}  // namespace mangaflow::pipeline::math_inpaint
