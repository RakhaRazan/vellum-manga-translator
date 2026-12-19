#include "upscaler.hpp"
#include "ort_provider.hpp"
#include "../utils.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace mangaflow::pipeline {

namespace fs = std::filesystem;

namespace {

constexpr double kPi = 3.14159265358979323846;

// Precomputed sRGB <-> Linear-Light LUTs
struct LinearLut {
    std::array<float, 256> srgb_to_lin{};
    std::array<uint8_t, 4096> lin_to_srgb{};

    LinearLut() {
        for (int i = 0; i < 256; ++i) {
            const float x = static_cast<float>(i) / 255.0f;
            srgb_to_lin[static_cast<size_t>(i)] = std::pow(x, 2.2f);
        }
        constexpr float inv_gamma = 1.0f / 2.2f;
        for (int i = 0; i < 4096; ++i) {
            const float lin = static_cast<float>(i) / 4095.0f;
            const int v = static_cast<int>(std::lround(std::pow(lin, inv_gamma) * 255.0f));
            lin_to_srgb[static_cast<size_t>(i)] = static_cast<uint8_t>(std::clamp(v, 0, 255));
        }
    }

    inline uint8_t to_srgb(float lin) const noexcept {
        const float clamped = std::clamp(lin, 0.0f, 1.0f);
        const int idx = static_cast<int>(clamped * 4095.0f + 0.5f);
        return lin_to_srgb[static_cast<size_t>(std::clamp(idx, 0, 4095))];
    }
};

const LinearLut& linear_lut() {
    static const LinearLut kLut;
    return kLut;
}

inline double lanczos3_weight(double x) noexcept {
    x = std::abs(x);
    if (x < 1e-8) return 1.0;
    if (x >= 3.0) return 0.0;
    const double px = kPi * x;
    const double px3 = px / 3.0;
    return (std::sin(px) / px) * (std::sin(px3) / px3);
}

inline uint16_t float32_to_float16_bits(float f) noexcept {
    uint32_t x = 0;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000U;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFU) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFU;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x00800000U) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000U) >> 13));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00U);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x00001000U) >> 13));
}

inline float float16_bits_to_float32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16;
    const uint32_t exp = (h >> 10) & 0x1FU;
    const uint32_t mant = h & 0x03FFU;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            float v = static_cast<float>(mant) / 1024.0f;
            v = std::ldexp(v, -14);
            return (sign != 0) ? -v : v;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000U | (mant << 13);
    } else {
        out = sign | ((exp + 112U) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

inline int reflect_coord(int c, int limit) noexcept {
    if (limit <= 1) return 0;
    while (c < 0 || c >= limit) {
        if (c < 0) c = -c;
        if (c >= limit) c = 2 * limit - 2 - c;
    }
    return c;
}

int infer_scale_from_filename(const fs::path& p) {
    const std::string lower = util::to_lower_ascii(util::path_to_utf8(p.filename()));
    if (lower.find("2x") != std::string::npos || lower.find("x2") != std::string::npos) {
        return 2;
    }
    if (lower.find("4x") != std::string::npos || lower.find("x4") != std::string::npos) {
        return 4;
    }
    if (lower.find("3x") != std::string::npos || lower.find("x3") != std::string::npos) {
        return 3;
    }
    return 4;
}

std::string clean_upscale_model_name(const fs::path& p) {
    std::string s = util::trim_ascii(util::path_to_utf8(p.filename()));
    const std::string lower = util::to_lower_ascii(s);
    if (lower.size() > 5 && lower.substr(lower.size() - 5) == ".onnx") {
        s.resize(s.size() - 5);
    }
    std::string out;
    out.reserve(s.size());
    bool prev_space = true;
    for (char c : s) {
        if (c == '_' || c == '-' || c == ' ' || c == '\t') {
            if (!prev_space) {
                out.push_back(' ');
                prev_space = true;
            }
        } else {
            out.push_back(c);
            prev_space = false;
        }
    }
    if (!out.empty() && out.back() == ' ') out.pop_back();
    return out;
}

Ort::Env& upscale_ort_env() {
    return ModelManager::shared_ort_env();
}

const std::array<Ort::Float16_t, 256>& u8_to_fp16_lut() {
    static const std::array<Ort::Float16_t, 256> lut = []() {
        std::array<Ort::Float16_t, 256> t{};
        for (int i = 0; i < 256; ++i) {
            t[static_cast<size_t>(i)] =
                Ort::Float16_t::FromBits(float32_to_float16_bits(static_cast<float>(i) * (1.0f / 255.0f)));
        }
        return t;
    }();
    return lut;
}

OrtSessionHandle create_tight_upscale_session(const fs::path& model_path, bool force_cpu) {
    if (!force_cpu) {
        try {
            Ort::SessionOptions opts;
            configure_session_options(opts, /*is_gpu_session=*/true);
            enable_shared_env_allocators(opts);
            try { opts.AddConfigEntry("session.set_denormal_as_zero", "1"); } catch (...) {}
            if (append_gpu_execution_provider(opts, "CUDAExecutionProvider", 0)) {
                OrtSessionHandle handle;
                handle.session = std::make_unique<Ort::Session>(upscale_ort_env(), model_path.c_str(), opts);
                handle.active_provider = "CUDAExecutionProvider";
                return handle;
            }
        } catch (...) {
            // Fall through to ModelManager (DirectML / CPU)
        }
    }

    if (force_cpu) {
        Ort::SessionOptions opts;
        configure_session_options(opts, /*is_gpu_session=*/false);
        enable_shared_env_allocators(opts);
        try { opts.AddConfigEntry("session.set_denormal_as_zero", "1"); } catch (...) {}

        OrtSessionHandle handle;
        handle.session = std::make_unique<Ort::Session>(upscale_ort_env(), model_path.c_str(), opts);
        handle.active_provider = "CPUExecutionProvider";
        return handle;
    }

    return ModelManager::create_ort_session(model_path, force_cpu);
}

}  // namespace

ImageUpscaler::ImageUpscaler(ModelManager& model_manager)
    : model_manager_(model_manager) {}

ImageUpscaler::~ImageUpscaler() {
    unload_all();
}

PageColorClassification ImageUpscaler::classify_page_color(const uint8_t* rgb, int width, int height) {
    PageColorClassification res;
    if (!rgb || width <= 0 || height <= 0) {
        return res;
    }

    const int mx = std::max(0, (width * 3) / 100);
    const int my = std::max(0, (height * 3) / 100);
    const int x0 = std::min(mx, width - 1);
    const int x1 = std::max(x0 + 1, width - mx);
    const int y0 = std::min(my, height - 1);
    const int y1 = std::max(y0 + 1, height - my);

    constexpr int kStride = 4;
    std::vector<float> bright_rg;
    std::vector<float> bright_yb;
    const size_t est = static_cast<size_t>(((x1 - x0 + kStride - 1) / kStride) *
                                           ((y1 - y0 + kStride - 1) / kStride));
    bright_rg.reserve(est / 2 + 16);
    bright_yb.reserve(est / 2 + 16);

    // Pass 1: estimate paper base tint (rg0, yb0) from bright pixels (luma >= 180)
    for (int y = y0; y < y1; y += kStride) {
        const uint8_t* row = rgb + static_cast<size_t>(y) * static_cast<size_t>(width) * 3ULL;
        for (int x = x0; x < x1; x += kStride) {
            const float r = static_cast<float>(row[x * 3 + 0]);
            const float g = static_cast<float>(row[x * 3 + 1]);
            const float b = static_cast<float>(row[x * 3 + 2]);
            const float luma = 0.299f * r + 0.587f * g + 0.114f * b;
            if (luma >= 180.0f) {
                bright_rg.push_back(r - g);
                bright_yb.push_back(0.5f * (r + g) - b);
            }
        }
    }

    float rg0 = 0.0f;
    float yb0 = 0.0f;
    if (!bright_rg.empty()) {
        const size_t mid = bright_rg.size() / 2;
        std::nth_element(bright_rg.begin(), bright_rg.begin() + static_cast<std::ptrdiff_t>(mid), bright_rg.end());
        std::nth_element(bright_yb.begin(), bright_yb.begin() + static_cast<std::ptrdiff_t>(mid), bright_yb.end());
        rg0 = bright_rg[mid];
        yb0 = bright_yb[mid];
    }

    // Pass 2: count pixels with paper-normalized chroma C > 22.0f && HSV saturation S > 0.15f
    size_t total_sampled = 0;
    size_t chromatic_count = 0;
    for (int y = y0; y < y1; y += kStride) {
        const uint8_t* row = rgb + static_cast<size_t>(y) * static_cast<size_t>(width) * 3ULL;
        for (int x = x0; x < x1; x += kStride) {
            const float r = static_cast<float>(row[x * 3 + 0]);
            const float g = static_cast<float>(row[x * 3 + 1]);
            const float b = static_cast<float>(row[x * 3 + 2]);
            const float rg = r - g;
            const float yb = 0.5f * (r + g) - b;
            const float drg = rg - rg0;
            const float dyb = yb - yb0;
            const float chroma_sq = drg * drg + dyb * dyb;

            const float cmax = std::max(r, std::max(g, b));
            const float cmin = std::min(r, std::min(g, b));

            ++total_sampled;
            if (chroma_sq > 484.0f && cmax > 1e-4f && (cmax - cmin) > 0.15f * cmax) {
                ++chromatic_count;
            }
        }
    }

    res.paper_rg0 = rg0;
    res.paper_yb0 = yb0;
    res.chromatic_ratio = (total_sampled > 0)
        ? (static_cast<float>(chromatic_count) / static_cast<float>(total_sampled))
        : 0.0f;
    res.is_bw = (res.chromatic_ratio < 0.015f);
    return res;
}

UpscaleTargetGeometry ImageUpscaler::compute_upscale_target(
    int src_width,
    int src_height,
    const std::string& preset,
    bool smart_skip) {
    UpscaleTargetGeometry out;
    if (src_width <= 0 || src_height <= 0) {
        return out;
    }

    const std::string p = util::to_lower_ascii(util::trim_ascii(preset));
    int preset_w = 1800;
    int preset_h = 2700;
    int webtoon_w = 1600;
    if (p == "compact" || p == "low") {
        preset_w = 1200;
        preset_h = 1800;
        webtoon_w = 1200;
    } else if (p == "collector" || p == "high") {
        preset_w = 2560;
        preset_h = 3840;
        webtoon_w = 2000;
    } else if (p == "archival" || p == "max") {
        preset_w = 2800;
        preset_h = 4200;
        webtoon_w = 2000;
    }

    constexpr double kMaxTotalPixels = 36000000.0;
    int dst_w = src_width;
    int dst_h = src_height;

    if (static_cast<double>(src_height) > static_cast<double>(src_width) * 2.5) {
        // Tall Webtoon strip: cap width only, respecting 36 MP total ceiling
        out.is_webtoon = true;
        const double scale = static_cast<double>(webtoon_w) / static_cast<double>(src_width);
        dst_w = webtoon_w;
        dst_h = std::max(1, static_cast<int>(std::lround(static_cast<double>(src_height) * scale)));
        const double total_px = static_cast<double>(dst_w) * static_cast<double>(dst_h);
        if (total_px > kMaxTotalPixels) {
            const double down = std::sqrt(kMaxTotalPixels / total_px);
            dst_w = std::max(1, static_cast<int>(std::floor(static_cast<double>(dst_w) * down)));
            dst_h = std::max(1, static_cast<int>(std::floor(static_cast<double>(dst_h) * down)));
        }
    } else if (src_width > src_height) {
        // Double-page spread: anchor by target height
        out.is_spread = true;
        const double scale = static_cast<double>(preset_h) / static_cast<double>(src_height);
        dst_h = preset_h;
        dst_w = std::max(1, static_cast<int>(std::lround(static_cast<double>(src_width) * scale)));
    } else {
        // Standard portrait: anchor by target width
        const double scale = static_cast<double>(preset_w) / static_cast<double>(src_width);
        dst_w = preset_w;
        dst_h = std::max(1, static_cast<int>(std::lround(static_cast<double>(src_height) * scale)));
    }

    if (smart_skip &&
        static_cast<double>(src_width) >= static_cast<double>(dst_w) * 0.95 &&
        static_cast<double>(src_height) >= static_cast<double>(dst_h) * 0.95) {
        out.target_width = src_width;
        out.target_height = src_height;
        out.skipped = true;
        return out;
    }

    out.target_width = dst_w;
    out.target_height = dst_h;
    out.skipped = false;
    return out;
}

std::vector<uint8_t> ImageUpscaler::resize_linear_lanczos3(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h) {
    if (!src_rgb || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        return {};
    }
    if (src_w == dst_w && src_h == dst_h) {
        return std::vector<uint8_t>(
            src_rgb, src_rgb + static_cast<size_t>(src_w) * static_cast<size_t>(src_h) * 3ULL);
    }

    const auto& lut = linear_lut();

    struct KernelRow {
        int start = 0;
        int count = 0;
        std::vector<float> weights;
    };

    auto build_kernels = [](int src_len, int dst_len) -> std::vector<KernelRow> {
        std::vector<KernelRow> rows(static_cast<size_t>(dst_len));
        const double ratio = static_cast<double>(src_len) / static_cast<double>(dst_len);
        const double filter_scale = (ratio > 1.0) ? ratio : 1.0;
        const double support = 3.0 * filter_scale;

        for (int i = 0; i < dst_len; ++i) {
            const double center = (static_cast<double>(i) + 0.5) * ratio - 0.5;
            const int left = std::max(0, static_cast<int>(std::floor(center - support)));
            const int right = std::min(src_len - 1, static_cast<int>(std::ceil(center + support)));
            const int count = std::max(1, right - left + 1);
            KernelRow kr;
            kr.start = left;
            kr.count = count;
            kr.weights.resize(static_cast<size_t>(count));
            double sum = 0.0;
            for (int k = 0; k < count; ++k) {
                const double w = lanczos3_weight((static_cast<double>(left + k) - center) / filter_scale);
                kr.weights[static_cast<size_t>(k)] = static_cast<float>(w);
                sum += w;
            }
            if (std::abs(sum) > 1e-8) {
                const float inv_sum = static_cast<float>(1.0 / sum);
                for (float& w : kr.weights) w *= inv_sum;
            } else {
                kr.weights[0] = 1.0f;
            }
            rows[static_cast<size_t>(i)] = std::move(kr);
        }
        return rows;
    };

    const auto x_kernels = build_kernels(src_w, dst_w);
    const auto y_kernels = build_kernels(src_h, dst_h);

    // Horizontal pass into reusable linear float buffer (src_h x dst_w x 3)
    const size_t horiz_elems = static_cast<size_t>(src_h) * static_cast<size_t>(dst_w) * 3ULL;
    thread_local std::vector<float> horiz;
    horiz.resize(horiz_elems);
    for (int y = 0; y < src_h; ++y) {
        const uint8_t* src_row = src_rgb + static_cast<size_t>(y) * static_cast<size_t>(src_w) * 3ULL;
        float* dst_row = horiz.data() + static_cast<size_t>(y) * static_cast<size_t>(dst_w) * 3ULL;
        for (int x = 0; x < dst_w; ++x) {
            const auto& kr = x_kernels[static_cast<size_t>(x)];
            float r = 0.0f, g = 0.0f, b = 0.0f;
            for (int k = 0; k < kr.count; ++k) {
                const float w = kr.weights[static_cast<size_t>(k)];
                const int sx = kr.start + k;
                r += w * lut.srgb_to_lin[src_row[sx * 3 + 0]];
                g += w * lut.srgb_to_lin[src_row[sx * 3 + 1]];
                b += w * lut.srgb_to_lin[src_row[sx * 3 + 2]];
            }
            dst_row[x * 3 + 0] = r;
            dst_row[x * 3 + 1] = g;
            dst_row[x * 3 + 2] = b;
        }
    }

    // Vertical pass into final sRGB uint8 buffer (dst_h x dst_w x 3) — row-major sequential access
    std::vector<uint8_t> out(static_cast<size_t>(dst_h) * static_cast<size_t>(dst_w) * 3ULL);
    std::vector<float> row_acc(static_cast<size_t>(dst_w) * 3ULL);
    const size_t row_floats = static_cast<size_t>(dst_w) * 3ULL;
    for (int y = 0; y < dst_h; ++y) {
        const auto& kr = y_kernels[static_cast<size_t>(y)];
        std::fill(row_acc.begin(), row_acc.end(), 0.0f);
        for (int k = 0; k < kr.count; ++k) {
            const float w = kr.weights[static_cast<size_t>(k)];
            const float* hrow = horiz.data() + static_cast<size_t>(kr.start + k) * row_floats;
            for (size_t i = 0; i < row_floats; ++i) {
                row_acc[i] += w * hrow[i];
            }
        }
        uint8_t* out_row = out.data() + static_cast<size_t>(y) * row_floats;
        for (size_t i = 0; i < row_floats; ++i) {
            out_row[i] = lut.to_srgb(row_acc[i]);
        }
    }
    if (horiz.capacity() > 16ULL * 1024ULL * 1024ULL) {
        std::vector<float>().swap(horiz);
    }
    return out;
}

std::vector<uint8_t> ImageUpscaler::resize_fast_area_parallel(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    int dst_w,
    int dst_h) {
    if (!src_rgb || src_w <= 0 || src_h <= 0 || dst_w <= 0 || dst_h <= 0) {
        return {};
    }
    if (src_w == dst_w && src_h == dst_h) {
        return std::vector<uint8_t>(
            src_rgb, src_rgb + static_cast<size_t>(src_w) * static_cast<size_t>(src_h) * 3ULL);
    }

    std::vector<uint8_t> out(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 3ULL);
    const int hw_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    const int num_threads = std::min(4, std::min(hw_threads, dst_h));

    const bool is_downscale = (src_w >= dst_w && src_h >= dst_h);

    if (is_downscale) {
        // Precompute integer box spans [x0, x1) for each destination column
        std::vector<int> x_starts(static_cast<size_t>(dst_w));
        std::vector<int> x_ends(static_cast<size_t>(dst_w));
        for (int dx = 0; dx < dst_w; ++dx) {
            const int x0 = static_cast<int>((static_cast<int64_t>(dx) * src_w) / dst_w);
            const int x1 = std::max(x0 + 1, std::min(src_w, static_cast<int>(((static_cast<int64_t>(dx + 1) * src_w) + dst_w - 1) / dst_w)));
            x_starts[static_cast<size_t>(dx)] = x0;
            x_ends[static_cast<size_t>(dx)] = x1;
        }

        auto worker = [&](int y_begin, int y_end) {
            for (int dy = y_begin; dy < y_end; ++dy) {
                const int y0 = static_cast<int>((static_cast<int64_t>(dy) * src_h) / dst_h);
                const int y1 = std::max(y0 + 1, std::min(src_h, static_cast<int>(((static_cast<int64_t>(dy + 1) * src_h) + dst_h - 1) / dst_h)));
                uint8_t* dst_row = out.data() + static_cast<size_t>(dy) * static_cast<size_t>(dst_w) * 3ULL;

                for (int dx = 0; dx < dst_w; ++dx) {
                    const int x0 = x_starts[static_cast<size_t>(dx)];
                    const int x1 = x_ends[static_cast<size_t>(dx)];
                    uint32_t sum_r = 0, sum_g = 0, sum_b = 0;
                    const uint32_t count = static_cast<uint32_t>((y1 - y0) * (x1 - x0));
                    for (int sy = y0; sy < y1; ++sy) {
                        const uint8_t* srow = src_rgb + static_cast<size_t>(sy) * static_cast<size_t>(src_w) * 3ULL;
                        for (int sx = x0; sx < x1; ++sx) {
                            const size_t off = static_cast<size_t>(sx) * 3ULL;
                            sum_r += srow[off + 0];
                            sum_g += srow[off + 1];
                            sum_b += srow[off + 2];
                        }
                    }
                    const uint32_t half = count >> 1;
                    dst_row[dx * 3 + 0] = static_cast<uint8_t>((sum_r + half) / count);
                    dst_row[dx * 3 + 1] = static_cast<uint8_t>((sum_g + half) / count);
                    dst_row[dx * 3 + 2] = static_cast<uint8_t>((sum_b + half) / count);
                }
            }
        };

        if (num_threads <= 1) {
            worker(0, dst_h);
        } else {
            std::vector<std::thread> threads;
            threads.reserve(static_cast<size_t>(num_threads));
            const int chunk = (dst_h + num_threads - 1) / num_threads;
            for (int t = 0; t < num_threads; ++t) {
                const int yb = t * chunk;
                const int ye = std::min(dst_h, yb + chunk);
                if (yb < ye) {
                    threads.emplace_back(worker, yb, ye);
                }
            }
            for (auto& th : threads) th.join();
        }
        return out;
    }

    // Fast parallel fixed-point bilinear interpolation for upscaling / mixed aspect
    std::vector<int> x0_lut(static_cast<size_t>(dst_w));
    std::vector<int> x1_lut(static_cast<size_t>(dst_w));
    std::vector<uint32_t> wx_lut(static_cast<size_t>(dst_w));
    for (int dx = 0; dx < dst_w; ++dx) {
        const double fx = ((static_cast<double>(dx) + 0.5) * static_cast<double>(src_w) / static_cast<double>(dst_w)) - 0.5;
        const double clamped = std::clamp(fx, 0.0, static_cast<double>(src_w - 1));
        const int x0 = static_cast<int>(std::floor(clamped));
        const int x1 = std::min(src_w - 1, x0 + 1);
        x0_lut[static_cast<size_t>(dx)] = x0;
        x1_lut[static_cast<size_t>(dx)] = x1;
        wx_lut[static_cast<size_t>(dx)] = static_cast<uint32_t>(std::lround((clamped - x0) * 256.0));
    }

    auto worker = [&](int y_begin, int y_end) {
        for (int dy = y_begin; dy < y_end; ++dy) {
            const double fy = ((static_cast<double>(dy) + 0.5) * static_cast<double>(src_h) / static_cast<double>(dst_h)) - 0.5;
            const double clamped = std::clamp(fy, 0.0, static_cast<double>(src_h - 1));
            const int y0 = static_cast<int>(std::floor(clamped));
            const int y1 = std::min(src_h - 1, y0 + 1);
            const uint32_t wy = static_cast<uint32_t>(std::lround((clamped - y0) * 256.0));
            const uint32_t iwy = 256U - wy;

            const uint8_t* r0 = src_rgb + static_cast<size_t>(y0) * static_cast<size_t>(src_w) * 3ULL;
            const uint8_t* r1 = src_rgb + static_cast<size_t>(y1) * static_cast<size_t>(src_w) * 3ULL;
            uint8_t* dst_row = out.data() + static_cast<size_t>(dy) * static_cast<size_t>(dst_w) * 3ULL;

            for (int dx = 0; dx < dst_w; ++dx) {
                const int x0 = x0_lut[static_cast<size_t>(dx)] * 3;
                const int x1 = x1_lut[static_cast<size_t>(dx)] * 3;
                const uint32_t wx = wx_lut[static_cast<size_t>(dx)];
                const uint32_t iwx = 256U - wx;
                for (int c = 0; c < 3; ++c) {
                    const uint32_t top = iwx * r0[x0 + c] + wx * r0[x1 + c];
                    const uint32_t bot = iwx * r1[x0 + c] + wx * r1[x1 + c];
                    dst_row[dx * 3 + c] = static_cast<uint8_t>((iwy * top + wy * bot + 32768U) >> 16);
                }
            }
        }
    };

    if (num_threads <= 1) {
        worker(0, dst_h);
    } else {
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(num_threads));
        const int chunk = (dst_h + num_threads - 1) / num_threads;
        for (int t = 0; t < num_threads; ++t) {
            const int yb = t * chunk;
            const int ye = std::min(dst_h, yb + chunk);
            if (yb < ye) {
                threads.emplace_back(worker, yb, ye);
            }
        }
        for (auto& th : threads) th.join();
    }
    return out;
}

void ImageUpscaler::apply_unsharp_mask_rgb(
    std::vector<uint8_t>& rgb,
    int width,
    int height,
    float amount,
    float threshold) {
    if (rgb.size() < static_cast<size_t>(width) * static_cast<size_t>(height) * 3ULL ||
        width < 3 || height < 3 || amount <= 0.0f) {
        return;
    }

    // Separable 3-tap Gaussian blur [0.25, 0.5, 0.25] (radius ~ 1.0)
    std::vector<float> tmp(rgb.size(), 0.0f);
    for (int y = 0; y < height; ++y) {
        const uint8_t* row = rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(width) * 3ULL;
        float* dst = tmp.data() + static_cast<size_t>(y) * static_cast<size_t>(width) * 3ULL;
        for (int x = 0; x < width; ++x) {
            const int xm = std::max(0, x - 1);
            const int xp = std::min(width - 1, x + 1);
            for (int c = 0; c < 3; ++c) {
                dst[x * 3 + c] = 0.25f * row[xm * 3 + c] + 0.5f * row[x * 3 + c] + 0.25f * row[xp * 3 + c];
            }
        }
    }

    for (int y = 0; y < height; ++y) {
        const int ym = std::max(0, y - 1);
        const int yp = std::min(height - 1, y + 1);
        const float* rm = tmp.data() + static_cast<size_t>(ym) * static_cast<size_t>(width) * 3ULL;
        const float* r0 = tmp.data() + static_cast<size_t>(y) * static_cast<size_t>(width) * 3ULL;
        const float* rp = tmp.data() + static_cast<size_t>(yp) * static_cast<size_t>(width) * 3ULL;
        uint8_t* out_row = rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(width) * 3ULL;
        for (int x = 0; x < width * 3; ++x) {
            const float blurred = 0.25f * rm[x] + 0.5f * r0[x] + 0.25f * rp[x];
            const float orig = static_cast<float>(out_row[x]);
            const float diff = orig - blurred;
            if (std::abs(diff) >= threshold) {
                const int v = static_cast<int>(std::lround(orig + amount * diff));
                out_row[x] = static_cast<uint8_t>(std::clamp(v, 0, 255));
            }
        }
    }
}

void ImageUpscaler::apply_zero_chroma_guard(std::vector<uint8_t>& rgb, int width, int height) {
    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    if (rgb.size() < pixels * 3ULL) return;
    for (size_t i = 0; i < pixels; ++i) {
        const size_t off = i * 3ULL;
        const float y = 0.299f * static_cast<float>(rgb[off + 0]) +
                        0.587f * static_cast<float>(rgb[off + 1]) +
                        0.114f * static_cast<float>(rgb[off + 2]);
        const uint8_t g = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(y)), 0, 255));
        rgb[off + 0] = g;
        rgb[off + 1] = g;
        rgb[off + 2] = g;
    }
}

std::vector<uint8_t> ImageUpscaler::rgb_to_gray8(const uint8_t* rgb, int width, int height) {
    if (!rgb || width <= 0 || height <= 0) return {};
    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    std::vector<uint8_t> gray(pixels);
    for (size_t i = 0; i < pixels; ++i) {
        const size_t off = i * 3ULL;
        const float y = 0.299f * static_cast<float>(rgb[off + 0]) +
                        0.587f * static_cast<float>(rgb[off + 1]) +
                        0.114f * static_cast<float>(rgb[off + 2]);
        gray[i] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(y)), 0, 255));
    }
    return gray;
}

void ImageUpscaler::apply_auto_levels(std::vector<uint8_t>& rgb, int width, int height, bool is_bw) {
    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    if (width <= 0 || height <= 0 || rgb.size() < pixels * 3ULL) {
        return;
    }

    const int mx = std::max(0, (width * 3) / 100);
    const int my = std::max(0, (height * 3) / 100);
    const int x0 = std::min(mx, width - 1);
    const int x1 = std::max(x0 + 1, width - mx);
    const int y0 = std::min(my, height - 1);
    const int y1 = std::max(y0 + 1, height - my);

    if (is_bw) {
        std::array<uint64_t, 256> hist{};
        uint64_t total = 0;
        const int stride = (width * height > 250000) ? 2 : 1;
        for (int y = y0; y < y1; y += stride) {
            const uint8_t* row = rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(width) * 3ULL;
            for (int x = x0; x < x1; x += stride) {
                const uint32_t r = row[x * 3 + 0];
                const uint32_t g = row[x * 3 + 1];
                const uint32_t b = row[x * 3 + 2];
                const uint32_t luma = (77U * r + 150U * g + 29U * b + 128U) >> 8;
                ++hist[std::min<uint32_t>(255U, luma)];
                ++total;
            }
        }
        if (total < 16) return;

        const uint64_t p2_target = (total * 2ULL) / 100ULL;
        const uint64_t p95_target = (total * 95ULL) / 100ULL;
        int p2 = 0;
        int p95 = 255;
        uint64_t acc = 0;
        bool got_p2 = false;
        for (int i = 0; i < 256; ++i) {
            acc += hist[static_cast<size_t>(i)];
            if (!got_p2 && acc >= p2_target) {
                p2 = i;
                got_p2 = true;
            }
            if (acc >= p95_target) {
                p95 = i;
                break;
            }
        }
        if (p95 - p2 < 20) {
            return;
        }

        std::array<uint8_t, 256> lut{};
        const float inv_span = 255.0f / static_cast<float>(p95 - p2);
        for (int i = 0; i < 256; ++i) {
            if (i <= p2) {
                lut[static_cast<size_t>(i)] = 0;
            } else if (i >= p95) {
                lut[static_cast<size_t>(i)] = 255;
            } else {
                const int v = static_cast<int>(std::lround(static_cast<float>(i - p2) * inv_span));
                lut[static_cast<size_t>(i)] = static_cast<uint8_t>(std::clamp(v, 0, 255));
            }
        }

        for (size_t i = 0; i < pixels; ++i) {
            const size_t off = i * 3ULL;
            const uint32_t r = rgb[off + 0];
            const uint32_t g = rgb[off + 1];
            const uint32_t b = rgb[off + 2];
            const uint32_t luma = (77U * r + 150U * g + 29U * b + 128U) >> 8;
            const uint8_t v = lut[std::min<uint32_t>(255U, luma)];
            rgb[off + 0] = v;
            rgb[off + 1] = v;
            rgb[off + 2] = v;
        }
        return;
    }

    // Color page: gentle highlight white-balance normalization on near-white paper borders only (luma >= 225)
    double sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;
    uint64_t bright_count = 0;
    const int stride = (width * height > 250000) ? 2 : 1;
    for (int y = y0; y < y1; y += stride) {
        const uint8_t* row = rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(width) * 3ULL;
        for (int x = x0; x < x1; x += stride) {
            const float r = static_cast<float>(row[x * 3 + 0]);
            const float g = static_cast<float>(row[x * 3 + 1]);
            const float b = static_cast<float>(row[x * 3 + 2]);
            const float luma = 0.299f * r + 0.587f * g + 0.114f * b;
            if (luma >= 225.0f) {
                sum_r += r;
                sum_g += g;
                sum_b += b;
                ++bright_count;
            }
        }
    }
    if (bright_count < 32) return;

    const float mean_r = static_cast<float>(sum_r / static_cast<double>(bright_count));
    const float mean_g = static_cast<float>(sum_g / static_cast<double>(bright_count));
    const float mean_b = static_cast<float>(sum_b / static_cast<double>(bright_count));
    const float target = std::max(mean_r, std::max(mean_g, mean_b));
    if (target < 1.0f) return;

    const float sr = std::clamp(target / std::max(1.0f, mean_r), 0.90f, 1.18f);
    const float sg = std::clamp(target / std::max(1.0f, mean_g), 0.90f, 1.18f);
    const float sb = std::clamp(target / std::max(1.0f, mean_b), 0.90f, 1.18f);

    for (size_t i = 0; i < pixels; ++i) {
        const size_t off = i * 3ULL;
        const float r = static_cast<float>(rgb[off + 0]);
        const float g = static_cast<float>(rgb[off + 1]);
        const float b = static_cast<float>(rgb[off + 2]);
        const float luma = 0.299f * r + 0.587f * g + 0.114f * b;
        if (luma >= 225.0f) {
            const float blend = std::clamp((luma - 225.0f) / 15.0f, 0.25f, 1.0f);
            const float nr = r * (1.0f + (sr - 1.0f) * blend);
            const float ng = g * (1.0f + (sg - 1.0f) * blend);
            const float nb = b * (1.0f + (sb - 1.0f) * blend);
            rgb[off + 0] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(nr)), 0, 255));
            rgb[off + 1] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(ng)), 0, 255));
            rgb[off + 2] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(nb)), 0, 255));
        }
    }
}

void ImageUpscaler::apply_demoire_bilateral(
    std::vector<uint8_t>& rgb,
    int width,
    int height,
    float sigma_s,
    float sigma_r) {
    const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    if (width < 3 || height < 3 || rgb.size() < pixels * 3ULL) {
        return;
    }

    const int radius = std::clamp(static_cast<int>(std::ceil(2.0f * sigma_s)), 1, 4);
    // Precomputed combined bilateral weight LUT: weight_lut[|d|][|diff|] = spatial(|d|) * range(|diff|)
    struct BilateralLut {
        std::array<std::array<float, 256>, 5> w{};
        BilateralLut(int rad, float ss, float sr) {
            std::array<float, 5> sw{};
            const float inv_2s2 = 1.0f / std::max(1e-4f, 2.0f * ss * ss);
            for (int d = 0; d <= rad; ++d) {
                sw[static_cast<size_t>(d)] = std::exp(-static_cast<float>(d * d) * inv_2s2);
            }
            std::array<float, 256> rw{};
            const float inv_2r2 = 1.0f / std::max(1e-4f, 2.0f * sr * sr);
            for (int d = 0; d < 256; ++d) {
                rw[static_cast<size_t>(d)] = std::exp(-static_cast<float>(d * d) * inv_2r2);
            }
            for (int d = 0; d <= rad; ++d) {
                for (int diff = 0; diff < 256; ++diff) {
                    w[static_cast<size_t>(d)][static_cast<size_t>(diff)] =
                        sw[static_cast<size_t>(d)] * rw[static_cast<size_t>(diff)];
                }
            }
        }
    };
    static const BilateralLut kDefaultLut(3, 1.5f, 18.0f);
    std::optional<BilateralLut> custom_lut;
    const auto& weight_lut = (sigma_s == 1.5f && sigma_r == 18.0f)
        ? kDefaultLut.w
        : (custom_lut.emplace(radius, sigma_s, sigma_r).w);

    std::vector<uint8_t> horiz(rgb.size());
    const int hw_threads = std::max(1, static_cast<int>(std::thread::hardware_concurrency()));
    const int num_threads = std::min(4, std::min(hw_threads, height));

    auto run_parallel = [&](auto&& worker) {
        if (num_threads <= 1) {
            worker(0, height);
            return;
        }
        std::vector<std::thread> threads;
        threads.reserve(static_cast<size_t>(num_threads));
        const int chunk = (height + num_threads - 1) / num_threads;
        for (int t = 0; t < num_threads; ++t) {
            const int yb = t * chunk;
            const int ye = std::min(height, yb + chunk);
            if (yb < ye) threads.emplace_back(worker, yb, ye);
        }
        for (auto& th : threads) th.join();
    };

    std::vector<uint8_t> luma(static_cast<size_t>(width) * static_cast<size_t>(height));
    run_parallel([&](int yb, int ye) {
        for (int y = yb; y < ye; ++y) {
            const uint8_t* src_row = rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(width) * 3ULL;
            uint8_t* luma_row = luma.data() + static_cast<size_t>(y) * static_cast<size_t>(width);
            for (int x = 0; x < width; ++x) {
                luma_row[x] = static_cast<uint8_t>(
                    (77 * src_row[x * 3 + 0] + 150 * src_row[x * 3 + 1] + 29 * src_row[x * 3 + 2] + 128) >> 8);
            }
        }
    });

    // Pass 1: Horizontal 1D bilateral
    run_parallel([&](int yb, int ye) {
        for (int y = yb; y < ye; ++y) {
            const uint8_t* src_row = rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(width) * 3ULL;
            const uint8_t* luma_row = luma.data() + static_cast<size_t>(y) * static_cast<size_t>(width);
            uint8_t* dst_row = horiz.data() + static_cast<size_t>(y) * static_cast<size_t>(width) * 3ULL;
            for (int x = 0; x < width; ++x) {
                const int cr = src_row[x * 3 + 0];
                const int cg = src_row[x * 3 + 1];
                const int cb = src_row[x * 3 + 2];
                const int cy = luma_row[x];

                float sr = static_cast<float>(cr);
                float sg = static_cast<float>(cg);
                float sb = static_cast<float>(cb);
                float wsum = 1.0f;

                for (int d = -radius; d <= radius; ++d) {
                    if (d == 0) continue;
                    const int sx = std::clamp(x + d, 0, width - 1);
                    const int diff = std::abs(cy - static_cast<int>(luma_row[sx]));
                    const float w = weight_lut[static_cast<size_t>(std::abs(d))][static_cast<size_t>(diff)];
                    sr += w * static_cast<float>(src_row[sx * 3 + 0]);
                    sg += w * static_cast<float>(src_row[sx * 3 + 1]);
                    sb += w * static_cast<float>(src_row[sx * 3 + 2]);
                    wsum += w;
                }
                const float inv_w = 1.0f / wsum;
                dst_row[x * 3 + 0] = static_cast<uint8_t>(std::clamp(static_cast<int>(sr * inv_w + 0.5f), 0, 255));
                dst_row[x * 3 + 1] = static_cast<uint8_t>(std::clamp(static_cast<int>(sg * inv_w + 0.5f), 0, 255));
                dst_row[x * 3 + 2] = static_cast<uint8_t>(std::clamp(static_cast<int>(sb * inv_w + 0.5f), 0, 255));
            }
        }
    });

    // Recompute luma of `horiz` once for Pass 2
    run_parallel([&](int yb, int ye) {
        for (int y = yb; y < ye; ++y) {
            const uint8_t* h_row = horiz.data() + static_cast<size_t>(y) * static_cast<size_t>(width) * 3ULL;
            uint8_t* luma_row = luma.data() + static_cast<size_t>(y) * static_cast<size_t>(width);
            for (int x = 0; x < width; ++x) {
                luma_row[x] = static_cast<uint8_t>(
                    (77 * h_row[x * 3 + 0] + 150 * h_row[x * 3 + 1] + 29 * h_row[x * 3 + 2] + 128) >> 8);
            }
        }
    });

    // Pass 2: Vertical 1D bilateral
    run_parallel([&](int yb, int ye) {
        for (int y = yb; y < ye; ++y) {
            const uint8_t* crow = horiz.data() + static_cast<size_t>(y) * static_cast<size_t>(width) * 3ULL;
            const uint8_t* cluma = luma.data() + static_cast<size_t>(y) * static_cast<size_t>(width);
            uint8_t* dst_row = rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(width) * 3ULL;
            for (int x = 0; x < width; ++x) {
                const int cr = crow[x * 3 + 0];
                const int cg = crow[x * 3 + 1];
                const int cb = crow[x * 3 + 2];
                const int cy = cluma[x];

                float sr = static_cast<float>(cr);
                float sg = static_cast<float>(cg);
                float sb = static_cast<float>(cb);
                float wsum = 1.0f;

                for (int d = -radius; d <= radius; ++d) {
                    if (d == 0) continue;
                    const int sy = std::clamp(y + d, 0, height - 1);
                    const uint8_t* nrow = horiz.data() + static_cast<size_t>(sy) * static_cast<size_t>(width) * 3ULL;
                    const int ny = luma[static_cast<size_t>(sy) * static_cast<size_t>(width) + static_cast<size_t>(x)];
                    const int diff = std::abs(cy - ny);
                    const float w = weight_lut[static_cast<size_t>(std::abs(d))][static_cast<size_t>(diff)];
                    sr += w * static_cast<float>(nrow[x * 3 + 0]);
                    sg += w * static_cast<float>(nrow[x * 3 + 1]);
                    sb += w * static_cast<float>(nrow[x * 3 + 2]);
                    wsum += w;
                }
                const float inv_w = 1.0f / wsum;
                dst_row[x * 3 + 0] = static_cast<uint8_t>(std::clamp(static_cast<int>(sr * inv_w + 0.5f), 0, 255));
                dst_row[x * 3 + 1] = static_cast<uint8_t>(std::clamp(static_cast<int>(sg * inv_w + 0.5f), 0, 255));
                dst_row[x * 3 + 2] = static_cast<uint8_t>(std::clamp(static_cast<int>(sb * inv_w + 0.5f), 0, 255));
            }
        }
    });
}

std::vector<uint8_t> ImageUpscaler::auto_crop_scanner_borders(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    bool is_bw,
    int& out_w,
    int& out_h) {
    out_w = src_w;
    out_h = src_h;
    if (!src_rgb || src_w < 32 || src_h < 32) {
        return {};
    }

    const int max_trim_x = (src_w * 12) / 100;
    const int max_trim_y = (src_h * 12) / 100;

    auto line_stats = [&](bool is_row, int idx, float& mean_out, float& std_out) {
        double sum = 0.0;
        double sum_sq = 0.0;
        int count = 0;
        const int len = is_row ? src_w : src_h;
        const int step = (len > 400) ? 2 : 1;
        for (int i = 0; i < len; i += step) {
            const int x = is_row ? i : idx;
            const int y = is_row ? idx : i;
            const size_t off = (static_cast<size_t>(y) * static_cast<size_t>(src_w) + static_cast<size_t>(x)) * 3ULL;
            const double luma = 0.299 * src_rgb[off + 0] + 0.587 * src_rgb[off + 1] + 0.114 * src_rgb[off + 2];
            sum += luma;
            sum_sq += luma * luma;
            ++count;
        }
        if (count <= 0) {
            mean_out = 128.0f;
            std_out = 100.0f;
            return;
        }
        const double mean = sum / static_cast<double>(count);
        const double var = std::max(0.0, (sum_sq / static_cast<double>(count)) - mean * mean);
        mean_out = static_cast<float>(mean);
        std_out = static_cast<float>(std::sqrt(var));
    };

    auto is_dark_bar = [](float mean, float sd) { return mean < 20.0f && sd < 12.0f; };
    auto is_blank_strip = [](float mean, float sd) { return mean > 242.0f && sd < 8.0f; };

    int dark_left = 0, dark_right = 0, dark_top = 0, dark_bot = 0;
    int blank_left = 0, blank_right = 0, blank_top = 0, blank_bot = 0;

    for (int x = 0; x < max_trim_x; ++x) {
        float m = 0, s = 0;
        line_stats(false, x, m, s);
        if (is_dark_bar(m, s)) dark_left = x + 1; else break;
    }
    for (int x = 0; x < max_trim_x; ++x) {
        float m = 0, s = 0;
        line_stats(false, src_w - 1 - x, m, s);
        if (is_dark_bar(m, s)) dark_right = x + 1; else break;
    }
    for (int y = 0; y < max_trim_y; ++y) {
        float m = 0, s = 0;
        line_stats(true, y, m, s);
        if (is_dark_bar(m, s)) dark_top = y + 1; else break;
    }
    for (int y = 0; y < max_trim_y; ++y) {
        float m = 0, s = 0;
        line_stats(true, src_h - 1 - y, m, s);
        if (is_dark_bar(m, s)) dark_bot = y + 1; else break;
    }

    // Also measure uniform blank scanner strips past any dark bars
    for (int x = dark_left; x < max_trim_x; ++x) {
        float m = 0, s = 0;
        line_stats(false, x, m, s);
        if (is_blank_strip(m, s)) ++blank_left; else break;
    }
    for (int x = dark_right; x < max_trim_x; ++x) {
        float m = 0, s = 0;
        line_stats(false, src_w - 1 - x, m, s);
        if (is_blank_strip(m, s)) ++blank_right; else break;
    }
    for (int y = dark_top; y < max_trim_y; ++y) {
        float m = 0, s = 0;
        line_stats(true, y, m, s);
        if (is_blank_strip(m, s)) ++blank_top; else break;
    }
    for (int y = dark_bot; y < max_trim_y; ++y) {
        float m = 0, s = 0;
        line_stats(true, src_h - 1 - y, m, s);
        if (is_blank_strip(m, s)) ++blank_bot; else break;
    }

    // Trim all dark bars + any asymmetric excess blank strips (> 8 px imbalance)
    int trim_left = dark_left;
    int trim_right = dark_right;
    if (blank_left > blank_right + 8) trim_left += (blank_left - blank_right);
    else if (blank_right > blank_left + 8) trim_right += (blank_right - blank_left);

    int trim_top = dark_top;
    int trim_bot = dark_bot;
    if (blank_top > blank_bot + 8) trim_top += (blank_top - blank_bot);
    else if (blank_bot > blank_top + 8) trim_bot += (blank_bot - blank_top);

    if (trim_left == 0 && trim_right == 0 && trim_top == 0 && trim_bot == 0) {
        return {};
    }

    const int crop_w = src_w - trim_left - trim_right;
    const int crop_h = src_h - trim_top - trim_bot;
    if (crop_w < src_w / 2 || crop_h < src_h / 2) {
        return {};
    }

    const int pad = is_bw ? 12 : 0;
    out_w = crop_w + pad * 2;
    out_h = crop_h + pad * 2;
    std::vector<uint8_t> out(static_cast<size_t>(out_w) * static_cast<size_t>(out_h) * 3ULL, 255);
    for (int y = 0; y < crop_h; ++y) {
        const uint8_t* srow = src_rgb +
            (static_cast<size_t>(trim_top + y) * static_cast<size_t>(src_w) + static_cast<size_t>(trim_left)) * 3ULL;
        uint8_t* drow = out.data() +
            (static_cast<size_t>(pad + y) * static_cast<size_t>(out_w) + static_cast<size_t>(pad)) * 3ULL;
        std::memcpy(drow, srow, static_cast<size_t>(crop_w) * 3ULL);
    }
    return out;
}

std::vector<PageImage> ImageUpscaler::split_wide_spread(
    const uint8_t* rgb,
    int width,
    int height,
    bool is_bw,
    const std::string& reading_direction) {
    std::vector<PageImage> pages;
    if (!rgb || width <= 0 || height <= 0) return pages;

    if (static_cast<double>(width) <= static_cast<double>(height) * 1.25 || width < 4) {
        PageImage p;
        p.width = width;
        p.height = height;
        p.is_bw = is_bw;
        p.rgb.assign(rgb, rgb + static_cast<size_t>(width) * static_cast<size_t>(height) * 3ULL);
        pages.push_back(std::move(p));
        return pages;
    }

    const int mid = width / 2;
    const int left_w = mid;
    const int right_w = width - mid;

    auto extract_half = [&](int x_start, int w) -> PageImage {
        PageImage half;
        half.width = w;
        half.height = height;
        half.is_bw = is_bw;
        half.rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(height) * 3ULL);
        for (int y = 0; y < height; ++y) {
            const uint8_t* srow = rgb +
                (static_cast<size_t>(y) * static_cast<size_t>(width) + static_cast<size_t>(x_start)) * 3ULL;
            uint8_t* drow = half.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(w) * 3ULL;
            std::memcpy(drow, srow, static_cast<size_t>(w) * 3ULL);
        }
        return half;
    };

    const std::string dir = util::to_lower_ascii(util::trim_ascii(reading_direction));
    PageImage left_page = extract_half(0, left_w);
    PageImage right_page = extract_half(mid, right_w);
    if (dir == "ltr") {
        pages.push_back(std::move(left_page));
        pages.push_back(std::move(right_page));
    } else {
        pages.push_back(std::move(right_page));
        pages.push_back(std::move(left_page));
    }
    return pages;
}

PageImage ImageUpscaler::join_portrait_pages(
    const PageImage& first,
    const PageImage& second,
    const std::string& reading_direction) {
    PageImage out;
    if (first.rgb.empty() || second.rgb.empty() || first.width <= 0 || second.width <= 0) {
        return out;
    }
    const std::string dir = util::to_lower_ascii(util::trim_ascii(reading_direction));
    const PageImage& left_p = (dir == "ltr") ? first : second;
    const PageImage& right_p = (dir == "ltr") ? second : first;

    out.width = left_p.width + right_p.width;
    out.height = std::max(left_p.height, right_p.height);
    out.is_bw = first.is_bw && second.is_bw;
    out.rgb.assign(static_cast<size_t>(out.width) * static_cast<size_t>(out.height) * 3ULL, 255);

    for (int y = 0; y < left_p.height; ++y) {
        const uint8_t* srow = left_p.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(left_p.width) * 3ULL;
        uint8_t* drow = out.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(out.width) * 3ULL;
        std::memcpy(drow, srow, static_cast<size_t>(left_p.width) * 3ULL);
    }
    for (int y = 0; y < right_p.height; ++y) {
        const uint8_t* srow = right_p.rgb.data() + static_cast<size_t>(y) * static_cast<size_t>(right_p.width) * 3ULL;
        uint8_t* drow = out.rgb.data() +
            (static_cast<size_t>(y) * static_cast<size_t>(out.width) + static_cast<size_t>(left_p.width)) * 3ULL;
        std::memcpy(drow, srow, static_cast<size_t>(right_p.width) * 3ULL);
    }
    return out;
}

void ImageUpscaler::unload_all() {
    std::lock_guard<std::mutex> lock(mutex_);
    bw_session_.reset();
    color_session_.reset();
    std::vector<float>().swap(scratch_in_f32_);
    std::vector<Ort::Float16_t>().swap(scratch_in_f16_);
    std::vector<uint8_t>().swap(scratch_out_rgb_);
    std::vector<std::vector<uint8_t>>().swap(scratch_tile_bufs_);
    ModelManager::trim_process_heap();
}

std::string ImageUpscaler::active_provider() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return last_provider_;
}

bool ImageUpscaler::ensure_slot_loaded_locked(
    const std::string& slot_name,
    const fs::path& model_path,
    const std::string& model_id,
    bool force_cpu) {
    auto& target_slot = (slot_name == "bw") ? bw_session_ : color_session_;
    auto& other_slot = (slot_name == "bw") ? color_session_ : bw_session_;

    if (target_slot &&
        target_slot->model_path == model_path &&
        target_slot->force_cpu == force_cpu &&
        target_slot->handle.session) {
        last_provider_ = target_slot->handle.active_provider;
        return true;
    }

    // Strict Single-Slot Residency: never hold both bw and color sessions simultaneously
    if (other_slot) {
        other_slot.reset();
        ModelManager::trim_process_heap();
    }

    target_slot.reset();
    try {
        auto slot = std::make_unique<LoadedSlot>();
        slot->model_path = model_path;
        slot->model_id = model_id;
        slot->force_cpu = force_cpu;
        slot->handle = create_tight_upscale_session(model_path, force_cpu);

        Ort::AllocatorWithDefaultOptions alloc;
        auto in_name = slot->handle.session->GetInputNameAllocated(0, alloc);
        auto out_name = slot->handle.session->GetOutputNameAllocated(0, alloc);
        slot->input_name = in_name.get();
        slot->output_name = out_name.get();

        const auto in_info = slot->handle.session->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo();
        const auto out_info = slot->handle.session->GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo();
        slot->input_type = in_info.GetElementType();
        slot->output_type = out_info.GetElementType();

        // Infer scale factor & dynamic batch support from input/output shapes
        const auto in_shape = in_info.GetShape();
        const auto out_shape = out_info.GetShape();
        slot->supports_batch = (!in_shape.empty() && in_shape[0] <= 0);
        if (in_shape.size() == 4 && out_shape.size() == 4 &&
            in_shape[2] > 0 && out_shape[2] > 0 && (out_shape[2] % in_shape[2] == 0)) {
            slot->scale_factor = static_cast<int>(out_shape[2] / in_shape[2]);
        } else {
            slot->scale_factor = infer_scale_from_filename(model_path);
        }

        last_provider_ = slot->handle.active_provider;
        target_slot = std::move(slot);
        return true;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[Vellum][Upscaler] Failed to load %s: %s\n",
                     util::path_to_utf8(model_path).c_str(), ex.what());
        return false;
    }
}

std::vector<uint8_t> ImageUpscaler::run_batch_tiles_locked(
    LoadedSlot& slot,
    const std::vector<const uint8_t*>& tile_ptrs,
    int tile_w,
    int tile_h,
    int& out_w,
    int& out_h) {
    const size_t batch = tile_ptrs.size();
    if (batch == 0) return {};
    if (batch == 1) {
        return run_single_tile_locked(slot, tile_ptrs[0], tile_w, tile_h, out_w, out_h);
    }

    const size_t hw = static_cast<size_t>(tile_w) * static_cast<size_t>(tile_h);
    const size_t tile_elems = 3ULL * hw;
    const std::array<int64_t, 4> in_shape{
        static_cast<int64_t>(batch), 3, static_cast<int64_t>(tile_h), static_cast<int64_t>(tile_w)};
    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    Ort::Value input_tensor{nullptr};

    if (slot.input_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
        const auto& fp16_lut = u8_to_fp16_lut();
        scratch_in_f16_.resize(batch * tile_elems);
        for (size_t b = 0; b < batch; ++b) {
            const uint8_t* src = tile_ptrs[b];
            Ort::Float16_t* dst = scratch_in_f16_.data() + b * tile_elems;
            for (size_t i = 0; i < hw; ++i) {
                dst[0ULL * hw + i] = fp16_lut[src[i * 3 + 0]];
                dst[1ULL * hw + i] = fp16_lut[src[i * 3 + 1]];
                dst[2ULL * hw + i] = fp16_lut[src[i * 3 + 2]];
            }
        }
        input_tensor = Ort::Value::CreateTensor<Ort::Float16_t>(
            mem_info, scratch_in_f16_.data(), scratch_in_f16_.size(), in_shape.data(), in_shape.size());
    } else {
        scratch_in_f32_.resize(batch * tile_elems);
        for (size_t b = 0; b < batch; ++b) {
            const uint8_t* src = tile_ptrs[b];
            float* dst = scratch_in_f32_.data() + b * tile_elems;
            for (size_t i = 0; i < hw; ++i) {
                dst[0ULL * hw + i] = static_cast<float>(src[i * 3 + 0]) * (1.0f / 255.0f);
                dst[1ULL * hw + i] = static_cast<float>(src[i * 3 + 1]) * (1.0f / 255.0f);
                dst[2ULL * hw + i] = static_cast<float>(src[i * 3 + 2]) * (1.0f / 255.0f);
            }
        }
        input_tensor = Ort::Value::CreateTensor<float>(
            mem_info, scratch_in_f32_.data(), scratch_in_f32_.size(), in_shape.data(), in_shape.size());
    }

    const char* in_names[] = {slot.input_name.c_str()};
    const char* out_names[] = {slot.output_name.c_str()};

    auto outputs = slot.handle.session->Run(
        Ort::RunOptions{nullptr}, in_names, &input_tensor, 1, out_names, 1);

    const auto& out_tensor = outputs[0];
    const auto out_info = out_tensor.GetTensorTypeAndShapeInfo();
    const auto out_shape = out_info.GetShape();
    if (out_shape.size() != 4 || out_shape[0] != static_cast<int64_t>(batch) ||
        out_shape[1] < 3 || out_shape[2] <= 0 || out_shape[3] <= 0) {
        throw std::runtime_error("Unexpected batched upscaler ONNX output tensor shape.");
    }

    out_h = static_cast<int>(out_shape[2]);
    out_w = static_cast<int>(out_shape[3]);
    if (tile_w > 0 && (out_w % tile_w) == 0) {
        slot.scale_factor = out_w / tile_w;
    }

    const size_t out_hw = static_cast<size_t>(out_w) * static_cast<size_t>(out_h);
    const size_t out_tile_elems = 3ULL * out_hw;
    std::vector<uint8_t> out_rgb(batch * out_tile_elems);

    if (out_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
        const auto* base_ptr = out_tensor.GetTensorData<Ort::Float16_t>();
        for (size_t b = 0; b < batch; ++b) {
            const auto* ptr = base_ptr + b * out_tile_elems;
            uint8_t* dst = out_rgb.data() + b * out_tile_elems;
            for (size_t i = 0; i < out_hw; ++i) {
                const float r = std::clamp(float16_bits_to_float32(ptr[0ULL * out_hw + i].val), 0.0f, 1.0f);
                const float g = std::clamp(float16_bits_to_float32(ptr[1ULL * out_hw + i].val), 0.0f, 1.0f);
                const float bl = std::clamp(float16_bits_to_float32(ptr[2ULL * out_hw + i].val), 0.0f, 1.0f);
                dst[i * 3 + 0] = static_cast<uint8_t>(r * 255.0f + 0.5f);
                dst[i * 3 + 1] = static_cast<uint8_t>(g * 255.0f + 0.5f);
                dst[i * 3 + 2] = static_cast<uint8_t>(bl * 255.0f + 0.5f);
            }
        }
    } else {
        const float* base_ptr = out_tensor.GetTensorData<float>();
        for (size_t b = 0; b < batch; ++b) {
            const float* ptr = base_ptr + b * out_tile_elems;
            uint8_t* dst = out_rgb.data() + b * out_tile_elems;
            for (size_t i = 0; i < out_hw; ++i) {
                const float r = std::clamp(ptr[0ULL * out_hw + i], 0.0f, 1.0f);
                const float g = std::clamp(ptr[1ULL * out_hw + i], 0.0f, 1.0f);
                const float bl = std::clamp(ptr[2ULL * out_hw + i], 0.0f, 1.0f);
                dst[i * 3 + 0] = static_cast<uint8_t>(r * 255.0f + 0.5f);
                dst[i * 3 + 1] = static_cast<uint8_t>(g * 255.0f + 0.5f);
                dst[i * 3 + 2] = static_cast<uint8_t>(bl * 255.0f + 0.5f);
            }
        }
    }
    return out_rgb;
}

std::vector<uint8_t> ImageUpscaler::run_single_tile_locked(
    LoadedSlot& slot,
    const uint8_t* tile_rgb,
    int tile_w,
    int tile_h,
    int& out_w,
    int& out_h) {
    const size_t hw = static_cast<size_t>(tile_w) * static_cast<size_t>(tile_h);
    const std::array<int64_t, 4> in_shape{1, 3, static_cast<int64_t>(tile_h), static_cast<int64_t>(tile_w)};
    Ort::MemoryInfo mem_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    Ort::Value input_tensor{nullptr};

    if (slot.input_type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
        const auto& fp16_lut = u8_to_fp16_lut();
        scratch_in_f16_.resize(3ULL * hw);
        for (size_t i = 0; i < hw; ++i) {
            scratch_in_f16_[0ULL * hw + i] = fp16_lut[tile_rgb[i * 3 + 0]];
            scratch_in_f16_[1ULL * hw + i] = fp16_lut[tile_rgb[i * 3 + 1]];
            scratch_in_f16_[2ULL * hw + i] = fp16_lut[tile_rgb[i * 3 + 2]];
        }
        input_tensor = Ort::Value::CreateTensor<Ort::Float16_t>(
            mem_info, scratch_in_f16_.data(), scratch_in_f16_.size(), in_shape.data(), in_shape.size());
    } else {
        scratch_in_f32_.resize(3ULL * hw);
        for (size_t i = 0; i < hw; ++i) {
            scratch_in_f32_[0ULL * hw + i] = static_cast<float>(tile_rgb[i * 3 + 0]) * (1.0f / 255.0f);
            scratch_in_f32_[1ULL * hw + i] = static_cast<float>(tile_rgb[i * 3 + 1]) * (1.0f / 255.0f);
            scratch_in_f32_[2ULL * hw + i] = static_cast<float>(tile_rgb[i * 3 + 2]) * (1.0f / 255.0f);
        }
        input_tensor = Ort::Value::CreateTensor<float>(
            mem_info, scratch_in_f32_.data(), scratch_in_f32_.size(), in_shape.data(), in_shape.size());
    }

    const char* in_names[] = {slot.input_name.c_str()};
    const char* out_names[] = {slot.output_name.c_str()};

    auto outputs = slot.handle.session->Run(
        Ort::RunOptions{nullptr}, in_names, &input_tensor, 1, out_names, 1);

    const auto& out_tensor = outputs[0];
    const auto out_info = out_tensor.GetTensorTypeAndShapeInfo();
    const auto out_shape = out_info.GetShape();
    if (out_shape.size() != 4 || out_shape[1] < 3 || out_shape[2] <= 0 || out_shape[3] <= 0) {
        throw std::runtime_error("Unexpected upscaler ONNX output tensor shape.");
    }

    out_h = static_cast<int>(out_shape[2]);
    out_w = static_cast<int>(out_shape[3]);
    if (tile_w > 0 && (out_w % tile_w) == 0) {
        slot.scale_factor = out_w / tile_w;
    }

    const size_t out_hw = static_cast<size_t>(out_w) * static_cast<size_t>(out_h);
    std::vector<uint8_t> out_rgb(out_hw * 3ULL);

    if (out_info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
        const auto* ptr = out_tensor.GetTensorData<Ort::Float16_t>();
        for (size_t i = 0; i < out_hw; ++i) {
            const float r = std::clamp(float16_bits_to_float32(ptr[0ULL * out_hw + i].val), 0.0f, 1.0f);
            const float g = std::clamp(float16_bits_to_float32(ptr[1ULL * out_hw + i].val), 0.0f, 1.0f);
            const float b = std::clamp(float16_bits_to_float32(ptr[2ULL * out_hw + i].val), 0.0f, 1.0f);
            out_rgb[i * 3 + 0] = static_cast<uint8_t>(std::lround(r * 255.0f));
            out_rgb[i * 3 + 1] = static_cast<uint8_t>(std::lround(g * 255.0f));
            out_rgb[i * 3 + 2] = static_cast<uint8_t>(std::lround(b * 255.0f));
        }
    } else {
        const float* ptr = out_tensor.GetTensorData<float>();
        for (size_t i = 0; i < out_hw; ++i) {
            const float r = std::clamp(ptr[0ULL * out_hw + i], 0.0f, 1.0f);
            const float g = std::clamp(ptr[1ULL * out_hw + i], 0.0f, 1.0f);
            const float b = std::clamp(ptr[2ULL * out_hw + i], 0.0f, 1.0f);
            out_rgb[i * 3 + 0] = static_cast<uint8_t>(std::lround(r * 255.0f));
            out_rgb[i * 3 + 1] = static_cast<uint8_t>(std::lround(g * 255.0f));
            out_rgb[i * 3 + 2] = static_cast<uint8_t>(std::lround(b * 255.0f));
        }
    }
    return out_rgb;
}

std::vector<uint8_t> ImageUpscaler::run_tiled_onnx_locked(
    LoadedSlot& slot,
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    int tile_size,
    int overlap,
    int* tiles_processed_out) {
    tile_size = std::clamp(tile_size, 128, 1024);
    overlap = std::clamp(overlap, 0, tile_size / 4);

    // Small image fast path: single tile without slicing
    if (src_w <= tile_size && src_h <= tile_size) {
        if (tiles_processed_out) *tiles_processed_out = 1;
        int ow = 0, oh = 0;
        return run_single_tile_locked(slot, src_rgb, src_w, src_h, ow, oh);
    }

    const int uni_w = std::min(tile_size, src_w);
    const int uni_h = std::min(tile_size, src_h);
    const int step_x = std::max(64, uni_w - 2 * overlap);
    const int step_y = std::max(64, uni_h - 2 * overlap);

    std::vector<int> xs;
    for (int x = 0; ; x += step_x) {
        const int clamped_x = std::min(x, src_w - uni_w);
        if (xs.empty() || xs.back() != clamped_x) xs.push_back(clamped_x);
        if (clamped_x + uni_w >= src_w) break;
    }
    std::vector<int> ys;
    for (int y = 0; ; y += step_y) {
        const int clamped_y = std::min(y, src_h - uni_h);
        if (ys.empty() || ys.back() != clamped_y) ys.push_back(clamped_y);
        if (clamped_y + uni_h >= src_h) break;
    }

    struct TileJob {
        int x0 = 0;
        int y0 = 0;
        bool has_left = false;
        bool has_right = false;
        bool has_top = false;
        bool has_bot = false;
    };
    std::vector<TileJob> jobs;
    jobs.reserve(xs.size() * ys.size());
    for (size_t yi = 0; yi < ys.size(); ++yi) {
        for (size_t xi = 0; xi < xs.size(); ++xi) {
            jobs.push_back({
                xs[xi],
                ys[yi],
                xi > 0,
                xi + 1 < xs.size(),
                yi > 0,
                yi + 1 < ys.size(),
            });
        }
    }

    if (tiles_processed_out) {
        *tiles_processed_out = static_cast<int>(jobs.size());
    }

    const bool is_gpu = (slot.handle.active_provider == "CUDAExecutionProvider" ||
                         slot.handle.active_provider == "DmlExecutionProvider");
    constexpr size_t kMaxUpscaleBatch = 2;

    int scale = slot.scale_factor;
    std::vector<float> accum_rgb;
    std::vector<float> accum_w;
    int full_w = 0;
    int full_h = 0;

    auto blend_tile = [&](const TileJob& job, const uint8_t* tile_out_ptr, int ow, int oh) {
        if (accum_rgb.empty()) {
            scale = slot.scale_factor;
            full_w = src_w * scale;
            full_h = src_h * scale;
            accum_rgb.assign(static_cast<size_t>(full_w) * static_cast<size_t>(full_h) * 3ULL, 0.0f);
            accum_w.assign(static_cast<size_t>(full_w) * static_cast<size_t>(full_h), 0.0f);
        }

        const int ox0 = job.x0 * scale;
        const int oy0 = job.y0 * scale;
        const int ramp = std::max(1, overlap * scale);

        for (int ty = 0; ty < oh; ++ty) {
            const int dy = oy0 + ty;
            if (dy < 0 || dy >= full_h) continue;
            float wy = 1.0f;
            if (job.has_top && ty < ramp) {
                wy = std::min(wy, static_cast<float>(ty + 1) / static_cast<float>(ramp + 1));
            }
            if (job.has_bot && ty >= oh - ramp) {
                wy = std::min(wy, static_cast<float>(oh - ty) / static_cast<float>(ramp + 1));
            }
            const uint8_t* trow = tile_out_ptr + static_cast<size_t>(ty) * static_cast<size_t>(ow) * 3ULL;
            const size_t dst_row_off = static_cast<size_t>(dy) * static_cast<size_t>(full_w);
            for (int tx = 0; tx < ow; ++tx) {
                const int dx = ox0 + tx;
                if (dx < 0 || dx >= full_w) continue;
                float wx = 1.0f;
                if (job.has_left && tx < ramp) {
                    wx = std::min(wx, static_cast<float>(tx + 1) / static_cast<float>(ramp + 1));
                }
                if (job.has_right && tx >= ow - ramp) {
                    wx = std::min(wx, static_cast<float>(ow - tx) / static_cast<float>(ramp + 1));
                }
                const float w = wx * wy;
                const size_t idx = dst_row_off + static_cast<size_t>(dx);
                accum_w[idx] += w;
                accum_rgb[idx * 3 + 0] += w * static_cast<float>(trow[tx * 3 + 0]);
                accum_rgb[idx * 3 + 1] += w * static_cast<float>(trow[tx * 3 + 1]);
                accum_rgb[idx * 3 + 2] += w * static_cast<float>(trow[tx * 3 + 2]);
            }
        }
    };

    const size_t tile_bytes = static_cast<size_t>(uni_w) * static_cast<size_t>(uni_h) * 3ULL;
    if (scratch_tile_bufs_.size() < kMaxUpscaleBatch) {
        scratch_tile_bufs_.resize(kMaxUpscaleBatch);
    }
    for (size_t b = 0; b < kMaxUpscaleBatch; ++b) {
        scratch_tile_bufs_[b].resize(tile_bytes);
    }
    std::vector<const uint8_t*> tile_ptrs;
    tile_ptrs.reserve(kMaxUpscaleBatch);

    size_t idx = 0;
    while (idx < jobs.size()) {
        const size_t batch_cap = (is_gpu && slot.supports_batch && jobs.size() >= 2) ? kMaxUpscaleBatch : 1;
        const size_t cur_batch = std::min(batch_cap, jobs.size() - idx);

        tile_ptrs.resize(cur_batch);
        for (size_t b = 0; b < cur_batch; ++b) {
            const auto& job = jobs[idx + b];
            for (int ty = 0; ty < uni_h; ++ty) {
                const uint8_t* srow = src_rgb +
                    (static_cast<size_t>(job.y0 + ty) * static_cast<size_t>(src_w) + static_cast<size_t>(job.x0)) * 3ULL;
                uint8_t* trow = scratch_tile_bufs_[b].data() + static_cast<size_t>(ty) * static_cast<size_t>(uni_w) * 3ULL;
                std::memcpy(trow, srow, static_cast<size_t>(uni_w) * 3ULL);
            }
            tile_ptrs[b] = scratch_tile_bufs_[b].data();
        }

        if (cur_batch > 1) {
            try {
                int ow = 0, oh = 0;
                const auto batch_out = run_batch_tiles_locked(slot, tile_ptrs, uni_w, uni_h, ow, oh);
                const size_t out_tile_bytes = static_cast<size_t>(ow) * static_cast<size_t>(oh) * 3ULL;
                for (size_t b = 0; b < cur_batch; ++b) {
                    blend_tile(jobs[idx + b], batch_out.data() + b * out_tile_bytes, ow, oh);
                }
                idx += cur_batch;
                continue;
            } catch (const Ort::Exception&) {
                // Model likely has static batch dim 1; disable batching and fall back to B = 1
                slot.supports_batch = false;
            }
        }

        for (size_t b = 0; b < cur_batch; ++b) {
            int ow = 0, oh = 0;
            const auto tile_out = run_single_tile_locked(slot, tile_ptrs[b], uni_w, uni_h, ow, oh);
            blend_tile(jobs[idx + b], tile_out.data(), ow, oh);
        }
        idx += cur_batch;
    }

    const size_t total = static_cast<size_t>(full_w) * static_cast<size_t>(full_h);
    std::vector<uint8_t> final_rgb(total * 3ULL);
    for (size_t i = 0; i < total; ++i) {
        const float inv = (accum_w[i] > 1e-6f) ? (1.0f / accum_w[i]) : 1.0f;
        final_rgb[i * 3 + 0] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(accum_rgb[i * 3 + 0] * inv)), 0, 255));
        final_rgb[i * 3 + 1] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(accum_rgb[i * 3 + 1] * inv)), 0, 255));
        final_rgb[i * 3 + 2] = static_cast<uint8_t>(std::clamp(static_cast<int>(std::lround(accum_rgb[i * 3 + 2] * inv)), 0, 255));
    }
    return final_rgb;
}

UpscaleResult ImageUpscaler::upscale_rgb(
    const uint8_t* src_rgb,
    int src_w,
    int src_h,
    const UpscaleOptions& opts) {
    const auto t0 = std::chrono::steady_clock::now();
    UpscaleResult result;
    result.orig_width = src_w;
    result.orig_height = src_h;

    if (!src_rgb || src_w <= 0 || src_h <= 0) {
        return result;
    }

    const auto color_cls = classify_page_color(src_rgb, src_w, src_h);
    result.is_bw = color_cls.is_bw;

    // Pre-Upscale Restoration Filters (pure C++17, 0 MB VRAM)
    const uint8_t* work_ptr = src_rgb;
    int work_w = src_w;
    int work_h = src_h;
    std::vector<uint8_t> work_buf;

    if (opts.auto_crop) {
        int crop_w = work_w;
        int crop_h = work_h;
        auto cropped = auto_crop_scanner_borders(work_ptr, work_w, work_h, color_cls.is_bw, crop_w, crop_h);
        if (!cropped.empty() && crop_w > 0 && crop_h > 0) {
            work_buf = std::move(cropped);
            work_ptr = work_buf.data();
            work_w = crop_w;
            work_h = crop_h;
        }
    }

    if (opts.auto_levels || opts.demoire) {
        if (work_buf.empty()) {
            work_buf.assign(work_ptr, work_ptr + static_cast<size_t>(work_w) * static_cast<size_t>(work_h) * 3ULL);
        }
        if (opts.auto_levels) {
            apply_auto_levels(work_buf, work_w, work_h, color_cls.is_bw);
        }
        if (opts.demoire) {
            apply_demoire_bilateral(work_buf, work_w, work_h, 1.5f, 18.0f);
        }
        work_ptr = work_buf.data();
    }

    const auto geom = compute_upscale_target(work_w, work_h, opts.preset, opts.smart_skip);
    if (geom.skipped) {
        result.width = work_w;
        result.height = work_h;
        result.skipped = true;
        result.routed_slot = "skipped";
        if (!work_buf.empty()) {
            result.rgb = std::move(work_buf);
        } else {
            result.rgb.assign(work_ptr, work_ptr + static_cast<size_t>(work_w) * static_cast<size_t>(work_h) * 3ULL);
        }
        result.elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
        return result;
    }

    const std::string routing = util::to_lower_ascii(util::trim_ascii(opts.model_routing));
    std::string chosen_slot = "classic";
    if (routing == "force_bw") {
        chosen_slot = "bw";
    } else if (routing == "force_color") {
        chosen_slot = "color";
    } else if (routing == "classic") {
        chosen_slot = "classic";
    } else {
        chosen_slot = color_cls.is_bw ? "bw" : "color";
    }

    std::optional<fs::path> resolved_model_path;
    std::string resolved_model_id;
    if (chosen_slot != "classic") {
        const std::string preferred_id = (chosen_slot == "bw") ? opts.bw_model : opts.color_model;
        resolved_model_path = model_manager_.resolve_upscale_model(preferred_id, chosen_slot, &resolved_model_id);
        if (!resolved_model_path.has_value() && routing == "auto") {
            // Transparently reuse whichever single ONNX model is installed
            const std::string alt_slot = (chosen_slot == "bw") ? "color" : "bw";
            const std::string alt_id = (alt_slot == "bw") ? opts.bw_model : opts.color_model;
            resolved_model_path = model_manager_.resolve_upscale_model(alt_id, alt_slot, &resolved_model_id);
            if (resolved_model_path.has_value()) {
                chosen_slot = alt_slot;
            }
        }
    }

    std::vector<uint8_t> upscaled;
    int up_w = geom.target_width;
    int up_h = geom.target_height;
    bool used_onnx = false;

    if (resolved_model_path.has_value()) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (ensure_slot_loaded_locked(chosen_slot, *resolved_model_path, resolved_model_id, opts.force_cpu)) {
            auto& slot_ptr = (chosen_slot == "bw") ? bw_session_ : color_session_;

            // Smart Pre-Scale Cap before 4x ONNX inference:
            // Avoid generating 4800x7200 only to downscale to Commercial (1800x2700).
            const uint8_t* infer_ptr = work_ptr;
            int infer_w = work_w;
            int infer_h = work_h;
            std::vector<uint8_t> prescaled_buf;
            const int mscale = std::max(1, slot_ptr->scale_factor);
            if (mscale >= 4 &&
                static_cast<double>(work_w * mscale) > static_cast<double>(geom.target_width) * 1.15) {
                const int pre_w = std::max(
                    64,
                    static_cast<int>(std::ceil((static_cast<double>(geom.target_width) * 1.05) / static_cast<double>(mscale))));
                if (pre_w < work_w) {
                    const int pre_h = std::max(
                        64,
                        static_cast<int>(std::lround(static_cast<double>(work_h) * (static_cast<double>(pre_w) / static_cast<double>(work_w)))));
                    prescaled_buf = resize_fast_area_parallel(work_ptr, work_w, work_h, pre_w, pre_h);
                    if (!prescaled_buf.empty()) {
                        infer_ptr = prescaled_buf.data();
                        infer_w = pre_w;
                        infer_h = pre_h;
                    }
                }
            }

            try {
                int tiles_count = 0;
                upscaled = run_tiled_onnx_locked(
                    *slot_ptr, infer_ptr, infer_w, infer_h, opts.tile_size, opts.tile_overlap, &tiles_count);
                result.model_scale_factor = slot_ptr->scale_factor;
                result.tiles_processed = tiles_count;
                up_w = infer_w * slot_ptr->scale_factor;
                up_h = infer_h * slot_ptr->scale_factor;
                result.active_provider = slot_ptr->handle.active_provider;
                result.model_used = clean_upscale_model_name(*resolved_model_path);
                used_onnx = true;
            } catch (const Ort::Exception& ex) {
                std::fprintf(stderr, "[Vellum][Upscaler] ORT GPU exception (%s), retrying on CPU...\n", ex.what());
                if (!opts.force_cpu &&
                    ensure_slot_loaded_locked(chosen_slot, *resolved_model_path, resolved_model_id, /*force_cpu=*/true)) {
                    try {
                        int tiles_count = 0;
                        upscaled = run_tiled_onnx_locked(
                            *slot_ptr, infer_ptr, infer_w, infer_h, opts.tile_size, opts.tile_overlap, &tiles_count);
                        result.model_scale_factor = slot_ptr->scale_factor;
                        result.tiles_processed = tiles_count;
                        up_w = infer_w * slot_ptr->scale_factor;
                        up_h = infer_h * slot_ptr->scale_factor;
                        result.active_provider = slot_ptr->handle.active_provider;
                        result.model_used = resolved_model_id;
                        used_onnx = true;
                    } catch (...) {
                        used_onnx = false;
                    }
                }
            } catch (...) {
                used_onnx = false;
            }
        }
    }

    if (used_onnx) {
        if (up_w != geom.target_width || up_h != geom.target_height) {
            upscaled = resize_fast_area_parallel(upscaled.data(), up_w, up_h, geom.target_width, geom.target_height);
        }
        result.routed_slot = chosen_slot;
    } else {
        // Zero-Model Fallback: Classic linear-light Lanczos3 + mild Unsharp Mask
        upscaled = resize_linear_lanczos3(work_ptr, work_w, work_h, geom.target_width, geom.target_height);
        apply_unsharp_mask_rgb(upscaled, geom.target_width, geom.target_height, 0.35f, 4.0f);
        result.routed_slot = "classic";
        result.model_scale_factor = 1;
        result.active_provider = "CPUExecutionProvider";
        result.model_used = "classic-lanczos3-usm";
    }

    if ((color_cls.is_bw || chosen_slot == "bw") && opts.zero_chroma) {
        apply_zero_chroma_guard(upscaled, geom.target_width, geom.target_height);
    }

    result.rgb = std::move(upscaled);
    result.width = geom.target_width;
    result.height = geom.target_height;
    result.elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    return result;
}

}  // namespace mangaflow::pipeline
