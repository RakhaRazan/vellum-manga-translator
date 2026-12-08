#pragma once

// Vellum v3.2.0 - Native C++17 ONNX Upscaler Engine, Auto-Color Router & Linear-Light Resampler

#include "model_manager.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace mangaflow::pipeline {

struct PageColorClassification {
    bool is_bw = true;
    float chromatic_ratio = 0.0f;
    float paper_rg0 = 0.0f;
    float paper_yb0 = 0.0f;
};

struct UpscaleTargetGeometry {
    int target_width = 0;
    int target_height = 0;
    bool skipped = false;
    bool is_spread = false;
    bool is_webtoon = false;
};

struct UpscaleOptions {
    std::string preset = "commercial";        // "compact" | "commercial" | "collector" | "archival"
    std::string model_routing = "auto";       // "auto" | "force_bw" | "force_color" | "classic"
    std::string bw_model = "upscale-bw-2x";
    std::string color_model = "upscale-color-2x";
    bool smart_skip = true;
    bool zero_chroma = true;
    int tile_size = 256;                      // 256 | 512
    int tile_overlap = 16;
    bool force_cpu = false;
    bool auto_levels = false;                 // [A] Auto-Levels & Paper De-Yellowing
    bool demoire = false;                     // [B] Vintage De-Moiré Filter
    bool auto_crop = false;                   // [C] Smart Scanner De-Border & Auto-Center
};

struct PageImage {
    std::vector<uint8_t> rgb;
    int width = 0;
    int height = 0;
    bool is_bw = true;
};

struct UpscaleResult {
    std::vector<uint8_t> rgb;
    int width = 0;
    int height = 0;
    int orig_width = 0;
    int orig_height = 0;
    int model_scale_factor = 1;
    int tiles_processed = 0;
    std::string routed_slot = "classic";      // "bw" | "color" | "classic" | "skipped"
    std::string active_provider = "CPUExecutionProvider";
    std::string model_used;
    bool is_bw = true;
    bool skipped = false;
    double elapsed_ms = 0.0;
    bool cold_start = false;
    double warmup_ms = 0.0;
};

class ImageUpscaler {
public:
    explicit ImageUpscaler(ModelManager& model_manager);
    ~ImageUpscaler();

    // Per-page automatic color router (< 1 ms, 0 VRAM, paper-tint normalized)
    static PageColorClassification classify_page_color(const uint8_t* rgb, int width, int height);

    // Smart target geometry & auto-skip calculator
    static UpscaleTargetGeometry compute_upscale_target(
        int src_width,
        int src_height,
        const std::string& preset,
        bool smart_skip);

    // Linear-light separable Lanczos3 resampler (used for classic fallback)
    static std::vector<uint8_t> resize_linear_lanczos3(
        const uint8_t* src_rgb,
        int src_w,
        int src_h,
        int dst_w,
        int dst_h);

    // Parallel multi-core fast integer/fixed-point box/bilinear area resampler
    static std::vector<uint8_t> resize_fast_area_parallel(
        const uint8_t* src_rgb,
        int src_w,
        int src_h,
        int dst_w,
        int dst_h);

    // Mild Unsharp Mask for classic fallback
    static void apply_unsharp_mask_rgb(
        std::vector<uint8_t>& rgb,
        int width,
        int height,
        float amount = 0.35f,
        float threshold = 4.0f);

    // Zero-Chroma guard: neutral luminance Y = 0.299R + 0.587G + 0.114B
    static void apply_zero_chroma_guard(std::vector<uint8_t>& rgb, int width, int height);

    // Convert RGB buffer to true 1-channel 8-bit grayscale
    static std::vector<uint8_t> rgb_to_gray8(const uint8_t* rgb, int width, int height);

    // [A] Auto-Levels & Paper De-Yellowing (< 3 ms/page)
    static void apply_auto_levels(std::vector<uint8_t>& rgb, int width, int height, bool is_bw);

    // [B] Fast separable edge-preserving bilateral De-Moiré filter (< 10 ms/page)
    static void apply_demoire_bilateral(
        std::vector<uint8_t>& rgb,
        int width,
        int height,
        float sigma_s = 1.5f,
        float sigma_r = 18.0f);

    // [C] Smart Scanner De-Border & Auto-Center (< 2 ms/page)
    static std::vector<uint8_t> auto_crop_scanner_borders(
        const uint8_t* src_rgb,
        int src_w,
        int src_h,
        bool is_bw,
        int& out_w,
        int& out_h);

    // [F1] Split wide double-page spread (width > height * 1.25) in RTL or LTR order
    static std::vector<PageImage> split_wide_spread(
        const uint8_t* rgb,
        int width,
        int height,
        bool is_bw,
        const std::string& reading_direction = "rtl");

    // [F2] Join two portrait pages horizontally in RTL or LTR order
    static PageImage join_portrait_pages(
        const PageImage& first,
        const PageImage& second,
        const std::string& reading_direction = "rtl");

    // Main thread-safe upscale entry point
    UpscaleResult upscale_rgb(
        const uint8_t* src_rgb,
        int src_w,
        int src_h,
        const UpscaleOptions& opts);

    // Unload all loaded ONNX upscaler sessions and release VRAM
    void unload_all();

    // Active execution provider of the most recently loaded session
    std::string active_provider() const;

private:
    struct LoadedSlot {
        std::filesystem::path model_path;
        std::string model_id;
        OrtSessionHandle handle;
        std::string input_name;
        std::string output_name;
        ONNXTensorElementDataType input_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        ONNXTensorElementDataType output_type = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;
        int scale_factor = 4;
        bool supports_batch = true;
        bool force_cpu = false;
    };

    bool ensure_slot_loaded_locked(
        const std::string& slot_name,
        const std::filesystem::path& model_path,
        const std::string& model_id,
        bool force_cpu,
        bool& cold_start_out,
        double& warmup_ms_out);

    std::vector<uint8_t> run_tiled_onnx_locked(
        LoadedSlot& slot,
        const uint8_t* src_rgb,
        int src_w,
        int src_h,
        int tile_size,
        int overlap,
        int* tiles_processed_out = nullptr);

    std::vector<uint8_t> run_batch_tiles_locked(
        LoadedSlot& slot,
        const std::vector<const uint8_t*>& tile_ptrs,
        int tile_w,
        int tile_h,
        int& out_w,
        int& out_h);

    std::vector<uint8_t> run_single_tile_locked(
        LoadedSlot& slot,
        const uint8_t* tile_rgb,
        int tile_w,
        int tile_h,
        int& out_w,
        int& out_h);

    ModelManager& model_manager_;
    mutable std::mutex mutex_;
    std::unique_ptr<LoadedSlot> bw_session_;
    std::unique_ptr<LoadedSlot> color_session_;
    std::string last_provider_ = "CPUExecutionProvider";

    // Reusable per-tile scratch buffers (guarded by mutex_, released in unload_all)
    std::vector<float> scratch_in_f32_;
    std::vector<Ort::Float16_t> scratch_in_f16_;
    std::vector<uint8_t> scratch_out_rgb_;
    std::vector<std::vector<uint8_t>> scratch_tile_bufs_;
};

}  // namespace mangaflow::pipeline
