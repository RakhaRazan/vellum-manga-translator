#pragma once

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace mangaflow {

class ArchiveImportError : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
};

class ComicExportError : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
};

struct PageDimensions {
    int width = 0;
    int height = 0;
};

struct ExtractedArchivePage {
    int index = 0;
    std::string filename;
    std::string archive_path;
    std::string image_id;
    std::string extension;
    std::filesystem::path saved_path;
    PageDimensions dimensions;
    size_t size_bytes = 0;
};

struct ExportPageInput {
    std::vector<uint8_t> image_bytes;
    std::optional<std::string> filename;
};

struct DiskExportPageEntry {
    std::filesystem::path file_path;
    std::optional<std::string> filename;
};

enum class ExportImageFormat {
    Original,
    Png,
    Jpg,
};

struct MvbStats {
    int target_mb = 0;
    double final_mb = 0.0;
    int full_quality_pages = 0;
    int tuned_pages = 0;
    int resized_pages = 0;

    nlohmann::json to_json() const {
        return {
            {"target_mb", target_mb},
            {"final_mb", std::round(final_mb * 100.0) / 100.0},
            {"full_quality_pages", full_quality_pages},
            {"tuned_pages", tuned_pages},
            {"resized_pages", resized_pages},
        };
    }
};

// MVB v2: Global Format-Preserving Volume Rate Controller (strict ceiling, running surplus pool)
class VolumeBudgetController {
public:
    VolumeBudgetController(int target_volume_mb, size_t total_pages, bool has_rendered_text = false);

    bool enabled() const noexcept { return target_total_bytes_ > 0; }
    uint64_t next_page_budget(size_t page_index) const noexcept;
    void record_passthrough(uint64_t bytes) noexcept {
        bytes_written_ += bytes;
        ++full_quality_pages_;
    }
    void record_written(uint64_t bytes) noexcept { bytes_written_ += bytes; }

    std::vector<uint8_t> encode_page(
        const uint8_t* rgb,
        int width,
        int height,
        bool is_bw,
        bool auto_grayscale,
        const std::string& format,
        int max_quality,
        size_t page_index,
        int* out_width = nullptr,
        int* out_height = nullptr);

    MvbStats finalize_stats(uint64_t final_archive_bytes = 0) const noexcept;

private:
    int target_mb_ = 0;
    uint64_t target_total_bytes_ = 0;
    size_t total_pages_ = 1;
    uint64_t base_budget_ = 0;
    uint64_t bytes_written_ = 0;
    bool has_rendered_text_ = false;
    int full_quality_pages_ = 0;
    int tuned_pages_ = 0;
    int resized_pages_ = 0;
    std::vector<uint8_t> probe_buf_;
    std::vector<uint8_t> post_buf_;
};

// Local image cache utilities (`/api/cache/images/{image_id}.{ext}`) & pinned project cache
std::filesystem::path get_image_cache_dir();
std::filesystem::path get_thumb_cache_dir();
std::filesystem::path get_projects_cache_dir();
std::filesystem::path get_export_sessions_dir();
void prune_image_cache(
    const std::filesystem::path& cache_dir,
    size_t max_files = 50000,
    uint64_t max_bytes = 4ULL * 1024ULL * 1024ULL * 1024ULL);
void prune_stale_exports_dir(
    const std::filesystem::path& exports_dir,
    int max_age_hours = 2);
std::filesystem::path resolve_cached_image_path(const std::string& id_or_url);
std::vector<uint8_t> get_or_create_cached_thumbnail(
    const std::string& id_or_url,
    int target_width = 180,
    int jpeg_quality = 75,
    std::string* out_content_type = nullptr);
std::filesystem::path resolve_pinned_project_image_path(
    const std::string& project_id,
    const std::string& filename);
std::string media_type_for_cache_ext(const std::string& ext_lower);

// Natural sorting & filename sanitization
bool natural_path_less(const std::string& a, const std::string& b);
std::string sanitize_export_filename(
    const std::optional<std::string>& raw_name,
    const std::string& extension,
    const std::string& default_stem = "translated_comic");
ExportImageFormat parse_export_image_format(const std::optional<std::string>& raw);

// Decode a JSON export image reference (`data:image/...;base64,...`, raw base64, or `/api/cache/images/...`)
std::vector<uint8_t> decode_export_image_reference(const std::string& ref, int page_index);

constexpr size_t kMaxArchivePages = 25000;
constexpr uint64_t kMaxArchiveUncompressedBytes = 32ULL * 1024ULL * 1024ULL * 1024ULL;  // 32 GiB

// Sync Auto-Normalize import width cap with active upscale_preset ("collector"/"archival" -> 3840px)
void set_import_upscale_preset(const std::string& preset) noexcept;

// `POST /api/import/archive` - extract valid comic page images from `.cbz`/`.zip` in natural page order
std::vector<ExtractedArchivePage> extract_archive_pages(
    const std::vector<uint8_t>& archive_bytes,
    const std::filesystem::path& output_dir,
    size_t max_pages = kMaxArchivePages);

// `POST /api/import/archive-path` - O(1) RAM 64-bit disk-backed `.cbz`/`.zip` extractor
std::vector<ExtractedArchivePage> extract_archive_pages_from_file(
    const std::filesystem::path& archive_path,
    const std::filesystem::path& output_dir,
    size_t max_pages = kMaxArchivePages);

// `POST /api/import/folder-path` - O(1) RAM local folder image importer in natural page order
std::vector<ExtractedArchivePage> import_folder_pages_from_dir(
    const std::filesystem::path& folder_path,
    const std::filesystem::path& output_dir,
    size_t max_pages = kMaxArchivePages);

// `POST /api/export/cbz` - package ordered pages into a downloadable `.cbz` archive
std::vector<uint8_t> build_cbz_bytes(
    const std::vector<ExportPageInput>& pages,
    ExportImageFormat image_format = ExportImageFormat::Original,
    int jpeg_quality = 95,
    bool smart_ssim_export = true);

// Disk-backed O(1)-RAM `.cbz` writer for large multi-thousand-page batches
void build_cbz_to_file(
    const std::vector<DiskExportPageEntry>& pages,
    const std::filesystem::path& output_path,
    ExportImageFormat image_format = ExportImageFormat::Original,
    int jpeg_quality = 95,
    bool smart_ssim_export = true,
    int target_volume_mb = 0,
    MvbStats* mvb_stats_out = nullptr);

// `POST /api/export/pdf` - native C++ PDF 1.4 multi-page writer (JPEG DCTDecode + lossless FlateDecode)
std::vector<uint8_t> build_pdf_bytes(
    const std::vector<ExportPageInput>& pages,
    bool smart_ssim_export = true);

// Disk-backed O(1)-RAM PDF 1.4 writer for large multi-thousand-page batches
void build_pdf_to_file(
    const std::vector<DiskExportPageEntry>& pages,
    const std::filesystem::path& output_path,
    bool smart_ssim_export = true,
    int target_volume_mb = 0,
    MvbStats* mvb_stats_out = nullptr);

// Package arbitrary named binary buffers (e.g. multi-page `.psd` files) into a `.zip` archive
std::vector<uint8_t> build_zip_from_named_buffers(
    const std::vector<std::pair<std::string, std::vector<uint8_t>>>& entries);

// -----------------------------------------------------------------------------
// Stage 5: Global MVB v2 (Format-Preserving Streaming Volume Rate Controller)
// -----------------------------------------------------------------------------
struct MvbStats {
    int target_mb = 0;
    double final_mb = 0.0;
    size_t full_quality_pages = 0;
    size_t tuned_pages = 0;
    size_t resized_pages = 0;

    nlohmann::json to_json() const {
        return {
            {"target_mb", target_mb},
            {"final_mb", final_mb},
            {"full_quality_pages", full_quality_pages},
            {"tuned_pages", tuned_pages},
            {"resized_pages", resized_pages},
        };
    }
};

class VolumeBudgetController {
public:
    VolumeBudgetController(int target_volume_mb, size_t total_pages, bool has_rendered_text);

    bool active() const noexcept { return target_mb_ > 0; }
    int target_mb() const noexcept { return target_mb_; }
    uint64_t target_total_bytes() const noexcept { return target_total_bytes_; }
    uint64_t bytes_written() const noexcept { return bytes_written_so_far_; }

    // Compute per-page byte ceiling using running surplus pool:
    // page_budget = clamp(remaining_budget / remaining_pages, base_budget * 0.50, base_budget * 2.00)
    uint64_t compute_page_budget() const noexcept;

    // Encode raw RGB pixels under MVB v2 format-preserving ladder.
    // Returns encoded bytes (reusing internal encode buffer) and updates out_width/out_height.
    std::vector<uint8_t> encode_rgb_page(
        const uint8_t* rgb,
        int width,
        int height,
        bool is_png,
        int requested_quality,
        bool use_gray,
        int* out_width = nullptr,
        int* out_height = nullptr);

    // Rate-control an already-encoded page (used by `/api/export/session/{id}/page`).
    // Preserves PNG when PNG is selected/detected, otherwise uses JPEG ladder.
    std::vector<uint8_t> rate_control_encoded_page(
        const uint8_t* raw_bytes,
        size_t raw_size,
        ExportImageFormat requested_format,
        bool is_pdf,
        int requested_quality,
        bool auto_grayscale = true);

    MvbStats stats(std::optional<uint64_t> override_final_bytes = std::nullopt) const noexcept;

private:
    int target_mb_ = 0;
    uint64_t target_total_bytes_ = 0;
    size_t total_pages_ = 1;
    size_t page_index_ = 0;
    uint64_t bytes_written_so_far_ = 0;
    bool has_rendered_text_ = false;

    size_t full_quality_pages_ = 0;
    size_t tuned_pages_ = 0;
    size_t resized_pages_ = 0;

    // Reusable pre-reserved encode buffer per session (zero repeated heap churn)
    std::vector<uint8_t> scratch_encode_buf_;
};

}  // namespace mangaflow
