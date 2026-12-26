#pragma once

// Vellum - Shared Server Application Context & HTTP/JSON Helpers

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "detector/detector_engine.hpp"
#include "exporter.hpp"
#include "font_manager.hpp"
#include "pipeline/detector.hpp"
#include "pipeline/inpainter.hpp"
#include "pipeline/math_nlp_qc.hpp"
#include "pipeline/model_manager.hpp"
#include "pipeline/ocr.hpp"
#include "pipeline/translator.hpp"
#include "pipeline/upscaler.hpp"
#include "settings_manager.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace mangaflow {

namespace fs = std::filesystem;
using json = nlohmann::json;

constexpr const char* kHost = "127.0.0.1";
constexpr int kDefaultPort = 8000;
constexpr const char* kWindowTitle = "Vellum";
constexpr int kWindowWidth = 1440;
constexpr int kWindowHeight = 900;
constexpr int kWindowMinWidth = 1024;
constexpr int kWindowMinHeight = 680;
constexpr const char* kAppVersion = "3.2.0";

struct TranslateBlockItemInput {
    std::string id;
    int order = 0;
    std::array<int, 4> bbox{0, 0, 0, 0};
    json polygon;
    std::string original_text;
    std::optional<int> font_size;
    std::string color = "#000000";
    std::string align = "center";
    double confidence = 1.0;
    std::string text_direction = "horizontal";
    std::string bubble_class;
    int panel_id = -1;
    int speaker_id = -1;
};

struct DecodedOptionalImage {
    bool valid = false;
    int width = 0;
    int height = 0;
    std::vector<uint8_t> rgb;
};

struct ParsedExportRequest {
    std::vector<ExportPageInput> pages;
    std::optional<std::string> export_name;
    ExportImageFormat image_format = ExportImageFormat::Original;
    int jpeg_quality = 95;
};

struct ExportSessionState {
    std::string id;
    std::string format = "cbz";  // "cbz" | "pdf"
    std::optional<std::string> export_name;
    ExportImageFormat image_format = ExportImageFormat::Original;
    int jpeg_quality = 95;
    bool auto_grayscale = true;
    fs::path session_dir;
    std::map<int, DiskExportPageEntry> pages;
    std::shared_ptr<VolumeBudgetController> mvb_controller;
    std::shared_ptr<std::mutex> mvb_mutex;
};

struct CompletedExportState {
    fs::path file_path;
    fs::path session_dir;
    std::string download_name;
    std::string mime_type;
    uint64_t file_size = 0;
    size_t page_count = 0;
};

struct UpscaleArchiveJob {
    std::string id;
    std::string status = "queued";  // "queued" | "running" | "paused" | "completed" | "cancelled" | "failed"
    std::string source_path;
    std::string output_path;
    std::string output_format = "cbz";
    size_t total_pages = 0;
    size_t processed_pages = 0;
    size_t skipped_pages = 0;
    size_t bw_pages = 0;
    size_t color_pages = 0;
    double elapsed_ms = 0.0;
    MvbStats mvb_stats;
    std::string error;
    bool pause_requested = false;
    bool cancel_requested = false;
    std::mutex state_mutex;
    std::condition_variable pause_cv;
    std::thread worker;
};

struct AppContext {
    fs::path exe_dir;
    fs::path frontend_dist_dir;
    std::string ort_version;
    std::vector<std::string> available_providers;
    std::unique_ptr<pipeline::ModelManager> model_manager;
    std::unique_ptr<pipeline::TextDetector> detector;
    std::unique_ptr<vellum::detector::IDetectorEngine> detector_v2;
    vellum::detector::BackendType detector_v2_backend = vellum::detector::BackendType::Auto;
    std::unique_ptr<pipeline::OcrEngine> ocr_engine;
    std::unique_ptr<pipeline::LamaInpainter> inpainter;
    std::unique_ptr<pipeline::ImageUpscaler> upscaler;
    std::shared_ptr<pipeline::math_nlp::PHashLruCache> preflight_phash_cache =
        std::make_shared<pipeline::math_nlp::PHashLruCache>(2048);
    std::atomic<void*> main_hwnd{nullptr};
    SettingsManager settings_manager;
    FontManager font_manager;
    std::mutex inference_mutex;
    std::mutex import_mutex;
    std::mutex export_sessions_mutex;
    std::unordered_map<std::string, ExportSessionState> export_sessions;
    std::unordered_map<std::string, CompletedExportState> completed_exports;

    // Background Zero-Cache Streaming Archive Upscaler Jobs
    struct UpscaleArchiveJob {
        std::string id;
        std::mutex state_mutex;
        std::condition_variable pause_cv;
        std::string status = "running";  // "running" | "paused" | "done" | "cancelled" | "error"
        int current_page = 0;
        int total_pages = 0;
        int skipped_pages = 0;
        int bw_pages = 0;
        int color_pages = 0;
        std::string output_path;
        std::string actual_format = "jpeg";
        uint64_t output_bytes = 0;
        double elapsed_ms = 0.0;
        std::string error;
        std::atomic<bool> pause_requested{false};
        std::atomic<bool> cancel_requested{false};
        std::thread worker;
    };
    std::mutex upscale_jobs_mutex;
    std::unordered_map<std::string, std::shared_ptr<UpscaleArchiveJob>> upscale_jobs;

    void cancel_and_join_upscale_jobs() {
        std::vector<std::shared_ptr<UpscaleArchiveJob>> jobs;
        {
            std::lock_guard<std::mutex> lock(upscale_jobs_mutex);
            for (auto& kv : upscale_jobs) {
                jobs.push_back(kv.second);
            }
        }
        for (auto& j : jobs) {
            if (!j) continue;
            j->cancel_requested.store(true);
            j->pause_requested.store(false);
            j->pause_cv.notify_all();
            if (j->worker.joinable()) {
                j->worker.join();
            }
        }
    }

    // Live per-stage progress reporting for UI polling (`GET /api/pipeline/status`)
    std::mutex progress_mutex;
    bool stage_active = false;
    std::string active_stage;
    std::string active_stage_detail;
    int active_stage_index = 0;
    int active_total_stages = 4;

    void set_live_stage(const std::string& stage, const std::string& detail, int idx, int total) {
        touch_pipeline_activity();
        std::lock_guard<std::mutex> lock(progress_mutex);
        stage_active = true;
        active_stage = stage;
        active_stage_detail = detail;
        active_stage_index = idx;
        active_total_stages = total;
    }

    void clear_live_stage() {
        touch_pipeline_activity();
        std::lock_guard<std::mutex> lock(progress_mutex);
        stage_active = false;
        active_stage.clear();
        active_stage_detail.clear();
        active_stage_index = 0;
    }

    // Batch Session Keep-Alive & Automatic Idle VRAM Watchdog (30s poll, 600s idle timeout)
    static constexpr int64_t kIdleVramTimeoutMs = 600000LL;
    std::atomic<int64_t> last_pipeline_activity_epoch_ms{0};
    std::atomic<int> active_pipeline_jobs{0};
    std::mutex unload_timer_mutex;
    std::condition_variable unload_timer_cv;
    uint64_t unload_generation = 0;
    bool idle_unload_pending = false;
    bool watchdog_stop = false;
    std::chrono::steady_clock::time_point idle_unload_deadline{};
    std::thread unload_watchdog_thread;

    static int64_t now_epoch_ms() noexcept {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
    }

    void touch_pipeline_activity() noexcept {
        last_pipeline_activity_epoch_ms.store(now_epoch_ms(), std::memory_order_release);
    }

    struct ScopedPipelineJob {
        AppContext& ctx;
        explicit ScopedPipelineJob(AppContext& c) noexcept : ctx(c) {
            ctx.active_pipeline_jobs.fetch_add(1, std::memory_order_acq_rel);
            ctx.touch_pipeline_activity();
        }
        ~ScopedPipelineJob() {
            ctx.touch_pipeline_activity();
            ctx.active_pipeline_jobs.fetch_sub(1, std::memory_order_acq_rel);
        }
        ScopedPipelineJob(const ScopedPipelineJob&) = delete;
        ScopedPipelineJob& operator=(const ScopedPipelineJob&) = delete;
    };

    void unload_all_sessions_unlocked() {
        if (detector) detector->unload();
        if (detector_v2) detector_v2->unload();
        if (ocr_engine) ocr_engine->unload();
        if (inpainter) inpainter->unload();
        if (upscaler) upscaler->unload_all();
        pipeline::ModelManager::trim_process_heap();
    }

    void unload_all_sessions() {
        std::lock_guard<std::mutex> lock(inference_mutex);
        unload_all_sessions_unlocked();
    }

    void cancel_pending_unload() {
        touch_pipeline_activity();
        std::lock_guard<std::mutex> lock(unload_timer_mutex);
        ++unload_generation;
        idle_unload_pending = false;
    }

    void schedule_deferred_unload(int delay_seconds) {
        touch_pipeline_activity();
        {
            std::lock_guard<std::mutex> lock(unload_timer_mutex);
            ++unload_generation;
            idle_unload_pending = true;
            idle_unload_deadline =
                std::chrono::steady_clock::now() + std::chrono::seconds(std::max(1, delay_seconds));
        }
        unload_timer_cv.notify_one();
    }

    void start_unload_watchdog() {
        touch_pipeline_activity();
        unload_watchdog_thread = std::thread([this]() {
            std::unique_lock<std::mutex> lock(unload_timer_mutex);
            while (!watchdog_stop) {
                if (idle_unload_pending) {
                    const uint64_t gen = unload_generation;
                    const auto deadline = idle_unload_deadline;
                    if (unload_timer_cv.wait_until(lock, deadline, [this, gen]() {
                            return watchdog_stop || !idle_unload_pending || unload_generation != gen;
                        })) {
                        continue;
                    }
                    idle_unload_pending = false;
                    if (active_pipeline_jobs.load(std::memory_order_acquire) == 0) {
                        last_pipeline_activity_epoch_ms.store(0, std::memory_order_release);
                        lock.unlock();
                        unload_all_sessions();
                        lock.lock();
                    }
                    continue;
                }

                // Periodic 30s idle VRAM check
                unload_timer_cv.wait_for(lock, std::chrono::seconds(30), [this]() {
                    return watchdog_stop || idle_unload_pending;
                });
                if (watchdog_stop || idle_unload_pending) {
                    continue;
                }
                const int64_t last_ms = last_pipeline_activity_epoch_ms.load(std::memory_order_acquire);
                if (last_ms > 0 &&
                    active_pipeline_jobs.load(std::memory_order_acquire) == 0 &&
                    (now_epoch_ms() - last_ms) >= kIdleVramTimeoutMs) {
                    last_pipeline_activity_epoch_ms.store(0, std::memory_order_release);
                    lock.unlock();
                    unload_all_sessions();
                    lock.lock();
                }
            }
        });
    }

    // Tiny 3-entry LRU in-memory RGB cache shared across Detect -> OCR -> Inpaint
    struct CachedRgbPage {
        std::string key;
        int width = 0;
        int height = 0;
        std::shared_ptr<const std::vector<uint8_t>> rgb;
    };
    static constexpr size_t kMaxCachedRgbPages = 3;
    std::mutex rgb_cache_mutex;
    std::vector<CachedRgbPage> rgb_cache_lru;

    static std::string make_rgb_cache_key(const std::string& tag, const void* data, size_t size) {
        const auto* bytes = static_cast<const uint8_t*>(data);
        uint64_t h = 14695981039346656037ULL ^ static_cast<uint64_t>(size);
        auto mix_range = [&](size_t start, size_t len) {
            const size_t end = std::min(size, start + len);
            for (size_t i = start; i < end; ++i) {
                h ^= static_cast<uint64_t>(bytes[i]);
                h *= 1099511628211ULL;
            }
        };
        if (bytes && size > 0) {
            mix_range(0, 1024);
            if (size > 2048) mix_range(size / 2, 1024);
            if (size > 1024) mix_range(size - 1024, 1024);
        }
        return tag + "|" + std::to_string(size) + "|" + std::to_string(h);
    }

    bool get_cached_rgb_shared(
        const std::string& key,
        std::shared_ptr<const std::vector<uint8_t>>& out_rgb,
        int& out_w,
        int& out_h) {
        std::lock_guard<std::mutex> lock(rgb_cache_mutex);
        for (size_t i = 0; i < rgb_cache_lru.size(); ++i) {
            if (rgb_cache_lru[i].key == key) {
                if (i + 1 < rgb_cache_lru.size()) {
                    CachedRgbPage hit = std::move(rgb_cache_lru[i]);
                    rgb_cache_lru.erase(rgb_cache_lru.begin() + static_cast<std::ptrdiff_t>(i));
                    rgb_cache_lru.push_back(std::move(hit));
                }
                const auto& back = rgb_cache_lru.back();
                out_rgb = back.rgb;
                out_w = back.width;
                out_h = back.height;
                return static_cast<bool>(out_rgb);
            }
        }
        return false;
    }

    bool get_cached_rgb(const std::string& key, std::vector<uint8_t>& out_rgb, int& out_w, int& out_h) {
        std::shared_ptr<const std::vector<uint8_t>> shared;
        if (!get_cached_rgb_shared(key, shared, out_w, out_h) || !shared) {
            return false;
        }
        out_rgb = *shared;
        return true;
    }

    void put_cached_rgb(const std::string& key, const uint8_t* rgb, int w, int h) {
        if (!rgb || w <= 0 || h <= 0) return;
        const size_t byte_len = static_cast<size_t>(w) * static_cast<size_t>(h) * 3ULL;
        // Allocate & copy RGB buffer outside mutex to avoid holding rgb_cache_mutex across 10-30 MB memcpy.
        auto shared_buf = std::make_shared<std::vector<uint8_t>>(rgb, rgb + byte_len);
        std::lock_guard<std::mutex> lock(rgb_cache_mutex);
        for (size_t i = 0; i < rgb_cache_lru.size(); ++i) {
            if (rgb_cache_lru[i].key == key) {
                rgb_cache_lru.erase(rgb_cache_lru.begin() + static_cast<std::ptrdiff_t>(i));
                break;
            }
        }
        while (rgb_cache_lru.size() >= kMaxCachedRgbPages) {
            rgb_cache_lru.erase(rgb_cache_lru.begin());
        }
        CachedRgbPage entry;
        entry.key = key;
        entry.width = w;
        entry.height = h;
        entry.rgb = std::move(shared_buf);
        rgb_cache_lru.push_back(std::move(entry));
    }

    void clear_rgb_cache() {
        std::lock_guard<std::mutex> lock(rgb_cache_mutex);
        rgb_cache_lru.clear();
        rgb_cache_lru.shrink_to_fit();
    }

    void evict_cached_rgb_by_ids(const std::unordered_set<std::string>& ids) {
        if (ids.empty()) return;
        std::lock_guard<std::mutex> lock(rgb_cache_mutex);
        rgb_cache_lru.erase(
            std::remove_if(rgb_cache_lru.begin(), rgb_cache_lru.end(), [&](const CachedRgbPage& entry) {
                for (const auto& id : ids) {
                    if (entry.key == ("cache:" + id) || entry.key == id) {
                        return true;
                    }
                    if (entry.key.rfind("cache:" + id + "|", 0) == 0 ||
                        entry.key.rfind(id + "|", 0) == 0) {
                        return true;
                    }
                }
                return false;
            }),
            rgb_cache_lru.end());
    }

    // Dedicated Single-Thread Async PNG Cache Writer (bounded queue MAX_PENDING = 4)
    struct AsyncPngJob {
        std::string image_id;
        fs::path target_path;
        int width = 0;
        int height = 0;
        std::vector<uint8_t> rgb;
    };
    static constexpr size_t kMaxAsyncPngPending = 4;
    std::mutex async_png_mutex;
    std::condition_variable async_png_cv;
    std::deque<AsyncPngJob> async_png_queue;
    std::unordered_set<std::string> async_png_pending_ids;
    bool async_png_stop = false;
    bool async_png_started = false;
    std::thread async_png_thread;

    static std::string normalize_pending_image_id(const std::string& raw_ref) {
        std::string s = raw_ref;
        const size_t qpos = s.find('?');
        if (qpos != std::string::npos) s.resize(qpos);
        const size_t slash = s.find_last_of("/\\");
        if (slash != std::string::npos) s = s.substr(slash + 1);
        const size_t dot = s.find_last_of('.');
        if (dot != std::string::npos) s.resize(dot);
        return s;
    }

    void ensure_async_png_writer_started_locked() {
        if (async_png_started) return;
        async_png_started = true;
        async_png_stop = false;
        async_png_thread = std::thread([this]() {
#ifdef _WIN32
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
            while (true) {
                AsyncPngJob job;
                {
                    std::unique_lock<std::mutex> lock(async_png_mutex);
                    async_png_cv.wait(lock, [this]() {
                        return async_png_stop || !async_png_queue.empty();
                    });
                    if (async_png_queue.empty()) {
                        if (async_png_stop) break;
                        continue;
                    }
                    job = std::move(async_png_queue.front());
                    async_png_queue.pop_front();
                }
                async_png_cv.notify_all();

                try {
                    const auto png_bytes = pipeline::LamaInpainter::encode_rgb_png(
                        job.rgb, job.width, job.height);
                    std::error_code ec;
                    fs::create_directories(job.target_path.parent_path(), ec);
                    fs::path tmp_path = job.target_path;
                    tmp_path += L".tmp";
                    {
                        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
                        if (ofs) {
                            ofs.write(reinterpret_cast<const char*>(png_bytes.data()),
                                      static_cast<std::streamsize>(png_bytes.size()));
                            ofs.flush();
                        }
                    }
                    fs::rename(tmp_path, job.target_path, ec);
                    if (ec) {
                        fs::remove(job.target_path, ec);
                        ec.clear();
                        fs::rename(tmp_path, job.target_path, ec);
                    }
                } catch (const std::exception& ex) {
                    std::fprintf(stderr, "[Vellum][AsyncPngWriter] Write failed for %s: %s\n",
                                 job.image_id.c_str(), ex.what());
                } catch (...) {
                    std::fprintf(stderr, "[Vellum][AsyncPngWriter] Unknown write error for %s\n",
                                 job.image_id.c_str());
                }

                {
                    std::lock_guard<std::mutex> lock(async_png_mutex);
                    async_png_pending_ids.erase(job.image_id);
                }
                async_png_cv.notify_all();
            }
        });
    }

    void start_async_png_writer() {
        std::lock_guard<std::mutex> lock(async_png_mutex);
        ensure_async_png_writer_started_locked();
    }

    void enqueue_async_png(
        const std::string& image_id,
        const fs::path& target_path,
        std::vector<uint8_t> rgb,
        int width,
        int height) {
        {
            std::unique_lock<std::mutex> lock(async_png_mutex);
            ensure_async_png_writer_started_locked();
            async_png_cv.wait(lock, [this]() {
                return async_png_stop || async_png_queue.size() < kMaxAsyncPngPending;
            });
            if (async_png_stop) {
                return;
            }
            async_png_pending_ids.insert(image_id);
            async_png_queue.push_back(AsyncPngJob{image_id, target_path, width, height, std::move(rgb)});
        }
        async_png_cv.notify_all();
    }

    std::pair<std::string, std::string> enqueue_async_png_to_cache(
        std::vector<uint8_t> rgb,
        int width,
        int height,
        const fs::path& cache_dir_override = {}) {
        static std::atomic<uint64_t> s_async_img_seq{1};
        const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
        const uint64_t seq = s_async_img_seq.fetch_add(1, std::memory_order_relaxed);
        char id_buf[64];
        std::snprintf(id_buf, sizeof(id_buf), "img_%010llx%06llx",
                      static_cast<unsigned long long>(now_ns & 0xFFFFFFFFFFULL),
                      static_cast<unsigned long long>(seq & 0xFFFFFFULL));
        const std::string image_id(id_buf);
        const fs::path dir = cache_dir_override.empty() ? get_image_cache_dir() : cache_dir_override;
        const fs::path target_path = dir / (image_id + ".png");

        put_cached_rgb("cache:" + image_id, rgb.data(), width, height);

        {
            std::unique_lock<std::mutex> lock(async_png_mutex);
            ensure_async_png_writer_started_locked();
            async_png_cv.wait(lock, [this]() {
                return async_png_stop || async_png_queue.size() < kMaxAsyncPngPending;
            });
            if (async_png_stop) {
                return {image_id, "/api/cache/images/" + image_id + ".png"};
            }
            async_png_pending_ids.insert(image_id);
            async_png_queue.push_back(AsyncPngJob{image_id, target_path, width, height, std::move(rgb)});
        }
        async_png_cv.notify_all();
        return {image_id, "/api/cache/images/" + image_id + ".png"};
    }

    void wait_for_pending_image(const std::string& ref, int timeout_ms = 5000) {
        const std::string norm_id = normalize_pending_image_id(ref);
        if (norm_id.empty()) return;
        std::unique_lock<std::mutex> lock(async_png_mutex);
        if (async_png_pending_ids.find(norm_id) == async_png_pending_ids.end()) {
            return;
        }
        async_png_cv.wait_for(lock, std::chrono::milliseconds(std::max(1, timeout_ms)), [this, &norm_id]() {
            return async_png_pending_ids.find(norm_id) == async_png_pending_ids.end();
        });
    }

    void wait_for_path(const fs::path& p, int timeout_ms = 5000) {
        wait_for_pending_image(p.filename().string(), timeout_ms);
    }

    void flush_async_png_writer(int timeout_ms = 10000) {
        std::unique_lock<std::mutex> lock(async_png_mutex);
        if (!async_png_started) return;
        async_png_cv.wait_for(
            lock,
            std::chrono::milliseconds(std::max(1, timeout_ms)),
            [this]() {
                return async_png_queue.empty() && async_png_pending_ids.empty();
            });
    }

    void stop_async_png_writer() {
        {
            std::lock_guard<std::mutex> lock(async_png_mutex);
            if (!async_png_started) return;
            async_png_stop = true;
        }
        async_png_cv.notify_all();
        if (async_png_thread.joinable()) {
            async_png_thread.join();
        }
        std::lock_guard<std::mutex> lock(async_png_mutex);
        async_png_started = false;
        async_png_stop = false;
        async_png_pending_ids.clear();
    }

    void stop_unload_watchdog() {
        cancel_and_join_upscale_jobs();
        stop_async_png_writer();
        {
            std::lock_guard<std::mutex> lock(unload_timer_mutex);
            watchdog_stop = true;
            idle_unload_pending = false;
        }
        unload_timer_cv.notify_all();
        if (unload_watchdog_thread.joinable()) {
            unload_watchdog_thread.join();
        }
        clear_rgb_cache();
        unload_all_sessions();
    }
};

struct BatchKeepAliveHint {
    std::optional<bool> keep_alive;
    bool unload_after = false;
};

// Shared Path, Image Cache, JSON & HTTP Helpers (defined in app_context.cpp)
fs::path get_executable_dir();
std::optional<fs::path> resolve_frontend_dist(const fs::path& exe_dir);
std::pair<std::string, std::string> save_mask_png_to_cache(const std::vector<uint8_t>& png_bytes);
std::pair<std::string, std::string> save_inpainted_png_to_cache(const std::vector<uint8_t>& png_bytes);
json probe_lm_studio(SettingsManager& settings_mgr, double timeout_seconds = 3.0);
size_t count_utf8_codepoints(const std::string& s);
int estimate_font_size(const std::array<int, 4>& bbox, const std::string& text);
json bbox_to_polygon_json(const std::array<int, 4>& bbox);
json build_default_style_json(int font_size, const std::string& color = "#000000", const std::string& align = "center");
std::string json_scalar_str(const json& v);
std::vector<TranslateBlockItemInput> parse_translate_block_inputs(const json& raw_blocks);
json build_translated_blocks_json(
    const std::vector<TranslateBlockItemInput>& items,
    const std::map<std::string, std::string>& trans_map);
std::string extract_page_id_from_filename(const std::string& filename);
DecodedOptionalImage decode_optional_page_image(
    const std::optional<std::string>& uploaded_bytes,
    const std::optional<std::string>& image_url,
    const std::optional<std::string>& image_base64);
std::string mime_type_for_extension(const std::string& raw_ext);
bool serve_file_from_disk(const fs::path& file_path, const std::string& request_path, httplib::Response& res);
bool parse_bool_param(const std::string& raw, bool default_val);
ParsedExportRequest parse_export_pages_request(const httplib::Request& req);
BatchKeepAliveHint parse_batch_keep_alive(const httplib::Request& req);
std::optional<float> parse_optional_float_field(const httplib::Request& req, const char* name);
void apply_optional_nullable_threshold_field(
    const httplib::Request& req,
    const char* name,
    std::optional<float>& target);
void populate_detection_options_from_settings(pipeline::DetectionOptions& opts, const json& settings);
void populate_ocr_options_from_settings(pipeline::OcrOptions& opts, const json& settings);
void populate_inpaint_options_from_settings(pipeline::InpaintOptions& opts, const json& settings);
json extract_multipart_translation_overrides(const httplib::Request& req);
void apply_cors_headers(httplib::Response& res);
void send_json(httplib::Response& res, const json& payload, int status = 200);

}  // namespace mangaflow
