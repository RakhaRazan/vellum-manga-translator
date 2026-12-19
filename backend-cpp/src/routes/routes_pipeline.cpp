#include "routes_pipeline.hpp"
#include "../detector/adaptive_tiler.hpp"
#include "../detector/cv_geometry.hpp"
#include "../detector/cv_typography.hpp"
#include "../detector/export_artifacts.hpp"
#include "../detector/geometry_postproc.hpp"
#include "../pipeline/ort_provider.hpp"
#include "../util/image_ops.hpp"
#include "../utils.hpp"

#include <stb_image.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace mangaflow::routes {

void register_pipeline_routes(httplib::Server& server, AppContext& ctx) {
    // Stage 1: Text & Layout Detection (`POST /api/stage/detect`, `/api/pipeline/detect`)
    // -------------------------------------------------------------------------

    // -------------------------------------------------------------------------
    // Stage 0: Fast CPU Preflight — Shannon Entropy Blank-Page Guard + 64-Bit 2D DCT pHash Cache (#7)
    // -------------------------------------------------------------------------
    auto preflight_phash_cache = ctx.preflight_phash_cache;

    auto handle_stage_preflight = [preflight_phash_cache](const httplib::Request& req, httplib::Response& res) {
        const auto t_start = std::chrono::steady_clock::now();
        if (!req.is_multipart_form_data()) {
            send_json(res, {{"detail", "Expected multipart/form-data upload with field 'image' or 'file'."}}, 400);
            return;
        }
        httplib::FormData upload;
        if (req.form.has_file("image")) {
            upload = req.form.get_file("image");
        } else if (req.form.has_file("file")) {
            upload = req.form.get_file("file");
        } else {
            send_json(res, {{"detail", "Missing uploaded image file. Provide multipart form field 'image' or 'file'."}}, 400);
            return;
        }
        if (upload.content.empty()) {
            send_json(res, {{"detail", "Uploaded image file is empty."}}, 400);
            return;
        }

        const std::string target_lang = req.form.has_field("target_lang")
            ? util::trim_ascii(req.form.get_field("target_lang"))
            : (req.form.has_field("target_language") ? util::trim_ascii(req.form.get_field("target_language")) : std::string("id"));
        const std::string profile_slug = req.form.has_field("profile_slug")
            ? util::trim_ascii(req.form.get_field("profile_slug"))
            : std::string("default");
        float entropy_thresh = 0.22f;
        if (auto et = parse_optional_float_field(req, "entropy_threshold"); et.has_value()) {
            entropy_thresh = *et;
        }
        int hamming_thresh = 4;
        if (req.form.has_field("hamming_threshold")) {
            try {
                hamming_thresh = std::clamp(std::stoi(util::trim_ascii(req.form.get_field("hamming_threshold"))), 0, 16);
            } catch (...) {}
        }

        int img_w = 0, img_h = 0, img_c = 0;
        std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> rgb(
            stbi_load_from_memory(
                reinterpret_cast<const stbi_uc*>(upload.content.data()),
                static_cast<int>(upload.content.size()),
                &img_w, &img_h, &img_c, 3),
            &stbi_image_free);
        std::vector<uint8_t> wic_rgb;
        const uint8_t* rgb_ptr = rgb.get();
        if (!rgb_ptr || img_w <= 0 || img_h <= 0) {
            rgb.reset();
            if (util::decode_image_wic(
                    reinterpret_cast<const uint8_t*>(upload.content.data()),
                    upload.content.size(), 3, wic_rgb, img_w, img_h) &&
                !wic_rgb.empty() && img_w > 0 && img_h > 0) {
                rgb_ptr = wic_rgb.data();
            }
        }
        if (!rgb_ptr || img_w <= 0 || img_h <= 0) {
            send_json(res, {{"detail", "Failed to decode uploaded image bytes."}}, 400);
            return;
        }

        const auto t_math = std::chrono::steady_clock::now();
        const float entropy = pipeline::math_nlp::computeBlankPageEntropy(rgb_ptr, img_w, img_h);
        const uint64_t phash = pipeline::math_nlp::computeDctPHash64(rgb_ptr, img_w, img_h);
        const std::string phash_hex = pipeline::math_nlp::formatPHashHex(phash);
        const double math_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_math).count();

        if (entropy < entropy_thresh) {
            const double elapsed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_start).count();
            send_json(res, {
                {"skipped", true},
                {"reason", "blank_page"},
                {"cache_hit", false},
                {"entropy", std::round(static_cast<double>(entropy) * 10000.0) / 10000.0},
                {"phash", phash_hex},
                {"width", img_w},
                {"height", img_h},
                {"blocks", json::array()},
                {"bubbles", json::array()},
                {"panels", json::array()},
                {"math_ms", std::round(math_ms * 1000.0) / 1000.0},
                {"elapsed_ms", std::round(elapsed_ms * 1000.0) / 1000.0},
            });
            return;
        }

        if (req.form.has_field("store_result")) {
            const std::string payload = req.form.get_field("store_result");
            if (!payload.empty()) {
                json parsed_payload = json::parse(payload, nullptr, false);
                if (parsed_payload.is_discarded()) {
                    parsed_payload = payload;
                }
                preflight_phash_cache->put(target_lang, profile_slug, phash, std::move(parsed_payload));
                const double elapsed_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_start).count();
                send_json(res, {
                    {"skipped", false},
                    {"cache_hit", false},
                    {"stored", true},
                    {"entropy", std::round(static_cast<double>(entropy) * 10000.0) / 10000.0},
                    {"phash", phash_hex},
                    {"math_ms", std::round(math_ms * 1000.0) / 1000.0},
                    {"elapsed_ms", std::round(elapsed_ms * 1000.0) / 1000.0},
                });
                return;
            }
        }

        if (auto hit = preflight_phash_cache->lookup(target_lang, profile_slug, phash, hamming_thresh); hit.has_value()) {
            const double elapsed_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_start).count();
            send_json(res, {
                {"skipped", false},
                {"cache_hit", true},
                {"reason", "phash_duplicate"},
                {"entropy", std::round(static_cast<double>(entropy) * 10000.0) / 10000.0},
                {"phash", phash_hex},
                {"matched_phash", pipeline::math_nlp::formatPHashHex(hit->matched_hash)},
                {"hamming_distance", hit->hamming_distance},
                {"cached_result", std::move(hit->payload)},
                {"math_ms", std::round(math_ms * 1000.0) / 1000.0},
                {"elapsed_ms", std::round(elapsed_ms * 1000.0) / 1000.0},
            });
            return;
        }

        const double elapsed_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_start).count();
        send_json(res, {
            {"skipped", false},
            {"cache_hit", false},
            {"entropy", std::round(static_cast<double>(entropy) * 10000.0) / 10000.0},
            {"phash", phash_hex},
            {"width", img_w},
            {"height", img_h},
            {"math_ms", std::round(math_ms * 1000.0) / 1000.0},
            {"elapsed_ms", std::round(elapsed_ms * 1000.0) / 1000.0},
        });
    };
    server.Post("/api/stage/preflight", handle_stage_preflight);
    server.Post("/api/pipeline/preflight", handle_stage_preflight);

    auto handle_stage_detect = [&ctx](const httplib::Request& req, httplib::Response& res) {
        if (!req.is_multipart_form_data()) {
            send_json(res, {{"detail", "Expected multipart/form-data upload with field 'image' or 'file'."}}, 400);
            return;
        }

        httplib::FormData upload;
        if (req.form.has_file("image")) {
            upload = req.form.get_file("image");
        } else if (req.form.has_file("file")) {
            upload = req.form.get_file("file");
        } else {
            send_json(res, {{"detail", "Missing uploaded image file. Provide multipart form field 'image' or 'file'."}}, 400);
            return;
        }

        if (upload.content.empty()) {
            send_json(res, {{"detail", "Uploaded image file is empty."}}, 400);
            return;
        }

        const json current_settings = ctx.settings_manager.load();
        pipeline::DetectionOptions opts;
        populate_detection_options_from_settings(opts, current_settings);
        bool include_mask_base64 = false;
        try {
            const std::string raw_lang = req.form.has_field("source_lang")
                ? req.form.get_field("source_lang")
                : (req.form.has_field("source_language")
                       ? req.form.get_field("source_language")
                       : current_settings.value("source_lang", std::string("ja")));
            opts.source_language = pipeline::TextDetector::normalize_source_language(raw_lang);

            if (auto cf = parse_optional_float_field(req, "conf_threshold"); cf.has_value()) {
                opts.conf_threshold = cf;
            }
            if (auto nf = parse_optional_float_field(req, "nms_threshold"); nf.has_value()) {
                opts.nms_threshold = nf;
            }
            if (auto mf = parse_optional_float_field(req, "mask_threshold"); mf.has_value()) {
                opts.mask_threshold = mf;
            }

            apply_optional_nullable_threshold_field(req, "text_threshold", opts.text_threshold);
            apply_optional_nullable_threshold_field(req, "bubble_threshold", opts.bubble_threshold);
            apply_optional_nullable_threshold_field(req, "panel_threshold", opts.panel_threshold);

            if (req.form.has_field("detection_model")) {
                const std::string dm = util::trim_ascii(req.form.get_field("detection_model"));
                if (!dm.empty()) {
                    opts.detection_model = SettingsManager::normalize_detection_model(dm);
                    opts.allow_model_fallback = false;
                }
            } else if (req.form.has_field("detector_backend")) {
                const std::string db = util::trim_ascii(req.form.get_field("detector_backend"));
                if (!db.empty()) {
                    opts.detector_backend = db;
                    if (util::to_lower_ascii(db) != "auto") {
                        opts.detection_model = SettingsManager::normalize_detection_model(db);
                        opts.allow_model_fallback = false;
                    }
                }
            }

            if (req.form.has_field("bbox_padding") || req.form.has_field("box_padding")) {
                const std::string pad_str = util::trim_ascii(
                    req.form.has_field("bbox_padding") ? req.form.get_field("bbox_padding") : req.form.get_field("box_padding"));
                if (!pad_str.empty()) {
                    try {
                        opts.box_padding = std::max(0, std::min(64, std::stoi(pad_str)));
                    } catch (...) {
                        throw std::invalid_argument("Invalid integer for 'bbox_padding': '" + pad_str + "'");
                    }
                }
            }
            if (req.form.has_field("reading_order")) {
                const std::string ro = util::to_lower_ascii(util::trim_ascii(req.form.get_field("reading_order")));
                if (ro == "auto" || ro == "rtl" || ro == "ltr") {
                    opts.reading_order = ro;
                }
            }
            if (req.form.has_field("include_mask_base64")) {
                include_mask_base64 = parse_bool_param(req.form.get_field("include_mask_base64"), false);
            }
        } catch (const std::invalid_argument& ex) {
            send_json(res, {{"detail", ex.what()}}, 400);
            return;
        }

        std::string export_dir;
        if (req.form.has_field("export_dir")) {
            export_dir = util::trim_ascii(req.form.get_field("export_dir"));
        }

        std::string detector_precision = current_settings.value("detector_precision", std::string("balanced"));
        if (req.form.has_field("detector_precision")) {
            const std::string dp = util::trim_ascii(req.form.get_field("detector_precision"));
            if (!dp.empty()) {
                detector_precision = SettingsManager::normalize_detector_precision(dp);
            }
        } else if (req.has_param("detector_precision")) {
            const std::string dp = util::trim_ascii(req.get_param_value("detector_precision"));
            if (!dp.empty()) {
                detector_precision = SettingsManager::normalize_detector_precision(dp);
            }
        }

        // Auto-resolve Detector Engine v2:
        //   1. ./models/vellum-det-yolo11m-seg-1024-fp16/vellum-det-yolo11m-seg-1024-fp16.onnx (or -int8 on CPU-only)
        //   2. ./models/comic-text-detector/comictextdetector.pt.onnx
        const std::string det_selector = !opts.detection_model.empty() ? opts.detection_model : opts.detector_backend;
        const std::string sel_lower = util::to_lower_ascii(det_selector);

        auto find_yolo_model = [&](bool prefer_int8) -> std::optional<fs::path> {
            const std::array<const char*, 4> order = prefer_int8
                ? std::array<const char*, 4>{
                      "vellum-det-yolo11m-seg-1024-int8/vellum-det-yolo11m-seg-1024-int8.onnx",
                      "vellum-det-yolo11m-seg-1024-fp16/vellum-det-yolo11m-seg-1024-fp16.onnx",
                      "vellum-det-yolo11m-seg-1024-int8.onnx",
                      "vellum-det-yolo11m-seg-1024-fp16.onnx"}
                : std::array<const char*, 4>{
                      "vellum-det-yolo11m-seg-1024-fp16/vellum-det-yolo11m-seg-1024-fp16.onnx",
                      "vellum-det-yolo11m-seg-1024-int8/vellum-det-yolo11m-seg-1024-int8.onnx",
                      "vellum-det-yolo11m-seg-1024-fp16.onnx",
                      "vellum-det-yolo11m-seg-1024-int8.onnx"};
            std::vector<fs::path> roots{ctx.model_manager->models_dir()};
            if (ctx.model_manager->fallback_models_dir().has_value()) {
                roots.push_back(*ctx.model_manager->fallback_models_dir());
            }
            std::error_code ec;
            for (const char* fname : order) {
                for (const auto& root : roots) {
                    const fs::path candidate = root / util::utf8_to_wide(fname);
                    if (fs::is_regular_file(candidate, ec) && !ec && fs::file_size(candidate, ec) > 1024ULL * 1024ULL) {
                        return candidate;
                    }
                }
            }
            return std::nullopt;
        };

        const bool is_cpu_only = opts.force_cpu ||
            (pipeline::ModelManager::get_primary_provider(opts.force_cpu) == "CPUExecutionProvider");
        std::optional<fs::path> yolo_path;
        if (sel_lower.empty() || sel_lower == "auto" ||
            sel_lower.find("yolo") != std::string::npos) {
            yolo_path = find_yolo_model(is_cpu_only || sel_lower.find("int8") != std::string::npos);
        }

        vellum::detector::BackendType target_backend = vellum::detector::BackendType::Yolo11Seg;
        std::string resolved_model_path;
        if (yolo_path.has_value()) {
            target_backend = vellum::detector::BackendType::Yolo11Seg;
            resolved_model_path = util::path_to_utf8(*yolo_path);
        } else {
            const auto legacy_det = ctx.model_manager->resolve_detector_model(det_selector, opts.allow_model_fallback);
            if (!legacy_det.has_value()) {
                send_json(
                    res,
                    {{"detail",
                      "Requested detector ONNX weights ('" + det_selector +
                          "') are missing. Download or import local models via Settings -> Pipeline first."}},
                    503);
                return;
            }
            target_backend = vellum::detector::BackendType::LegacyCtd;
            resolved_model_path = util::path_to_utf8(legacy_det->model_path);
        }

        const BatchKeepAliveHint keep_hint = parse_batch_keep_alive(req);
        const bool want_auto_unload = opts.auto_unload;
        if (keep_hint.keep_alive.value_or(false)) {
            opts.auto_unload = false;
        }

        try {
            const std::string rgb_cache_key = AppContext::make_rgb_cache_key(
                upload.filename, upload.content.data(), upload.content.size());
            int img_w = 0;
            int img_h = 0;
            int img_c = 0;
            std::vector<uint8_t> cached_rgb;
            std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> rgb(nullptr, &stbi_image_free);
            std::vector<uint8_t> wic_rgb;
            const uint8_t* rgb_ptr = nullptr;
            if (ctx.get_cached_rgb(rgb_cache_key, cached_rgb, img_w, img_h) &&
                !cached_rgb.empty() && img_w > 0 && img_h > 0) {
                rgb_ptr = cached_rgb.data();
            } else {
                rgb.reset(stbi_load_from_memory(
                    reinterpret_cast<const stbi_uc*>(upload.content.data()),
                    static_cast<int>(upload.content.size()),
                    &img_w, &img_h, &img_c, 3));
                rgb_ptr = rgb.get();
                if (!rgb_ptr || img_w <= 0 || img_h <= 0) {
                    rgb.reset();
                    if (util::decode_image_wic(
                            reinterpret_cast<const uint8_t*>(upload.content.data()),
                            upload.content.size(),
                            3,
                            wic_rgb,
                            img_w,
                            img_h) &&
                        !wic_rgb.empty() && img_w > 0 && img_h > 0) {
                        rgb_ptr = wic_rgb.data();
                    }
                }
                if (rgb_ptr && img_w > 0 && img_h > 0) {
                    ctx.put_cached_rgb(rgb_cache_key, rgb_ptr, img_w, img_h);
                }
            }
            if (!rgb_ptr || img_w <= 0 || img_h <= 0) {
                const char* stbi_err = stbi_failure_reason();
                const bool looks_webp = util::is_webp_bytes(
                    reinterpret_cast<const uint8_t*>(upload.content.data()),
                    upload.content.size());
                const std::string detail = std::string("Failed to decode uploaded image bytes (") +
                    (stbi_err ? stbi_err : "unrecognized/corrupt format") +
                    (looks_webp ? "; WebP WIC fallback failed" : "; WIC fallback failed") + ").";
                send_json(res, {{"detail", detail}}, 400);
                return;
            }

            // #7: Fast Shannon Entropy Blank-Page Guard before invoking GPU ONNX
            bool skip_blank_pages = false;
            if (req.form.has_field("skip_blank_pages")) {
                skip_blank_pages = parse_bool_param(req.form.get_field("skip_blank_pages"), false);
            } else if (req.has_param("skip_blank_pages")) {
                skip_blank_pages = parse_bool_param(req.get_param_value("skip_blank_pages"), false);
            }
            if (skip_blank_pages) {
                const float page_entropy = pipeline::math_nlp::computeBlankPageEntropy(rgb_ptr, img_w, img_h);
                if (page_entropy < 0.22f) {
                    const uint64_t phash = pipeline::math_nlp::computeDctPHash64(rgb_ptr, img_w, img_h);
                    send_json(res, {
                        {"skipped", true},
                        {"reason", "blank_page"},
                        {"entropy", std::round(static_cast<double>(page_entropy) * 10000.0) / 10000.0},
                        {"phash", pipeline::math_nlp::formatPHashHex(phash)},
                        {"width", img_w},
                        {"height", img_h},
                        {"count", 0},
                        {"bubbles", json::array()},
                        {"blocks", json::array()},
                        {"panels", json::array()},
                    });
                    return;
                }
            }

            vellum::detector::DetectorConfig v2_cfg;
            v2_cfg.model_path = resolved_model_path;
            v2_cfg.backend = target_backend;
            v2_cfg.force_cpu = opts.force_cpu;
            v2_cfg.keep_session_alive = !opts.auto_unload;
            v2_cfg.export_dir = export_dir;
            v2_cfg.enable_adaptive_tiling = current_settings.value("enable_adaptive_tiling", true);
            v2_cfg.enable_cv_style_detect = current_settings.value("enable_cv_style_detect", true);
            v2_cfg.enable_waist_cut = current_settings.value("enable_waist_cut", true);
            v2_cfg.auto_deskew_scans = current_settings.value("auto_deskew_scans", false);
            v2_cfg.precision = vellum::detector::parse_detector_precision(detector_precision);
            int extreme_sensitivity = std::clamp(current_settings.value("extreme_balloon_sensitivity", 50), 0, 100);
            if (req.form.has_field("extreme_balloon_sensitivity")) {
                try {
                    extreme_sensitivity = std::clamp(std::stoi(util::trim_ascii(req.form.get_field("extreme_balloon_sensitivity"))), 0, 100);
                } catch (...) {}
            } else if (req.has_param("extreme_balloon_sensitivity")) {
                try {
                    extreme_sensitivity = std::clamp(std::stoi(util::trim_ascii(req.get_param_value("extreme_balloon_sensitivity"))), 0, 100);
                } catch (...) {}
            }
            v2_cfg.extreme_balloon_sensitivity = extreme_sensitivity;
            v2_cfg.sfx_suppress_iou = static_cast<float>(current_settings.value("sfx_suppress_iou", 0.60));
            if (current_settings.contains("whisper_threshold") && current_settings["whisper_threshold"].is_number()) {
                v2_cfg.class_thresholds[static_cast<size_t>(vellum::detector::ClassId::WhisperBubble)] =
                    current_settings["whisper_threshold"].get<float>();
            }
            if (current_settings.contains("borderless_threshold") && current_settings["borderless_threshold"].is_number()) {
                v2_cfg.class_thresholds[static_cast<size_t>(vellum::detector::ClassId::BorderlessDialogue)] =
                    current_settings["borderless_threshold"].get<float>();
            }
            if (opts.reading_order == "ltr") {
                v2_cfg.reading_direction = vellum::detector::ReadingDirection::LTR;
            } else if (opts.reading_order == "rtl") {
                v2_cfg.reading_direction = vellum::detector::ReadingDirection::RTL;
            } else {
                v2_cfg.reading_direction = (opts.source_language == "ja")
                    ? vellum::detector::ReadingDirection::RTL
                    : vellum::detector::ReadingDirection::LTR;
            }
            if (opts.nms_threshold.has_value()) {
                v2_cfg.nms_iou_threshold = *opts.nms_threshold;
            }
            if (opts.conf_threshold.has_value()) {
                v2_cfg.class_thresholds[0] = *opts.conf_threshold;
            } else if (opts.text_threshold.has_value()) {
                v2_cfg.class_thresholds[0] = *opts.text_threshold;
            }
            if (opts.bubble_threshold.has_value()) {
                v2_cfg.class_thresholds[0] = *opts.bubble_threshold;
            }
            if (opts.panel_threshold.has_value()) {
                v2_cfg.class_thresholds[static_cast<size_t>(vellum::detector::ClassId::Panel)] = *opts.panel_threshold;
            }

            ctx.cancel_pending_unload();
            vellum::detector::PageDetectionResult v2_res;
            {
                std::lock_guard<std::mutex> lock(ctx.inference_mutex);
                const uint64_t vram_tight_mb = keep_hint.keep_alive.value_or(false) ? 1280ULL : 2560ULL;
                if (pipeline::is_vram_tight(vram_tight_mb)) {
                    if (ctx.ocr_engine) ctx.ocr_engine->unload();
                    if (ctx.inpainter) ctx.inpainter->unload();
                }
                if (!ctx.detector_v2 || ctx.detector_v2_backend != target_backend) {
                    if (ctx.detector_v2) {
                        ctx.detector_v2->unload();
                    }
                    ctx.detector_v2 = vellum::detector::DetectorFactory::create(target_backend);
                    ctx.detector_v2_backend = target_backend;
                }
                const auto t_load0 = std::chrono::steady_clock::now();
                ctx.detector_v2->load(v2_cfg);
                const auto t_run0 = std::chrono::steady_clock::now();
                v2_res = vellum::detector::AdaptiveTiler::detectPage(
                    *ctx.detector_v2, rgb_ptr, img_w, img_h, upload.filename, v2_cfg);
                const auto t_run1 = std::chrono::steady_clock::now();
                const double det_load_ms = std::chrono::duration<double, std::milli>(t_run0 - t_load0).count();
                const double det_run_ms = std::chrono::duration<double, std::milli>(t_run1 - t_run0).count();
                std::fprintf(stderr, "[STAGE-TIMING] stage=detect load_ms=%.1f run_ms=%.1f\n", det_load_ms, det_run_ms);

                // Active Hybrid Fusion (YOLO11m-Seg + ComicTextDetector):
                // Whenever comictextdetector.pt.onnx exists and detector_precision != "fast",
                // run ComicTextDetector alongside YOLO11m-Seg on EVERY page for:
                //   1) Dual-Threshold Whisper/Cloud Rescue (0.12 <= conf < 0.25 confirmed by CTD IoA >= 0.35)
                //   2) Multi-Cluster Waist-Cutting (split merged masks enclosing >= 2 distinct CTD clusters)
                //   3) Unmatched Extreme-Balloon Rescue (NarrationBox / SpeechBubble / BorderlessDialogue)
                //      with artistic SFX suppression (SfxIgnore overlap >= 0.45 or multi-angle stroke scatter).
                const bool ctd_installed =
                    ctx.model_manager->resolve_detector_model("comic-text-detector", false).has_value();
                // 0 (Off): standard YOLO11m-Seg only (no CTD fusion).
                // >= 50 (Balanced+): Active Hybrid Fusion (YOLO11m-Seg + ComicTextDetector) on every page.
                const bool run_active_hybrid =
                    (target_backend == vellum::detector::BackendType::Yolo11Seg) &&
                    ctx.detector && ctd_installed &&
                    (v2_cfg.extreme_balloon_sensitivity >= 50);

                if (run_active_hybrid) {
                    try {
                        pipeline::DetectionOptions ctd_opts = opts;
                        ctd_opts.detection_model = "comic-text-detector";
                        ctd_opts.detector_backend = "ctd";
                        ctd_opts.allow_model_fallback = false;
                        ctd_opts.auto_unload = !keep_hint.keep_alive.value_or(false);
                        const auto ctd_res = ctx.detector->detect_rgb(rgb_ptr, img_w, img_h, ctd_opts);

                        auto lumaAt = [rgb_ptr, img_w, img_h](int x, int y) noexcept -> int {
                            const int cx = std::clamp(x, 0, img_w - 1);
                            const int cy = std::clamp(y, 0, img_h - 1);
                            const size_t off = (static_cast<size_t>(cy) * static_cast<size_t>(img_w) +
                                                static_cast<size_t>(cx)) * 3ULL;
                            return (77 * static_cast<int>(rgb_ptr[off]) +
                                    150 * static_cast<int>(rgb_ptr[off + 1]) +
                                    29 * static_cast<int>(rgb_ptr[off + 2])) >> 8;
                        };

                        auto boxIoU = [](const vellum::detector::BBox& a, const vellum::detector::BBox& b) noexcept -> float {
                            const float ix1 = std::max(a.x1, b.x1);
                            const float iy1 = std::max(a.y1, b.y1);
                            const float ix2 = std::min(a.x2, b.x2);
                            const float iy2 = std::min(a.y2, b.y2);
                            if (ix2 <= ix1 || iy2 <= iy1) return 0.0f;
                            const float inter = (ix2 - ix1) * (iy2 - iy1);
                            return inter / std::max(1.0f, a.area() + b.area() - inter);
                        };

                        auto boxIoA = [](const vellum::detector::BBox& inner, const vellum::detector::BBox& outer) noexcept -> float {
                            const float ix1 = std::max(inner.x1, outer.x1);
                            const float iy1 = std::max(inner.y1, outer.y1);
                            const float ix2 = std::min(inner.x2, outer.x2);
                            const float iy2 = std::min(inner.y2, outer.y2);
                            if (ix2 <= ix1 || iy2 <= iy1) return 0.0f;
                            return ((ix2 - ix1) * (iy2 - iy1)) / std::max(1.0f, inner.area());
                        };

                        // Collect valid CTD text boxes
                        struct CtdBoxInfo {
                            vellum::detector::BBox bbox;
                            vellum::detector::BBox safe_bbox;
                            float confidence = 0.0f;
                        };
                        std::vector<CtdBoxInfo> ctd_boxes;
                        ctd_boxes.reserve(ctd_res.bubbles.size());
                        for (const auto& cb : ctd_res.bubbles) {
                            vellum::detector::BBox b{
                                static_cast<float>(cb.bbox[0]),
                                static_cast<float>(cb.bbox[1]),
                                static_cast<float>(cb.bbox[2]),
                                static_cast<float>(cb.bbox[3])};
                            if (!b.is_valid() || b.width() < 10.0f || b.height() < 10.0f) continue;
                            vellum::detector::BBox sb{
                                static_cast<float>(cb.safe_bbox[0]),
                                static_cast<float>(cb.safe_bbox[1]),
                                static_cast<float>(cb.safe_bbox[2]),
                                static_cast<float>(cb.safe_bbox[3])};
                            ctd_boxes.push_back(CtdBoxInfo{b, sb.is_valid() ? sb : b, cb.confidence});
                        }

                        bool detections_modified = false;

                        // (A) Dual-Threshold Whisper/Cloud Rescue Gate:
                        // Keep low-confidence YOLO11m-Seg candidates (0.12 <= conf < 0.25) whenever
                        // a CTD text box overlaps inside them (IoA >= 0.35); prune unconfirmed
                        // very-low-conf (< 0.22) background candidates to prevent empty FPs.
                        {
                            std::vector<vellum::detector::BubbleDetection> gated;
                            gated.reserve(v2_res.detections.size());
                            for (auto& d : v2_res.detections) {
                                if (vellum::detector::is_dialogue_class(d.class_id) && d.confidence < 0.25f) {
                                    bool ctd_confirmed = false;
                                    for (const auto& cb : ctd_boxes) {
                                        if (boxIoA(cb.bbox, d.bbox) >= 0.35f || boxIoA(d.bbox, cb.bbox) >= 0.35f) {
                                            ctd_confirmed = true;
                                            break;
                                        }
                                    }
                                    if (ctd_confirmed) {
                                        d.confidence = std::max(d.confidence, 0.26f);
                                        gated.push_back(std::move(d));
                                    } else if (d.confidence >= 0.22f) {
                                        gated.push_back(std::move(d));
                                    } else {
                                        detections_modified = true;
                                    }
                                } else {
                                    gated.push_back(std::move(d));
                                }
                            }
                            v2_res.detections = std::move(gated);
                        }

                        // (B) Multi-Cluster Waist-Cutting (CTD-Guided):
                        // If a single merged YOLO11m-Seg mask encloses >= 2 distinct non-overlapping
                        // CTD text clusters (IoA >= 0.40), split into separate lobe detections.
                        {
                            std::vector<vellum::detector::BubbleDetection> split_out;
                            split_out.reserve(v2_res.detections.size() + 4);
                            for (auto& d : v2_res.detections) {
                                if (!vellum::detector::is_dialogue_class(d.class_id) ||
                                    !v2_cfg.enable_waist_cut ||
                                    d.mask.empty() ||
                                    (d.bbox.width() < 60.0f && d.bbox.height() < 60.0f)) {
                                    split_out.push_back(std::move(d));
                                    continue;
                                }

                                std::vector<const CtdBoxInfo*> enclosed;
                                for (const auto& cb : ctd_boxes) {
                                    if (boxIoA(cb.bbox, d.bbox) >= 0.35f) {
                                        bool overlaps_existing_cluster = false;
                                        for (const auto* prev : enclosed) {
                                            if (boxIoU(cb.bbox, prev->bbox) >= 0.55f) {
                                                overlaps_existing_cluster = true;
                                                break;
                                            }
                                        }
                                        if (!overlaps_existing_cluster) {
                                            enclosed.push_back(&cb);
                                        }
                                    }
                                }

                                // Require distinct spatial separation between cluster centroids
                                bool has_separated_clusters = false;
                                if (enclosed.size() >= 2) {
                                    for (size_t a = 0; a < enclosed.size() && !has_separated_clusters; ++a) {
                                        for (size_t b = a + 1; b < enclosed.size(); ++b) {
                                            const float dx = enclosed[a]->bbox.cx() - enclosed[b]->bbox.cx();
                                            const float dy = enclosed[a]->bbox.cy() - enclosed[b]->bbox.cy();
                                            const float dist = std::sqrt(dx * dx + dy * dy);
                                            const float min_sep = 0.22f * std::min(d.bbox.width(), d.bbox.height());
                                            if (dist >= std::max(18.0f, min_sep)) {
                                                has_separated_clusters = true;
                                                break;
                                            }
                                        }
                                    }
                                }

                                if (enclosed.size() < 2 || !has_separated_clusters) {
                                    split_out.push_back(std::move(d));
                                    continue;
                                }

                                // Partition d.mask pixels across enclosed CTD clusters (Voronoi waist cut)
                                const size_t kClusters = enclosed.size();
                                const int mw = d.mask.width;
                                const int mh = d.mask.height;
                                std::vector<int> c_min_x(kClusters, mw), c_min_y(kClusters, mh);
                                std::vector<int> c_max_x(kClusters, -1), c_max_y(kClusters, -1);
                                std::vector<int> pixel_owner(static_cast<size_t>(mw) * static_cast<size_t>(mh), -1);

                                for (int y = 0; y < mh; ++y) {
                                    const int gy = d.mask.offset_y + y;
                                    const size_t row = static_cast<size_t>(y) * static_cast<size_t>(mw);
                                    for (int x = 0; x < mw; ++x) {
                                        if (d.mask.data[row + static_cast<size_t>(x)] == 0) continue;
                                        const int gx = d.mask.offset_x + x;
                                        int best_k = 0;
                                        float best_d2 = 1e30f;
                                        for (size_t k = 0; k < kClusters; ++k) {
                                            const auto& cb = enclosed[k]->bbox;
                                            const float px = std::clamp(static_cast<float>(gx), cb.x1, cb.x2);
                                            const float py = std::clamp(static_cast<float>(gy), cb.y1, cb.y2);
                                            const float dx = static_cast<float>(gx) - px;
                                            const float dy = static_cast<float>(gy) - py;
                                            const float d2 = dx * dx + dy * dy;
                                            if (d2 < best_d2) {
                                                best_d2 = d2;
                                                best_k = static_cast<int>(k);
                                            }
                                        }
                                        pixel_owner[row + static_cast<size_t>(x)] = best_k;
                                        c_min_x[static_cast<size_t>(best_k)] = std::min(c_min_x[static_cast<size_t>(best_k)], x);
                                        c_max_x[static_cast<size_t>(best_k)] = std::max(c_max_x[static_cast<size_t>(best_k)], x);
                                        c_min_y[static_cast<size_t>(best_k)] = std::min(c_min_y[static_cast<size_t>(best_k)], y);
                                        c_max_y[static_cast<size_t>(best_k)] = std::max(c_max_y[static_cast<size_t>(best_k)], y);
                                    }
                                }

                                int valid_children = 0;
                                std::vector<vellum::detector::BubbleDetection> children;
                                children.reserve(kClusters);
                                for (size_t k = 0; k < kClusters; ++k) {
                                    if (c_max_x[k] <= c_min_x[k] + 8 || c_max_y[k] <= c_min_y[k] + 8) continue;
                                    vellum::detector::BubbleDetection child = d;
                                    const int cw = c_max_x[k] - c_min_x[k] + 1;
                                    const int ch = c_max_y[k] - c_min_y[k] + 1;
                                    child.mask.offset_x = d.mask.offset_x + c_min_x[k];
                                    child.mask.offset_y = d.mask.offset_y + c_min_y[k];
                                    child.mask.width = cw;
                                    child.mask.height = ch;
                                    child.mask.data.assign(static_cast<size_t>(cw) * static_cast<size_t>(ch), 0);
                                    double area_px = 0.0;
                                    for (int cy = 0; cy < ch; ++cy) {
                                        const size_t srow = static_cast<size_t>(c_min_y[k] + cy) * static_cast<size_t>(mw);
                                        const size_t drow = static_cast<size_t>(cy) * static_cast<size_t>(cw);
                                        for (int cx = 0; cx < cw; ++cx) {
                                            if (pixel_owner[srow + static_cast<size_t>(c_min_x[k] + cx)] == static_cast<int>(k)) {
                                                child.mask.data[drow + static_cast<size_t>(cx)] = 255;
                                                area_px += 1.0;
                                            }
                                        }
                                    }
                                    child.mask.area_px = area_px;
                                    child.mask.polygon.clear();
                                    child.room_polygon.clear();
                                    child.bbox = vellum::detector::BBox{
                                        static_cast<float>(child.mask.offset_x),
                                        static_cast<float>(child.mask.offset_y),
                                        static_cast<float>(child.mask.offset_x + cw),
                                        static_cast<float>(child.mask.offset_y + ch)
                                    };
                                    child.bbox_norm = vellum::detector::BBox{
                                        child.bbox.x1 / static_cast<float>(img_w),
                                        child.bbox.y1 / static_cast<float>(img_h),
                                        child.bbox.x2 / static_cast<float>(img_w),
                                        child.bbox.y2 / static_cast<float>(img_h)
                                    };
                                    const vellum::detector::BBox mask_safe =
                                        vellum::detector::computeSafeBBox(child.bbox, child.mask);
                                    const vellum::detector::BBox& ctd_safe = enclosed[k]->safe_bbox;
                                    child.safe_bbox = vellum::detector::BBox{
                                        std::clamp(std::min(mask_safe.x1, ctd_safe.x1), child.bbox.x1, child.bbox.x2),
                                        std::clamp(std::min(mask_safe.y1, ctd_safe.y1), child.bbox.y1, child.bbox.y2),
                                        std::clamp(std::max(mask_safe.x2, ctd_safe.x2), child.bbox.x1, child.bbox.x2),
                                        std::clamp(std::max(mask_safe.y2, ctd_safe.y2), child.bbox.y1, child.bbox.y2)
                                    };
                                    children.push_back(std::move(child));
                                    ++valid_children;
                                }

                                if (valid_children >= 2) {
                                    // Run cv_geometry multi-cluster waist-cutting / watershed room polygons
                                    // immediately on the split lobes so each lobe gets its own distinct room_polygon.
                                    std::vector<vellum::detector::RoomSeedBlock> split_seeds;
                                    std::vector<vellum::detector::RectI> split_rects;
                                    split_seeds.reserve(children.size());
                                    split_rects.reserve(children.size());
                                    for (size_t ci = 0; ci < children.size(); ++ci) {
                                        vellum::detector::RoomSeedBlock seed;
                                        seed.block_index = static_cast<int>(ci);
                                        seed.bbox = vellum::detector::RectI{
                                            static_cast<int>(std::floor(children[ci].safe_bbox.x1)),
                                            static_cast<int>(std::floor(children[ci].safe_bbox.y1)),
                                            static_cast<int>(std::ceil(children[ci].safe_bbox.x2)),
                                            static_cast<int>(std::ceil(children[ci].safe_bbox.y2))
                                        }.clamped(img_w, img_h);
                                        split_seeds.push_back(seed);
                                        split_rects.push_back(vellum::detector::RectI{
                                            static_cast<int>(std::floor(children[ci].bbox.x1)),
                                            static_cast<int>(std::floor(children[ci].bbox.y1)),
                                            static_cast<int>(std::ceil(children[ci].bbox.x2)),
                                            static_cast<int>(std::ceil(children[ci].bbox.y2))
                                        }.clamped(img_w, img_h));
                                    }
                                    const auto lobe_polys = vellum::detector::computePageRoomPolygons(
                                        rgb_ptr, img_w, img_h, split_seeds, split_rects, nullptr, true);
                                    for (size_t ci = 0; ci < children.size() && ci < lobe_polys.size(); ++ci) {
                                        if (lobe_polys[ci].size() >= 4) {
                                            children[ci].room_polygon = lobe_polys[ci];
                                        }
                                    }
                                    for (auto& ch : children) {
                                        split_out.push_back(std::move(ch));
                                    }
                                    detections_modified = true;
                                } else {
                                    split_out.push_back(std::move(d));
                                }
                            }
                            v2_res.detections = std::move(split_out);
                        }

                        // (C) Unmatched Extreme-Balloon Rescue:
                        // Rescue any CTD text box NOT covered by a YOLO11m-Seg bubble (IoU < 0.22 and IoA < 0.35),
                        // classifying into NarrationBox / SpeechBubble / BorderlessDialogue while suppressing
                        // artistic SFX (SfxIgnore overlap >= 0.45 or extreme multi-angle stroke scatter).
                        auto classifyAndFilterCtdBox = [&](const vellum::detector::BBox& b,
                                                           vellum::detector::ClassId& out_cls) -> bool {
                            // 1. Suppress if overlapping YOLO SfxIgnore >= 0.45
                            for (const auto& existing : v2_res.detections) {
                                if (existing.class_id != vellum::detector::ClassId::SfxIgnore) continue;
                                if (boxIoA(b, existing.bbox) >= 0.45f || boxIoU(b, existing.bbox) >= 0.45f) {
                                    return false;
                                }
                            }

                            const int x1 = std::clamp(static_cast<int>(std::floor(b.x1)), 0, img_w - 1);
                            const int y1 = std::clamp(static_cast<int>(std::floor(b.y1)), 0, img_h - 1);
                            const int x2 = std::clamp(static_cast<int>(std::ceil(b.x2)), x1 + 1, img_w);
                            const int y2 = std::clamp(static_cast<int>(std::ceil(b.y2)), y1 + 1, img_h);
                            const int bw = x2 - x1;
                            const int bh = y2 - y1;

                            // Compute interior local background median
                            std::array<int, 256> hist{};
                            int samp_cnt = 0;
                            const int step = std::max(1, std::max(bw, bh) / 48);
                            for (int y = y1; y < y2; y += step) {
                                for (int x = x1; x < x2; x += step) {
                                    ++hist[static_cast<size_t>(lumaAt(x, y))];
                                    ++samp_cnt;
                                }
                            }
                            int bg_med = 220;
                            if (samp_cnt > 0) {
                                int acc = 0;
                                const int half = samp_cnt / 2;
                                for (int v = 0; v < 256; ++v) {
                                    acc += hist[static_cast<size_t>(v)];
                                    if (acc >= half) { bg_med = v; break; }
                                }
                            }

                            // Check for straight horizontal & vertical box border lines in expanded margin (NarrationBox)
                            const int pad = std::clamp(std::min(bw, bh) / 4, 4, 18);
                            const int ex1 = std::max(0, x1 - pad);
                            const int ey1 = std::max(0, y1 - pad);
                            const int ex2 = std::min(img_w - 1, x2 + pad);
                            const int ey2 = std::min(img_h - 1, y2 + pad);

                            auto hasDarkHorizLine = [&](int ys, int ye) -> bool {
                                const int span = std::max(1, x2 - x1);
                                for (int y = ys; y <= ye; ++y) {
                                    int dark = 0;
                                    for (int x = x1; x < x2; ++x) {
                                        if (lumaAt(x, y) < 85) ++dark;
                                    }
                                    if (static_cast<float>(dark) / static_cast<float>(span) >= 0.72f) return true;
                                }
                                return false;
                            };
                            auto hasDarkVertLine = [&](int xs, int xe) -> bool {
                                const int span = std::max(1, y2 - y1);
                                for (int x = xs; x <= xe; ++x) {
                                    int dark = 0;
                                    for (int y = y1; y < y2; ++y) {
                                        if (lumaAt(x, y) < 85) ++dark;
                                    }
                                    if (static_cast<float>(dark) / static_cast<float>(span) >= 0.72f) return true;
                                }
                                return false;
                            };

                            const bool top_line = hasDarkHorizLine(ey1, std::min(img_h - 1, y1 + 4));
                            const bool bot_line = hasDarkHorizLine(std::max(0, y2 - 4), ey2);
                            const bool left_line = hasDarkVertLine(ex1, std::min(img_w - 1, x1 + 4));
                            const bool right_line = hasDarkVertLine(std::max(0, x2 - 4), ex2);
                            const int box_sides = (top_line ? 1 : 0) + (bot_line ? 1 : 0) +
                                                  (left_line ? 1 : 0) + (right_line ? 1 : 0);

                            if (box_sides >= 3) {
                                out_cls = vellum::detector::ClassId::NarrationBox;
                                return true;
                            }

                            // Check if surrounded by a closed/radial white or solid black core (SpeechBubble)
                            const bool is_white_core = (bg_med >= 215);
                            const bool is_black_core = (bg_med <= 75);
                            if (is_white_core || is_black_core) {
                                // Check if outer ring contrasts with core (bubble over gray/art)
                                int ring_contrast = 0, ring_tot = 0;
                                const int rpad = std::clamp(std::min(bw, bh) / 3, 8, 28);
                                const int rx1 = std::max(0, x1 - rpad);
                                const int ry1 = std::max(0, y1 - rpad);
                                const int rx2 = std::min(img_w - 1, x2 + rpad);
                                const int ry2 = std::min(img_h - 1, y2 + rpad);
                                for (int x = rx1; x <= rx2; x += std::max(1, (rx2 - rx1) / 16)) {
                                    if (std::abs(lumaAt(x, ry1) - bg_med) >= 35) ++ring_contrast;
                                    if (std::abs(lumaAt(x, ry2) - bg_med) >= 35) ++ring_contrast;
                                    ring_tot += 2;
                                }
                                for (int y = ry1; y <= ry2; y += std::max(1, (ry2 - ry1) / 16)) {
                                    if (std::abs(lumaAt(rx1, y) - bg_med) >= 35) ++ring_contrast;
                                    if (std::abs(lumaAt(rx2, y) - bg_med) >= 35) ++ring_contrast;
                                    ring_tot += 2;
                                }
                                if (ring_tot > 0 && static_cast<float>(ring_contrast) / static_cast<float>(ring_tot) >= 0.30f) {
                                    out_cls = vellum::detector::ClassId::SpeechBubble;
                                    return true;
                                }
                            }

                            // Unenclosed region over background: suppress artistic SFX with extreme
                            // multi-angle stroke scatter (diagonal gradient dominance + thick/irregular strokes).
                            int axial_edges = 0;
                            int diag_edges = 0;
                            int ink_px = 0;
                            int tot_px = 0;
                            const int gstep = std::max(1, std::max(bw, bh) / 64);
                            for (int y = y1 + gstep; y < y2 - gstep; y += gstep) {
                                for (int x = x1 + gstep; x < x2 - gstep; x += gstep) {
                                    const int c = lumaAt(x, y);
                                    ++tot_px;
                                    if (std::abs(c - bg_med) >= 45) ++ink_px;
                                    const int gx = lumaAt(x + gstep, y) - lumaAt(x - gstep, y);
                                    const int gy = lumaAt(x, y + gstep) - lumaAt(x, y - gstep);
                                    const int agx = std::abs(gx);
                                    const int agy = std::abs(gy);
                                    const int mag = agx + agy;
                                    if (mag < 60) continue;
                                    // Diagonal edge when both |gx| and |gy| are comparable (ratio >= 0.45)
                                    const int mn = std::min(agx, agy);
                                    const int mx = std::max(agx, agy);
                                    if (mx > 0 && static_cast<float>(mn) / static_cast<float>(mx) >= 0.48f) {
                                        ++diag_edges;
                                    } else {
                                        ++axial_edges;
                                    }
                                }
                            }
                            const int total_edges = axial_edges + diag_edges;
                            const float diag_ratio = (total_edges > 0)
                                ? (static_cast<float>(diag_edges) / static_cast<float>(total_edges))
                                : 0.0f;
                            const float ink_frac = (tot_px > 0)
                                ? (static_cast<float>(ink_px) / static_cast<float>(tot_px))
                                : 0.0f;
                            // Artistic SFX over gray/screentone has strongly diagonal/jagged strokes
                            // (diag_ratio >= 0.56) or massive solid-fill ink (>= 0.48) without a bubble border.
                            if (total_edges >= 20 && (diag_ratio >= 0.56f || (diag_ratio >= 0.46f && ink_frac >= 0.28f))) {
                                return false;
                            }

                            // Suppress large mostly-empty background blobs (interior_ink_ratio < 0.008 with < 2
                            // distinct character columns) and oversized decorative title calligraphy
                            // (estimated_font_size > 0.048 * image_width) from triggering OCR hallucinations.
                            if (ink_frac < 0.008f) {
                                const int col_bins = std::clamp(bw / std::max(1, gstep), 1, 64);
                                std::vector<int> col_ink(static_cast<size_t>(col_bins), 0);
                                for (int y = y1 + gstep; y < y2 - gstep; y += gstep) {
                                    for (int x = x1 + gstep; x < x2 - gstep; x += gstep) {
                                        if (std::abs(lumaAt(x, y) - bg_med) >= 45) {
                                            const int bi = std::clamp(((x - x1) * col_bins) / std::max(1, bw), 0, col_bins - 1);
                                            ++col_ink[static_cast<size_t>(bi)];
                                        }
                                    }
                                }
                                int distinct_cols = 0;
                                bool in_col = false;
                                for (int bi = 0; bi < col_bins; ++bi) {
                                    if (col_ink[static_cast<size_t>(bi)] > 0) {
                                        if (!in_col) { ++distinct_cols; in_col = true; }
                                    } else {
                                        in_col = false;
                                    }
                                }
                                if (distinct_cols < 2) {
                                    return false;
                                }
                            }
                            if (static_cast<float>(std::min(bw, bh)) > 0.048f * static_cast<float>(img_w)) {
                                const vellum::detector::RectI title_rect{x1, y1, x2, y2};
                                const bool is_vert_box = (bh > static_cast<int>(bw * 1.15));
                                const auto typo = vellum::detector::analyzeBlockTypographyFromBox(
                                    rgb_ptr, img_w, img_h, title_rect, is_vert_box, false, nullptr, nullptr);
                                if (typo.valid && typo.estimated_font_size > 0.048f * static_cast<float>(img_w)) {
                                    return false;
                                }
                            }

                            // For BorderlessDialogue (no enclosing bubble wall):
                            // Require >= 2 distinct connected ink components (rejecting isolated 1-character
                            // hand-drawn SFX like `あ`/`っ`) AND interior 3D RGB stddev >= 14 with stroke
                            // pixel ratio >= 1.5% (rejecting blank clothing-fold shading patches).
                            {
                                const int gw = std::clamp(bw / std::max(1, gstep), 4, 64);
                                const int gh = std::clamp(bh / std::max(1, gstep), 4, 64);
                                const size_t gtot = static_cast<size_t>(gw) * static_cast<size_t>(gh);
                                std::vector<uint8_t> g_ink(gtot, 0);
                                double sum_r = 0.0, sum_g = 0.0, sum_b = 0.0;
                                double sq_r = 0.0, sq_g = 0.0, sq_b = 0.0;
                                std::array<int, 256> rh{}, gh_arr{}, bh_arr{};
                                for (int gy = 0; gy < gh; ++gy) {
                                    const int sy = std::min(y2 - 1, y1 + (gy * bh) / gh);
                                    const size_t srow = static_cast<size_t>(sy) * static_cast<size_t>(img_w) * 3ULL;
                                    for (int gx = 0; gx < gw; ++gx) {
                                        const int sx = std::min(x2 - 1, x1 + (gx * bw) / gw);
                                        const size_t off = srow + static_cast<size_t>(sx) * 3ULL;
                                        const int r = rgb_ptr[off + 0];
                                        const int g = rgb_ptr[off + 1];
                                        const int bl = rgb_ptr[off + 2];
                                        ++rh[static_cast<size_t>(r)];
                                        ++gh_arr[static_cast<size_t>(g)];
                                        ++bh_arr[static_cast<size_t>(bl)];
                                        sum_r += r; sum_g += g; sum_b += bl;
                                        sq_r += static_cast<double>(r) * r;
                                        sq_g += static_cast<double>(g) * g;
                                        sq_b += static_cast<double>(bl) * bl;
                                    }
                                }
                                const double inv_n = 1.0 / static_cast<double>(gtot);
                                const double var_r = std::max(0.0, sq_r * inv_n - (sum_r * inv_n) * (sum_r * inv_n));
                                const double var_g = std::max(0.0, sq_g * inv_n - (sum_g * inv_n) * (sum_g * inv_n));
                                const double var_b = std::max(0.0, sq_b * inv_n - (sum_b * inv_n) * (sum_b * inv_n));
                                const double rgb_stddev = std::sqrt(var_r + var_g + var_b);
                                if (rgb_stddev < 14.0) {
                                    return false;
                                }
                                auto medOf = [gtot](const std::array<int, 256>& h) -> int {
                                    size_t acc = 0;
                                    const size_t half = gtot / 2;
                                    for (int v = 0; v < 256; ++v) {
                                        acc += static_cast<size_t>(h[static_cast<size_t>(v)]);
                                        if (acc >= half) return v;
                                    }
                                    return 255;
                                };
                                const int mr = medOf(rh), mg = medOf(gh_arr), mb = medOf(bh_arr);
                                int stroke_cnt = 0;
                                for (int gy = 0; gy < gh; ++gy) {
                                    const int sy = std::min(y2 - 1, y1 + (gy * bh) / gh);
                                    const size_t srow = static_cast<size_t>(sy) * static_cast<size_t>(img_w) * 3ULL;
                                    for (int gx = 0; gx < gw; ++gx) {
                                        const int sx = std::min(x2 - 1, x1 + (gx * bw) / gw);
                                        const size_t off = srow + static_cast<size_t>(sx) * 3ULL;
                                        const int dr = static_cast<int>(rgb_ptr[off + 0]) - mr;
                                        const int dg = static_cast<int>(rgb_ptr[off + 1]) - mg;
                                        const int db = static_cast<int>(rgb_ptr[off + 2]) - mb;
                                        if (dr * dr + dg * dg + db * db > 38 * 38) {
                                            g_ink[static_cast<size_t>(gy) * static_cast<size_t>(gw) + static_cast<size_t>(gx)] = 1;
                                            ++stroke_cnt;
                                        }
                                    }
                                }
                                const float stroke_ratio = static_cast<float>(stroke_cnt) / static_cast<float>(gtot);
                                if (stroke_ratio < 0.015f) {
                                    return false;
                                }
                                std::vector<uint8_t> vis(gtot, 0);
                                std::vector<int> q;
                                q.reserve(128);
                                int distinct_comps = 0;
                                static constexpr int kDx8[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
                                static constexpr int kDy8[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
                                for (int gy = 0; gy < gh; ++gy) {
                                    for (int gx = 0; gx < gw; ++gx) {
                                        const int sidx = gy * gw + gx;
                                        if (!g_ink[static_cast<size_t>(sidx)] || vis[static_cast<size_t>(sidx)]) continue;
                                        vis[static_cast<size_t>(sidx)] = 1;
                                        q.clear();
                                        q.push_back(sidx);
                                        size_t qh = 0;
                                        while (qh < q.size()) {
                                            const int cur = q[qh++];
                                            const int cx = cur % gw;
                                            const int cy = cur / gw;
                                            for (int k = 0; k < 8; ++k) {
                                                const int nx = cx + kDx8[k];
                                                const int ny = cy + kDy8[k];
                                                if (nx < 0 || nx >= gw || ny < 0 || ny >= gh) continue;
                                                const int nidx = ny * gw + nx;
                                                if (g_ink[static_cast<size_t>(nidx)] && !vis[static_cast<size_t>(nidx)]) {
                                                    vis[static_cast<size_t>(nidx)] = 1;
                                                    q.push_back(nidx);
                                                }
                                            }
                                        }
                                        if (q.size() >= 2) {
                                            ++distinct_comps;
                                        }
                                    }
                                }
                                if (distinct_comps < 2) {
                                    return false;
                                }
                            }

                            out_cls = vellum::detector::ClassId::BorderlessDialogue;
                            return true;
                        };

                        int next_id = static_cast<int>(v2_res.detections.size());
                        for (const auto& cb : ctd_boxes) {
                            bool covered = false;
                            for (const auto& existing : v2_res.detections) {
                                if (existing.class_id == vellum::detector::ClassId::SfxIgnore) continue;
                                const float iou = boxIoU(cb.bbox, existing.bbox);
                                const float ioa = std::max(boxIoA(cb.bbox, existing.bbox), boxIoA(existing.bbox, cb.bbox));
                                if (iou >= 0.22f || ioa >= 0.35f) {
                                    covered = true;
                                    break;
                                }
                            }
                            if (covered) continue;

                            vellum::detector::ClassId rescued_cls = vellum::detector::ClassId::BorderlessDialogue;
                            if (!classifyAndFilterCtdBox(cb.bbox, rescued_cls)) {
                                continue;
                            }

                            vellum::detector::BubbleDetection rescued;
                            rescued.id = next_id++;
                            rescued.reading_order = next_id;
                            rescued.class_id = rescued_cls;
                            rescued.class_name = vellum::detector::class_id_to_string(rescued_cls);
                            rescued.confidence = std::max(cb.confidence, 0.35f);
                            rescued.bbox = cb.bbox;
                            rescued.bbox_norm = vellum::detector::BBox{
                                cb.bbox.x1 / static_cast<float>(img_w),
                                cb.bbox.y1 / static_cast<float>(img_h),
                                cb.bbox.x2 / static_cast<float>(img_w),
                                cb.bbox.y2 / static_cast<float>(img_h)
                            };
                            rescued.safe_bbox = cb.safe_bbox;
                            v2_res.detections.push_back(std::move(rescued));
                            detections_modified = true;
                        }

                        if (detections_modified) {
                            for (size_t i = 0; i < v2_res.detections.size(); ++i) {
                                v2_res.detections[i].id = static_cast<int>(i);
                            }
                            vellum::detector::runGeometryPostproc(v2_res, v2_cfg, rgb_ptr);
                        }
                    } catch (...) {
                        // Best-effort active hybrid fusion; never fail primary YOLO detection
                    }
                }
            }
            // Cooperative 8ms yield for clean 60 Hz Windows DWM frames after heavy GPU detect
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
            if (!v2_cfg.export_dir.empty()) {
                vellum::detector::exportPageArtifacts(v2_res, rgb_ptr, img_w, img_h, v2_cfg);
            }
            if (want_auto_unload) {
                if (keep_hint.unload_after) {
                    ctx.unload_all_sessions();
                } else if (keep_hint.keep_alive.value_or(false)) {
                    ctx.schedule_deferred_unload(60);
                }
            }

            // Build tight text-stroke inpainting mask strictly inside each dialogue safe_bbox
            // (never pass full YOLO/RF-DETR bubble segmentation masks into LaMa inpainting).
            const std::vector<uint8_t> page_mask =
                vellum::detector::buildTextStrokeInpaintMask(
                    rgb_ptr, img_w, img_h, v2_res.detections);
            rgb.reset();  // Release uncompressed RGB image buffer before PNG/JSON encoding
            std::vector<uint8_t>().swap(wic_rgb);

            const auto mask_png = pipeline::TextDetector::encode_mask_png(page_mask, img_w, img_h);
            const auto [mask_id, mask_url] = save_mask_png_to_cache(mask_png);

            std::optional<std::string> mask_b64;
            if (include_mask_base64) {
                mask_b64 = "data:image/png;base64," +
                           util::base64_encode(mask_png.data(), mask_png.size());
            }

            json bubbles_json = json::array();
            json ordered_ids = json::array();
            json layout_bubbles_json = json::array();
            for (const auto& d : v2_res.detections) {
                const std::string id_str = "b_" + std::to_string(d.id);
                const int x1 = static_cast<int>(std::lround(d.bbox.x1));
                const int y1 = static_cast<int>(std::lround(d.bbox.y1));
                const int x2 = static_cast<int>(std::lround(d.bbox.x2));
                const int y2 = static_cast<int>(std::lround(d.bbox.y2));
                const int sx1 = static_cast<int>(std::lround(d.safe_bbox.x1));
                const int sy1 = static_cast<int>(std::lround(d.safe_bbox.y1));
                const int sx2 = static_cast<int>(std::lround(d.safe_bbox.x2));
                const int sy2 = static_cast<int>(std::lround(d.safe_bbox.y2));

                json poly_json = json::array();
                for (const auto& pt : d.mask.polygon) {
                    poly_json.push_back({static_cast<int>(std::lround(pt.x)), static_cast<int>(std::lround(pt.y))});
                }

                const std::string legacy_cat =
                    (d.class_id == vellum::detector::ClassId::SfxIgnore) ? "onomatopoeia" : "text";
                const std::string text_dir =
                    (v2_res.reading_direction == vellum::detector::ReadingDirection::RTL && (y2 - y1) >= (x2 - x1))
                        ? "vertical"
                        : "horizontal";

                json bubble_obj = {
                    {"id", id_str},
                    {"order", d.reading_order},
                    {"reading_order", d.reading_order},
                    {"bbox", {x1, y1, x2, y2}},
                    {"bubble_bbox", {x1, y1, x2, y2}},
                    {"safe_bbox", {sx1, sy1, sx2, sy2}},
                    {"polygon", std::move(poly_json)},
                    {"confidence", d.confidence},
                    {"text_direction", text_dir},
                    {"category", legacy_cat},
                    {"class_id", static_cast<int>(d.class_id)},
                    {"class_name", d.class_name},
                    {"panel_id", d.panel_id},
                    {"speaker_id", d.speaker_cluster_id},
                    {"is_cross_panel", d.is_cross_panel},
                };
                if (!d.room_polygon.empty()) {
                    json rpoly = json::array();
                    for (const auto& pt : d.room_polygon) {
                        rpoly.push_back({pt.x, pt.y});
                    }
                    bubble_obj["room_polygon"] = std::move(rpoly);
                }
                if (d.angle_deg.has_value()) {
                    bubble_obj["angle_deg"] = *d.angle_deg;
                }
                if (d.estimated_font_size.has_value()) {
                    bubble_obj["estimated_font_size"] = *d.estimated_font_size;
                }
                if (d.text_color.has_value()) {
                    bubble_obj["text_color"] = {
                        static_cast<int>((*d.text_color)[0]),
                        static_cast<int>((*d.text_color)[1]),
                        static_cast<int>((*d.text_color)[2]),
                    };
                }
                if (d.outline.has_value()) {
                    bubble_obj["outline"] = {
                        {"color", {
                            static_cast<int>(d.outline->color[0]),
                            static_cast<int>(d.outline->color[1]),
                            static_cast<int>(d.outline->color[2]),
                        }},
                        {"width", d.outline->width},
                    };
                }
                bubbles_json.push_back(std::move(bubble_obj));
                ordered_ids.push_back(id_str);

                if (vellum::detector::is_dialogue_class(d.class_id)) {
                    layout_bubbles_json.push_back({
                        {"id", "lb_" + std::to_string(d.id)},
                        {"order", d.reading_order},
                        {"bbox", {x1, y1, x2, y2}},
                        {"confidence", d.confidence},
                        {"category", "bubble"},
                    });
                }
            }

            json panels_json = json::array();
            for (const auto& p : v2_res.panels) {
                panels_json.push_back({
                    {"id", "p_" + std::to_string(p.id)},
                    {"panel_id", p.id},
                    {"order", p.reading_order},
                    {"reading_order", p.reading_order},
                    {"bbox", {static_cast<int>(std::lround(p.bbox.x1)),
                              static_cast<int>(std::lround(p.bbox.y1)),
                              static_cast<int>(std::lround(p.bbox.x2)),
                              static_cast<int>(std::lround(p.bbox.y2))}},
                    {"bbox_norm", {p.bbox_norm.x1, p.bbox_norm.y1, p.bbox_norm.x2, p.bbox_norm.y2}},
                    {"confidence", p.confidence},
                    {"category", "panel"},
                });
            }

            std::string page_id = "page_001";
            if (!upload.filename.empty()) {
                std::string fname = upload.filename;
                std::replace(fname.begin(), fname.end(), '\\', '/');
                if (const auto slash = fname.rfind('/'); slash != std::string::npos) {
                    fname = fname.substr(slash + 1);
                }
                const std::string stem = util::path_to_utf8(fs::path(util::utf8_to_wide(fname)).stem());
                if (!stem.empty()) {
                    page_id = stem;
                }
            }

            const nlohmann::json v2_schema = vellum::detector::toSchemaV2Json(v2_res);
            json payload = {
                {"schema_version", "2.0"},
                {"page_id", page_id},
                {"dimensions", {{"width", img_w}, {"height", img_h}}},
                {"source_lang", opts.source_language},
                {"source_language", opts.source_language},
                {"reading_order", v2_res.reading_direction == vellum::detector::ReadingDirection::RTL ? "rtl" : "ltr"},
                {"execution_provider", v2_res.runtime_meta.execution_provider},
                {"detector_backend", v2_schema["runtime_meta"]["backend"]},
                {"detector_model", v2_res.runtime_meta.model_name},
                {"model_path", resolved_model_path},
                {"runtime_meta", v2_schema["runtime_meta"]},
                {"mask_id", mask_id},
                {"mask_url", mask_url},
                {"mask", mask_b64.has_value() ? *mask_b64 : mask_url},
                {"ordered_ids", std::move(ordered_ids)},
                {"bubbles", bubbles_json},
                {"blocks", std::move(bubbles_json)},
                {"layout_bubbles", std::move(layout_bubbles_json)},
                {"panels", std::move(panels_json)},
                {"detections", v2_schema["detections"]},
            };
            if (mask_b64.has_value()) {
                payload["mask_base64"] = *mask_b64;
            }
            send_json(res, payload);
        } catch (const std::invalid_argument& ex) {
            send_json(res, {{"detail", ex.what()}}, 400);
        } catch (const std::exception& ex) {
            send_json(res, {{"detail", std::string("Text detection failed: ") + ex.what()}}, 500);
        }
    };
    server.Post("/api/stage/detect", handle_stage_detect);
    server.Post("/api/pipeline/detect", handle_stage_detect);

    // -------------------------------------------------------------------------
    // Stage 2: Multi-Language OCR Router (`POST /api/stage/ocr`, `/api/pipeline/ocr`)
    // -------------------------------------------------------------------------

    auto handle_stage_ocr = [&ctx](const httplib::Request& req, httplib::Response& res) {
        if (!req.is_multipart_form_data()) {
            send_json(res, {{"detail", "Expected multipart/form-data upload with field 'image' or 'file'."}}, 400);
            return;
        }

        httplib::FormData upload;
        if (req.form.has_file("image")) {
            upload = req.form.get_file("image");
        } else if (req.form.has_file("file")) {
            upload = req.form.get_file("file");
        } else {
            send_json(res, {{"detail", "Missing uploaded image file. Provide multipart form field 'image' or 'file'."}}, 400);
            return;
        }
        if (upload.content.empty()) {
            send_json(res, {{"detail", "Uploaded image file is empty."}}, 400);
            return;
        }

        std::string raw_boxes_json;
        if (req.form.has_field("bboxes")) {
            raw_boxes_json = req.form.get_field("bboxes");
        } else if (req.form.has_field("blocks")) {
            raw_boxes_json = req.form.get_field("blocks");
        } else if (req.form.has_field("bubbles")) {
            raw_boxes_json = req.form.get_field("bubbles");
        }
        if (util::trim_ascii(raw_boxes_json).empty()) {
            send_json(
                res,
                {{"detail", "Missing selected bounding boxes. Provide JSON array in form field 'bboxes' (or 'blocks'/'bubbles')."}},
                400);
            return;
        }

        const json current_settings = ctx.settings_manager.load();
        pipeline::OcrOptions opts;
        populate_ocr_options_from_settings(opts, current_settings);
        opts.auto_mask_furigana_ocr = current_settings.value("auto_mask_furigana_ocr", true);
        std::vector<pipeline::OcrBubbleInput> parsed_bubbles;
        std::string effective_ocr_model;
        try {
            const std::string raw_lang = req.form.has_field("source_lang")
                ? req.form.get_field("source_lang")
                : (req.form.has_field("source_language")
                       ? req.form.get_field("source_language")
                       : current_settings.value("source_lang", std::string("ja")));
            opts.source_lang = pipeline::TextDetector::normalize_source_language(raw_lang);
            if (req.form.has_field("ocr_model")) {
                const std::string om = util::trim_ascii(req.form.get_field("ocr_model"));
                if (!om.empty()) {
                    opts.ocr_model = SettingsManager::normalize_ocr_model(om);
                }
            }
            effective_ocr_model = pipeline::OcrEngine::resolve_effective_ocr_model(
                opts.ocr_model, opts.source_lang);
            parsed_bubbles = pipeline::OcrEngine::parse_bubbles_json(raw_boxes_json);
        } catch (const std::invalid_argument& ex) {
            send_json(res, {{"detail", ex.what()}}, 400);
            return;
        }

        if (parsed_bubbles.empty()) {
            send_json(res, {
                {"ok", true},
                {"source_lang", opts.source_lang},
                {"ocr_model", effective_ocr_model},
                {"blocks", json::array()},
                {"bubbles", json::array()},
                {"count", 0},
                {"low_confidence_ocr_ids", json::array()},
            });
            return;
        }

        if (effective_ocr_model == "manga-ocr") {
            if (!ctx.model_manager->resolve_manga_ocr_models().has_value()) {
                send_json(
                    res,
                    {{"detail",
                      "Japanese manga-ocr ONNX weights are missing. Download or import local models via Settings -> Pipeline first."}},
                    503);
                return;
            }
        } else if (effective_ocr_model == "baberu-ocr") {
            if (!ctx.model_manager->resolve_baberu_ocr_models().has_value()) {
                send_json(res, {{"detail", "Baberu OCR ONNX weights are missing in ./models/baberu-ocr/."}}, 503);
                return;
            }
        } else if (effective_ocr_model == "hayai-ocr") {
            if (!ctx.model_manager->resolve_hayai_ocr_models().has_value()) {
                send_json(res, {{"detail", "Hayai OCR ONNX weights are missing in ./models/hayai-ocr/."}}, 503);
                return;
            }
        } else if (effective_ocr_model == "rapidocr-ppocrv4") {
            if (!ctx.model_manager->resolve_rapidocr_paths(opts.source_lang).has_value()) {
                send_json(
                    res,
                    {{"detail",
                      "RapidOCR (" + opts.source_lang + ") PP-OCRv4 ONNX weights are missing. "
                      "Call GET /api/models/download first."}},
                    503);
                return;
            }
        }

        const BatchKeepAliveHint keep_hint = parse_batch_keep_alive(req);
        const bool want_auto_unload = opts.auto_unload;
        if (keep_hint.keep_alive.value_or(false)) {
            opts.auto_unload = false;
        }

        try {
            ctx.cancel_pending_unload();

            // Reuse shared rgb_cache_lru (zero-copy shared_ptr) or decode outside inference_mutex
            const std::string cache_key = AppContext::make_rgb_cache_key(
                "page", upload.content.data(), upload.content.size());
            std::shared_ptr<const std::vector<uint8_t>> cached_rgb;
            int dec_w = 0, dec_h = 0;
            bool has_decoded_rgb = ctx.get_cached_rgb_shared(cache_key, cached_rgb, dec_w, dec_h);
            if (!has_decoded_rgb) {
                int ch = 0;
                stbi_uc* raw_rgb = stbi_load_from_memory(
                    reinterpret_cast<const stbi_uc*>(upload.content.data()),
                    static_cast<int>(upload.content.size()),
                    &dec_w, &dec_h, &ch, 3);
                if (raw_rgb && dec_w > 0 && dec_h > 0) {
                    ctx.put_cached_rgb(cache_key, raw_rgb, dec_w, dec_h);
                    stbi_image_free(raw_rgb);
                    has_decoded_rgb = ctx.get_cached_rgb_shared(cache_key, cached_rgb, dec_w, dec_h);
                } else if (raw_rgb) {
                    stbi_image_free(raw_rgb);
                }
            }

            pipeline::OcrStageResult ocr_res;
            {
                std::lock_guard<std::mutex> lock(ctx.inference_mutex);
                const uint64_t vram_tight_mb = keep_hint.keep_alive.value_or(false) ? 1280ULL : 2560ULL;
                if (pipeline::is_vram_tight(vram_tight_mb)) {
                    if (ctx.detector) ctx.detector->unload();
                    if (ctx.detector_v2) ctx.detector_v2->unload();
                    if (ctx.inpainter) ctx.inpainter->unload();
                }
                const auto t_ocr0 = std::chrono::steady_clock::now();
                if (has_decoded_rgb && cached_rgb && dec_w > 0 && dec_h > 0) {
                    ocr_res = ctx.ocr_engine->recognize_rgb(
                        cached_rgb->data(),
                        dec_w,
                        dec_h,
                        parsed_bubbles,
                        opts);
                } else {
                    ocr_res = ctx.ocr_engine->recognize_from_bytes(
                        reinterpret_cast<const uint8_t*>(upload.content.data()),
                        upload.content.size(),
                        parsed_bubbles,
                        opts);
                }
                const double ocr_run_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_ocr0).count();
                std::fprintf(stderr, "[STAGE-TIMING] stage=ocr load_ms=0.0 run_ms=%.1f\n", ocr_run_ms);
            }
            // Cooperative 8ms yield for clean 60 Hz Windows DWM frames after heavy GPU OCR
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
            if (want_auto_unload) {
                if (keep_hint.unload_after) {
                    ctx.unload_all_sessions();
                } else if (keep_hint.keep_alive.value_or(false)) {
                    ctx.schedule_deferred_unload(60);
                }
            }

            json blocks_json = json::array();
            json texts_json = json::array();
            for (const auto& blk : ocr_res.blocks) {
                blocks_json.push_back(blk.to_json());
                texts_json.push_back(blk.source_text);
            }

            send_json(res, {
                {"source_lang", ocr_res.source_lang},
                {"source_language", ocr_res.source_lang},
                {"engine", ocr_res.engine},
                {"ocr_model", ocr_res.ocr_model},
                {"requested_ocr_model", ocr_res.requested_model},
                {"execution_provider", ocr_res.execution_provider},
                {"neighbor_blanked_blocks", ocr_res.neighbor_blanked_blocks},
                {"low_confidence_ocr_ids", ocr_res.low_confidence_ocr_ids},
                {"count", ocr_res.blocks.size()},
                {"texts", std::move(texts_json)},
                {"blocks", blocks_json},
                {"bubbles", std::move(blocks_json)},
            });
        } catch (const std::invalid_argument& ex) {
            send_json(res, {{"detail", ex.what()}}, 400);
        } catch (const std::exception& ex) {
            const int err_status = (effective_ocr_model == "paddleocr-vl-gguf") ? 503 : 500;
            send_json(res, {{"detail", std::string("OCR failed: ") + ex.what()}}, err_status);
        }
    };
    server.Post("/api/stage/ocr", handle_stage_ocr);
    server.Post("/api/pipeline/ocr", handle_stage_ocr);

    // Stage 2B: Cross-Page OCR Batch Endpoint (`POST /api/stage/ocr-batch`, max 4 pages)
    server.Post("/api/stage/ocr-batch", [&ctx](const httplib::Request& req, httplib::Response& res) {
        const json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded() || !body.is_object() || !body.contains("pages") || !body["pages"].is_array()) {
            send_json(res, {{"detail", "Expected JSON object with 'pages' array."}}, 400);
            return;
        }
        const auto& pages_arr = body["pages"];
        if (pages_arr.empty() || pages_arr.size() > 4) {
            send_json(res, {{"detail", "'pages' must contain 1 to 4 entries."}}, 400);
            return;
        }

        const json current_settings = ctx.settings_manager.load();
        pipeline::OcrOptions opts;
        populate_ocr_options_from_settings(opts, current_settings);
        opts.auto_mask_furigana_ocr = current_settings.value("auto_mask_furigana_ocr", true);
        if (body.contains("source_lang") && body["source_lang"].is_string()) {
            opts.source_lang = pipeline::TextDetector::normalize_source_language(body["source_lang"].get<std::string>());
        }
        if (body.contains("ocr_model") && body["ocr_model"].is_string()) {
            const std::string om = util::trim_ascii(body["ocr_model"].get<std::string>());
            if (!om.empty()) opts.ocr_model = SettingsManager::normalize_ocr_model(om);
        }
        if (body.contains("auto_mask_furigana_ocr") && body["auto_mask_furigana_ocr"].is_boolean()) {
            opts.auto_mask_furigana_ocr = body["auto_mask_furigana_ocr"].get<bool>();
        }
        const bool keep_alive = body.value("keep_alive", true);
        const bool unload_after = body.value("unload_after", false);
        const bool want_auto_unload = opts.auto_unload;
        if (keep_alive) opts.auto_unload = false;

        std::vector<std::vector<uint8_t>> page_rgbs(pages_arr.size());
        std::vector<pipeline::OcrEngine::MultiPageOcrInput> inputs(pages_arr.size());

        try {
            for (size_t i = 0; i < pages_arr.size(); ++i) {
                const auto& p = pages_arr[i];
                if (!p.is_object()) continue;
                const std::string img_ref = p.value("image_id", p.value("image_url", std::string("")));
                if (img_ref.empty()) {
                    send_json(res, {{"detail", "Each page in /api/stage/ocr-batch requires 'image_id' or 'image_url'."}}, 400);
                    return;
                }
                ctx.wait_for_pending_image(img_ref);
                const std::string norm_id = AppContext::normalize_pending_image_id(img_ref);
                int w = 0, h = 0;
                if (!ctx.get_cached_rgb("cache:" + norm_id, page_rgbs[i], w, h)) {
                    const fs::path img_path = resolve_cached_image_path(img_ref);
                    const auto file_bytes = util::read_file_bytes(img_path);
                    if (!file_bytes.has_value() || file_bytes->empty()) {
                        send_json(res, {{"detail", "Cached image not found for page " + std::to_string(i)}}, 404);
                        return;
                    }
                    page_rgbs[i] = pipeline::LamaInpainter::decode_rgb_from_bytes(
                        file_bytes->data(), file_bytes->size(), w, h);
                    ctx.put_cached_rgb("cache:" + norm_id, page_rgbs[i].data(), w, h);
                }
                inputs[i].rgb_data = page_rgbs[i].data();
                inputs[i].width = w;
                inputs[i].height = h;
                if (p.contains("blocks")) {
                    inputs[i].bubbles = pipeline::OcrEngine::parse_bubbles_json(p["blocks"].dump());
                } else if (p.contains("bboxes")) {
                    inputs[i].bubbles = pipeline::OcrEngine::parse_bubbles_json(p["bboxes"].dump());
                }
            }

            ctx.cancel_pending_unload();
            std::vector<pipeline::OcrStageResult> batch_out;
            {
                std::lock_guard<std::mutex> lock(ctx.inference_mutex);
                const uint64_t vram_tight_mb = keep_alive ? 1280ULL : 2560ULL;
                if (pipeline::is_vram_tight(vram_tight_mb)) {
                    if (ctx.detector) ctx.detector->unload();
                    if (ctx.detector_v2) ctx.detector_v2->unload();
                    if (ctx.inpainter) ctx.inpainter->unload();
                }
                batch_out = ctx.ocr_engine->recognize_pages_batch(inputs, opts);
            }
            // Cooperative 8ms yield for clean 60 Hz Windows DWM frames after heavy GPU OCR batch
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
            if (want_auto_unload) {
                if (unload_after) ctx.unload_all_sessions();
                else if (keep_alive) ctx.schedule_deferred_unload(60);
            }

            json results_json = json::array();
            for (size_t i = 0; i < batch_out.size(); ++i) {
                json blocks_json = json::array();
                for (const auto& blk : batch_out[i].blocks) {
                    blocks_json.push_back(blk.to_json());
                }
                results_json.push_back({
                    {"page_index", static_cast<int>(i)},
                    {"source_lang", batch_out[i].source_lang},
                    {"engine", batch_out[i].engine},
                    {"ocr_model", batch_out[i].ocr_model},
                    {"execution_provider", batch_out[i].execution_provider},
                    {"low_confidence_ocr_ids", batch_out[i].low_confidence_ocr_ids},
                    {"blocks", std::move(blocks_json)},
                });
            }
            send_json(res, {{"ok", true}, {"results", std::move(results_json)}});
        } catch (const std::exception& ex) {
            send_json(res, {{"detail", std::string("OCR batch failed: ") + ex.what()}}, 500);
        }
    });

    // -------------------------------------------------------------------------
    // Stage 3: Tile-Based LaMa Inpainter (`POST /api/stage/inpaint`, `/api/pipeline/inpaint`)
    // -------------------------------------------------------------------------

    auto handle_stage_inpaint = [&ctx](const httplib::Request& req, httplib::Response& res) {
        if (!req.is_multipart_form_data()) {
            send_json(res, {{"detail", "Expected multipart/form-data upload with field 'image' or 'file'."}}, 400);
            return;
        }

        httplib::FormData upload;
        if (req.form.has_file("image")) {
            upload = req.form.get_file("image");
        } else if (req.form.has_file("file")) {
            upload = req.form.get_file("file");
        } else {
            send_json(res, {{"detail", "Missing uploaded image file. Provide multipart form field 'image' or 'file'."}}, 400);
            return;
        }
        if (upload.content.empty()) {
            send_json(res, {{"detail", "Uploaded image file is empty."}}, 400);
            return;
        }

        const json current_settings = ctx.settings_manager.load();
        pipeline::InpaintOptions opts;
        populate_inpaint_options_from_settings(opts, current_settings);
        try {
            if (req.form.has_field("inpainting_model")) {
                const std::string im = util::trim_ascii(req.form.get_field("inpainting_model"));
                if (!im.empty()) {
                    opts.inpainting_model = SettingsManager::normalize_inpainting_model(im);
                    opts.allow_model_fallback = false;
                }
            }
            if (req.form.has_field("lama_tile_size") || req.form.has_field("tile_size")) {
                const std::string ts_str = util::trim_ascii(
                    req.form.has_field("lama_tile_size") ? req.form.get_field("lama_tile_size") : req.form.get_field("tile_size"));
                if (!ts_str.empty()) {
                    try {
                        opts.tile_size = std::max(256, std::min(1024, std::stoi(ts_str)));
                    } catch (...) {
                        throw std::invalid_argument("Invalid integer for 'lama_tile_size': '" + ts_str + "'");
                    }
                }
            }
            if (req.form.has_field("enable_3tier_inpaint")) {
                opts.enable_3tier_inpaint = parse_bool_param(
                    req.form.get_field("enable_3tier_inpaint"), opts.enable_3tier_inpaint);
            }
            if (req.form.has_field("enable_tone_match")) {
                opts.enable_tone_match = parse_bool_param(
                    req.form.get_field("enable_tone_match"), opts.enable_tone_match);
            }
        } catch (const std::invalid_argument& ex) {
            send_json(res, {{"detail", ex.what()}}, 400);
            return;
        }

        const bool has_inpaint_weights =
            (opts.inpainting_model == "aot-inpainting")
                ? (ctx.model_manager->resolve_aot_model().has_value() || ctx.model_manager->resolve_lama_model().has_value())
                : (opts.inpainting_model == "flux-2-klein" || opts.inpainting_model == "rorem-mixed")
                ? (ctx.model_manager->resolve_aot_model().has_value() || ctx.model_manager->resolve_lama_model().has_value())
                : ctx.model_manager->resolve_lama_model(opts.inpainting_model, opts.allow_model_fallback).has_value();
        if (!opts.enable_3tier_inpaint && !has_inpaint_weights) {
            send_json(
                res,
                {{"detail",
                  "Requested Inpainting ONNX weights ('" + opts.inpainting_model +
                      "') are missing. Download or import local models via Settings -> Pipeline first."}},
                503);
            return;
        }

        const std::string rgb_cache_key = AppContext::make_rgb_cache_key(
            upload.filename, upload.content.data(), upload.content.size());
        int orig_w = 0;
        int orig_h = 0;
        std::vector<uint8_t> rgb_image;
        if (!ctx.get_cached_rgb(rgb_cache_key, rgb_image, orig_w, orig_h) ||
            rgb_image.empty() || orig_w <= 0 || orig_h <= 0) {
            try {
                rgb_image = pipeline::LamaInpainter::decode_rgb_from_bytes(
                    reinterpret_cast<const uint8_t*>(upload.content.data()),
                    upload.content.size(),
                    orig_w,
                    orig_h);
                ctx.put_cached_rgb(rgb_cache_key, rgb_image.data(), orig_w, orig_h);
            } catch (const std::invalid_argument& ex) {
                send_json(res, {{"detail", ex.what()}}, 400);
                return;
            }
        }

        std::optional<std::vector<std::array<int, 4>>> selected_bboxes;
        std::string raw_boxes_json;
        if (req.form.has_field("bboxes")) {
            raw_boxes_json = req.form.get_field("bboxes");
        } else if (req.form.has_field("blocks")) {
            raw_boxes_json = req.form.get_field("blocks");
        } else if (req.form.has_field("bubbles")) {
            raw_boxes_json = req.form.get_field("bubbles");
        }
        if (!util::trim_ascii(raw_boxes_json).empty()) {
            try {
                const auto parsed = pipeline::OcrEngine::parse_bubbles_json(raw_boxes_json);
                std::vector<std::array<int, 4>> boxes;
                boxes.reserve(parsed.size());
                for (const auto& b : parsed) {
                    boxes.push_back(b.bbox);
                }
                selected_bboxes = std::move(boxes);
            } catch (const std::invalid_argument& ex) {
                send_json(res, {{"detail", ex.what()}}, 400);
                return;
            }
        }

        std::vector<uint8_t> working_mask;
        bool has_explicit_mask = false;

        try {
            if (req.form.has_file("mask")) {
                const auto mask_upload = req.form.get_file("mask");
                if (mask_upload.content.empty()) {
                    send_json(res, {{"detail", "Uploaded mask file is empty."}}, 400);
                    return;
                }
                working_mask = pipeline::LamaInpainter::decode_mask_from_bytes(
                    reinterpret_cast<const uint8_t*>(mask_upload.content.data()),
                    mask_upload.content.size(),
                    orig_w,
                    orig_h);
                has_explicit_mask = true;
            } else {
                std::string mask_ref;
                if (req.form.has_field("mask_id") && !util::trim_ascii(req.form.get_field("mask_id")).empty()) {
                    mask_ref = util::trim_ascii(req.form.get_field("mask_id"));
                } else if (req.form.has_field("mask_url") && !util::trim_ascii(req.form.get_field("mask_url")).empty()) {
                    mask_ref = util::trim_ascii(req.form.get_field("mask_url"));
                }
                if (!mask_ref.empty()) {
                    const fs::path cached_mask_path = resolve_cached_image_path(mask_ref);
                    const auto mask_file_bytes = util::read_file_bytes(cached_mask_path);
                    if (!mask_file_bytes.has_value() || mask_file_bytes->empty()) {
                        send_json(res, {{"detail", "Failed to read cached mask image from disk."}}, 404);
                        return;
                    }
                    working_mask = pipeline::LamaInpainter::decode_mask_from_bytes(
                        mask_file_bytes->data(), mask_file_bytes->size(), orig_w, orig_h);
                    has_explicit_mask = true;
                }
            }
        } catch (const ComicExportError& ex) {
            send_json(res, {{"detail", ex.what()}}, 400);
            return;
        } catch (const std::invalid_argument& ex) {
            send_json(res, {{"detail", ex.what()}}, 400);
            return;
        } catch (const std::exception& ex) {
            send_json(res, {{"detail", ex.what()}}, 404);
            return;
        }

        // Parse optional rich `blocks` metadata (preserving safe_bbox, room_polygon, class_name)
        // so /api/stage/inpaint never depends on InstanceMask buffers surviving JSON round-trips.
        std::vector<vellum::detector::BubbleDetection> rich_blocks;
        if (req.form.has_field("blocks")) {
            const json parsed_blocks = json::parse(req.form.get_field("blocks"), nullptr, false);
            if (parsed_blocks.is_array()) {
                int det_id = 0;
                for (const auto& entry : parsed_blocks) {
                    if (!entry.is_object() || !entry.contains("bbox") || !entry["bbox"].is_array() || entry["bbox"].size() < 4) {
                        continue;
                    }
                    vellum::detector::BubbleDetection d;
                    d.id = det_id++;
                    const std::string cname = util::to_lower_ascii(entry.value("class_name", std::string("")));
                    if (cname.find("borderless") != std::string::npos) {
                        d.class_id = vellum::detector::ClassId::BorderlessDialogue;
                    } else if (cname.find("narration") != std::string::npos) {
                        d.class_id = vellum::detector::ClassId::NarrationBox;
                    } else {
                        d.class_id = vellum::detector::ClassId::SpeechBubble;
                    }
                    d.bbox = vellum::detector::BBox{
                        entry["bbox"][0].get<float>(),
                        entry["bbox"][1].get<float>(),
                        entry["bbox"][2].get<float>(),
                        entry["bbox"][3].get<float>()};
                    if (entry.contains("safe_bbox") && entry["safe_bbox"].is_array() && entry["safe_bbox"].size() >= 4) {
                        d.safe_bbox = vellum::detector::BBox{
                            entry["safe_bbox"][0].get<float>(),
                            entry["safe_bbox"][1].get<float>(),
                            entry["safe_bbox"][2].get<float>(),
                            entry["safe_bbox"][3].get<float>()};
                    }
                    if (entry.contains("room_polygon") && entry["room_polygon"].is_array()) {
                        for (const auto& pt : entry["room_polygon"]) {
                            if (pt.is_array() && pt.size() >= 2) {
                                d.room_polygon.push_back(vellum::detector::Point2f{
                                    pt[0].get<float>(), pt[1].get<float>()});
                            }
                        }
                    }
                    rich_blocks.push_back(std::move(d));
                }
            }
        }

        if (!has_explicit_mask) {
            if (rich_blocks.empty() && (!selected_bboxes.has_value() || selected_bboxes->empty())) {
                send_json(
                    res,
                    {{"detail", "Provide at least one of 'mask', 'mask_id', 'mask_url', or 'bboxes'."}},
                    400);
                return;
            }
            if (rich_blocks.empty() && selected_bboxes.has_value()) {
                rich_blocks.reserve(selected_bboxes->size());
                int det_id = 0;
                for (const auto& bx : *selected_bboxes) {
                    vellum::detector::BubbleDetection d;
                    d.id = det_id++;
                    d.class_id = vellum::detector::ClassId::SpeechBubble;
                    d.bbox = vellum::detector::BBox{
                        static_cast<float>(bx[0]),
                        static_cast<float>(bx[1]),
                        static_cast<float>(bx[2]),
                        static_cast<float>(bx[3])};
                    rich_blocks.push_back(std::move(d));
                }
            }
            working_mask = vellum::detector::buildTextStrokeInpaintMask(
                rgb_image.data(), orig_w, orig_h, rich_blocks);
            if (working_mask.size() != static_cast<size_t>(orig_w) * static_cast<size_t>(orig_h) && selected_bboxes.has_value()) {
                working_mask = pipeline::LamaInpainter::synthesize_mask_from_bboxes(*selected_bboxes, orig_w, orig_h);
            }
        } else {
            if (selected_bboxes.has_value()) {
                pipeline::LamaInpainter::restrict_mask_to_bboxes(working_mask, *selected_bboxes, orig_w, orig_h, 8);
            }
            // Guarantee non-empty pixel-accurate stroke mask even if cached mask had gaps for any block
            if (!rich_blocks.empty()) {
                const auto rgb_stroke_mask = vellum::detector::buildTextStrokeInpaintMask(
                    rgb_image.data(), orig_w, orig_h, rich_blocks);
                if (rgb_stroke_mask.size() == working_mask.size()) {
                    for (size_t i = 0; i < working_mask.size(); ++i) {
                        if (rgb_stroke_mask[i] > 0) working_mask[i] = 255;
                    }
                }
            }
        }

        opts.bboxes = selected_bboxes;
        bool refine_mask = opts.refine_mask;
        bool include_base64 = false;
        if (req.form.has_field("tile_padding")) {
            const std::string tp_str = util::trim_ascii(req.form.get_field("tile_padding"));
            if (!tp_str.empty()) {
                try {
                    opts.tile_padding = std::max(0, std::min(128, std::stoi(tp_str)));
                } catch (...) {
                    send_json(res, {{"detail", "Invalid integer for 'tile_padding': '" + tp_str + "'"}}, 400);
                    return;
                }
            }
        }
        if (req.form.has_field("refine_mask")) {
            refine_mask = parse_bool_param(req.form.get_field("refine_mask"), refine_mask);
        }
        if (req.form.has_field("include_base64")) {
            include_base64 = parse_bool_param(req.form.get_field("include_base64"), false);
        }
        // Only run refine_bubble_mask when a synthetic bounding-box mask was built (!has_explicit_mask);
        // when an explicit text-stroke mask is uploaded/cached, preserve it without re-thresholding the full bbox.
        opts.refine_mask = (!has_explicit_mask) || (req.form.has_field("refine_mask") && refine_mask);

        const BatchKeepAliveHint keep_hint = parse_batch_keep_alive(req);
        const bool want_auto_unload = opts.auto_unload;
        if (keep_hint.keep_alive.value_or(false)) {
            opts.auto_unload = false;
        }

        try {
            ctx.cancel_pending_unload();
            pipeline::InpaintResult inpaint_res;
            {
                std::lock_guard<std::mutex> lock(ctx.inference_mutex);
                const uint64_t vram_tight_mb = keep_hint.keep_alive.value_or(false) ? 1280ULL : 2560ULL;
                if (pipeline::is_vram_tight(vram_tight_mb)) {
                    if (ctx.detector) ctx.detector->unload();
                    if (ctx.detector_v2) ctx.detector_v2->unload();
                    if (ctx.ocr_engine) ctx.ocr_engine->unload();
                }
                const auto t_inp0 = std::chrono::steady_clock::now();
                inpaint_res = ctx.inpainter->inpaint_rgb(rgb_image.data(), orig_w, orig_h, working_mask, opts);
                const double inp_run_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_inp0).count();
                std::fprintf(stderr, "[STAGE-TIMING] stage=inpaint load_ms=0.0 run_ms=%.1f\n", inp_run_ms);
            }
            // Cooperative 8ms yield for clean 60 Hz Windows DWM frames after heavy GPU inpaint
            std::this_thread::sleep_for(std::chrono::milliseconds(8));
            if (want_auto_unload) {
                if (keep_hint.unload_after) {
                    ctx.unload_all_sessions();
                } else if (keep_hint.keep_alive.value_or(false)) {
                    ctx.schedule_deferred_unload(60);
                }
            }

            std::string cleaned_id;
            std::string cleaned_url;
            std::string image_payload;
            if (include_base64) {
                const auto png_bytes = pipeline::LamaInpainter::encode_rgb_png(
                    inpaint_res.rgb, inpaint_res.width, inpaint_res.height);
                std::tie(cleaned_id, cleaned_url) = save_inpainted_png_to_cache(png_bytes);
                image_payload = "data:image/png;base64," +
                                util::base64_encode(png_bytes.data(), png_bytes.size());
            } else {
                std::tie(cleaned_id, cleaned_url) = ctx.enqueue_async_png_to_cache(
                    std::move(inpaint_res.rgb), inpaint_res.width, inpaint_res.height);
                image_payload = cleaned_url;
            }

            send_json(res, {
                {"dimensions", {{"width", inpaint_res.width}, {"height", inpaint_res.height}}},
                {"execution_provider", inpaint_res.execution_provider},
                {"inpainting_model", inpaint_res.model_id},
                {"model_path", inpaint_res.model_path},
                {"tile_size", inpaint_res.tile_size},
                {"is_manga_lama", inpaint_res.is_manga_lama},
                {"tiles_inpainted", inpaint_res.tiles_processed},
                {"tier1_blocks", inpaint_res.tier1_blocks},
                {"tier2_blocks", inpaint_res.tier2_blocks},
                {"tier3_blocks", inpaint_res.tier3_blocks},
                {"gpu_skipped", inpaint_res.gpu_skipped},
                {"tone_match_applied", inpaint_res.tone_match_applied},
                {"cleaned_image_id", cleaned_id},
                {"cleaned_image_url", cleaned_url},
                {"inpainted_image_url", cleaned_url},
                {"cleaned_image", image_payload},
                {"inpainted_image", image_payload},
            });
        } catch (const std::invalid_argument& ex) {
            send_json(res, {{"detail", ex.what()}}, 400);
        } catch (const std::exception& ex) {
            send_json(res, {{"detail", std::string("LaMa inpainting failed: ") + ex.what()}}, 500);
        }
    };
    server.Post("/api/stage/inpaint", handle_stage_inpaint);
    server.Post("/api/pipeline/inpaint", handle_stage_inpaint);

    // -------------------------------------------------------------------------
    // Manual Spot-Remove Endpoint (`POST /api/inpaint/region`)
    // Accepts `{ page_id / image, mask_rect, mask_png_base64 }`, runs 3-Tier +
    // Tone Match on that region, and composites with a 4 px Euclidean feather
    // (Felzenszwalb DT) returning the updated cleaned image URL.
    // -------------------------------------------------------------------------

    server.Post("/api/inpaint/region", [&ctx](const httplib::Request& req, httplib::Response& res) {
        if (req.body.empty()) {
            send_json(res, {{"detail", "Empty JSON request body for /api/inpaint/region."}}, 400);
            return;
        }
        const json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded() || !body.is_object()) {
            send_json(res, {{"detail", "Request body must be a valid JSON object."}}, 400);
            return;
        }

        // 1. Resolve source image from `image`, `image_url`, `cleaned_image_url`, `image_id`, or `page_id`
        std::string img_ref;
        for (const char* key : {"image", "image_url", "cleaned_image_url", "inpainted_image_url", "image_id", "page_id"}) {
            if (body.contains(key) && body[key].is_string()) {
                const std::string v = util::trim_ascii(body[key].get<std::string>());
                if (!v.empty()) {
                    img_ref = v;
                    break;
                }
            }
        }
        if (img_ref.empty()) {
            send_json(res, {{"detail", "Provide 'page_id' or 'image' (cached image ID, URL, or base64 data URI)."}}, 400);
            return;
        }

        int orig_w = 0;
        int orig_h = 0;
        std::vector<uint8_t> rgb_image;
        try {
            const std::vector<uint8_t> img_bytes = decode_export_image_reference(img_ref, 1);
            rgb_image = pipeline::LamaInpainter::decode_rgb_from_bytes(
                img_bytes.data(), img_bytes.size(), orig_w, orig_h);
        } catch (const std::exception& ex) {
            send_json(res, {{"detail", std::string("Failed to resolve source image: ") + ex.what()}}, 400);
            return;
        }

        // 2. Parse optional `mask_rect` (`[x1, y1, x2, y2]` or `{x, y, width/w, height/h}` or `{x1, y1, x2, y2}`)
        std::optional<std::array<int, 4>> mask_rect;
        if (body.contains("mask_rect") && !body["mask_rect"].is_null()) {
            const auto& mr = body["mask_rect"];
            if (mr.is_array() && mr.size() >= 4) {
                int x1 = static_cast<int>(std::llround(mr[0].get<double>()));
                int y1 = static_cast<int>(std::llround(mr[1].get<double>()));
                int x2 = static_cast<int>(std::llround(mr[2].get<double>()));
                int y2 = static_cast<int>(std::llround(mr[3].get<double>()));
                if (x2 < x1) std::swap(x1, x2);
                if (y2 < y1) std::swap(y1, y2);
                x1 = std::max(0, std::min(orig_w, x1));
                y1 = std::max(0, std::min(orig_h, y1));
                x2 = std::max(0, std::min(orig_w, x2));
                y2 = std::max(0, std::min(orig_h, y2));
                if (x2 > x1 && y2 > y1) {
                    mask_rect = std::array<int, 4>{x1, y1, x2, y2};
                }
            } else if (mr.is_object()) {
                int x1 = 0, y1 = 0, x2 = 0, y2 = 0;
                if (mr.contains("x1") && mr.contains("y1") && mr.contains("x2") && mr.contains("y2")) {
                    x1 = static_cast<int>(std::llround(mr["x1"].get<double>()));
                    y1 = static_cast<int>(std::llround(mr["y1"].get<double>()));
                    x2 = static_cast<int>(std::llround(mr["x2"].get<double>()));
                    y2 = static_cast<int>(std::llround(mr["y2"].get<double>()));
                } else if (mr.contains("x") && mr.contains("y") &&
                           (mr.contains("width") || mr.contains("w")) &&
                           (mr.contains("height") || mr.contains("h"))) {
                    x1 = static_cast<int>(std::llround(mr["x"].get<double>()));
                    y1 = static_cast<int>(std::llround(mr["y"].get<double>()));
                    const int rw = static_cast<int>(std::llround(
                        (mr.contains("width") ? mr["width"] : mr["w"]).get<double>()));
                    const int rh = static_cast<int>(std::llround(
                        (mr.contains("height") ? mr["height"] : mr["h"]).get<double>()));
                    x2 = x1 + std::max(0, rw);
                    y2 = y1 + std::max(0, rh);
                } else {
                    send_json(res, {{"detail", "Invalid 'mask_rect' object format."}}, 400);
                    return;
                }
                if (x2 < x1) std::swap(x1, x2);
                if (y2 < y1) std::swap(y1, y2);
                x1 = std::max(0, std::min(orig_w, x1));
                y1 = std::max(0, std::min(orig_h, y1));
                x2 = std::max(0, std::min(orig_w, x2));
                y2 = std::max(0, std::min(orig_h, y2));
                if (x2 > x1 && y2 > y1) {
                    mask_rect = std::array<int, 4>{x1, y1, x2, y2};
                }
            } else {
                send_json(res, {{"detail", "'mask_rect' must be a 4-element array or object."}}, 400);
                return;
            }
        }

        // 3. Parse optional `mask_png_base64` (supports both white-on-black grayscale and RGBA brush PNGs)
        std::vector<uint8_t> region_mask(static_cast<size_t>(orig_w) * static_cast<size_t>(orig_h), 0);
        bool has_mask_png = false;
        if (body.contains("mask_png_base64") && body["mask_png_base64"].is_string()) {
            std::string b64 = util::trim_ascii(body["mask_png_base64"].get<std::string>());
            if (!b64.empty()) {
                if (b64.size() >= 5 && util::to_lower_ascii(b64.substr(0, 5)) == "data:") {
                    const size_t comma = b64.find(',');
                    if (comma != std::string::npos) {
                        b64 = b64.substr(comma + 1);
                    }
                }
                const auto decoded = util::base64_decode(b64);
                if (!decoded.has_value() || decoded->empty()) {
                    send_json(res, {{"detail", "Failed to decode 'mask_png_base64': invalid Base64 data."}}, 400);
                    return;
                }
                int mw = 0, mh = 0, mcomp = 0;
                unsigned char* rgba = stbi_load_from_memory(
                    decoded->data(), static_cast<int>(decoded->size()), &mw, &mh, &mcomp, 4);
                if (!rgba || mw <= 0 || mh <= 0) {
                    if (rgba) stbi_image_free(rgba);
                    send_json(res, {{"detail", "Failed to decode PNG from 'mask_png_base64'."}}, 400);
                    return;
                }

                // Detect whether mask uses alpha channel (transparent brush overlay) or luminance
                bool has_transparency = false;
                const size_t mtotal = static_cast<size_t>(mw) * static_cast<size_t>(mh);
                if (mcomp == 2 || mcomp == 4) {
                    for (size_t i = 0; i < mtotal; ++i) {
                        if (rgba[i * 4 + 3] < 250) {
                            has_transparency = true;
                            break;
                        }
                    }
                }
                std::vector<uint8_t> decoded_bin(mtotal, 0);
                for (size_t i = 0; i < mtotal; ++i) {
                    const uint8_t r = rgba[i * 4 + 0];
                    const uint8_t g = rgba[i * 4 + 1];
                    const uint8_t b = rgba[i * 4 + 2];
                    const uint8_t a = rgba[i * 4 + 3];
                    if (has_transparency) {
                        decoded_bin[i] = (a > 127) ? 255 : 0;
                    } else {
                        const int luma = (77 * r + 150 * g + 29 * b) >> 8;
                        decoded_bin[i] = (luma > 127) ? 255 : 0;
                    }
                }
                stbi_image_free(rgba);

                if (mw == orig_w && mh == orig_h) {
                    region_mask = std::move(decoded_bin);
                    if (mask_rect.has_value()) {
                        pipeline::LamaInpainter::restrict_mask_to_bboxes(
                            region_mask, {*mask_rect}, orig_w, orig_h, 0);
                    }
                } else if (mask_rect.has_value()) {
                    const int rx1 = (*mask_rect)[0];
                    const int ry1 = (*mask_rect)[1];
                    const int rw = (*mask_rect)[2] - rx1;
                    const int rh = (*mask_rect)[3] - ry1;
                    const float sx_ratio = static_cast<float>(mw) / static_cast<float>(rw);
                    const float sy_ratio = static_cast<float>(mh) / static_cast<float>(rh);
                    for (int ry = 0; ry < rh; ++ry) {
                        const int sy = std::max(0, std::min(mh - 1, static_cast<int>(std::floor((ry + 0.5f) * sy_ratio))));
                        uint8_t* drow = region_mask.data() + static_cast<size_t>(ry1 + ry) * static_cast<size_t>(orig_w) + static_cast<size_t>(rx1);
                        const uint8_t* srow = decoded_bin.data() + static_cast<size_t>(sy) * static_cast<size_t>(mw);
                        for (int rx = 0; rx < rw; ++rx) {
                            const int sx = std::max(0, std::min(mw - 1, static_cast<int>(std::floor((rx + 0.5f) * sx_ratio))));
                            drow[rx] = srow[sx];
                        }
                    }
                } else {
                    const float sx_ratio = static_cast<float>(mw) / static_cast<float>(orig_w);
                    const float sy_ratio = static_cast<float>(mh) / static_cast<float>(orig_h);
                    for (int y = 0; y < orig_h; ++y) {
                        const int sy = std::max(0, std::min(mh - 1, static_cast<int>(std::floor((y + 0.5f) * sy_ratio))));
                        uint8_t* drow = region_mask.data() + static_cast<size_t>(y) * static_cast<size_t>(orig_w);
                        const uint8_t* srow = decoded_bin.data() + static_cast<size_t>(sy) * static_cast<size_t>(mw);
                        for (int x = 0; x < orig_w; ++x) {
                            const int sx = std::max(0, std::min(mw - 1, static_cast<int>(std::floor((x + 0.5f) * sx_ratio))));
                            drow[x] = srow[sx];
                        }
                    }
                }
                has_mask_png = true;
            }
        }

        if (!has_mask_png) {
            if (!mask_rect.has_value()) {
                send_json(res, {{"detail", "Provide 'mask_rect' and/or 'mask_png_base64'."}}, 400);
                return;
            }
            region_mask = pipeline::LamaInpainter::synthesize_mask_from_bboxes({*mask_rect}, orig_w, orig_h);
        }

        // Compute tight active ROI bounds of `region_mask`
        int min_x = orig_w, min_y = orig_h, max_x = -1, max_y = -1;
        for (int y = 0; y < orig_h; ++y) {
            const uint8_t* mrow = region_mask.data() + static_cast<size_t>(y) * static_cast<size_t>(orig_w);
            for (int x = 0; x < orig_w; ++x) {
                if (mrow[x] > 0) {
                    if (x < min_x) min_x = x;
                    if (x > max_x) max_x = x;
                    if (y < min_y) min_y = y;
                    if (y > max_y) max_y = y;
                }
            }
        }
        if (max_x < min_x || max_y < min_y) {
            send_json(res, {{"detail", "Provided region mask contains no active pixels."}}, 400);
            return;
        }
        const std::array<int, 4> active_roi{min_x, min_y, max_x + 1, max_y + 1};

        // 4. Configure 3-Tier + Tone Match options
        const json current_settings = ctx.settings_manager.load();
        pipeline::InpaintOptions opts;
        populate_inpaint_options_from_settings(opts, current_settings);
        opts.bboxes = std::vector<std::array<int, 4>>{active_roi};
        opts.refine_mask = false;  // Respect exact manual brush / spot-remove mask
        try {
            if (body.contains("inpainting_model") && body["inpainting_model"].is_string()) {
                const std::string im = util::trim_ascii(body["inpainting_model"].get<std::string>());
                if (!im.empty()) {
                    opts.inpainting_model = SettingsManager::normalize_inpainting_model(im);
                }
            }
            if (body.contains("enable_3tier_inpaint") && body["enable_3tier_inpaint"].is_boolean()) {
                opts.enable_3tier_inpaint = body["enable_3tier_inpaint"].get<bool>();
            }
            if (body.contains("enable_tone_match") && body["enable_tone_match"].is_boolean()) {
                opts.enable_tone_match = body["enable_tone_match"].get<bool>();
            }
        } catch (const std::invalid_argument& ex) {
            send_json(res, {{"detail", ex.what()}}, 400);
            return;
        }

        const bool include_base64 = body.value("include_base64", false);
        constexpr float kFeatherPx = 4.0f;

        try {
            ctx.cancel_pending_unload();
            pipeline::InpaintResult inpaint_res;
            {
                std::lock_guard<std::mutex> lock(ctx.inference_mutex);
                inpaint_res = ctx.inpainter->inpaint_rgb(rgb_image.data(), orig_w, orig_h, region_mask, opts);
            }

            // 5. Composite with a 4 px Euclidean feather (Felzenszwalb DT)
            std::vector<uint8_t> composited = rgb_image;
            pipeline::LamaInpainter::composite_feathered_region(
                composited, inpaint_res.rgb, region_mask, orig_w, orig_h, active_roi, kFeatherPx);

            const auto png_bytes = pipeline::LamaInpainter::encode_rgb_png(composited, orig_w, orig_h);
            const auto [cleaned_id, cleaned_url] = save_inpainted_png_to_cache(png_bytes);
            const std::string image_payload = include_base64
                ? ("data:image/png;base64," +
                   util::base64_encode(png_bytes.data(), png_bytes.size()))
                : cleaned_url;

            send_json(res, {
                {"dimensions", {{"width", orig_w}, {"height", orig_h}}},
                {"mask_rect", json::array({active_roi[0], active_roi[1], active_roi[2], active_roi[3]})},
                {"feather_px", kFeatherPx},
                {"execution_provider", inpaint_res.execution_provider},
                {"inpainting_model", inpaint_res.model_id},
                {"tiles_inpainted", inpaint_res.tiles_processed},
                {"tier1_blocks", inpaint_res.tier1_blocks},
                {"tier2_blocks", inpaint_res.tier2_blocks},
                {"tier3_blocks", inpaint_res.tier3_blocks},
                {"gpu_skipped", inpaint_res.gpu_skipped},
                {"tone_match_applied", inpaint_res.tone_match_applied},
                {"cleaned_image_id", cleaned_id},
                {"cleaned_image_url", cleaned_url},
                {"inpainted_image_url", cleaned_url},
                {"cleaned_image", image_payload},
                {"inpainted_image", image_payload},
            });
        } catch (const std::invalid_argument& ex) {
            send_json(res, {{"detail", ex.what()}}, 400);
        } catch (const std::exception& ex) {
            send_json(res, {{"detail", std::string("Region inpainting failed: ") + ex.what()}}, 500);
        }
    });

    // -------------------------------------------------------------------------
    // Stage 4: Context-Aware Multi-Provider Translation (`POST /api/stage/translate`)
    // -------------------------------------------------------------------------

    server.Post("/api/stage/translate", [&ctx](const httplib::Request& req, httplib::Response& res) {
        json raw_blocks = json::array();
        json overrides = json::object();
        std::string raw_src = "ja";
        std::string raw_tgt = "id";
        std::optional<std::string> uploaded_img_bytes;
        std::optional<std::string> image_url;
        std::optional<std::string> image_base64;

        try {
            if (req.is_multipart_form_data()) {
                std::string raw_blocks_str;
                if (req.form.has_field("blocks")) {
                    raw_blocks_str = req.form.get_field("blocks");
                } else if (req.form.has_field("bubbles")) {
                    raw_blocks_str = req.form.get_field("bubbles");
                } else if (req.form.has_field("dialogues")) {
                    raw_blocks_str = req.form.get_field("dialogues");
                }
                if (!util::trim_ascii(raw_blocks_str).empty()) {
                    raw_blocks = json::parse(raw_blocks_str, nullptr, false);
                    if (raw_blocks.is_discarded() || !raw_blocks.is_array()) {
                        send_json(res, {{"detail", "'blocks' form field must be a valid JSON array."}}, 400);
                        return;
                    }
                }

                overrides = extract_multipart_translation_overrides(req);

                if (req.form.has_file("image")) {
                    uploaded_img_bytes = req.form.get_file("image").content;
                } else if (req.form.has_file("file")) {
                    uploaded_img_bytes = req.form.get_file("file").content;
                }

                if (req.form.has_field("source_language") && !util::trim_ascii(req.form.get_field("source_language")).empty()) {
                    raw_src = req.form.get_field("source_language");
                } else if (req.form.has_field("source_lang") && !util::trim_ascii(req.form.get_field("source_lang")).empty()) {
                    raw_src = req.form.get_field("source_lang");
                }

                if (req.form.has_field("target_language") && !util::trim_ascii(req.form.get_field("target_language")).empty()) {
                    raw_tgt = req.form.get_field("target_language");
                } else if (req.form.has_field("target_lang") && !util::trim_ascii(req.form.get_field("target_lang")).empty()) {
                    raw_tgt = req.form.get_field("target_lang");
                }

                if (req.form.has_field("image_url") && !util::trim_ascii(req.form.get_field("image_url")).empty()) {
                    image_url = req.form.get_field("image_url");
                }
                if (req.form.has_field("image_base64") && !util::trim_ascii(req.form.get_field("image_base64")).empty()) {
                    image_base64 = req.form.get_field("image_base64");
                }
            } else {
                if (util::trim_ascii(req.body).empty()) {
                    send_json(res, {{"detail", "Empty request body."}}, 400);
                    return;
                }
                const json body = json::parse(req.body, nullptr, false);
                if (body.is_discarded() || !body.is_object()) {
                    send_json(res, {{"detail", "Invalid JSON request body."}}, 400);
                    return;
                }

                if (body.contains("blocks") && body["blocks"].is_array() && !body["blocks"].empty()) {
                    raw_blocks = body["blocks"];
                } else if (body.contains("bubbles") && body["bubbles"].is_array() && !body["bubbles"].empty()) {
                    raw_blocks = body["bubbles"];
                } else if (body.contains("dialogues") && body["dialogues"].is_array() && !body["dialogues"].empty()) {
                    raw_blocks = body["dialogues"];
                } else if (body.contains("blocks") && body["blocks"].is_array()) {
                    raw_blocks = body["blocks"];
                }

                if (body.contains("source_language") && body["source_language"].is_string() &&
                    !util::trim_ascii(body["source_language"].get<std::string>()).empty()) {
                    raw_src = body["source_language"].get<std::string>();
                } else if (body.contains("source_lang") && body["source_lang"].is_string() &&
                           !util::trim_ascii(body["source_lang"].get<std::string>()).empty()) {
                    raw_src = body["source_lang"].get<std::string>();
                }

                if (body.contains("target_language") && body["target_language"].is_string() &&
                    !util::trim_ascii(body["target_language"].get<std::string>()).empty()) {
                    raw_tgt = body["target_language"].get<std::string>();
                } else if (body.contains("target_lang") && body["target_lang"].is_string() &&
                           !util::trim_ascii(body["target_lang"].get<std::string>()).empty()) {
                    raw_tgt = body["target_lang"].get<std::string>();
                }

                if (body.contains("image_url") && body["image_url"].is_string() &&
                    !util::trim_ascii(body["image_url"].get<std::string>()).empty()) {
                    image_url = body["image_url"].get<std::string>();
                }
                if (body.contains("image_base64") && body["image_base64"].is_string() &&
                    !util::trim_ascii(body["image_base64"].get<std::string>()).empty()) {
                    image_base64 = body["image_base64"].get<std::string>();
                }

                if (body.contains("config") && body["config"].is_object()) {
                    overrides = body["config"];
                }
                for (const char* top_key : {
                         "provider", "model", "base_url", "api_key",
                         "temperature", "top_p", "top_k", "max_tokens",
                         "frequency_penalty", "reasoning_effort", "translation_tone",
                         "honorifics_policy",
                         "strip_thinking", "use_vision", "vision_max_side",
                         "custom_instructions", "glossary", "timeout"}) {
                    if (body.contains(top_key) && !body[top_key].is_null() && !overrides.contains(top_key)) {
                        overrides[top_key] = body[top_key];
                    }
                }
            }

            const std::string src_lang = pipeline::ComicTranslator::normalize_source_language(raw_src);
            const std::string tgt_lang = pipeline::ComicTranslator::normalize_target_language(raw_tgt);
            const auto input_items = parse_translate_block_inputs(raw_blocks);

            const json current_settings = ctx.settings_manager.load();
            const auto translator_cfg = pipeline::TranslatorConfig::from_settings_with_overrides(
                current_settings, overrides);
            pipeline::ComicTranslator translator(translator_cfg);

            DecodedOptionalImage page_img = decode_optional_page_image(
                uploaded_img_bytes, image_url, image_base64);

            std::optional<std::string> page_image_data_uri;
            json page_image_dims = nullptr;
            if (page_img.valid) {
                page_image_dims = {{"width", page_img.width}, {"height", page_img.height}};
                if (translator.config().use_vision) {
                    page_image_data_uri = pipeline::ComicTranslator::encode_rgb_for_vision(
                        page_img.rgb.data(),
                        page_img.width,
                        page_img.height,
                        translator.config().vision_max_side);
                }
            }

            std::vector<pipeline::DialogueBlockInput> dialogue_inputs;
            dialogue_inputs.reserve(input_items.size());
            for (const auto& item : input_items) {
                pipeline::DialogueBlockInput di;
                di.id = item.id;
                di.source_text = item.original_text;
                di.bubble_class = item.bubble_class;
                di.panel_id = item.panel_id;
                di.speaker_id = item.speaker_id;
                dialogue_inputs.push_back(std::move(di));
            }

            pipeline::TranslateRequestOptions req_opts;
            req_opts.source_lang = src_lang;
            req_opts.target_lang = tgt_lang;
            req_opts.page_image_data_uri = page_image_data_uri;
            req_opts.use_vision = translator.config().use_vision;
            if (req.is_multipart_form_data()) {
                if (req.form.has_field("project_id")) {
                    req_opts.project_id = util::trim_ascii(req.form.get_field("project_id"));
                }
                if (req.form.has_field("use_history")) {
                    req_opts.use_history = parse_bool_param(req.form.get_field("use_history"), true);
                }
            } else {
                const json req_body = json::parse(req.body, nullptr, false);
                if (!req_body.is_discarded() && req_body.is_object()) {
                    if (req_body.contains("project_id") && req_body["project_id"].is_string()) {
                        req_opts.project_id = util::trim_ascii(req_body["project_id"].get<std::string>());
                    }
                    if (req_body.contains("use_history") && req_body["use_history"].is_boolean()) {
                        req_opts.use_history = req_body["use_history"].get<bool>();
                    }
                }
            }

            const auto t_tr0 = std::chrono::steady_clock::now();
            const auto translation_res = translator.translate_blocks(dialogue_inputs, req_opts);
            const double tr_run_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_tr0).count();
            std::fprintf(stderr, "[STAGE-TIMING] stage=translate load_ms=0.0 run_ms=%.1f\n", tr_run_ms);
            json translated_blocks = build_translated_blocks_json(
                input_items, translation_res.translations);

            json dialogues_json = json::array();
            for (const auto& d : translation_res.dialogues) {
                dialogues_json.push_back(d.to_json());
            }

            send_json(res, {
                {"status", translation_res.status},
                {"provider", translation_res.provider},
                {"model", translation_res.model},
                {"vision_used", translation_res.vision_used},
                {"echo_retried", translation_res.echo_retried},
                {"history_compacted", translation_res.history_compacted},
                {"leaked_block_ids", translation_res.leaked_block_ids},
                {"anomaly_block_ids", translation_res.anomaly_block_ids},
                {"reasoning_effort", translation_res.reasoning_effort},
                {"source_lang", src_lang},
                {"target_lang", tgt_lang},
                {"source_language", src_lang},
                {"target_language", tgt_lang},
                {"has_page_image", page_img.valid},
                {"page_image_dimensions", page_image_dims},
                {"translations", translation_res.translations},
                {"dialogues", std::move(dialogues_json)},
                {"blocks", translated_blocks},
                {"bubbles", std::move(translated_blocks)},
            });
        } catch (const ComicExportError& ex) {
            send_json(res, {{"detail", ex.what()}}, 400);
        } catch (const std::invalid_argument& ex) {
            send_json(res, {{"detail", ex.what()}}, 400);
        } catch (const pipeline::ProviderConnectionError& ex) {
            send_json(res, {{"detail", ex.what()}}, 503);
        } catch (const pipeline::ProviderTranslationError& ex) {
            send_json(res, {{"detail", ex.what()}}, 502);
        } catch (const std::exception& ex) {
            send_json(res, {{"detail", std::string("Translation failed: ") + ex.what()}}, 500);
        }
    });

    // -------------------------------------------------------------------------
    // Retranslate Existing Dialogue Blocks (`POST /api/retranslate`, `/api/pipeline/translate`)
    // -------------------------------------------------------------------------

    auto handle_retranslate = [&ctx](const httplib::Request& req, httplib::Response& res) {
        if (util::trim_ascii(req.body).empty()) {
            send_json(res, {{"detail", "Empty request body."}}, 400);
            return;
        }
        const json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded() || !body.is_object()) {
            send_json(res, {{"detail", "Invalid JSON request body."}}, 400);
            return;
        }

        try {
            std::string raw_src = "ja";
            if (body.contains("source_language") && body["source_language"].is_string() &&
                !util::trim_ascii(body["source_language"].get<std::string>()).empty()) {
                raw_src = body["source_language"].get<std::string>();
            } else if (body.contains("source_lang") && body["source_lang"].is_string() &&
                       !util::trim_ascii(body["source_lang"].get<std::string>()).empty()) {
                raw_src = body["source_lang"].get<std::string>();
            }

            std::string raw_tgt = "id";
            if (body.contains("target_language") && body["target_language"].is_string() &&
                !util::trim_ascii(body["target_language"].get<std::string>()).empty()) {
                raw_tgt = body["target_language"].get<std::string>();
            } else if (body.contains("target_lang") && body["target_lang"].is_string() &&
                       !util::trim_ascii(body["target_lang"].get<std::string>()).empty()) {
                raw_tgt = body["target_lang"].get<std::string>();
            }

            const std::string src_lang = pipeline::ComicTranslator::normalize_source_language(raw_src);
            const std::string tgt_lang = pipeline::ComicTranslator::normalize_target_language(raw_tgt);

            json raw_blocks = json::array();
            if (body.contains("blocks") && body["blocks"].is_array() && !body["blocks"].empty()) {
                raw_blocks = body["blocks"];
            } else if (body.contains("bubbles") && body["bubbles"].is_array() && !body["bubbles"].empty()) {
                raw_blocks = body["bubbles"];
            } else if (body.contains("dialogues") && body["dialogues"].is_array() && !body["dialogues"].empty()) {
                raw_blocks = body["dialogues"];
            }
            const auto input_items = parse_translate_block_inputs(raw_blocks);

            json overrides = json::object();
            if (body.contains("config") && body["config"].is_object()) {
                overrides = body["config"];
            }
            for (const char* top_key : {
                     "provider", "model", "base_url", "api_key",
                     "temperature", "top_p", "top_k", "max_tokens",
                     "frequency_penalty", "reasoning_effort", "translation_tone",
                     "honorifics_policy",
                     "strip_thinking", "use_vision", "vision_max_side",
                     "custom_instructions", "glossary", "timeout"}) {
                if (body.contains(top_key) && !body[top_key].is_null()) {
                    overrides[top_key] = body[top_key];
                }
            }

            const json current_settings = ctx.settings_manager.load();
            const auto translator_cfg = pipeline::TranslatorConfig::from_settings_with_overrides(
                current_settings, overrides);
            pipeline::ComicTranslator translator(translator_cfg);

            std::optional<std::string> page_image_data_uri;
            if (translator.config().use_vision) {
                std::optional<std::string> image_url;
                std::optional<std::string> image_base64;
                if (body.contains("image_url") && body["image_url"].is_string() &&
                    !util::trim_ascii(body["image_url"].get<std::string>()).empty()) {
                    image_url = body["image_url"].get<std::string>();
                }
                if (body.contains("image_base64") && body["image_base64"].is_string() &&
                    !util::trim_ascii(body["image_base64"].get<std::string>()).empty()) {
                    image_base64 = body["image_base64"].get<std::string>();
                }
                DecodedOptionalImage page_img = decode_optional_page_image(
                    std::nullopt, image_url, image_base64);
                if (page_img.valid) {
                    page_image_data_uri = pipeline::ComicTranslator::encode_rgb_for_vision(
                        page_img.rgb.data(),
                        page_img.width,
                        page_img.height,
                        translator.config().vision_max_side);
                }
            }

            std::vector<pipeline::DialogueBlockInput> dialogue_inputs;
            dialogue_inputs.reserve(input_items.size());
            for (const auto& item : input_items) {
                pipeline::DialogueBlockInput di;
                di.id = item.id;
                di.source_text = item.original_text;
                di.bubble_class = item.bubble_class;
                di.panel_id = item.panel_id;
                di.speaker_id = item.speaker_id;
                dialogue_inputs.push_back(std::move(di));
            }

            pipeline::TranslateRequestOptions req_opts;
            req_opts.source_lang = src_lang;
            req_opts.target_lang = tgt_lang;
            req_opts.page_image_data_uri = page_image_data_uri;
            req_opts.use_vision = translator.config().use_vision;
            if (body.contains("project_id") && body["project_id"].is_string()) {
                req_opts.project_id = util::trim_ascii(body["project_id"].get<std::string>());
            }
            if (body.contains("use_history") && body["use_history"].is_boolean()) {
                req_opts.use_history = body["use_history"].get<bool>();
            }

            const auto t_tr0 = std::chrono::steady_clock::now();
            const auto translation_res = translator.translate_blocks(dialogue_inputs, req_opts);
            const double tr_run_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_tr0).count();
            std::fprintf(stderr, "[STAGE-TIMING] stage=translate load_ms=0.0 run_ms=%.1f\n", tr_run_ms);
            json retranslated_blocks = build_translated_blocks_json(
                input_items, translation_res.translations);

            json dialogues_json = json::array();
            for (const auto& d : translation_res.dialogues) {
                dialogues_json.push_back(d.to_json());
            }

            send_json(res, {
                {"status", translation_res.status},
                {"provider", translation_res.provider},
                {"model", translation_res.model},
                {"vision_used", translation_res.vision_used},
                {"echo_retried", translation_res.echo_retried},
                {"history_compacted", translation_res.history_compacted},
                {"leaked_block_ids", translation_res.leaked_block_ids},
                {"anomaly_block_ids", translation_res.anomaly_block_ids},
                {"reasoning_effort", translation_res.reasoning_effort},
                {"source_lang", src_lang},
                {"target_lang", tgt_lang},
                {"source_language", src_lang},
                {"target_language", tgt_lang},
                {"translations", translation_res.translations},
                {"dialogues", std::move(dialogues_json)},
                {"blocks", retranslated_blocks},
                {"bubbles", std::move(retranslated_blocks)},
            });
        } catch (const ComicExportError& ex) {
            send_json(res, {{"detail", ex.what()}}, 400);
        } catch (const std::invalid_argument& ex) {
            send_json(res, {{"detail", ex.what()}}, 400);
        } catch (const pipeline::ProviderConnectionError& ex) {
            send_json(res, {{"detail", ex.what()}}, 503);
        } catch (const pipeline::ProviderTranslationError& ex) {
            send_json(res, {{"detail", ex.what()}}, 502);
        } catch (const std::exception& ex) {
            send_json(res, {{"detail", std::string("Retranslation failed: ") + ex.what()}}, 500);
        }
    };
    server.Post("/api/retranslate", handle_retranslate);
    server.Post("/api/pipeline/translate", handle_retranslate);

    // -------------------------------------------------------------------------
    // Full End-to-End Page Pipeline (`POST /api/process-page`, `/api/pipeline/process-page`)
    // Detect -> Reading-Order Sort -> OCR -> Tile-Based LaMa Inpaint -> LLM Translate
    // -------------------------------------------------------------------------

    auto handle_process_page = [&ctx](const httplib::Request& req, httplib::Response& res) {
        if (!req.is_multipart_form_data()) {
            send_json(res, {{"detail", "Expected multipart/form-data upload with field 'image' or 'file'."}}, 400);
            return;
        }

        httplib::FormData upload;
        if (req.form.has_file("image")) {
            upload = req.form.get_file("image");
        } else if (req.form.has_file("file")) {
            upload = req.form.get_file("file");
        } else {
            send_json(res, {{"detail", "Missing uploaded image file. Provide multipart form field 'image' or 'file'."}}, 400);
            return;
        }
        if (upload.content.empty()) {
            send_json(res, {{"detail", "Uploaded image file is empty."}}, 400);
            return;
        }

        const json current_settings = ctx.settings_manager.load();

        std::string src_lang;
        std::string tgt_lang;
        bool include_base64 = false;
        pipeline::DetectionOptions det_opts;
        pipeline::OcrOptions ocr_opts;
        pipeline::InpaintOptions inpaint_opts;
        populate_detection_options_from_settings(det_opts, current_settings);
        populate_ocr_options_from_settings(ocr_opts, current_settings);
        ocr_opts.auto_mask_furigana_ocr = current_settings.value("auto_mask_furigana_ocr", true);
        populate_inpaint_options_from_settings(inpaint_opts, current_settings);
        std::string effective_ocr_model;
        json translation_overrides = json::object();

        try {
            std::string raw_src = current_settings.value("source_lang", std::string("ja"));
            if (req.form.has_field("source_language") && !util::trim_ascii(req.form.get_field("source_language")).empty()) {
                raw_src = req.form.get_field("source_language");
            } else if (req.form.has_field("source_lang") && !util::trim_ascii(req.form.get_field("source_lang")).empty()) {
                raw_src = req.form.get_field("source_lang");
            }

            std::string raw_tgt = current_settings.value("target_lang", std::string("id"));
            if (req.form.has_field("target_language") && !util::trim_ascii(req.form.get_field("target_language")).empty()) {
                raw_tgt = req.form.get_field("target_language");
            } else if (req.form.has_field("target_lang") && !util::trim_ascii(req.form.get_field("target_lang")).empty()) {
                raw_tgt = req.form.get_field("target_lang");
            }

            src_lang = pipeline::ComicTranslator::normalize_source_language(raw_src);
            tgt_lang = pipeline::ComicTranslator::normalize_target_language(raw_tgt);

            if (req.form.has_field("include_base64")) {
                include_base64 = parse_bool_param(req.form.get_field("include_base64"), false);
            }
            if (req.has_param("include_base64")) {
                include_base64 = include_base64 || parse_bool_param(req.get_param_value("include_base64"), false);
            }

            det_opts.source_language = src_lang;
            if (auto cf = parse_optional_float_field(req, "conf_threshold"); cf.has_value()) {
                det_opts.conf_threshold = cf;
            }
            if (auto nf = parse_optional_float_field(req, "nms_threshold"); nf.has_value()) {
                det_opts.nms_threshold = nf;
            }
            if (auto mf = parse_optional_float_field(req, "mask_threshold"); mf.has_value()) {
                det_opts.mask_threshold = mf;
            }
            apply_optional_nullable_threshold_field(req, "text_threshold", det_opts.text_threshold);
            apply_optional_nullable_threshold_field(req, "bubble_threshold", det_opts.bubble_threshold);
            apply_optional_nullable_threshold_field(req, "panel_threshold", det_opts.panel_threshold);

            if (req.form.has_field("detection_model")) {
                const std::string dm = util::trim_ascii(req.form.get_field("detection_model"));
                if (!dm.empty()) {
                    det_opts.detection_model = SettingsManager::normalize_detection_model(dm);
                    det_opts.allow_model_fallback = false;
                }
            } else if (req.form.has_field("detector_backend")) {
                const std::string db = util::trim_ascii(req.form.get_field("detector_backend"));
                if (!db.empty()) {
                    det_opts.detector_backend = db;
                    if (util::to_lower_ascii(db) != "auto") {
                        det_opts.detection_model = SettingsManager::normalize_detection_model(db);
                        det_opts.allow_model_fallback = false;
                    }
                }
            }
            if (req.form.has_field("bbox_padding") || req.form.has_field("box_padding")) {
                const std::string pad_str = util::trim_ascii(
                    req.form.has_field("bbox_padding") ? req.form.get_field("bbox_padding") : req.form.get_field("box_padding"));
                if (!pad_str.empty()) {
                    try {
                        det_opts.box_padding = std::max(0, std::min(64, std::stoi(pad_str)));
                    } catch (...) {
                        throw std::invalid_argument("Invalid integer for 'bbox_padding': '" + pad_str + "'");
                    }
                }
            }
            if (req.form.has_field("reading_order")) {
                const std::string ro = util::to_lower_ascii(util::trim_ascii(req.form.get_field("reading_order")));
                if (ro == "auto" || ro == "rtl" || ro == "ltr") {
                    det_opts.reading_order = ro;
                }
            }

            ocr_opts.source_lang = src_lang;
            if (req.form.has_field("ocr_model")) {
                const std::string om = util::trim_ascii(req.form.get_field("ocr_model"));
                if (!om.empty()) {
                    ocr_opts.ocr_model = SettingsManager::normalize_ocr_model(om);
                }
            }
            effective_ocr_model = pipeline::OcrEngine::resolve_effective_ocr_model(
                ocr_opts.ocr_model, src_lang);

            if (req.form.has_field("inpainting_model")) {
                const std::string im = util::trim_ascii(req.form.get_field("inpainting_model"));
                if (!im.empty()) {
                    inpaint_opts.inpainting_model = SettingsManager::normalize_inpainting_model(im);
                    inpaint_opts.allow_model_fallback = false;
                }
            }
            if (req.form.has_field("lama_tile_size") || req.form.has_field("tile_size")) {
                const std::string ts_str = util::trim_ascii(
                    req.form.has_field("lama_tile_size") ? req.form.get_field("lama_tile_size") : req.form.get_field("tile_size"));
                if (!ts_str.empty()) {
                    try {
                        inpaint_opts.tile_size = std::max(256, std::min(1024, std::stoi(ts_str)));
                    } catch (...) {
                        throw std::invalid_argument("Invalid integer for 'lama_tile_size': '" + ts_str + "'");
                    }
                }
            }
            if (req.form.has_field("tile_padding")) {
                const std::string tp_str = util::trim_ascii(req.form.get_field("tile_padding"));
                if (!tp_str.empty()) {
                    try {
                        inpaint_opts.tile_padding = std::max(0, std::min(128, std::stoi(tp_str)));
                    } catch (...) {
                        throw std::invalid_argument("Invalid integer for 'tile_padding': '" + tp_str + "'");
                    }
                }
            }
            if (req.form.has_field("refine_mask")) {
                inpaint_opts.refine_mask = parse_bool_param(req.form.get_field("refine_mask"), inpaint_opts.refine_mask);
            }

            translation_overrides = extract_multipart_translation_overrides(req);
        } catch (const std::invalid_argument& ex) {
            send_json(res, {{"detail", ex.what()}}, 400);
            return;
        }

        // Verify local CV/OCR/Inpainting models before decoding/inferencing
        const std::string det_selector =
            !det_opts.detection_model.empty() ? det_opts.detection_model : det_opts.detector_backend;
        const std::string det_sel_lower = util::to_lower_ascii(det_selector);
        const bool is_cpu_det = det_opts.force_cpu ||
            (pipeline::ModelManager::get_primary_provider(det_opts.force_cpu) == "CPUExecutionProvider");

        auto find_yolo_model = [&](bool prefer_int8) -> std::optional<fs::path> {
            const std::array<const char*, 4> order = prefer_int8
                ? std::array<const char*, 4>{
                      "vellum-det-yolo11m-seg-1024-int8/vellum-det-yolo11m-seg-1024-int8.onnx",
                      "vellum-det-yolo11m-seg-1024-fp16/vellum-det-yolo11m-seg-1024-fp16.onnx",
                      "vellum-det-yolo11m-seg-1024-int8.onnx",
                      "vellum-det-yolo11m-seg-1024-fp16.onnx"}
                : std::array<const char*, 4>{
                      "vellum-det-yolo11m-seg-1024-fp16/vellum-det-yolo11m-seg-1024-fp16.onnx",
                      "vellum-det-yolo11m-seg-1024-int8/vellum-det-yolo11m-seg-1024-int8.onnx",
                      "vellum-det-yolo11m-seg-1024-fp16.onnx",
                      "vellum-det-yolo11m-seg-1024-int8.onnx"};
            std::vector<fs::path> roots{ctx.model_manager->models_dir()};
            if (ctx.model_manager->fallback_models_dir().has_value()) {
                roots.push_back(*ctx.model_manager->fallback_models_dir());
            }
            std::error_code ec;
            for (const char* fname : order) {
                for (const auto& root : roots) {
                    const fs::path candidate = root / util::utf8_to_wide(fname);
                    if (fs::is_regular_file(candidate, ec) && !ec && fs::file_size(candidate, ec) > 1024ULL * 1024ULL) {
                        return candidate;
                    }
                }
            }
            return std::nullopt;
        };

        std::optional<fs::path> yolo_path;
        if (det_sel_lower.empty() || det_sel_lower == "auto" ||
            det_sel_lower.find("yolo") != std::string::npos ||
            det_sel_lower.find("rfdetr") != std::string::npos) {
            yolo_path = find_yolo_model(is_cpu_det || det_sel_lower.find("int8") != std::string::npos);
        }

        vellum::detector::BackendType target_det_backend = vellum::detector::BackendType::Yolo11Seg;
        std::string resolved_det_model_path;
        if (yolo_path.has_value()) {
            target_det_backend = vellum::detector::BackendType::Yolo11Seg;
            resolved_det_model_path = util::path_to_utf8(*yolo_path);
        } else {
            const auto legacy_det = ctx.model_manager->resolve_detector_model(det_selector, det_opts.allow_model_fallback);
            if (!legacy_det.has_value()) {
                send_json(res, {{"detail", "Requested detector ONNX weights ('" + det_selector + "') are missing. Download or import local models via Settings -> Pipeline first."}}, 503);
                return;
            }
            target_det_backend = vellum::detector::BackendType::LegacyCtd;
            resolved_det_model_path = util::path_to_utf8(legacy_det->model_path);
        }
        if (effective_ocr_model == "manga-ocr") {
            if (!ctx.model_manager->resolve_manga_ocr_models().has_value()) {
                send_json(res, {{"detail", "Japanese manga-ocr ONNX weights are missing. Download or import local models via Settings -> Pipeline first."}}, 503);
                return;
            }
        } else if (effective_ocr_model == "baberu-ocr") {
            if (!ctx.model_manager->resolve_baberu_ocr_models().has_value()) {
                send_json(res, {{"detail", "Baberu OCR ONNX weights are missing in ./models/baberu-ocr/."}}, 503);
                return;
            }
        } else if (effective_ocr_model == "hayai-ocr") {
            if (!ctx.model_manager->resolve_hayai_ocr_models().has_value()) {
                send_json(res, {{"detail", "Hayai OCR ONNX weights are missing in ./models/hayai-ocr/."}}, 503);
                return;
            }
        } else if (effective_ocr_model == "baberu-ocr") {
            if (!ctx.model_manager->resolve_baberu_ocr_models().has_value()) {
                send_json(res, {{"detail", "Baberu OCR ONNX weights are missing in ./models/baberu-ocr/."}}, 503);
                return;
            }
        } else if (effective_ocr_model == "hayai-ocr") {
            if (!ctx.model_manager->resolve_hayai_ocr_models().has_value()) {
                send_json(res, {{"detail", "Hayai OCR ONNX weights are missing in ./models/hayai-ocr/."}}, 503);
                return;
            }
        } else if (effective_ocr_model == "rapidocr-ppocrv4") {
            if (!ctx.model_manager->resolve_rapidocr_paths(src_lang).has_value()) {
                send_json(res, {{"detail", "RapidOCR (" + src_lang + ") PP-OCRv4 ONNX weights are missing. Call GET /api/models/download first."}}, 503);
                return;
            }
        }
        const bool has_page_inpaint_weights =
            (inpaint_opts.inpainting_model == "aot-inpainting" ||
             inpaint_opts.inpainting_model == "flux-2-klein" ||
             inpaint_opts.inpainting_model == "rorem-mixed")
                ? (ctx.model_manager->resolve_aot_model().has_value() || ctx.model_manager->resolve_lama_model().has_value())
                : ctx.model_manager->resolve_lama_model(inpaint_opts.inpainting_model, inpaint_opts.allow_model_fallback).has_value();
        if (!has_page_inpaint_weights) {
            send_json(res, {{"detail", "Requested Inpainting ONNX weights ('" + inpaint_opts.inpainting_model + "') are missing. Download or import local models via Settings -> Pipeline first."}}, 503);
            return;
        }

        std::unique_ptr<pipeline::ComicTranslator> translator;
        try {
            const auto translator_cfg = pipeline::TranslatorConfig::from_settings_with_overrides(
                current_settings, translation_overrides);
            translator = std::make_unique<pipeline::ComicTranslator>(translator_cfg);
        } catch (const std::invalid_argument& ex) {
            send_json(res, {{"detail", ex.what()}}, 400);
            return;
        }

        const std::string rgb_cache_key = AppContext::make_rgb_cache_key(
            upload.filename, upload.content.data(), upload.content.size());
        int orig_w = 0;
        int orig_h = 0;
        std::vector<uint8_t> rgb_image;
        if (!ctx.get_cached_rgb(rgb_cache_key, rgb_image, orig_w, orig_h) ||
            rgb_image.empty() || orig_w <= 0 || orig_h <= 0) {
            try {
                rgb_image = pipeline::LamaInpainter::decode_rgb_from_bytes(
                    reinterpret_cast<const uint8_t*>(upload.content.data()),
                    upload.content.size(),
                    orig_w,
                    orig_h);
                ctx.put_cached_rgb(rgb_cache_key, rgb_image.data(), orig_w, orig_h);
            } catch (const std::invalid_argument& ex) {
                send_json(res, {{"detail", ex.what()}}, 400);
                return;
            }
        }

        vellum::detector::PageDetectionResult v2_det_result;
        std::vector<uint8_t> page_mask;
        std::unordered_map<std::string, std::array<int, 4>> bubble_box_by_id;
        std::unordered_map<std::string, std::array<int, 4>> safe_box_by_id;
        std::unordered_map<std::string, size_t> det_index_by_id;
        pipeline::OcrStageResult ocr_result;
        pipeline::InpaintResult inpaint_result;
        std::string mask_id;
        std::string mask_url;
        std::string cleaned_image_id;
        std::string cleaned_image_url;
        std::string cleaned_image_payload;

        const BatchKeepAliveHint keep_hint = parse_batch_keep_alive(req);
        const bool want_auto_unload = current_settings.value("auto_unload_vram", true);
        const auto hw_profile = pipeline::ModelManager::query_hardware_profile();
        const bool constrain_memory =
            want_auto_unload &&
            (hw_profile.low_memory_mode || pipeline::ModelManager::is_under_memory_pressure());

        // Adaptive RAM/VRAM policy:
        // - Standard/High-headroom PCs (e.g. >=12 GB RAM & >=6 GB VRAM): keep all 3 Ort::Sessions
        //   cached across pages in a batch and unload VRAM once after the final page.
        // - Low-spec PCs (<10 GB RAM or <5 GB VRAM) or live high RAM pressure (>=86% used / <1.5 GB free
        //   while LM Studio is loaded): unload each stage immediately so peak VRAM stays <600 MB.
        det_opts.auto_unload = constrain_memory;
        ocr_opts.auto_unload = constrain_memory;
        inpaint_opts.auto_unload = constrain_memory;

        pipeline::PageTranslationResult translation_res;
        std::future<pipeline::PageTranslationResult> trans_future;
        bool trans_started = false;

        struct LiveStageGuard {
            AppContext& app;
            ~LiveStageGuard() { app.clear_live_stage(); }
        } live_stage_guard{ctx};

        try {
            ctx.cancel_pending_unload();
            // Stages 1 -> 2 -> 3 serialized under inference_mutex with warm Ort::Session reuse
            {
                std::lock_guard<std::mutex> lock(ctx.inference_mutex);

                // Stage 1: Detector Engine v2 + Adaptive Tiler (YOLO11m-Seg / RF-DETR-Seg / Legacy CTD)
                ctx.set_live_stage("detect", det_selector, 1, 4);
                vellum::detector::DetectorConfig v2_cfg;
                v2_cfg.model_path = resolved_det_model_path;
                v2_cfg.backend = target_det_backend;
                v2_cfg.force_cpu = det_opts.force_cpu;
                v2_cfg.keep_session_alive = !det_opts.auto_unload;
                v2_cfg.enable_adaptive_tiling = current_settings.value("enable_adaptive_tiling", true);
                v2_cfg.enable_cv_style_detect = current_settings.value("enable_cv_style_detect", true);
                v2_cfg.enable_waist_cut = current_settings.value("enable_waist_cut", true);
                v2_cfg.auto_deskew_scans = current_settings.value("auto_deskew_scans", false);
                {
                    std::string auto_prec = current_settings.value("detector_precision", std::string("balanced"));
                    if (req.form.has_field("detector_precision")) {
                        const std::string dp = util::trim_ascii(req.form.get_field("detector_precision"));
                        if (!dp.empty()) {
                            auto_prec = SettingsManager::normalize_detector_precision(dp);
                        }
                    }
                    v2_cfg.precision = vellum::detector::parse_detector_precision(auto_prec);
                }
                v2_cfg.sfx_suppress_iou = static_cast<float>(current_settings.value("sfx_suppress_iou", 0.60));
                if (current_settings.contains("whisper_threshold") && current_settings["whisper_threshold"].is_number()) {
                    v2_cfg.class_thresholds[static_cast<size_t>(vellum::detector::ClassId::WhisperBubble)] =
                        current_settings["whisper_threshold"].get<float>();
                }
                if (current_settings.contains("borderless_threshold") && current_settings["borderless_threshold"].is_number()) {
                    v2_cfg.class_thresholds[static_cast<size_t>(vellum::detector::ClassId::BorderlessDialogue)] =
                        current_settings["borderless_threshold"].get<float>();
                }
                if (det_opts.reading_order == "ltr") {
                    v2_cfg.reading_direction = vellum::detector::ReadingDirection::LTR;
                } else if (det_opts.reading_order == "rtl") {
                    v2_cfg.reading_direction = vellum::detector::ReadingDirection::RTL;
                } else {
                    v2_cfg.reading_direction = (src_lang == "ja")
                        ? vellum::detector::ReadingDirection::RTL
                        : vellum::detector::ReadingDirection::LTR;
                }
                if (det_opts.nms_threshold.has_value()) {
                    v2_cfg.nms_iou_threshold = *det_opts.nms_threshold;
                }
                if (det_opts.conf_threshold.has_value()) {
                    v2_cfg.class_thresholds[0] = *det_opts.conf_threshold;
                } else if (det_opts.text_threshold.has_value()) {
                    v2_cfg.class_thresholds[0] = *det_opts.text_threshold;
                }
                if (det_opts.bubble_threshold.has_value()) {
                    v2_cfg.class_thresholds[0] = *det_opts.bubble_threshold;
                }
                if (det_opts.panel_threshold.has_value()) {
                    v2_cfg.class_thresholds[static_cast<size_t>(vellum::detector::ClassId::Panel)] = *det_opts.panel_threshold;
                }

                if (!ctx.detector_v2 || ctx.detector_v2_backend != target_det_backend) {
                    if (ctx.detector_v2) {
                        ctx.detector_v2->unload();
                    }
                    ctx.detector_v2 = vellum::detector::DetectorFactory::create(target_det_backend);
                    ctx.detector_v2_backend = target_det_backend;
                }
                ctx.detector_v2->load(v2_cfg);
                v2_det_result = vellum::detector::AdaptiveTiler::detectPage(
                    *ctx.detector_v2, rgb_image.data(), orig_w, orig_h, upload.filename, v2_cfg);

                // Build tight text-stroke inpainting mask strictly inside each dialogue safe_bbox
                // (never pass full YOLO/RF-DETR bubble segmentation masks into LaMa inpainting).
                page_mask = vellum::detector::buildTextStrokeInpaintMask(
                    rgb_image.data(), orig_w, orig_h, v2_det_result.detections);

                const auto mask_png = pipeline::TextDetector::encode_mask_png(
                    page_mask, orig_w, orig_h);
                std::tie(mask_id, mask_url) = save_mask_png_to_cache(mask_png);

                // Stage 2: Multi-Language OCR Router (`manga-ocr` / `rapidocr-ppocrv4` / `paddleocr-vl-gguf`)
                ctx.set_live_stage("ocr", ocr_opts.ocr_model.empty() ? "manga-ocr" : ocr_opts.ocr_model, 2, 4);
                std::vector<pipeline::OcrBubbleInput> ocr_inputs;
                ocr_inputs.reserve(v2_det_result.detections.size());
                std::vector<std::array<int, 4>> detected_bboxes;
                detected_bboxes.reserve(v2_det_result.detections.size());

                for (size_t di = 0; di < v2_det_result.detections.size(); ++di) {
                    const auto& d = v2_det_result.detections[di];
                    if (d.class_id == vellum::detector::ClassId::SfxIgnore) {
                        continue;
                    }
                    const std::string bid = "b_" + std::to_string(d.id);
                    det_index_by_id[bid] = di;
                    const int x1 = static_cast<int>(std::lround(d.bbox.x1));
                    const int y1 = static_cast<int>(std::lround(d.bbox.y1));
                    const int x2 = static_cast<int>(std::lround(d.bbox.x2));
                    const int y2 = static_cast<int>(std::lround(d.bbox.y2));
                    const int sx1 = static_cast<int>(std::lround(d.safe_bbox.x1));
                    const int sy1 = static_cast<int>(std::lround(d.safe_bbox.y1));
                    const int sx2 = static_cast<int>(std::lround(d.safe_bbox.x2));
                    const int sy2 = static_cast<int>(std::lround(d.safe_bbox.y2));

                    pipeline::OcrBubbleInput item;
                    item.id = bid;
                    item.order = d.reading_order;
                    item.bbox = {x1, y1, x2, y2};
                    for (const auto& pt : d.mask.polygon) {
                        item.polygon.push_back({static_cast<int>(std::lround(pt.x)), static_cast<int>(std::lround(pt.y))});
                    }
                    if (item.polygon.empty()) {
                        item.polygon = {
                            {x1, y1}, {x2, y1}, {x2, y2}, {x1, y2}
                        };
                    }
                    item.confidence = d.confidence;
                    item.text_direction =
                        (v2_det_result.reading_direction == vellum::detector::ReadingDirection::RTL &&
                         (y2 - y1) >= (x2 - x1))
                            ? "vertical"
                            : "horizontal";
                    bubble_box_by_id[bid] = item.bbox;
                    safe_box_by_id[bid] = {sx1, sy1, sx2, sy2};
                    detected_bboxes.push_back(item.bbox);
                    ocr_inputs.push_back(std::move(item));
                }

                ocr_opts.page_glyph_mask = &page_mask;
                ocr_opts.page_glyph_mask_w = orig_w;
                ocr_opts.page_glyph_mask_h = orig_h;
                ocr_result = ctx.ocr_engine->recognize_rgb(
                    rgb_image.data(), orig_w, orig_h, ocr_inputs, ocr_opts);

                // Launch Stage 4 (LLM Translation) asynchronously in parallel with Stage 3 (LaMa Inpainting)
                // since translation only depends on OCR text (plus optional compressed vision JPEG).
                const std::string active_llm_name = !translator->config().preferred_model.empty()
                    ? translator->config().preferred_model
                    : translator->config().provider;
                ctx.set_live_stage("inpaint_translate", inpaint_opts.inpainting_model + " + " + active_llm_name, 3, 4);
                std::vector<pipeline::DialogueBlockInput> async_dialogues;
                async_dialogues.reserve(ocr_result.blocks.size());
                for (const auto& b : ocr_result.blocks) {
                    pipeline::DialogueBlockInput di;
                    di.id = b.id;
                    di.source_text = b.source_text;
                    const auto dit = det_index_by_id.find(b.id);
                    if (dit != det_index_by_id.end() && dit->second < v2_det_result.detections.size()) {
                        const auto& det = v2_det_result.detections[dit->second];
                        di.bubble_class = det.class_name;
                        di.panel_id = det.panel_id;
                        di.speaker_id = det.speaker_cluster_id;
                    }
                    async_dialogues.push_back(std::move(di));
                }
                std::optional<std::string> async_vision_uri;
                if (translator->config().use_vision) {
                    try {
                        async_vision_uri = pipeline::ComicTranslator::encode_rgb_for_vision(
                            rgb_image.data(),
                            orig_w,
                            orig_h,
                            translator->config().vision_max_side);
                    } catch (...) {
                        async_vision_uri = std::nullopt;
                    }
                }
                pipeline::TranslateRequestOptions async_req_opts;
                async_req_opts.source_lang = src_lang;
                async_req_opts.target_lang = tgt_lang;
                async_req_opts.page_image_data_uri = std::move(async_vision_uri);
                async_req_opts.use_vision = translator->config().use_vision;
                if (req.form.has_field("project_id")) {
                    async_req_opts.project_id = util::trim_ascii(req.form.get_field("project_id"));
                } else if (translation_overrides.contains("project_id") &&
                           translation_overrides["project_id"].is_string()) {
                    async_req_opts.project_id = util::trim_ascii(
                        translation_overrides["project_id"].get<std::string>());
                }
                if (req.form.has_field("use_history")) {
                    async_req_opts.use_history = parse_bool_param(req.form.get_field("use_history"), true);
                } else if (translation_overrides.contains("use_history") &&
                           translation_overrides["use_history"].is_boolean()) {
                    async_req_opts.use_history = translation_overrides["use_history"].get<bool>();
                }

                // Stage 3: Tile-Based LaMa Inpainting + Solid-Bubble Clean Erase
                // Run synchronously BEFORE Stage 4 LLM so LaMa CUDA tiles never contend with local LM Studio VRAM.
                inpaint_opts.bboxes = detected_bboxes;
                inpaint_opts.refine_mask = false;
                inpaint_result = ctx.inpainter->inpaint_rgb(
                    rgb_image.data(), orig_w, orig_h, page_mask, inpaint_opts);
                ctx.set_live_stage("translate", active_llm_name, 4, 4);

                trans_future = std::async(
                    std::launch::async,
                    [&translator, dialogues = std::move(async_dialogues), req_opts = std::move(async_req_opts)]() {
                        return translator->translate_blocks(dialogues, req_opts);
                    });
                trans_started = true;

                // Unload VRAM immediately once after the final page of a batch (or under memory pressure)
                if (want_auto_unload &&
                    (constrain_memory ||
                     keep_hint.unload_after ||
                     (keep_hint.keep_alive.has_value() && !*keep_hint.keep_alive))) {
                    if (ctx.detector) ctx.detector->unload();
                    if (ctx.detector_v2) ctx.detector_v2->unload();
                    if (ctx.ocr_engine) ctx.ocr_engine->unload();
                    if (ctx.inpainter) ctx.inpainter->unload();
                    pipeline::ModelManager::trim_process_heap();
                }
            }

            if (want_auto_unload && !constrain_memory) {
                if (keep_hint.keep_alive.has_value() && *keep_hint.keep_alive) {
                    // Safety fallback: unload VRAM if batch client disconnects mid-batch
                    ctx.schedule_deferred_unload(60);
                } else if (!keep_hint.unload_after && !keep_hint.keep_alive.has_value()) {
                    // Automatic batch keep-alive: keep Ort::Sessions hot for back-to-back pages,
                    // then unload once after 15s of inactivity when the batch finishes.
                    ctx.schedule_deferred_unload(15);
                }
            }

            if (include_base64) {
                const auto cleaned_png = pipeline::LamaInpainter::encode_rgb_png(
                    inpaint_result.rgb, inpaint_result.width, inpaint_result.height);
                std::tie(cleaned_image_id, cleaned_image_url) = save_inpainted_png_to_cache(cleaned_png);
                cleaned_image_payload =
                    "data:image/png;base64," +
                    util::base64_encode(cleaned_png.data(), cleaned_png.size());
            } else {
                std::tie(cleaned_image_id, cleaned_image_url) = ctx.enqueue_async_png_to_cache(
                    std::move(inpaint_result.rgb), inpaint_result.width, inpaint_result.height);
                cleaned_image_payload = cleaned_image_url;
            }

            // Free large per-page uncompressed image/mask buffers before waiting on Stage 4 LLM HTTP
            page_mask.clear();
            page_mask.shrink_to_fit();
            inpaint_result.rgb.clear();
            inpaint_result.rgb.shrink_to_fit();
            rgb_image.clear();
            rgb_image.shrink_to_fit();
        } catch (const std::invalid_argument& ex) {
            if (trans_started && trans_future.valid()) {
                try { trans_future.wait(); } catch (...) {}
            }
            send_json(res, {{"detail", ex.what()}}, 400);
            return;
        } catch (const std::exception& ex) {
            if (trans_started && trans_future.valid()) {
                try { trans_future.wait(); } catch (...) {}
            }
            send_json(res, {{"detail", std::string("Page CV/OCR/Inpaint pipeline failed: ") + ex.what()}}, 500);
            return;
        }

        // Collect Stage 4 LLM Translation result (already running in parallel with Stage 3)
        try {
            translation_res = trans_future.get();
        } catch (const pipeline::ProviderConnectionError& ex) {
            send_json(res, {{"detail", ex.what()}}, 503);
            return;
        } catch (const pipeline::ProviderTranslationError& ex) {
            send_json(res, {{"detail", ex.what()}}, 502);
            return;
        } catch (const std::exception& ex) {
            send_json(res, {{"detail", std::string("Translation failed: ") + ex.what()}}, 500);
            return;
        }

        json processed_blocks = json::array();
        for (const auto& b : ocr_result.blocks) {
            const auto it = translation_res.translations.find(b.id);
            const std::string trans_text =
                (it != translation_res.translations.end()) ? it->second : b.source_text;
            const std::string sizing_text = trans_text.empty() ? b.source_text : trans_text;

            std::array<int, 4> bubble_bb = b.bbox;
            std::array<int, 4> safe_bb = b.bbox;
            if (const auto bit = bubble_box_by_id.find(b.id); bit != bubble_box_by_id.end()) {
                bubble_bb = bit->second;
            }
            if (const auto sit = safe_box_by_id.find(b.id); sit != safe_box_by_id.end()) {
                safe_bb = sit->second;
            }
            const int fsize = estimate_font_size(safe_bb, sizing_text);

            json poly_json = json::array();
            for (const auto& pt : b.polygon) {
                poly_json.push_back(json::array({pt[0], pt[1]}));
            }
            if (poly_json.empty()) {
                poly_json = bbox_to_polygon_json(b.bbox);
            }

            json block_obj = {
                {"id", b.id},
                {"order", b.order},
                {"bbox", json::array({b.bbox[0], b.bbox[1], b.bbox[2], b.bbox[3]})},
                {"bubble_bbox", json::array({bubble_bb[0], bubble_bb[1], bubble_bb[2], bubble_bb[3]})},
                {"safe_bbox", json::array({safe_bb[0], safe_bb[1], safe_bb[2], safe_bb[3]})},
                {"polygon", std::move(poly_json)},
                {"original_text", b.source_text},
                {"source_text", b.source_text},
                {"translated_text", trans_text},
                {"font_size", fsize},
                {"color", "#000000"},
                {"align", "center"},
                {"confidence", b.confidence},
                {"text_direction", b.text_direction},
                {"style", build_default_style_json(fsize, "#000000", "center")},
            };
            if (const auto dit = det_index_by_id.find(b.id);
                dit != det_index_by_id.end() && dit->second < v2_det_result.detections.size()) {
                const auto& d = v2_det_result.detections[dit->second];
                block_obj["speaker_id"] = d.speaker_cluster_id;
                if (!d.room_polygon.empty()) {
                    json rpoly = json::array();
                    for (const auto& pt : d.room_polygon) {
                        rpoly.push_back({pt.x, pt.y});
                    }
                    block_obj["room_polygon"] = std::move(rpoly);
                }
                if (d.angle_deg.has_value()) {
                    block_obj["angle_deg"] = *d.angle_deg;
                }
                if (d.estimated_font_size.has_value()) {
                    block_obj["estimated_font_size"] = *d.estimated_font_size;
                }
                if (d.text_color.has_value()) {
                    block_obj["text_color"] = {
                        static_cast<int>((*d.text_color)[0]),
                        static_cast<int>((*d.text_color)[1]),
                        static_cast<int>((*d.text_color)[2]),
                    };
                }
                if (d.outline.has_value()) {
                    block_obj["outline"] = {
                        {"color", {
                            static_cast<int>(d.outline->color[0]),
                            static_cast<int>(d.outline->color[1]),
                            static_cast<int>(d.outline->color[2]),
                        }},
                        {"width", d.outline->width},
                    };
                }
            }
            processed_blocks.push_back(std::move(block_obj));
        }

        const nlohmann::json v2_schema = vellum::detector::toSchemaV2Json(v2_det_result);
        json layout_bubbles_json = json::array();
        for (const auto& d : v2_det_result.detections) {
            if (vellum::detector::is_dialogue_class(d.class_id)) {
                layout_bubbles_json.push_back({
                    {"id", "lb_" + std::to_string(d.id)},
                    {"order", d.reading_order},
                    {"bbox", {static_cast<int>(std::lround(d.bbox.x1)),
                              static_cast<int>(std::lround(d.bbox.y1)),
                              static_cast<int>(std::lround(d.bbox.x2)),
                              static_cast<int>(std::lround(d.bbox.y2))}},
                    {"confidence", d.confidence},
                    {"category", "bubble"},
                });
            }
        }
        json panels_json = json::array();
        for (const auto& p : v2_det_result.panels) {
            panels_json.push_back({
                {"id", "p_" + std::to_string(p.id)},
                {"panel_id", p.id},
                {"order", p.reading_order},
                {"reading_order", p.reading_order},
                {"bbox", {static_cast<int>(std::lround(p.bbox.x1)),
                          static_cast<int>(std::lround(p.bbox.y1)),
                          static_cast<int>(std::lround(p.bbox.x2)),
                          static_cast<int>(std::lround(p.bbox.y2))}},
                {"bbox_norm", {p.bbox_norm.x1, p.bbox_norm.y1, p.bbox_norm.x2, p.bbox_norm.y2}},
                {"confidence", p.confidence},
                {"category", "panel"},
            });
        }

        const std::string page_id = extract_page_id_from_filename(upload.filename);
        const std::string active_exec_mode = current_settings.value("execution_mode", std::string("hybrid"));
        json combined_runtime_meta = v2_schema["runtime_meta"];
        combined_runtime_meta["execution_mode"] = active_exec_mode;
        combined_runtime_meta["detector_provider"] = v2_det_result.runtime_meta.execution_provider;
        combined_runtime_meta["ocr_provider"] = ocr_result.execution_provider;
        combined_runtime_meta["inpainter_provider"] = inpaint_result.execution_provider;
        combined_runtime_meta["detector_model"] = v2_det_result.runtime_meta.model_name;
        combined_runtime_meta["ocr_model"] = ocr_result.ocr_model;
        combined_runtime_meta["inpainting_model"] = inpaint_result.model_id;

        send_json(res, {
            {"schema_version", "2.0"},
            {"page_id", page_id},
            {"dimensions", {{"width", orig_w}, {"height", orig_h}}},
            {"source_lang", src_lang},
            {"target_lang", tgt_lang},
            {"source_language", src_lang},
            {"target_language", tgt_lang},
            {"reading_order", v2_det_result.reading_direction == vellum::detector::ReadingDirection::RTL ? "rtl" : "ltr"},
            {"execution_mode", active_exec_mode},
            {"execution_provider", v2_det_result.runtime_meta.execution_provider},
            {"detector_provider", v2_det_result.runtime_meta.execution_provider},
            {"ocr_provider", ocr_result.execution_provider},
            {"inpainter_provider", inpaint_result.execution_provider},
            {"runtime_meta", std::move(combined_runtime_meta)},
            {"detector_backend", v2_schema["runtime_meta"]["backend"]},
            {"detector_model", v2_det_result.runtime_meta.model_name},
            {"tiles_detected", v2_det_result.runtime_meta.tiles_processed},
            {"provider", translation_res.provider},
            {"translation_status", translation_res.status},
            {"echo_retried", translation_res.echo_retried},
            {"history_compacted", translation_res.history_compacted},
            {"leaked_block_ids", translation_res.leaked_block_ids},
            {"anomaly_block_ids", translation_res.anomaly_block_ids},
            {"low_confidence_ocr_ids", ocr_result.low_confidence_ocr_ids},
            {"model", translation_res.model},
            {"vision_used", translation_res.vision_used},
            {"reasoning_effort", translation_res.reasoning_effort},
            {"ocr_engine", ocr_result.engine},
            {"ocr_model", ocr_result.ocr_model},
            {"inpainting_model", inpaint_result.model_id},
            {"tiles_inpainted", inpaint_result.tiles_processed},
            {"tier1_blocks", inpaint_result.tier1_blocks},
            {"tier2_blocks", inpaint_result.tier2_blocks},
            {"tier3_blocks", inpaint_result.tier3_blocks},
            {"gpu_skipped", inpaint_result.gpu_skipped},
            {"tone_match_applied", inpaint_result.tone_match_applied},
            {"cleaned_image_id", cleaned_image_id},
            {"cleaned_image_url", cleaned_image_url},
            {"inpainted_image_url", cleaned_image_url},
            {"cleaned_image", cleaned_image_payload},
            {"inpainted_image", cleaned_image_payload},
            {"mask_id", mask_id},
            {"mask_url", mask_url},
            {"layout_bubbles", std::move(layout_bubbles_json)},
            {"panels", std::move(panels_json)},
            {"blocks", processed_blocks},
            {"bubbles", std::move(processed_blocks)},
        });
    };
    server.Post("/api/process-page", handle_process_page);
    server.Post("/api/pipeline/process-page", handle_process_page);

    // -------------------------------------------------------------------------
    // Stage 5: Native ONNX Upscaler (`POST /api/stage/upscale`)
    // -------------------------------------------------------------------------
    server.Post("/api/stage/upscale", [&ctx](const httplib::Request& req, httplib::Response& res) {
        const json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded() || !body.is_object()) {
            send_json(res, {{"detail", "Invalid JSON object in /api/stage/upscale request body."}}, 400);
            return;
        }
        std::string image_id = body.value("image_id", std::string(""));
        if (util::trim_ascii(image_id).empty()) {
            const std::string fallback_url = body.value("image_url", std::string(""));
            if (!util::trim_ascii(fallback_url).empty()) image_id = fallback_url;
        }
        if (util::trim_ascii(image_id).empty()) {
            send_json(res, {{"detail", "Missing required 'image_id' in /api/stage/upscale."}}, 400);
            return;
        }

        const std::string norm_id = AppContext::normalize_pending_image_id(image_id);
        if (body.value("force_skip", false)) {
            send_json(res, {
                {"ok", true},
                {"image_id", norm_id},
                {"url", "/api/cache/images/" + norm_id + ".png"},
                {"skipped", true},
                {"routed_slot", "skipped"},
                {"model_used", "skipped"},
                {"active_provider", "CPUExecutionProvider"},
                {"elapsed_ms", 0.0},
            });
            return;
        }

        // Wait on AsyncPngWriter if this image_id is still being flushed to disk
        ctx.wait_for_pending_image(image_id);

        std::vector<uint8_t> src_rgb;
        int src_w = 0, src_h = 0;
        if (!ctx.get_cached_rgb("cache:" + norm_id, src_rgb, src_w, src_h)) {
            try {
                const fs::path img_path = resolve_cached_image_path(image_id);
                const auto bytes = util::read_file_bytes(img_path);
                if (!bytes.has_value() || bytes->empty()) {
                    send_json(res, {{"detail", "Cached image not found for image_id: " + image_id}}, 404);
                    return;
                }
                int ch = 0;
                std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> px(
                    stbi_load_from_memory(bytes->data(), static_cast<int>(bytes->size()), &src_w, &src_h, &ch, 3),
                    &stbi_image_free);
                if (px && src_w > 0 && src_h > 0) {
                    src_rgb.assign(px.get(), px.get() + static_cast<size_t>(src_w) * static_cast<size_t>(src_h) * 3ULL);
                } else if (!util::decode_image_wic(bytes->data(), bytes->size(), 3, src_rgb, src_w, src_h) ||
                           src_rgb.empty()) {
                    send_json(res, {{"detail", "Failed to decode cached image for upscale."}}, 400);
                    return;
                }
            } catch (const std::exception& ex) {
                send_json(res, {{"detail", ex.what()}}, 404);
                return;
            }
        }

        const json settings = ctx.settings_manager.load();
        pipeline::UpscaleOptions opts;
        opts.preset = body.value("preset", settings.value("upscale_preset", std::string("commercial")));
        opts.model_routing = body.value("model_routing", settings.value("upscale_model_routing", std::string("auto")));
        opts.bw_model = body.value("bw_model", settings.value("upscale_bw_model", std::string("upscale-bw-2x")));
        opts.color_model = body.value("color_model", settings.value("upscale_color_model", std::string("upscale-color-2x")));
        opts.smart_skip = body.value("smart_skip", settings.value("upscale_smart_skip", true));
        opts.zero_chroma = body.value("zero_chroma", settings.value("upscale_zero_chroma", true));
        opts.tile_size = body.value("tile_size", settings.value("upscale_tile_size", 256));
        opts.auto_levels = body.value("auto_levels", settings.value("upscale_auto_levels", false));
        opts.demoire = body.value("demoire", settings.value("upscale_demoire", false));
        opts.auto_crop = body.value("auto_crop", settings.value("upscale_auto_crop", false));
        const std::string exec_mode = settings.value("execution_mode", std::string("hybrid"));
        opts.force_cpu = (exec_mode == "cpu_only" || exec_mode == "cpu");

        ctx.cancel_pending_unload();
        pipeline::UpscaleResult ures;
        {
            std::lock_guard<std::mutex> lock(ctx.inference_mutex);
            // Auto-unload detect/ocr/inpaint sessions before upscale starts when free VRAM < 1800 MB
            if (pipeline::query_free_vram_mb() < 1800ULL) {
                if (ctx.detector) ctx.detector->unload();
                if (ctx.detector_v2) ctx.detector_v2->unload();
                if (ctx.ocr_engine) ctx.ocr_engine->unload();
                if (ctx.inpainter) ctx.inpainter->unload();
                pipeline::ModelManager::trim_process_heap();
            }
            if (!ctx.upscaler) {
                ctx.upscaler = std::make_unique<pipeline::ImageUpscaler>(*ctx.model_manager);
            }
            ures = ctx.upscaler->upscale_rgb(src_rgb.data(), src_w, src_h, opts);
        }

        std::string out_id = norm_id;
        std::string out_url = "/api/cache/images/" + norm_id + ".png";
        if (!ures.skipped && !ures.rgb.empty()) {
            auto [new_id, new_url] = ctx.enqueue_async_png_to_cache(
                std::move(ures.rgb), ures.width, ures.height, get_image_cache_dir());
            out_id = std::move(new_id);
            out_url = std::move(new_url);
        }

        send_json(res, {
            {"ok", true},
            {"image_id", out_id},
            {"url", out_url},
            {"width", ures.width},
            {"height", ures.height},
            {"orig_width", ures.orig_width},
            {"orig_height", ures.orig_height},
            {"scale_factor", ures.model_scale_factor},
            {"tiles_processed", ures.tiles_processed},
            {"routed_slot", ures.routed_slot},
            {"provider", ures.active_provider},
            {"active_provider", ures.active_provider},
            {"model_used", ures.model_used},
            {"is_bw", ures.is_bw},
            {"skipped", ures.skipped},
            {"elapsed_ms", std::round(ures.elapsed_ms * 10.0) / 10.0},
        });
    });

}

}  // namespace mangaflow::routes
