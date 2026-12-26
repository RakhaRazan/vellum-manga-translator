#include "routes_export.hpp"
#include "../psd_writer.hpp"
#include "../util/image_ops.hpp"
#include "../utils.hpp"

#include <miniz.h>
#include <shellapi.h>
#include <stb_image.h>
#include <stb_image_write.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace mangaflow::routes {

namespace {
std::mutex g_upscale_mvb_mutex;
std::unordered_map<std::string, MvbStats> g_upscale_mvb_stats;

struct ExportSessionMvb {
    std::unique_ptr<VolumeBudgetController> controller;
    std::string format = "cbz";
    ExportImageFormat image_format = ExportImageFormat::Original;
    int jpeg_quality = 95;
    size_t page_seq = 0;
};
std::mutex g_session_mvb_mutex;
std::unordered_map<std::string, ExportSessionMvb> g_session_mvb;

size_t compute_max_stem_utf16(const fs::path& dest_dir, const std::string& ext_no_dot) {
    const size_t dir_len = dest_dir.wstring().size();
    const size_t ext_len = ext_no_dot.empty() ? 0 : (1 + util::utf8_to_wide(ext_no_dot).size());
    const size_t max_by_ntfs = (ext_len < 240) ? (240 - ext_len) : 32;
    const size_t max_by_path = (dir_len + 1 + ext_len + 32 <= 255)
        ? (255 - dir_len - 1 - ext_len)
        : 32;
    return std::min(max_by_ntfs, max_by_path);
}
}  // namespace

void register_export_routes(httplib::Server& server, AppContext& ctx) {
    server.Post("/api/export/cbz", [](const httplib::Request& req, httplib::Response& res) {
        try {
            const auto parsed = parse_export_pages_request(req);
            const auto cbz_bytes = build_cbz_bytes(parsed.pages, parsed.image_format, parsed.jpeg_quality);
            const std::string download_name = sanitize_export_filename(parsed.export_name, "cbz");

            apply_cors_headers(res);
            res.set_header("Content-Disposition", "attachment; filename=\"" + download_name + "\"");
            res.set_header("X-Page-Count", std::to_string(parsed.pages.size()));
            res.set_content(
                reinterpret_cast<const char*>(cbz_bytes.data()),
                cbz_bytes.size(),
                "application/vnd.comicbook+zip");
        } catch (const ComicExportError& ex) {
            send_json(res, {{"detail", ex.what()}}, 400);
        } catch (const std::exception& ex) {
            send_json(res, {{"detail", std::string("CBZ export failed: ") + ex.what()}}, 500);
        }
    });

    server.Post("/api/export/pdf", [](const httplib::Request& req, httplib::Response& res) {
        try {
            const auto parsed = parse_export_pages_request(req);
            const auto pdf_bytes = build_pdf_bytes(parsed.pages);
            const std::string download_name = sanitize_export_filename(parsed.export_name, "pdf");

            apply_cors_headers(res);
            res.set_header("Content-Disposition", "attachment; filename=\"" + download_name + "\"");
            res.set_header("X-Page-Count", std::to_string(parsed.pages.size()));
            res.set_content(
                reinterpret_cast<const char*>(pdf_bytes.data()),
                pdf_bytes.size(),
                "application/pdf");
        } catch (const ComicExportError& ex) {
            send_json(res, {{"detail", ex.what()}}, 400);
        } catch (const std::exception& ex) {
            send_json(res, {{"detail", std::string("PDF export failed: ") + ex.what()}}, 500);
        }
    });

    server.Post("/api/export/psd", [](const httplib::Request& req, httplib::Response& res) {
        try {
            auto decode_rgba = [](const std::vector<uint8_t>& raw, int& w, int& h, const std::string& label) -> std::vector<uint8_t> {
                int ch = 0;
                util::StbiPtr px(stbi_load_from_memory(
                    raw.data(), static_cast<int>(raw.size()), &w, &h, &ch, 4));
                if (!px || w <= 0 || h <= 0) {
                    throw ComicExportError("Failed to decode image for PSD (" + label + ").");
                }
                return std::vector<uint8_t>(px.get(), px.get() + static_cast<size_t>(w) * static_cast<size_t>(h) * 4U);
            };

            auto decode_gray = [](const std::vector<uint8_t>& raw, int& w, int& h) -> std::vector<uint8_t> {
                int ch = 0;
                util::StbiPtr px(stbi_load_from_memory(
                    raw.data(), static_cast<int>(raw.size()), &w, &h, &ch, 1));
                if (!px || w <= 0 || h <= 0) {
                    return {};
                }
                return std::vector<uint8_t>(px.get(), px.get() + static_cast<size_t>(w) * static_cast<size_t>(h));
            };

            auto pick_str = [](const json& obj, std::initializer_list<const char*> keys) -> std::string {
                for (const char* k : keys) {
                    if (obj.contains(k) && obj[k].is_string()) {
                        const std::string v = util::trim_ascii(obj[k].get<std::string>());
                        if (!v.empty()) return v;
                    }
                }
                return {};
            };

            if (req.body.empty()) {
                throw ComicExportError("Empty PSD export request body.");
            }
            const json body = json::parse(req.body, nullptr, false);
            if (body.is_discarded() || !body.is_object()) {
                throw ComicExportError("Invalid JSON request body for /api/export/psd.");
            }

            const json* raw_pages = nullptr;
            if (body.contains("pages") && body["pages"].is_array() && !body["pages"].empty()) {
                raw_pages = &body["pages"];
            }
            if (!raw_pages) {
                throw ComicExportError("Provide a non-empty 'pages' array for /api/export/psd.");
            }

            std::optional<std::string> export_name;
            if (const std::string fn = pick_str(body, {"filename", "title"}); !fn.empty()) {
                export_name = fn;
            }
            const std::string output_dir = pick_str(body, {"output_dir"});
            std::optional<std::string> output_filename_opt;
            if (const std::string ofn = pick_str(body, {"output_filename"}); !ofn.empty()) {
                output_filename_opt = ofn;
            }
            const bool overwrite =
                body.contains("overwrite") && body["overwrite"].is_boolean()
                    ? body["overwrite"].get<bool>()
                    : false;
            const bool editable_text_layers =
                body.contains("editable_text_layers") && body["editable_text_layers"].is_boolean()
                    ? body["editable_text_layers"].get<bool>()
                    : false;

            std::vector<std::pair<std::string, std::vector<uint8_t>>> page_psds;
            page_psds.reserve(raw_pages->size());
            const size_t pad_width = std::max<size_t>(3, std::to_string(raw_pages->size()).size());

            for (size_t i = 0; i < raw_pages->size(); ++i) {
                const int page_num = static_cast<int>(i + 1);
                const auto& p = (*raw_pages)[i];
                if (!p.is_object()) {
                    throw ComicExportError("Page " + std::to_string(page_num) + " must be a JSON object.");
                }

                const std::string orig_ref = pick_str(p, {"original_image", "original", "image", "image_url"});
                if (orig_ref.empty()) {
                    throw ComicExportError("Page " + std::to_string(page_num) + " is missing 'original_image'.");
                }
                const auto orig_bytes = decode_export_image_reference(orig_ref, page_num);
                int doc_w = 0, doc_h = 0;
                const auto orig_rgba = decode_rgba(orig_bytes, doc_w, doc_h, "original_image");

                std::vector<vellum::psd::PsdLayer> layers;

                // Layer 0: Background (original raw page image, opaque RGB)
                {
                    vellum::psd::PsdLayer bg;
                    bg.name = "Background";
                    bg.left = 0;
                    bg.top = 0;
                    bg.width = doc_w;
                    bg.height = doc_h;
                    bg.has_alpha = false;
                    bg.pixels.resize(static_cast<size_t>(doc_w) * static_cast<size_t>(doc_h) * 3U);
                    for (size_t px = 0; px < static_cast<size_t>(doc_w) * static_cast<size_t>(doc_h); ++px) {
                        bg.pixels[px * 3 + 0] = orig_rgba[px * 4 + 0];
                        bg.pixels[px * 3 + 1] = orig_rgba[px * 4 + 1];
                        bg.pixels[px * 3 + 2] = orig_rgba[px * 4 + 2];
                    }
                    layers.push_back(std::move(bg));
                }

                // Layer 1: Cleanup (non-destructive diff patch + transparency)
                {
                    const std::string clean_ref = pick_str(p, {"cleaned_image", "inpainted_image", "cleaned"});
                    if (!clean_ref.empty() && clean_ref != orig_ref) {
                        const auto clean_bytes = decode_export_image_reference(clean_ref, page_num);
                        int cw = 0, ch = 0;
                        const auto clean_rgba = decode_rgba(clean_bytes, cw, ch, "cleaned_image");

                        std::vector<uint8_t> mask_gray;
                        const std::string mask_ref = pick_str(p, {"mask_image", "mask_url", "mask"});
                        if (!mask_ref.empty()) {
                            try {
                                const auto mask_bytes = decode_export_image_reference(mask_ref, page_num);
                                int mw = 0, mh = 0;
                                auto decoded_mask = decode_gray(mask_bytes, mw, mh);
                                if (mw == doc_w && mh == doc_h) {
                                    mask_gray = std::move(decoded_mask);
                                }
                            } catch (...) {
                                // Ignore optional mask decode errors; fall back to pixel diff
                            }
                        }

                        if (cw == doc_w && ch == doc_h) {
                            layers.push_back(vellum::psd::build_cleanup_diff_layer(
                                orig_rgba.data(),
                                clean_rgba.data(),
                                doc_w,
                                doc_h,
                                mask_gray.empty() ? nullptr : mask_gray.data(),
                                2,
                                "Cleanup"));
                        } else {
                            vellum::psd::PsdLayer clean_layer;
                            clean_layer.name = "Cleanup";
                            clean_layer.left = 0;
                            clean_layer.top = 0;
                            clean_layer.width = cw;
                            clean_layer.height = ch;
                            clean_layer.has_alpha = true;
                            clean_layer.pixels = clean_rgba;
                            layers.push_back(std::move(clean_layer));
                        }
                    } else {
                        vellum::psd::PsdLayer empty_clean;
                        empty_clean.name = "Cleanup";
                        empty_clean.has_alpha = true;
                        layers.push_back(std::move(empty_clean));
                    }
                }

                // Layer 2+: Text (per-block layers with exact (x, y) offsets, or full-page Text layer)
                bool added_text_layer = false;
                const json* raw_tlayers = nullptr;
                for (const char* tkey : {"text_layers", "blocks", "bubbles"}) {
                    if (p.contains(tkey) && p[tkey].is_array() && !p[tkey].empty()) {
                        raw_tlayers = &p[tkey];
                        break;
                    }
                }
                if (raw_tlayers != nullptr) {
                    const auto& tlayers = *raw_tlayers;
                    for (size_t ti = 0; ti < tlayers.size(); ++ti) {
                        const auto& tl = tlayers[ti];
                        if (!tl.is_object()) continue;

                        vellum::psd::PsdLayer layer;
                        std::string lname = pick_str(tl, {"name", "id"});
                        if (lname.empty()) {
                            char nb[32]{};
                            std::snprintf(nb, sizeof(nb), "Text %02zu", ti + 1);
                            lname = nb;
                        }
                        layer.name = lname;
                        layer.has_alpha = true;

                        // Extract bounding coordinates from explicit x/y/width/height or fallback `bbox: [x1, y1, x2, y2]`
                        double bx = 0.0, by = 0.0, bw = 0.0, bh = 0.0;
                        if (tl.contains("bbox") && tl["bbox"].is_array() && tl["bbox"].size() >= 4 &&
                            tl["bbox"][0].is_number() && tl["bbox"][1].is_number() &&
                            tl["bbox"][2].is_number() && tl["bbox"][3].is_number()) {
                            bx = tl["bbox"][0].get<double>();
                            by = tl["bbox"][1].get<double>();
                            bw = std::max(1.0, tl["bbox"][2].get<double>() - bx);
                            bh = std::max(1.0, tl["bbox"][3].get<double>() - by);
                        }
                        const int32_t lx = tl.contains("x") && tl["x"].is_number()
                            ? static_cast<int32_t>(std::llround(tl["x"].get<double>()))
                            : static_cast<int32_t>(std::llround(bx));
                        const int32_t ly = tl.contains("y") && tl["y"].is_number()
                            ? static_cast<int32_t>(std::llround(tl["y"].get<double>()))
                            : static_cast<int32_t>(std::llround(by));
                        if (tl.contains("opacity") && tl["opacity"].is_number()) {
                            const double op = std::max(0.0, std::min(1.0, tl["opacity"].get<double>()));
                            layer.opacity = static_cast<uint8_t>(std::llround(op * 255.0));
                        }

                        const std::string img_ref = pick_str(tl, {"image", "raster_image"});
                        if (!img_ref.empty()) {
                            const auto img_bytes = decode_export_image_reference(img_ref, page_num);
                            int tw = 0, th = 0;
                            auto trgba = decode_rgba(img_bytes, tw, th, "text_layer");
                            layer.left = lx;
                            layer.top = ly;
                            layer.width = tw;
                            layer.height = th;
                            layer.pixels = std::move(trgba);
                        }

                        if (editable_text_layers) {
                            const std::string txt = pick_str(tl, {"text", "translated_text", "original_text"});
                            if (!txt.empty()) {
                                vellum::psd::TypeLayerSpec spec;
                                spec.text = txt;
                                const std::string font = pick_str(tl, {"font_family", "font"});
                                if (!font.empty()) spec.font_name = font;
                                if (tl.contains("font_size") && tl["font_size"].is_number()) {
                                    spec.font_size = std::max(4.0, tl["font_size"].get<double>());
                                }
                                if (tl.contains("line_height") && tl["line_height"].is_number()) {
                                    spec.leading = spec.font_size * std::max(0.5, tl["line_height"].get<double>());
                                }
                                const std::string col = pick_str(tl, {"color", "fill"});
                                if (!col.empty()) {
                                    spec.fill_color = vellum::psd::parse_hex_color(col, {0, 0, 0});
                                }
                                const std::string al = util::to_lower_ascii(pick_str(tl, {"align"}));
                                if (al == "left") spec.align = vellum::psd::TextAlign::Left;
                                else if (al == "right") spec.align = vellum::psd::TextAlign::Right;
                                else spec.align = vellum::psd::TextAlign::Center;

                                spec.faux_bold = tl.contains("bold") && tl["bold"].is_boolean() && tl["bold"].get<bool>();
                                spec.faux_italic = tl.contains("italic") && tl["italic"].is_boolean() && tl["italic"].get<bool>();
                                spec.vertical = tl.contains("vertical") && tl["vertical"].is_boolean() && tl["vertical"].get<bool>();
                                spec.box_x = tl.contains("box_x") && tl["box_x"].is_number()
                                    ? tl["box_x"].get<double>() : static_cast<double>(lx);
                                spec.box_y = tl.contains("box_y") && tl["box_y"].is_number()
                                    ? tl["box_y"].get<double>() : static_cast<double>(ly);
                                spec.box_width = tl.contains("width") && tl["width"].is_number()
                                    ? std::max(1.0, tl["width"].get<double>())
                                    : (bw > 0.0 ? bw : static_cast<double>(std::max<int32_t>(1, layer.width)));
                                spec.box_height = tl.contains("height") && tl["height"].is_number()
                                    ? std::max(1.0, tl["height"].get<double>())
                                    : (bh > 0.0 ? bh : static_cast<double>(std::max<int32_t>(1, layer.height)));
                                if (tl.contains("rotation") && tl["rotation"].is_number()) {
                                    spec.rotation_deg = tl["rotation"].get<double>();
                                }
                                if (tl.contains("stroke_width") && tl["stroke_width"].is_number() &&
                                    tl["stroke_width"].get<double>() > 0.0) {
                                    spec.outline.enabled = true;
                                    spec.outline.width_px = tl["stroke_width"].get<double>();
                                    const std::string scol = pick_str(tl, {"stroke_color", "stroke"});
                                    spec.outline.color = vellum::psd::parse_hex_color(scol, {255, 255, 255});
                                }
                                layer.type_spec = std::move(spec);
                            }
                        }

                        layers.push_back(std::move(layer));
                        added_text_layer = true;
                    }
                } else if (const std::string text_ref = pick_str(p, {"text_image", "text_layer"}); !text_ref.empty()) {
                    const auto text_bytes = decode_export_image_reference(text_ref, page_num);
                    int tw = 0, th = 0;
                    const auto text_rgba = decode_rgba(text_bytes, tw, th, "text_image");
                    layers.push_back(vellum::psd::build_cropped_rgba_layer(text_rgba.data(), tw, th, "Text"));
                    added_text_layer = true;
                }

                if (!added_text_layer) {
                    vellum::psd::PsdLayer empty_text;
                    empty_text.name = "Text";
                    empty_text.has_alpha = true;
                    layers.push_back(std::move(empty_text));
                }

                vellum::psd::PsdDocumentOptions psd_opts;
                psd_opts.width = doc_w;
                psd_opts.height = doc_h;
                psd_opts.channels = 3;
                psd_opts.dpi = 72.0;
                psd_opts.editable_text_layers = editable_text_layers;

                auto psd_bytes = vellum::psd::write_psd_bytes(psd_opts, layers);

                std::ostringstream prefix_ss;
                prefix_ss << std::setw(static_cast<int>(pad_width)) << std::setfill('0') << page_num;
                const std::string page_fn = pick_str(p, {"filename", "name"});
                const std::string entry_name = page_fn.empty()
                    ? (prefix_ss.str() + ".psd")
                    : (prefix_ss.str() + "_" + sanitize_export_filename(page_fn, "psd", "page"));
                page_psds.emplace_back(entry_name, std::move(psd_bytes));
            }

            const bool is_zip = (page_psds.size() > 1);
            const std::string out_ext = is_zip ? "zip" : "psd";
            const std::vector<uint8_t> final_bytes = is_zip
                ? build_zip_from_named_buffers(page_psds)
                : std::move(page_psds[0].second);
            const std::string download_name = sanitize_export_filename(
                output_filename_opt.has_value() ? output_filename_opt : export_name,
                out_ext,
                is_zip ? "vellum_psd" : "comic_page");

            if (!output_dir.empty()) {
                const fs::path dest_dir(util::utf8_to_wide(output_dir));
                std::error_code dir_ec;
                fs::create_directories(util::to_win32_extended_path(dest_dir), dir_ec);
                if (dir_ec) {
                    send_json(res, {{"detail", "Failed to create output_dir: " + dir_ec.message()}}, 500);
                    return;
                }
                const size_t max_stem_utf16 = compute_max_stem_utf16(dest_dir, out_ext);
                const std::string disk_name = sanitize_export_filename(
                    output_filename_opt.has_value() ? output_filename_opt : export_name,
                    out_ext,
                    is_zip ? "vellum_psd" : "comic_page",
                    max_stem_utf16);
                fs::path dest_path = dest_dir / util::utf8_to_wide(disk_name);
                if (!overwrite) {
                    const fs::path stem = dest_path.stem();
                    const fs::path ext = dest_path.extension();
                    int suffix_num = 1;
                    std::error_code ex_ec;
                    while (fs::exists(util::to_win32_extended_path(dest_path), ex_ec) && !ex_ec && suffix_num < 10000) {
                        dest_path = dest_dir / (stem.wstring() + L"_" + std::to_wstring(suffix_num) + ext.wstring());
                        ++suffix_num;
                    }
                }
                std::string write_err;
                if (!util::atomic_write_bytes(dest_path, final_bytes.data(), final_bytes.size(), &write_err)) {
                    send_json(res, {{"detail", "Failed to write PSD export to disk: " + write_err}}, 500);
                    return;
                }
                const fs::path ext_dest = util::to_win32_extended_path(dest_path);
                std::error_code ver_ec;
                const uint64_t verified_size =
                    (fs::is_regular_file(ext_dest, ver_ec) && !ver_ec)
                    ? static_cast<uint64_t>(fs::file_size(ext_dest, ver_ec))
                    : 0ULL;
                if (ver_ec || verified_size == 0) {
                    send_json(res, {{"detail", "PSD export verification failed: output file missing or empty on disk."}}, 500);
                    return;
                }
                send_json(res, {
                    {"ok", true},
                    {"status", "ok"},
                    {"saved_path", util::path_to_utf8(dest_path)},
                    {"filename", util::path_to_utf8(dest_path.filename())},
                    {"size_bytes", verified_size},
                    {"page_count", page_psds.size()},
                    {"is_zip", is_zip},
                });
                return;
            }

            apply_cors_headers(res);
            res.set_header("X-Page-Count", std::to_string(page_psds.size()));
            res.set_header("Content-Disposition", "attachment; filename=\"" + download_name + "\"");
            res.set_content(
                reinterpret_cast<const char*>(final_bytes.data()),
                final_bytes.size(),
                is_zip ? "application/zip" : "image/vnd.adobe.photoshop");
        } catch (const vellum::psd::PsdWriteError& ex) {
            send_json(res, {{"detail", ex.what()}}, 400);
        } catch (const ComicExportError& ex) {
            send_json(res, {{"detail", ex.what()}}, 400);
        } catch (const std::exception& ex) {
            send_json(res, {{"detail", std::string("PSD export failed: ") + ex.what()}}, 500);
        }
    });

    // Direct-to-disk binary file writer for manual Save As exports (`.png`, `.jpg`, etc.)
    server.Post("/api/export/save-file", [](const httplib::Request& req, httplib::Response& res) {
        if (!req.is_multipart_form_data()) {
            send_json(res, {{"detail", "Expected multipart/form-data for /api/export/save-file."}}, 400);
            return;
        }
        httplib::FormData upload;
        if (req.form.has_file("file")) {
            upload = req.form.get_file("file");
        } else if (req.form.has_file("image")) {
            upload = req.form.get_file("image");
        } else {
            send_json(res, {{"detail", "Missing 'file' or 'image' upload."}}, 400);
            return;
        }
        const std::string output_dir = req.form.has_field("output_dir")
            ? util::trim_ascii(req.form.get_field("output_dir"))
            : std::string();
        const std::string raw_filename = req.form.has_field("output_filename")
            ? util::trim_ascii(req.form.get_field("output_filename"))
            : util::trim_ascii(upload.filename);
        if (output_dir.empty() || raw_filename.empty()) {
            send_json(res, {{"detail", "Both 'output_dir' and 'output_filename' are required."}}, 400);
            return;
        }
        bool overwrite = true;
        if (req.form.has_field("overwrite")) {
            overwrite = parse_bool_param(req.form.get_field("overwrite"), true);
        }

        const fs::path dest_dir(util::utf8_to_wide(output_dir));
        std::error_code dir_ec;
        fs::create_directories(util::to_win32_extended_path(dest_dir), dir_ec);
        if (dir_ec) {
            send_json(res, {{"detail", "Failed to create output_dir: " + dir_ec.message()}}, 500);
            return;
        }
        std::string ext = "png";
        std::string stem_only = raw_filename;
        if (const auto dot = raw_filename.rfind('.'); dot != std::string::npos && dot + 1 < raw_filename.size()) {
            ext = util::to_lower_ascii(raw_filename.substr(dot + 1));
            stem_only = raw_filename.substr(0, dot);
        }
        const size_t max_stem_utf16 = compute_max_stem_utf16(dest_dir, ext);
        const std::string safe_name = sanitize_export_filename(stem_only, ext, "comic_page", max_stem_utf16);
        fs::path dest_path = dest_dir / util::utf8_to_wide(safe_name);
        if (!overwrite) {
            const fs::path stem = dest_path.stem();
            const fs::path ext_p = dest_path.extension();
            int suffix_num = 1;
            std::error_code ex_ec;
            while (fs::exists(util::to_win32_extended_path(dest_path), ex_ec) && !ex_ec && suffix_num < 10000) {
                dest_path = dest_dir / (stem.wstring() + L"_" + std::to_wstring(suffix_num) + ext_p.wstring());
                ++suffix_num;
            }
        }

        std::string write_err;
        if (!util::atomic_write_bytes(dest_path, upload.content.data(), upload.content.size(), &write_err)) {
            send_json(res, {{"detail", "Failed to save file to disk: " + write_err}}, 500);
            return;
        }
        const fs::path ext_dest = util::to_win32_extended_path(dest_path);
        std::error_code ver_ec;
        const uint64_t verified_size =
            (fs::is_regular_file(ext_dest, ver_ec) && !ver_ec)
            ? static_cast<uint64_t>(fs::file_size(ext_dest, ver_ec))
            : 0ULL;
        if (ver_ec || verified_size == 0) {
            send_json(res, {{"detail", "Export verification failed: saved file is missing or empty on disk."}}, 500);
            return;
        }
        send_json(res, {
            {"ok", true},
            {"saved_path", util::path_to_utf8(dest_path)},
            {"filename", util::path_to_utf8(dest_path.filename())},
            {"size_bytes", verified_size},
        });
    });

    // -------------------------------------------------------------------------
    // Streamed Disk-Backed Export Sessions (O(1) RAM for 1,500 - 10,000+ Pages)
    //   POST /api/export/session/start
    //   POST /api/export/session/{id}/page
    //   POST /api/export/session/{id}/finalize
    //   POST /api/export/session/{id}/cancel
    // -------------------------------------------------------------------------

    server.Post("/api/export/session/start", [&ctx](const httplib::Request& req, httplib::Response& res) {
        try {
            json body = json::object();
            if (!util::trim_ascii(req.body).empty()) {
                body = json::parse(req.body, nullptr, false);
                if (body.is_discarded() || !body.is_object()) {
                    send_json(res, {{"detail", "Invalid JSON object for /api/export/session/start."}}, 400);
                    return;
                }
            }

            ExportSessionState st;
            st.id = "exp_" + util::generate_uuid_hex();
            const std::string fmt = util::to_lower_ascii(util::trim_ascii(body.value("format", std::string("cbz"))));
            st.format = (fmt == "pdf") ? "pdf" : "cbz";
            if (body.contains("filename") && body["filename"].is_string() &&
                !util::trim_ascii(body["filename"].get<std::string>()).empty()) {
                st.export_name = util::trim_ascii(body["filename"].get<std::string>());
            }
            if (body.contains("image_format") && body["image_format"].is_string()) {
                st.image_format = parse_export_image_format(body["image_format"].get<std::string>());
            }
            if (body.contains("jpeg_quality") && body["jpeg_quality"].is_number()) {
                st.jpeg_quality = std::max(50, std::min(100, body["jpeg_quality"].get<int>()));
            }
            const json settings = ctx.settings_manager.load();
            st.auto_grayscale = body.value("auto_grayscale", settings.value("upscale_auto_grayscale", true));
            const int target_volume_mb = std::clamp(
                body.contains("target_volume_mb") && body["target_volume_mb"].is_number()
                    ? body["target_volume_mb"].get<int>()
                    : settings.value("upscale_target_volume_mb", 0),
                0, 100000);
            const size_t total_pages = (body.contains("total_pages") && body["total_pages"].is_number())
                ? static_cast<size_t>(std::max(1, body["total_pages"].get<int>()))
                : 1ULL;
            if (target_volume_mb > 0) {
                st.mvb_controller = std::make_shared<VolumeBudgetController>(
                    target_volume_mb, total_pages, /*has_rendered_text=*/true);
                st.mvb_mutex = std::make_shared<std::mutex>();
            }

            st.session_dir = get_export_sessions_dir() / util::utf8_to_wide(st.id);
            std::error_code ec;
            fs::create_directories(st.session_dir, ec);
            if (ec) {
                throw std::runtime_error("Failed to create temporary export session directory.");
            }

            const std::string sid = st.id;
            const std::string st_format = st.format;
            const ExportImageFormat st_img_fmt = st.image_format;
            const int st_jpg_q = st.jpeg_quality;
            {
                std::lock_guard<std::mutex> lock(ctx.export_sessions_mutex);
                ctx.export_sessions[sid] = std::move(st);
            }

            // Initialize per-session MVB v2 controller when total_pages & target_volume_mb are provided
            if (target_volume_mb > 0 && total_pages > 0) {
                std::lock_guard<std::mutex> mlk(g_session_mvb_mutex);
                ExportSessionMvb sm;
                sm.controller = std::make_unique<VolumeBudgetController>(
                    target_volume_mb, total_pages, /*has_rendered_text=*/true);
                sm.format = st_format;
                sm.image_format = st_img_fmt;
                sm.jpeg_quality = st_jpg_q;
                g_session_mvb[sid] = std::move(sm);
            }

            send_json(res, {
                {"status", "ok"},
                {"session_id", sid},
            });
        } catch (const ComicExportError& ex) {
            send_json(res, {{"detail", ex.what()}}, 400);
        } catch (const std::exception& ex) {
            send_json(res, {{"detail", std::string("Failed to start export session: ") + ex.what()}}, 500);
        }
    });

    server.Post(R"(/api/export/session/([A-Za-z0-9_-]{1,64})/page)",
        [&ctx](const httplib::Request& req, httplib::Response& res) {
            const std::string sid = req.matches[1].str();
            if (!req.is_multipart_form_data()) {
                send_json(res, {{"detail", "Expected multipart/form-data with field 'image'."}}, 400);
                return;
            }
            httplib::FormData upload;
            if (req.form.has_file("image")) {
                upload = req.form.get_file("image");
            } else if (req.form.has_file("file")) {
                upload = req.form.get_file("file");
            } else {
                send_json(res, {{"detail", "Missing 'image' file in export page upload."}}, 400);
                return;
            }
            if (upload.content.empty()) {
                send_json(res, {{"detail", "Uploaded export page image is empty."}}, 400);
                return;
            }

            int page_index = -1;
            if (req.form.has_field("index")) {
                try {
                    page_index = std::stoi(util::trim_ascii(req.form.get_field("index")));
                } catch (...) {
                    send_json(res, {{"detail", "Invalid integer for 'index'."}}, 400);
                    return;
                }
            }

            std::optional<std::string> page_filename;
            if (req.form.has_field("filename") && !util::trim_ascii(req.form.get_field("filename")).empty()) {
                page_filename = util::trim_ascii(req.form.get_field("filename"));
            } else if (!upload.filename.empty()) {
                page_filename = upload.filename;
            }

            fs::path session_dir;
            int assigned_index = 0;
            std::shared_ptr<VolumeBudgetController> mvb_ctrl;
            std::shared_ptr<std::mutex> mvb_mtx;
            ExportImageFormat sess_img_fmt = ExportImageFormat::Original;
            bool sess_is_pdf = false;
            int sess_jpeg_quality = 95;
            bool sess_auto_gray = true;
            {
                std::lock_guard<std::mutex> lock(ctx.export_sessions_mutex);
                auto it = ctx.export_sessions.find(sid);
                if (it == ctx.export_sessions.end()) {
                    send_json(res, {{"detail", "Export session not found or already finalized."}}, 404);
                    return;
                }
                session_dir = it->second.session_dir;
                assigned_index = (page_index >= 0)
                    ? page_index
                    : (it->second.pages.empty() ? 0 : (it->second.pages.rbegin()->first + 1));
                mvb_ctrl = it->second.mvb_controller;
                mvb_mtx = it->second.mvb_mutex;
                sess_img_fmt = it->second.image_format;
                sess_is_pdf = (it->second.format == "pdf");
                sess_jpeg_quality = it->second.jpeg_quality;
                sess_auto_gray = it->second.auto_grayscale;
            }

            char fname_buf[64]{};
            std::snprintf(fname_buf, sizeof(fname_buf), "p_%06d.img", assigned_index);
            const fs::path page_path = session_dir / util::utf8_to_wide(fname_buf);

            std::vector<uint8_t> mvb_encoded;
            const uint8_t* write_ptr = reinterpret_cast<const uint8_t*>(upload.content.data());
            size_t write_len = upload.content.size();
            // Check MVB budget under brief lock, then decode & classify OUTSIDE global lock
            bool need_mvb_reencode = false;
            size_t mvb_seq_snapshot = 0;
            bool mvb_want_jpg = false;
            int mvb_jpeg_q = sess_jpeg_quality;
            {
                std::lock_guard<std::mutex> mlk(g_session_mvb_mutex);
                auto mit = g_session_mvb.find(sid);
                if (mit != g_session_mvb.end() && mit->second.controller && mit->second.controller->enabled()) {
                    auto& sm = mit->second;
                    const uint64_t budget = sm.controller->next_page_budget(sm.page_seq);
                    if (write_len <= budget) {
                        sm.controller->record_passthrough(write_len);
                        ++sm.page_seq;
                    } else {
                        need_mvb_reencode = true;
                        mvb_seq_snapshot = sm.page_seq++;
                        mvb_want_jpg = (sm.format == "pdf") ||
                            (sm.image_format == ExportImageFormat::Jpg) ||
                            (write_len >= 2 && write_ptr[0] == 0xFF && write_ptr[1] == 0xD8);
                        mvb_jpeg_q = sm.jpeg_quality;
                    }
                }
            }

            if (need_mvb_reencode) {
                int w = 0, h = 0, ch = 0;
                std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> dec(
                    stbi_load_from_memory(write_ptr, static_cast<int>(write_len), &w, &h, &ch, 3),
                    &stbi_image_free);
                const bool decoded_ok = (dec && w > 0 && h > 0);
                const bool is_bw = decoded_ok &&
                    ((ch <= 2) || pipeline::ImageUpscaler::classify_page_color(dec.get(), w, h).is_bw);

                std::lock_guard<std::mutex> mlk(g_session_mvb_mutex);
                auto mit = g_session_mvb.find(sid);
                if (mit != g_session_mvb.end() && mit->second.controller && mit->second.controller->enabled()) {
                    if (decoded_ok) {
                        mvb_encoded = mit->second.controller->encode_page(
                            dec.get(), w, h, is_bw, sess_auto_gray,
                            mvb_want_jpg ? "jpeg" : "png", mvb_jpeg_q, mvb_seq_snapshot);
                        if (!mvb_encoded.empty()) {
                            write_ptr = mvb_encoded.data();
                            write_len = mvb_encoded.size();
                        }
                    } else {
                        mit->second.controller->record_passthrough(write_len);
                    }
                }
            }

            std::string write_err;
            if (!util::atomic_write_bytes(
                    page_path,
                    write_ptr,
                    write_len,
                    &write_err)) {
                std::vector<uint8_t>().swap(mvb_encoded);
                send_json(res, {{"detail", "Failed to write export page to disk: " + write_err}}, 500);
                return;
            }
            std::vector<uint8_t>().swap(mvb_encoded);

            size_t count_now = 0;
            {
                std::lock_guard<std::mutex> lock(ctx.export_sessions_mutex);
                auto it = ctx.export_sessions.find(sid);
                if (it == ctx.export_sessions.end()) {
                    std::error_code ec;
                    fs::remove(page_path, ec);
                    send_json(res, {{"detail", "Export session closed during upload."}}, 404);
                    return;
                }
                it->second.pages[assigned_index] = DiskExportPageEntry{page_path, std::move(page_filename)};
                count_now = it->second.pages.size();
            }

            send_json(res, {
                {"status", "ok"},
                {"index", assigned_index},
                {"received_pages", count_now},
            });
        });

    server.Post(R"(/api/export/session/([A-Za-z0-9_-]{1,64})/finalize)",
        [&ctx](const httplib::Request& req, httplib::Response& res) {
            const std::string sid = req.matches[1].str();
            ExportSessionState st;
            {
                std::lock_guard<std::mutex> lock(ctx.export_sessions_mutex);
                auto it = ctx.export_sessions.find(sid);
                if (it == ctx.export_sessions.end()) {
                    send_json(res, {{"detail", "Export session not found or already finalized."}}, 404);
                    return;
                }
                st = std::move(it->second);
                ctx.export_sessions.erase(it);
            }

            auto cleanup_dir = [dir = st.session_dir]() {
                std::error_code ec;
                fs::remove_all(dir, ec);
            };

            try {
                std::vector<DiskExportPageEntry> ordered_pages;
                ordered_pages.reserve(st.pages.size());
                for (auto& kv : st.pages) {
                    ordered_pages.push_back(std::move(kv.second));
                }
                if (ordered_pages.empty()) {
                    cleanup_dir();
                    send_json(res, {{"detail", "Export session has no uploaded pages."}}, 400);
                    return;
                }

                const std::string download_name = sanitize_export_filename(st.export_name, st.format);
                const fs::path out_file = st.session_dir / util::utf8_to_wide("output." + st.format);
                const std::string mime = (st.format == "pdf")
                    ? "application/pdf"
                    : "application/vnd.comicbook+zip";

                std::unique_ptr<VolumeBudgetController> session_mvb_ctrl;
                {
                    std::lock_guard<std::mutex> mlk(g_session_mvb_mutex);
                    auto mit = g_session_mvb.find(sid);
                    if (mit != g_session_mvb.end()) {
                        session_mvb_ctrl = std::move(mit->second.controller);
                        g_session_mvb.erase(mit);
                    }
                }

                const json settings_mvb = ctx.settings_manager.load();
                int target_volume_mb = session_mvb_ctrl
                    ? 0
                    : std::clamp(settings_mvb.value("upscale_target_volume_mb", 0), 0, 100000);
                if (!session_mvb_ctrl && !util::trim_ascii(req.body).empty()) {
                    const json pre_body = json::parse(req.body, nullptr, false);
                    if (pre_body.is_object() && pre_body.contains("target_volume_mb") && pre_body["target_volume_mb"].is_number()) {
                        target_volume_mb = std::clamp(pre_body["target_volume_mb"].get<int>(), 0, 100000);
                    }
                }
                MvbStats mvb_stats;
                if (st.format == "pdf") {
                    build_pdf_to_file(ordered_pages, out_file, true, target_volume_mb, &mvb_stats);
                } else {
                    build_cbz_to_file(ordered_pages, out_file, st.image_format, st.jpeg_quality, true, target_volume_mb, &mvb_stats);
                }

                std::error_code sz_ec;
                const uint64_t file_size = fs::file_size(out_file, sz_ec);
                if (session_mvb_ctrl) {
                    mvb_stats = session_mvb_ctrl->finalize_stats(sz_ec ? 0ULL : file_size);
                }
                if (sz_ec || file_size == 0) {
                    cleanup_dir();
                    send_json(res, {{"detail", "Finalized export file is missing or empty."}}, 500);
                    return;
                }

                // Phase 1 cleanup: immediately remove intermediate `p_*.img` staging files
                // now that `output.pdf` / `output.cbz` is finalized and verified on disk.
                for (const auto& page_entry : ordered_pages) {
                    if (!page_entry.file_path.empty()) {
                        std::error_code rm_ec;
                        fs::remove(page_entry.file_path, rm_ec);
                    }
                }

                st.mvb_controller.reset();
                st.mvb_mutex.reset();

                bool return_url = req.has_param("return_url") &&
                    parse_bool_param(req.get_param_value("return_url"), false);
                std::string output_dir_str;
                std::optional<std::string> output_filename_opt;
                bool overwrite = false;
                if (!util::trim_ascii(req.body).empty()) {
                    const json body = json::parse(req.body, nullptr, false);
                    if (body.is_object()) {
                        if (!return_url && body.contains("return_url") && body["return_url"].is_boolean()) {
                            return_url = body["return_url"].get<bool>();
                        }
                        if (body.contains("output_dir") && body["output_dir"].is_string()) {
                            output_dir_str = util::trim_ascii(body["output_dir"].get<std::string>());
                        }
                        if (body.contains("output_filename") && body["output_filename"].is_string()) {
                            const std::string fn = util::trim_ascii(body["output_filename"].get<std::string>());
                            if (!fn.empty()) output_filename_opt = fn;
                        }
                        if (body.contains("overwrite") && body["overwrite"].is_boolean()) {
                            overwrite = body["overwrite"].get<bool>();
                        }
                    }
                }

                if (!output_dir_str.empty()) {
                    const fs::path dest_dir(util::utf8_to_wide(output_dir_str));
                    std::error_code dir_ec;
                    fs::create_directories(util::to_win32_extended_path(dest_dir), dir_ec);
                    if (dir_ec) {
                        cleanup_dir();
                        send_json(res, {{"detail", "Failed to create output_dir: " + dir_ec.message()}}, 500);
                        return;
                    }
                    const size_t max_stem_utf16 = compute_max_stem_utf16(dest_dir, st.format);
                    const std::string base_name = sanitize_export_filename(
                        output_filename_opt.has_value() ? output_filename_opt : st.export_name,
                        st.format,
                        "translated_comic",
                        max_stem_utf16);
                    fs::path dest_path = dest_dir / util::utf8_to_wide(base_name);
                    if (!overwrite) {
                        const fs::path stem = dest_path.stem();
                        const fs::path ext = dest_path.extension();
                        int suffix_num = 1;
                        std::error_code ex_ec;
                        while (fs::exists(util::to_win32_extended_path(dest_path), ex_ec) && !ex_ec && suffix_num < 10000) {
                            dest_path = dest_dir / (stem.wstring() + L"_" + std::to_wstring(suffix_num) + ext.wstring());
                            ++suffix_num;
                        }
                    }
                    std::error_code cp_ec;
                    const fs::path ext_dest = util::to_win32_extended_path(dest_path);
                    fs::copy_file(
                        util::to_win32_extended_path(out_file),
                        ext_dest,
                        fs::copy_options::overwrite_existing,
                        cp_ec);
                    if (cp_ec) {
                        cleanup_dir();
                        send_json(res, {{"detail", "Failed to write finalized export to output_dir: " + cp_ec.message()}}, 500);
                        return;
                    }
                    std::error_code ver_ec;
                    const uint64_t verified_size =
                        (fs::is_regular_file(ext_dest, ver_ec) && !ver_ec)
                        ? static_cast<uint64_t>(fs::file_size(ext_dest, ver_ec))
                        : 0ULL;
                    if (ver_ec || verified_size == 0) {
                        cleanup_dir();
                        send_json(res, {{"detail", "Export verification failed: finalized archive is missing or empty on disk."}}, 500);
                        return;
                    }

                    // Phase 2 cleanup: destination file is verified on disk (`size > 0`),
                    // so immediately remove the entire `./cache/exports/exp_<id>/` folder
                    // and avoid retaining a stale `completed_exports` entry in RAM.
                    cleanup_dir();
                    send_json(res, {
                        {"ok", true},
                        {"status", "ok"},
                        {"session_id", sid},
                        {"saved_path", util::path_to_utf8(dest_path)},
                        {"filename", util::path_to_utf8(dest_path.filename())},
                        {"size_bytes", verified_size},
                        {"page_count", ordered_pages.size()},
                        {"mvb_stats", mvb_stats.to_json()},
                    });
                    return;
                }

                if (return_url) {
                    CompletedExportState done;
                    done.file_path = out_file;
                    done.session_dir = st.session_dir;
                    done.download_name = download_name;
                    done.mime_type = mime;
                    done.file_size = file_size;
                    done.page_count = ordered_pages.size();
                    {
                        std::lock_guard<std::mutex> lock(ctx.export_sessions_mutex);
                        ctx.completed_exports[sid] = std::move(done);
                    }
                    send_json(res, {
                        {"status", "ok"},
                        {"session_id", sid},
                        {"download_url", "/api/export/session/" + sid + "/download"},
                        {"filename", download_name},
                        {"size_bytes", file_size},
                        {"page_count", ordered_pages.size()},
                        {"mvb_stats", mvb_stats.to_json()},
                    });
                    return;
                }

                auto stream_file = std::make_shared<std::ifstream>(out_file, std::ios::binary);
                if (!stream_file->is_open()) {
                    cleanup_dir();
                    send_json(res, {{"detail", "Failed to open finalized export file for streaming."}}, 500);
                    return;
                }

                apply_cors_headers(res);
                res.set_header("Content-Disposition", "attachment; filename=\"" + download_name + "\"");
                res.set_header("X-Page-Count", std::to_string(ordered_pages.size()));

                const fs::path dir_to_clean = st.session_dir;
                res.set_content_provider(
                    static_cast<size_t>(file_size),
                    mime,
                    [stream_file](size_t offset, size_t length, httplib::DataSink& sink) -> bool {
                        constexpr size_t kChunk = 1024ULL * 1024ULL;  // 1 MiB stream chunks
                        std::vector<char> buf(std::min(length, kChunk));
                        stream_file->clear();
                        stream_file->seekg(static_cast<std::streamoff>(offset), std::ios::beg);
                        size_t remaining = length;
                        while (remaining > 0) {
                            const size_t to_read = std::min(remaining, buf.size());
                            stream_file->read(buf.data(), static_cast<std::streamsize>(to_read));
                            const std::streamsize got = stream_file->gcount();
                            if (got <= 0) {
                                return false;
                            }
                            if (!sink.write(buf.data(), static_cast<size_t>(got))) {
                                return false;
                            }
                            remaining -= static_cast<size_t>(got);
                        }
                        return true;
                    },
                    [stream_file, dir_to_clean](bool /*success*/) {
                        stream_file->close();
                        std::error_code ec;
                        fs::remove_all(dir_to_clean, ec);
                    });
            } catch (const ComicExportError& ex) {
                cleanup_dir();
                send_json(res, {{"detail", ex.what()}}, 400);
            } catch (const std::exception& ex) {
                cleanup_dir();
                send_json(res, {{"detail", std::string("Streamed export failed: ") + ex.what()}}, 500);
            }
        });

    server.Get(R"(/api/export/session/([A-Za-z0-9_-]{1,64})/download)",
        [&ctx](const httplib::Request& req, httplib::Response& res) {
            const std::string sid = req.matches[1].str();
            CompletedExportState done;
            {
                std::lock_guard<std::mutex> lock(ctx.export_sessions_mutex);
                auto it = ctx.completed_exports.find(sid);
                if (it == ctx.completed_exports.end()) {
                    send_json(res, {{"detail", "Completed export not found or already downloaded."}}, 404);
                    return;
                }
                done = std::move(it->second);
                ctx.completed_exports.erase(it);
            }

            auto cleanup_dir = [dir = done.session_dir]() {
                std::error_code ec;
                fs::remove_all(dir, ec);
            };

            auto stream_file = std::make_shared<std::ifstream>(done.file_path, std::ios::binary);
            if (!stream_file->is_open()) {
                cleanup_dir();
                send_json(res, {{"detail", "Failed to open finalized export file for download."}}, 500);
                return;
            }

            apply_cors_headers(res);
            res.set_header("Content-Disposition", "attachment; filename=\"" + done.download_name + "\"");
            res.set_header("X-Page-Count", std::to_string(done.page_count));

            const fs::path dir_to_clean = done.session_dir;
            res.set_content_provider(
                static_cast<size_t>(done.file_size),
                done.mime_type,
                [stream_file](size_t offset, size_t length, httplib::DataSink& sink) -> bool {
                    constexpr size_t kChunk = 1024ULL * 1024ULL;  // 1 MiB stream chunks
                    std::vector<char> buf(std::min(length, kChunk));
                    stream_file->clear();
                    stream_file->seekg(static_cast<std::streamoff>(offset), std::ios::beg);
                    size_t remaining = length;
                    while (remaining > 0) {
                        const size_t to_read = std::min(remaining, buf.size());
                        stream_file->read(buf.data(), static_cast<std::streamsize>(to_read));
                        const std::streamsize got = stream_file->gcount();
                        if (got <= 0) {
                            return false;
                        }
                        if (!sink.write(buf.data(), static_cast<size_t>(got))) {
                            return false;
                        }
                        remaining -= static_cast<size_t>(got);
                    }
                    return true;
                },
                [stream_file, dir_to_clean](bool /*success*/) {
                    stream_file->close();
                    std::error_code ec;
                    fs::remove_all(dir_to_clean, ec);
                });
        });

    server.Post(R"(/api/export/session/([A-Za-z0-9_-]{1,64})/cancel)",
        [&ctx](const httplib::Request& req, httplib::Response& res) {
            const std::string sid = req.matches[1].str();
            fs::path dir;
            {
                std::lock_guard<std::mutex> lock(ctx.export_sessions_mutex);
                auto it = ctx.export_sessions.find(sid);
                if (it != ctx.export_sessions.end()) {
                    dir = it->second.session_dir;
                    ctx.export_sessions.erase(it);
                }
            }
            {
                std::lock_guard<std::mutex> mlk(g_session_mvb_mutex);
                g_session_mvb.erase(sid);
            }
            if (!dir.empty()) {
                std::error_code ec;
                fs::remove_all(dir, ec);
            }
            send_json(res, {{"status", "ok"}, {"cancelled", true}});
        });

    // #16: Portable Settings + Series Profiles + Fonts Backup Bundle (.zip)
    server.Get("/api/backup/export", [&ctx](const httplib::Request& req, httplib::Response& res) {
        bool include_keys = false;
        if (req.has_param("include_keys")) {
            include_keys = parse_bool_param(req.get_param_value("include_keys"), false);
        }

        mz_zip_archive zip{};
        if (!mz_zip_writer_init_heap(&zip, 0, 256 * 1024)) {
            send_json(res, {{"detail", "Failed to initialize backup ZIP writer."}}, 500);
            return;
        }

        auto strip_keys_recursive = [](auto&& self, json& node) -> void {
            if (node.is_object()) {
                for (auto it = node.begin(); it != node.end(); ++it) {
                    if (it.key() == "api_key" && it.value().is_string()) {
                        it.value() = "";
                    } else {
                        self(self, it.value());
                    }
                }
            } else if (node.is_array()) {
                for (auto& el : node) self(self, el);
            }
        };

        json settings_copy = ctx.settings_manager.load();
        if (!include_keys) {
            strip_keys_recursive(strip_keys_recursive, settings_copy);
        }
        const std::string settings_str = settings_copy.dump(2, ' ', false, json::error_handler_t::replace);
        mz_zip_writer_add_mem(&zip, "settings.json", settings_str.data(), settings_str.size(), MZ_BEST_SPEED);

        std::error_code ec;
        const fs::path profiles_dir = fs::current_path() / L"series_profiles";
        if (fs::is_directory(profiles_dir, ec)) {
            for (const auto& entry : fs::directory_iterator(profiles_dir, ec)) {
                if (!entry.is_regular_file(ec)) continue;
                const std::string ext = util::to_lower_ascii(util::path_to_utf8(entry.path().extension()));
                if (ext != ".json") continue;
                const auto bytes = util::read_file_bytes(entry.path());
                if (bytes.has_value() && !bytes->empty()) {
                    const std::string arc_name = "series_profiles/" + util::path_to_utf8(entry.path().filename());
                    mz_zip_writer_add_mem(&zip, arc_name.c_str(), bytes->data(), bytes->size(), MZ_BEST_SPEED);
                }
            }
        }

        const fs::path fonts_dir = fs::current_path() / L"fonts";
        if (fs::is_directory(fonts_dir, ec)) {
            for (const auto& entry : fs::directory_iterator(fonts_dir, ec)) {
                if (!entry.is_regular_file(ec)) continue;
                const std::string ext = util::to_lower_ascii(util::path_to_utf8(entry.path().extension()));
                if (ext != ".ttf" && ext != ".otf" && ext != ".ttc" && ext != ".woff" && ext != ".woff2") continue;
                const auto bytes = util::read_file_bytes(entry.path());
                if (bytes.has_value() && !bytes->empty()) {
                    const std::string arc_name = "fonts/" + util::path_to_utf8(entry.path().filename());
                    mz_zip_writer_add_mem(&zip, arc_name.c_str(), bytes->data(), bytes->size(), MZ_BEST_SPEED);
                }
            }
        }

        void* zip_buf = nullptr;
        size_t zip_size = 0;
        const bool ok = mz_zip_writer_finalize_heap_archive(&zip, &zip_buf, &zip_size) != 0;
        mz_zip_writer_end(&zip);
        if (!ok || !zip_buf || zip_size == 0) {
            if (zip_buf) mz_free(zip_buf);
            send_json(res, {{"detail", "Failed to finalize backup ZIP archive."}}, 500);
            return;
        }

        apply_cors_headers(res);
        res.set_header("Content-Disposition", "attachment; filename=\"vellum-backup.zip\"");
        res.set_content(reinterpret_cast<const char*>(zip_buf), zip_size, "application/zip");
        mz_free(zip_buf);
    });

    server.Post("/api/backup/import", [&ctx](const httplib::Request& req, httplib::Response& res) {
        std::string zip_bytes;
        if (req.is_multipart_form_data()) {
            if (req.form.has_file("file")) {
                zip_bytes = req.form.get_file("file").content;
            } else if (req.form.has_file("backup")) {
                zip_bytes = req.form.get_file("backup").content;
            }
        } else {
            zip_bytes = req.body;
        }
        if (zip_bytes.empty()) {
            send_json(res, {{"detail", "Missing backup .zip payload."}}, 400);
            return;
        }

        mz_zip_archive zip{};
        if (!mz_zip_reader_init_mem(&zip, zip_bytes.data(), zip_bytes.size(), 0)) {
            send_json(res, {{"detail", "Invalid or corrupted backup .zip archive."}}, 400);
            return;
        }

        auto is_safe_entry_name = [](const std::string& p) -> bool {
            if (p.empty() || p[0] == '/' || p[0] == '\\') return false;
            if (p.find("..") != std::string::npos || p.find('\\') != std::string::npos || p.find(':') != std::string::npos) {
                return false;
            }
            return true;
        };

        int imported_profiles = 0;
        int imported_fonts = 0;
        bool imported_settings = false;
        std::error_code ec;

        const mz_uint num_files = mz_zip_reader_get_num_files(&zip);
        for (mz_uint i = 0; i < num_files; ++i) {
            mz_zip_archive_file_stat st{};
            if (!mz_zip_reader_file_stat(&zip, i, &st) || st.m_is_directory) continue;
            const std::string name(st.m_filename);
            if (!is_safe_entry_name(name)) continue;

            size_t out_sz = 0;
            void* raw = mz_zip_reader_extract_to_heap(&zip, i, &out_sz, 0);
            if (!raw) continue;
            std::vector<uint8_t> data(static_cast<const uint8_t*>(raw), static_cast<const uint8_t*>(raw) + out_sz);
            mz_free(raw);

            if (name == "settings.json") {
                const json incoming = json::parse(data.begin(), data.end(), nullptr, false);
                if (!incoming.is_discarded() && incoming.is_object()) {
                    json merged = ctx.settings_manager.load();
                    for (auto it = incoming.begin(); it != incoming.end(); ++it) {
                        if (it.key() == "api_key") {
                            if (it.value().is_string() && !util::trim_ascii(it.value().get<std::string>()).empty()) {
                                merged["api_key"] = it.value();
                            }
                            continue;
                        }
                        if (it.key() == "providers" && it.value().is_object() && merged.contains("providers") && merged["providers"].is_object()) {
                            for (auto pit = it.value().begin(); pit != it.value().end(); ++pit) {
                                if (!pit.value().is_object()) continue;
                                json p_obj = pit.value();
                                if ((!p_obj.contains("api_key") || !p_obj["api_key"].is_string() ||
                                     util::trim_ascii(p_obj["api_key"].get<std::string>()).empty()) &&
                                    merged["providers"].contains(pit.key()) &&
                                    merged["providers"][pit.key()].is_object() &&
                                    merged["providers"][pit.key()].contains("api_key")) {
                                    p_obj["api_key"] = merged["providers"][pit.key()]["api_key"];
                                }
                                merged["providers"][pit.key()] = std::move(p_obj);
                            }
                            continue;
                        }
                        merged[it.key()] = it.value();
                    }
                    ctx.settings_manager.update(merged);
                    imported_settings = true;
                }
            } else if (name.rfind("series_profiles/", 0) == 0) {
                const std::string fname = name.substr(16);
                if (fname.find('/') == std::string::npos &&
                    util::to_lower_ascii(util::path_to_utf8(fs::path(util::utf8_to_wide(fname)).extension())) == ".json") {
                    const fs::path dir = fs::current_path() / L"series_profiles";
                    fs::create_directories(dir, ec);
                    std::string werr;
                    if (util::atomic_write_bytes(dir / util::utf8_to_wide(fname), data.data(), data.size(), &werr)) {
                        ++imported_profiles;
                    }
                }
            } else if (name.rfind("fonts/", 0) == 0) {
                const std::string fname = name.substr(6);
                const std::string ext = util::to_lower_ascii(util::path_to_utf8(fs::path(util::utf8_to_wide(fname)).extension()));
                if (fname.find('/') == std::string::npos &&
                    (ext == ".ttf" || ext == ".otf" || ext == ".ttc" || ext == ".woff" || ext == ".woff2")) {
                    const fs::path dir = fs::current_path() / L"fonts";
                    fs::create_directories(dir, ec);
                    std::string werr;
                    if (util::atomic_write_bytes(dir / util::utf8_to_wide(fname), data.data(), data.size(), &werr)) {
                        ++imported_fonts;
                    }
                }
            }
        }
        mz_zip_reader_end(&zip);

        send_json(res, {
            {"ok", true},
            {"imported_settings", imported_settings},
            {"imported_profiles", imported_profiles},
            {"imported_fonts", imported_fonts},
        });
    });

    // -------------------------------------------------------------------------
    // v3.2.0 Upscaler Source Inspector & Zero-Cache Streaming Archive Upscaler
    // -------------------------------------------------------------------------
    server.Post("/api/upscale/inspect-source", [&ctx](const httplib::Request& req, httplib::Response& res) {
        const json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded() || !body.is_object()) {
            send_json(res, {{"detail", "Invalid JSON object in /api/upscale/inspect-source."}}, 400);
            return;
        }
        const std::string raw_path = util::trim_ascii(body.value("path", std::string("")));
        if (raw_path.empty()) {
            send_json(res, {{"detail", "Missing 'path' in /api/upscale/inspect-source."}}, 400);
            return;
        }
        const json settings = ctx.settings_manager.load();
        const std::string preset = body.value("preset", settings.value("upscale_preset", std::string("commercial")));
        const bool smart_skip = body.value("smart_skip", settings.value("upscale_smart_skip", true));

        const fs::path src_path(util::utf8_to_wide(raw_path));
        std::error_code ec;
        std::vector<int> widths;
        std::vector<int> heights;
        bool would_skip_all = true;

        auto inspect_header_bytes = [&](const uint8_t* data, size_t len) {
            int w = 0, h = 0, ch = 0;
            if (stbi_info_from_memory(data, static_cast<int>(len), &w, &h, &ch) && w > 0 && h > 0) {
                widths.push_back(w);
                heights.push_back(h);
                const auto g = pipeline::ImageUpscaler::compute_upscale_target(w, h, preset, smart_skip);
                if (!g.skipped) would_skip_all = false;
            }
        };

        if (fs::is_directory(src_path, ec) && !ec) {
            std::vector<fs::path> files;
            for (const auto& entry : fs::directory_iterator(src_path, ec)) {
                if (ec) break;
                std::error_code f_ec;
                if (!entry.is_regular_file(f_ec) || f_ec) continue;
                const std::string ext = util::to_lower_ascii(util::path_to_utf8(entry.path().extension()));
                if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".webp" || ext == ".bmp") {
                    files.push_back(entry.path());
                }
            }
            for (const auto& f : files) {
                FILE* fp = _wfopen(f.c_str(), L"rb");
                if (!fp) continue;
                int w = 0, h = 0, ch = 0;
                if (stbi_info_from_file(fp, &w, &h, &ch) && w > 0 && h > 0) {
                    widths.push_back(w);
                    heights.push_back(h);
                    const auto g = pipeline::ImageUpscaler::compute_upscale_target(w, h, preset, smart_skip);
                    if (!g.skipped) would_skip_all = false;
                }
                fclose(fp);
            }
        } else if (fs::is_regular_file(src_path, ec) && !ec) {
            FILE* fp = _wfopen(src_path.c_str(), L"rb");
            if (!fp) {
                send_json(res, {{"detail", "Failed to open archive file: " + raw_path}}, 400);
                return;
            }
            mz_zip_archive zip{};
            if (!mz_zip_reader_init_cfile(&zip, fp, 0, 0)) {
                fclose(fp);
                send_json(res, {{"detail", "Invalid ZIP/CBZ archive: " + raw_path}}, 400);
                return;
            }
            const mz_uint num = mz_zip_reader_get_num_files(&zip);
            for (mz_uint i = 0; i < num; ++i) {
                mz_zip_archive_file_stat st{};
                if (!mz_zip_reader_file_stat(&zip, i, &st) || st.m_is_directory) continue;
                const std::string name(st.m_filename);
                const std::string ext = util::to_lower_ascii(util::path_to_utf8(fs::path(util::utf8_to_wide(name)).extension()));
                if (ext != ".png" && ext != ".jpg" && ext != ".jpeg" && ext != ".webp" && ext != ".bmp") continue;
                size_t sz = 0;
                void* ptr = mz_zip_reader_extract_to_heap(&zip, i, &sz, 0);
                if (ptr) {
                    inspect_header_bytes(static_cast<const uint8_t*>(ptr), sz);
                    mz_free(ptr);
                }
            }
            mz_zip_reader_end(&zip);
            fclose(fp);
        } else {
            send_json(res, {{"detail", "Source path does not exist: " + raw_path}}, 404);
            return;
        }

        if (widths.empty()) {
            send_json(res, {
                {"ok", true},
                {"page_count", 0},
                {"median_width", 0},
                {"median_height", 0},
                {"target_width", 0},
                {"target_height", 0},
                {"would_skip_all", true},
            });
            return;
        }

        std::sort(widths.begin(), widths.end());
        std::sort(heights.begin(), heights.end());
        const int med_w = widths[widths.size() / 2];
        const int med_h = heights[heights.size() / 2];
        const auto tgt = pipeline::ImageUpscaler::compute_upscale_target(med_w, med_h, preset, false);
        send_json(res, {
            {"ok", true},
            {"page_count", widths.size()},
            {"median_width", med_w},
            {"median_height", med_h},
            {"target_width", tgt.target_width},
            {"target_height", tgt.target_height},
            {"would_skip_all", would_skip_all},
        });
    });

    server.Post("/api/upscale/archive-stream", [&ctx](const httplib::Request& req, httplib::Response& res) {
        const json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded() || !body.is_object()) {
            send_json(res, {{"detail", "Invalid JSON object in /api/upscale/archive-stream."}}, 400);
            return;
        }
        const std::string input_path_str = util::trim_ascii(body.value("input_path", body.value("path", std::string(""))));
        const std::string output_path_str = util::trim_ascii(body.value("output_path", std::string("")));
        if (input_path_str.empty() || output_path_str.empty()) {
            send_json(res, {{"detail", "Both 'input_path' and 'output_path' are required."}}, 400);
            return;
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
        opts.tile_overlap = 16;
        opts.auto_levels = body.value("auto_levels", settings.value("upscale_auto_levels", false));
        opts.demoire = body.value("demoire", settings.value("upscale_demoire", false));
        opts.auto_crop = body.value("auto_crop", settings.value("upscale_auto_crop", false));
        const std::string exec_mode = settings.value("execution_mode", std::string("hybrid"));
        opts.force_cpu = (exec_mode == "cpu_only" || exec_mode == "cpu");

        const std::string req_format = util::to_lower_ascii(util::trim_ascii(
            body.value("format", settings.value("upscale_format", std::string("jpeg")))));
        const std::string actual_format = (req_format == "png") ? "png" : "jpeg";
        const int quality = std::clamp(body.value("quality", settings.value("upscale_quality", 90)), 60, 100);
        const bool auto_grayscale = body.value("auto_grayscale", settings.value("upscale_auto_grayscale", true));
        const bool split_spreads = body.value("split_spreads", settings.value("upscale_split_spreads", false));
        const bool join_spreads = (!split_spreads) && body.value("join_spreads", settings.value("upscale_join_spreads", false));
        const int target_volume_mb = std::clamp(
            body.value("target_volume_mb", settings.value("upscale_target_volume_mb", 0)), 0, 100000);
        std::string reading_direction = util::to_lower_ascii(util::trim_ascii(
            body.value("reading_direction", settings.value("reading_order", std::string("auto")))));
        if (reading_direction != "ltr" && reading_direction != "rtl") {
            const std::string src_lang = util::to_lower_ascii(settings.value("source_lang", std::string("ja")));
            reading_direction = (src_lang == "ko" || src_lang == "zh") ? "ltr" : "rtl";
        }

        const fs::path raw_dst_path(util::utf8_to_wide(output_path_str));
        const fs::path dst_dir = raw_dst_path.parent_path();
        std::string dst_ext = util::to_lower_ascii(util::path_to_utf8(raw_dst_path.extension()));
        if (!dst_ext.empty() && dst_ext.front() == '.') {
            dst_ext.erase(dst_ext.begin());
        }
        if (dst_ext.empty()) {
            dst_ext = "cbz";
        }
        const std::string raw_dst_stem = util::path_to_utf8(raw_dst_path.stem());
        const size_t max_stem_utf16 = compute_max_stem_utf16(dst_dir, dst_ext);
        const std::string safe_dst_name = sanitize_export_filename(
            raw_dst_stem, dst_ext, "upscaled_comic", max_stem_utf16);
        const fs::path safe_dst_path = dst_dir.empty()
            ? fs::path(util::utf8_to_wide(safe_dst_name))
            : (dst_dir / util::utf8_to_wide(safe_dst_name));
        const std::string safe_output_path_str = util::path_to_utf8(safe_dst_path);

        auto job = std::make_shared<AppContext::UpscaleArchiveJob>();
        job->id = "upjob_" + util::generate_uuid_hex().substr(0, 12);
        job->output_path = safe_output_path_str;
        job->actual_format = actual_format;

        {
            std::lock_guard<std::mutex> lock(ctx.upscale_jobs_mutex);
            ctx.upscale_jobs[job->id] = job;
        }

        job->worker = std::thread([&ctx, job, input_path_str, output_path_str = safe_output_path_str, opts, actual_format, quality, auto_grayscale, split_spreads, join_spreads, target_volume_mb, reading_direction]() {
            const auto t_start = std::chrono::steady_clock::now();
            try {
                const fs::path src_path(util::utf8_to_wide(input_path_str));
                const fs::path dst_path(util::utf8_to_wide(output_path_str));
                const fs::path ext_dst_path = util::to_win32_extended_path(dst_path);
                std::error_code ec;
                if (dst_path.has_parent_path()) {
                    fs::create_directories(util::to_win32_extended_path(dst_path.parent_path()), ec);
                }

                struct SourceEntry {
                    std::string name;
                    fs::path file_path;
                    mz_uint zip_idx = 0;
                    bool from_zip = false;
                };
                struct FileGuard {
                    FILE* fp = nullptr;
                    void close() { if (fp) { fclose(fp); fp = nullptr; } }
                    ~FileGuard() { close(); }
                };
                struct ZipReaderGuard {
                    mz_zip_archive zip{};
                    bool open = false;
                    void close() { if (open) { mz_zip_reader_end(&zip); open = false; } }
                    ~ZipReaderGuard() { close(); }
                };
                struct ZipWriterGuard {
                    mz_zip_archive zip{};
                    bool open = false;
                    bool finalize_and_close() {
                        if (!open) return true;
                        const bool ok = mz_zip_writer_finalize_archive(&zip) != 0;
                        mz_zip_writer_end(&zip);
                        open = false;
                        return ok;
                    }
                    void abort_and_close() {
                        if (!open) return;
                        mz_zip_writer_end(&zip);
                        open = false;
                    }
                    ~ZipWriterGuard() { abort_and_close(); }
                };

                const fs::path part_path = util::to_win32_extended_path(fs::path(dst_path.wstring() + L".part"));
                struct PartFileCleanup {
                    fs::path path;
                    bool active = true;
                    ~PartFileCleanup() {
                        if (active && !path.empty()) {
                            std::error_code rm_ec;
                            fs::remove(path, rm_ec);
                        }
                    }
                };
                PartFileCleanup part_cleanup{part_path, true};

                std::vector<SourceEntry> entries;
                FileGuard zip_fp_guard;
                ZipReaderGuard in_zip_guard;

                if (fs::is_directory(src_path, ec) && !ec) {
                    for (const auto& e : fs::directory_iterator(src_path, ec)) {
                        if (ec) break;
                        std::error_code f_ec;
                        if (!e.is_regular_file(f_ec) || f_ec) continue;
                        const std::string ext = util::to_lower_ascii(util::path_to_utf8(e.path().extension()));
                        if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".webp" || ext == ".bmp") {
                            entries.push_back({util::path_to_utf8(e.path().filename()), e.path(), 0, false});
                        }
                    }
                } else {
                    zip_fp_guard.fp = _wfopen(src_path.c_str(), L"rb");
                    if (!zip_fp_guard.fp || !mz_zip_reader_init_cfile(&in_zip_guard.zip, zip_fp_guard.fp, 0, 0)) {
                        throw std::runtime_error("Failed to open input archive: " + input_path_str);
                    }
                    in_zip_guard.open = true;
                    const mz_uint num = mz_zip_reader_get_num_files(&in_zip_guard.zip);
                    for (mz_uint i = 0; i < num; ++i) {
                        mz_zip_archive_file_stat st{};
                        if (!mz_zip_reader_file_stat(&in_zip_guard.zip, i, &st) || st.m_is_directory) continue;
                        const std::string name(st.m_filename);
                        const std::string ext = util::to_lower_ascii(util::path_to_utf8(fs::path(util::utf8_to_wide(name)).extension()));
                        if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".webp" || ext == ".bmp") {
                            entries.push_back({name, {}, i, true});
                        }
                    }
                }

                std::sort(entries.begin(), entries.end(), [](const SourceEntry& a, const SourceEntry& b) {
                    return natural_path_less(a.name, b.name);
                });

                {
                    std::lock_guard<std::mutex> lk(job->state_mutex);
                    job->total_pages = static_cast<int>(entries.size());
                }

                FileGuard out_fp_guard;
                out_fp_guard.fp = _wfopen(part_path.c_str(), L"wb");
                if (!out_fp_guard.fp) {
                    throw std::runtime_error("Failed to open output archive for writing: " + output_path_str);
                }

                ZipWriterGuard out_zip_guard;
                if (!mz_zip_writer_init_cfile(&out_zip_guard.zip, out_fp_guard.fp, MZ_ZIP_FLAG_WRITE_ZIP64)) {
                    throw std::runtime_error("Failed to initialize ZIP64 writer.");
                }
                out_zip_guard.open = true;

                std::vector<uint8_t> raw_bytes;
                std::vector<uint8_t> rgb;
                std::vector<uint8_t> encoded;
                VolumeBudgetController mvb(target_volume_mb, entries.size(), /*has_rendered_text=*/false);
                size_t out_page_num = 0;

                auto encode_and_write_page = [&](const pipeline::PageImage& page) {
                    if (page.rgb.empty() || page.width <= 0 || page.height <= 0) return;
                    encoded = mvb.encode_page(
                        page.rgb.data(),
                        page.width,
                        page.height,
                        page.is_bw,
                        auto_grayscale,
                        actual_format,
                        quality,
                        out_page_num);

                    char page_name[64];
                    std::snprintf(page_name, sizeof(page_name), "page_%04zu.%s",
                                  ++out_page_num, (actual_format == "png" ? "png" : "jpg"));
                    mz_zip_writer_add_mem(&out_zip_guard.zip, page_name, encoded.data(), encoded.size(), MZ_NO_COMPRESSION);
                    std::vector<uint8_t>().swap(encoded);
                };

                std::optional<pipeline::PageImage> pending_portrait;
                bool was_cancelled = false;

                AppContext::ScopedPipelineJob pipeline_job_guard(ctx);
                for (size_t idx = 0; idx < entries.size(); ++idx) {
                    ctx.touch_pipeline_activity();
                    // Handle pause / cancel cleanly
                    {
                        std::unique_lock<std::mutex> lk(job->state_mutex);
                        while (job->pause_requested.load() && !job->cancel_requested.load()) {
                            job->status = "paused";
                            job->pause_cv.wait(lk);
                        }
                        if (job->cancel_requested.load()) {
                            job->status = "cancelled";
                            was_cancelled = true;
                            break;
                        }
                        job->status = "running";
                    }

                    const auto& ent = entries[idx];
                    raw_bytes.clear();
                    if (ent.from_zip) {
                        size_t sz = 0;
                        void* ptr = mz_zip_reader_extract_to_heap(&in_zip_guard.zip, ent.zip_idx, &sz, 0);
                        if (ptr && sz > 0) {
                            raw_bytes.assign(static_cast<const uint8_t*>(ptr), static_cast<const uint8_t*>(ptr) + sz);
                        }
                        if (ptr) mz_free(ptr);
                    } else {
                        if (auto b = util::read_file_bytes(ent.file_path)) {
                            raw_bytes = std::move(*b);
                        }
                    }

                    if (raw_bytes.empty()) continue;

                    int w = 0, h = 0, ch = 0;
                    rgb.clear();
                    util::StbiPtr dec(stbi_load_from_memory(
                        raw_bytes.data(), static_cast<int>(raw_bytes.size()), &w, &h, &ch, 3));
                    if (dec && w > 0 && h > 0) {
                        rgb.assign(dec.get(), dec.get() + static_cast<size_t>(w) * static_cast<size_t>(h) * 3ULL);
                    } else if (!util::decode_image_wic(raw_bytes.data(), raw_bytes.size(), 3, rgb, w, h) || rgb.empty()) {
                        continue;
                    }
                    dec.reset();
                    std::vector<uint8_t>().swap(raw_bytes);

                    pipeline::UpscaleResult ures;
                    {
                        std::lock_guard<std::mutex> lk(ctx.inference_mutex);
                        if (!ctx.upscaler) {
                            ctx.upscaler = std::make_unique<pipeline::ImageUpscaler>(*ctx.model_manager);
                        }
                        ures = ctx.upscaler->upscale_rgb(rgb.data(), w, h, opts);
                    }
                    std::vector<uint8_t>().swap(rgb);

                    pipeline::PageImage cur_page;
                    cur_page.rgb = std::move(ures.rgb);
                    cur_page.width = ures.width;
                    cur_page.height = ures.height;
                    cur_page.is_bw = ures.is_bw;

                    if (split_spreads &&
                        static_cast<double>(cur_page.width) > static_cast<double>(cur_page.height) * 1.25) {
                        auto halves = pipeline::ImageUpscaler::split_wide_spread(
                            cur_page.rgb.data(), cur_page.width, cur_page.height, cur_page.is_bw, reading_direction);
                        std::vector<uint8_t>().swap(cur_page.rgb);
                        for (auto& half : halves) {
                            encode_and_write_page(half);
                            std::vector<uint8_t>().swap(half.rgb);
                        }
                    } else if (join_spreads) {
                        const bool is_portrait = (cur_page.height > cur_page.width);
                        if (idx == 0 || !is_portrait) {
                            if (pending_portrait.has_value()) {
                                encode_and_write_page(*pending_portrait);
                                pending_portrait.reset();
                            }
                            encode_and_write_page(cur_page);
                            std::vector<uint8_t>().swap(cur_page.rgb);
                        } else if (!pending_portrait.has_value()) {
                            pending_portrait = std::move(cur_page);
                        } else if (std::abs(pending_portrait->height - cur_page.height) <=
                                   std::max(16, pending_portrait->height / 20)) {
                            auto joined = pipeline::ImageUpscaler::join_portrait_pages(
                                *pending_portrait, cur_page, reading_direction);
                            pending_portrait.reset();
                            std::vector<uint8_t>().swap(cur_page.rgb);
                            encode_and_write_page(joined);
                            std::vector<uint8_t>().swap(joined.rgb);
                        } else {
                            encode_and_write_page(*pending_portrait);
                            pending_portrait = std::move(cur_page);
                        }
                    } else {
                        encode_and_write_page(cur_page);
                        std::vector<uint8_t>().swap(cur_page.rgb);
                    }

                    {
                        std::lock_guard<std::mutex> lk(job->state_mutex);
                        job->current_page = static_cast<int>(idx + 1);
                        if (ures.skipped) ++job->skipped_pages;
                        if (ures.is_bw) ++job->bw_pages; else ++job->color_pages;
                        job->elapsed_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t_start).count();
                    }
                }

                if (was_cancelled) {
                    pending_portrait.reset();
                    out_zip_guard.abort_and_close();
                    out_fp_guard.close();
                    in_zip_guard.close();
                    zip_fp_guard.close();
                    // part_cleanup removes part_path on scope exit
                    std::lock_guard<std::mutex> lk(job->state_mutex);
                    job->status = "cancelled";
                    job->output_bytes = 0ULL;
                    job->elapsed_ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t_start).count();
                    return;
                }

                if (pending_portrait.has_value()) {
                    encode_and_write_page(*pending_portrait);
                    pending_portrait.reset();
                }

                const bool finalized_ok = out_zip_guard.finalize_and_close();
                out_fp_guard.close();
                in_zip_guard.close();
                zip_fp_guard.close();
                if (!finalized_ok) {
                    throw std::runtime_error("Failed to finalize ZIP64 output archive.");
                }

                if (!MoveFileExW(part_path.c_str(), ext_dst_path.c_str(),
                                 MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
                    throw std::runtime_error("Failed to atomically move completed archive to destination.");
                }
                part_cleanup.active = false;

                std::error_code sz_ec;
                const bool exists_ok = fs::is_regular_file(ext_dst_path, sz_ec) && !sz_ec;
                const uint64_t out_sz = exists_ok ? static_cast<uint64_t>(fs::file_size(ext_dst_path, sz_ec)) : 0ULL;
                if (!exists_ok || sz_ec || out_sz == 0) {
                    throw std::runtime_error("Export verification failed: upscaled archive is missing or empty on disk.");
                }
                const uint64_t final_bytes = out_sz;
                {
                    std::lock_guard<std::mutex> mlk(g_upscale_mvb_mutex);
                    g_upscale_mvb_stats[job->id] = mvb.finalize_stats(final_bytes);
                }
                std::lock_guard<std::mutex> lk(job->state_mutex);
                if (job->status != "cancelled") {
                    job->status = "done";
                }
                job->output_bytes = final_bytes;
                job->elapsed_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_start).count();
            } catch (const std::exception& ex) {
                std::lock_guard<std::mutex> lk(job->state_mutex);
                job->status = "error";
                job->error = ex.what();
                job->elapsed_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_start).count();
            }
        });

        send_json(res, {
            {"ok", true},
            {"job_id", job->id},
            {"actual_format", actual_format},
        });
    });

    server.Get(R"(/api/upscale/job/([^/]+))", [&ctx](const httplib::Request& req, httplib::Response& res) {
        const std::string jid = req.matches[1].str();
        std::shared_ptr<AppContext::UpscaleArchiveJob> job;
        {
            std::lock_guard<std::mutex> lk(ctx.upscale_jobs_mutex);
            auto it = ctx.upscale_jobs.find(jid);
            if (it != ctx.upscale_jobs.end()) job = it->second;
        }
        if (!job) {
            send_json(res, {{"detail", "Upscale job not found: " + jid}}, 404);
            return;
        }
        MvbStats mvb_out;
        {
            std::lock_guard<std::mutex> mlk(g_upscale_mvb_mutex);
            auto mit = g_upscale_mvb_stats.find(jid);
            if (mit != g_upscale_mvb_stats.end()) mvb_out = mit->second;
        }
        std::lock_guard<std::mutex> lk(job->state_mutex);
        send_json(res, {
            {"ok", true},
            {"job_id", job->id},
            {"status", job->status},
            {"current_page", job->current_page},
            {"total_pages", job->total_pages},
            {"skipped_pages", job->skipped_pages},
            {"bw_pages", job->bw_pages},
            {"color_pages", job->color_pages},
            {"output_path", job->output_path},
            {"actual_format", job->actual_format},
            {"output_bytes", job->output_bytes},
            {"elapsed_ms", std::round(job->elapsed_ms * 10.0) / 10.0},
            {"error", job->error},
            {"mvb_stats", mvb_out.to_json()},
        });
    });

    server.Post(R"(/api/upscale/job/([^/]+)/pause)", [&ctx](const httplib::Request& req, httplib::Response& res) {
        const std::string jid = req.matches[1].str();
        std::shared_ptr<AppContext::UpscaleArchiveJob> job;
        {
            std::lock_guard<std::mutex> lk(ctx.upscale_jobs_mutex);
            auto it = ctx.upscale_jobs.find(jid);
            if (it != ctx.upscale_jobs.end()) job = it->second;
        }
        if (!job) { send_json(res, {{"detail", "Upscale job not found."}}, 404); return; }
        {
            std::lock_guard<std::mutex> lk(job->state_mutex);
            job->pause_requested.store(true);
            job->pause_cv.notify_all();
        }
        send_json(res, {{"ok", true}, {"job_id", jid}, {"status", "paused"}});
    });

    server.Post(R"(/api/upscale/job/([^/]+)/resume)", [&ctx](const httplib::Request& req, httplib::Response& res) {
        const std::string jid = req.matches[1].str();
        std::shared_ptr<AppContext::UpscaleArchiveJob> job;
        {
            std::lock_guard<std::mutex> lk(ctx.upscale_jobs_mutex);
            auto it = ctx.upscale_jobs.find(jid);
            if (it != ctx.upscale_jobs.end()) job = it->second;
        }
        if (!job) { send_json(res, {{"detail", "Upscale job not found."}}, 404); return; }
        {
            std::lock_guard<std::mutex> lk(job->state_mutex);
            job->pause_requested.store(false);
            job->pause_cv.notify_all();
        }
        send_json(res, {{"ok", true}, {"job_id", jid}, {"status", "running"}});
    });

    server.Post(R"(/api/upscale/job/([^/]+)/cancel)", [&ctx](const httplib::Request& req, httplib::Response& res) {
        const std::string jid = req.matches[1].str();
        std::shared_ptr<AppContext::UpscaleArchiveJob> job;
        {
            std::lock_guard<std::mutex> lk(ctx.upscale_jobs_mutex);
            auto it = ctx.upscale_jobs.find(jid);
            if (it != ctx.upscale_jobs.end()) job = it->second;
        }
        if (!job) { send_json(res, {{"detail", "Upscale job not found."}}, 404); return; }
        {
            std::lock_guard<std::mutex> lk(job->state_mutex);
            job->cancel_requested.store(true);
            job->pause_requested.store(false);
            job->pause_cv.notify_all();
        }
        send_json(res, {{"ok", true}, {"job_id", jid}, {"status", "cancelled"}});
    });

    // [H] Generate 2x2 Before/After Comparison Sheet PNG next to output archive
    server.Post("/api/upscale/comparison-sheet", [](const httplib::Request& req, httplib::Response& res) {
        const json body = json::parse(req.body, nullptr, false);
        if (body.is_discarded() || !body.is_object()) {
            send_json(res, {{"detail", "Invalid JSON object in /api/upscale/comparison-sheet."}}, 400);
            return;
        }
        const std::string input_path_str = util::trim_ascii(body.value("input_path", std::string("")));
        const std::string output_path_str = util::trim_ascii(body.value("output_path", std::string("")));
        if (input_path_str.empty() || output_path_str.empty()) {
            send_json(res, {{"detail", "Both 'input_path' and 'output_path' are required."}}, 400);
            return;
        }

        auto load_archive_page = [](const fs::path& src_path, size_t req_idx, std::vector<uint8_t>& out_rgb, int& out_w, int& out_h, size_t& total_out) -> bool {
            out_rgb.clear();
            out_w = 0;
            out_h = 0;
            total_out = 0;
            std::error_code ec;
            std::vector<uint8_t> raw;
            if (fs::is_directory(src_path, ec) && !ec) {
                std::vector<fs::path> files;
                for (const auto& e : fs::directory_iterator(src_path, ec)) {
                    if (ec) break;
                    std::error_code f_ec;
                    if (!e.is_regular_file(f_ec) || f_ec) continue;
                    const std::string ext = util::to_lower_ascii(util::path_to_utf8(e.path().extension()));
                    if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".webp" || ext == ".bmp") {
                        files.push_back(e.path());
                    }
                }
                std::sort(files.begin(), files.end(), [](const fs::path& a, const fs::path& b) {
                    return natural_path_less(util::path_to_utf8(a.filename()), util::path_to_utf8(b.filename()));
                });
                total_out = files.size();
                if (files.empty()) return false;
                const size_t pick = std::min(req_idx, files.size() - 1);
                if (auto b = util::read_file_bytes(files[pick])) raw = std::move(*b);
            } else {
                FILE* fp = _wfopen(src_path.c_str(), L"rb");
                if (!fp) return false;
                mz_zip_archive zip{};
                if (!mz_zip_reader_init_cfile(&zip, fp, 0, 0)) {
                    fclose(fp);
                    return false;
                }
                std::vector<std::pair<std::string, mz_uint>> items;
                const mz_uint num = mz_zip_reader_get_num_files(&zip);
                for (mz_uint i = 0; i < num; ++i) {
                    mz_zip_archive_file_stat st{};
                    if (!mz_zip_reader_file_stat(&zip, i, &st) || st.m_is_directory) continue;
                    const std::string name(st.m_filename);
                    const std::string ext = util::to_lower_ascii(util::path_to_utf8(fs::path(util::utf8_to_wide(name)).extension()));
                    if (ext == ".png" || ext == ".jpg" || ext == ".jpeg" || ext == ".webp" || ext == ".bmp") {
                        items.push_back({name, i});
                    }
                }
                std::sort(items.begin(), items.end(), [](const auto& a, const auto& b) {
                    return natural_path_less(a.first, b.first);
                });
                total_out = items.size();
                if (!items.empty()) {
                    const size_t pick = std::min(req_idx, items.size() - 1);
                    size_t sz = 0;
                    void* ptr = mz_zip_reader_extract_to_heap(&zip, items[pick].second, &sz, 0);
                    if (ptr && sz > 0) {
                        raw.assign(static_cast<const uint8_t*>(ptr), static_cast<const uint8_t*>(ptr) + sz);
                    }
                    if (ptr) mz_free(ptr);
                }
                mz_zip_reader_end(&zip);
                fclose(fp);
            }
            if (raw.empty()) return false;
            int ch = 0;
            std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> dec(
                stbi_load_from_memory(raw.data(), static_cast<int>(raw.size()), &out_w, &out_h, &ch, 3),
                &stbi_image_free);
            if (dec && out_w > 0 && out_h > 0) {
                out_rgb.assign(dec.get(), dec.get() + static_cast<size_t>(out_w) * static_cast<size_t>(out_h) * 3ULL);
                return true;
            }
            return util::decode_image_wic(raw.data(), raw.size(), 3, out_rgb, out_w, out_h) && !out_rgb.empty();
        };

        auto crop_region = [](const std::vector<uint8_t>& rgb, int w, int h, int cx, int cy, int cw, int ch) {
            cw = std::clamp(cw, 1, w);
            ch = std::clamp(ch, 1, h);
            const int x0 = std::clamp(cx - cw / 2, 0, std::max(0, w - cw));
            const int y0 = std::clamp(cy - ch / 2, 0, std::max(0, h - ch));
            std::vector<uint8_t> out(static_cast<size_t>(cw) * static_cast<size_t>(ch) * 3ULL);
            for (int y = 0; y < ch; ++y) {
                const uint8_t* srow = rgb.data() + (static_cast<size_t>(y0 + y) * static_cast<size_t>(w) + static_cast<size_t>(x0)) * 3ULL;
                uint8_t* drow = out.data() + static_cast<size_t>(y) * static_cast<size_t>(cw) * 3ULL;
                std::memcpy(drow, srow, static_cast<size_t>(cw) * 3ULL);
            }
            return out;
        };

        const fs::path in_path(util::utf8_to_wide(input_path_str));
        const fs::path out_path(util::utf8_to_wide(output_path_str));

        constexpr int kCell = 512;
        constexpr int kDiv = 4;
        constexpr int kSheetW = kCell * 2 + kDiv;
        constexpr int kSheetH = kCell * 2 + kDiv;
        std::vector<uint8_t> sheet(static_cast<size_t>(kSheetW) * static_cast<size_t>(kSheetH) * 3ULL, 24);
        // Fill divider lines with warm amber RGB(245, 158, 11)
        for (int y = 0; y < kSheetH; ++y) {
            for (int x = kCell; x < kCell + kDiv; ++x) {
                const size_t o = (static_cast<size_t>(y) * kSheetW + static_cast<size_t>(x)) * 3ULL;
                sheet[o] = 245; sheet[o + 1] = 158; sheet[o + 2] = 11;
            }
        }
        for (int y = kCell; y < kCell + kDiv; ++y) {
            for (int x = 0; x < kSheetW; ++x) {
                const size_t o = (static_cast<size_t>(y) * kSheetW + static_cast<size_t>(x)) * 3ULL;
                sheet[o] = 245; sheet[o + 1] = 158; sheet[o + 2] = 11;
            }
        }

        auto blit_cell = [&](const std::vector<uint8_t>& cell, int ox, int oy) {
            if (cell.size() < static_cast<size_t>(kCell) * static_cast<size_t>(kCell) * 3ULL) return;
            for (int y = 0; y < kCell; ++y) {
                const uint8_t* srow = cell.data() + static_cast<size_t>(y) * kCell * 3ULL;
                uint8_t* drow = sheet.data() + (static_cast<size_t>(oy + y) * kSheetW + static_cast<size_t>(ox)) * 3ULL;
                std::memcpy(drow, srow, static_cast<size_t>(kCell) * 3ULL);
            }
        };

        size_t total_in = 0, total_out = 0;
        std::vector<uint8_t> b_rgb, a_rgb;
        int bw = 0, bh = 0, aw = 0, ah = 0;
        if (!load_archive_page(in_path, 0, b_rgb, bw, bh, total_in) ||
            !load_archive_page(out_path, 0, a_rgb, aw, ah, total_out)) {
            send_json(res, {{"detail", "Failed to read sample pages from input/output archives."}}, 400);
            return;
        }

        const size_t sample_indices[2] = {
            (total_in >= 3) ? 1ULL : 0ULL,
            (total_in >= 4) ? (total_in / 2ULL) : ((total_in >= 2) ? 1ULL : 0ULL),
        };

        for (int row = 0; row < 2; ++row) {
            load_archive_page(in_path, sample_indices[row], b_rgb, bw, bh, total_in);
            load_archive_page(out_path, sample_indices[row], a_rgb, aw, ah, total_out);
            if (b_rgb.empty() || a_rgb.empty()) continue;

            const int a_cw = std::min(kCell, aw);
            const int a_ch = std::min(kCell, ah);
            const int b_cw = std::max(32, static_cast<int>(std::lround(static_cast<double>(a_cw) * bw / std::max(1, aw))));
            const int b_ch = std::max(32, static_cast<int>(std::lround(static_cast<double>(a_ch) * bh / std::max(1, ah))));

            auto a_crop = crop_region(a_rgb, aw, ah, aw / 2, ah / 2, a_cw, a_ch);
            if (a_cw != kCell || a_ch != kCell) {
                a_crop = pipeline::ImageUpscaler::resize_fast_area_parallel(a_crop.data(), a_cw, a_ch, kCell, kCell);
            }
            auto b_crop = crop_region(b_rgb, bw, bh, bw / 2, bh / 2, b_cw, b_ch);
            b_crop = pipeline::ImageUpscaler::resize_fast_area_parallel(b_crop.data(), b_cw, b_ch, kCell, kCell);

            const int oy = row * (kCell + kDiv);
            blit_cell(b_crop, 0, oy);
            blit_cell(a_crop, kCell + kDiv, oy);
        }

        std::vector<uint8_t> png_buf;
        auto cb = [](void* ctx_p, void* data, int sz) {
            auto* v = static_cast<std::vector<uint8_t>*>(ctx_p);
            const auto* p = static_cast<const uint8_t*>(data);
            v->insert(v->end(), p, p + sz);
        };
        stbi_write_png_to_func(cb, &png_buf, kSheetW, kSheetH, 3, sheet.data(), kSheetW * 3);

        fs::path sheet_path = out_path.parent_path() / (out_path.stem().wstring() + L"_comparison_2x2.png");
        std::string err;
        if (!util::atomic_write_bytes(sheet_path, png_buf.data(), png_buf.size(), &err)) {
            send_json(res, {{"detail", "Failed to save comparison sheet: " + err}}, 500);
            return;
        }

        std::error_code sh_ec;
        const std::wstring sheet_name_w = sheet_path.filename().wstring();
        const std::wstring kSuffix = L"_comparison_2x2.png";
        const bool suffix_ok = sheet_name_w.size() >= kSuffix.size() &&
                               sheet_name_w.compare(sheet_name_w.size() - kSuffix.size(), kSuffix.size(), kSuffix) == 0;
        if (suffix_ok && fs::is_regular_file(sheet_path, sh_ec) && !sh_ec) {
            ShellExecuteW(nullptr, L"open", sheet_path.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        }
        send_json(res, {
            {"ok", true},
            {"sheet_path", util::path_to_utf8(sheet_path)},
        });
    });

}

}  // namespace mangaflow::routes
