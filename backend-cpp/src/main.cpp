// Vellum - Native Modern C++17 Backend & WebView2 Desktop Host

#include <httplib.h>
#include <stb_image.h>
#include <windows.h>
#include <dwmapi.h>
#include <psapi.h>
#pragma comment(lib, "psapi.lib")
#include <onnxruntime_cxx_api.h>
#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4005)
#endif
#include "webview/webview.h"
#ifdef _MSC_VER
#pragma warning(pop)
#endif

#include "app_context.hpp"
#include "detector/cv_geometry.hpp"
#include "detector/geometry_postproc.hpp"
#include "detector/yolo_seg_backend.hpp"
#include "pipeline/ort_provider.hpp"
#include "routes/routes_export.hpp"
#include "routes/routes_pipeline.hpp"
#include "routes/routes_projects.hpp"
#include "routes/routes_system.hpp"
#include "utils.hpp"

#include <stb_image_write.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace mangaflow {

void register_routes(httplib::Server& server, AppContext& ctx) {
    routes::register_system_routes(server, ctx);
    routes::register_pipeline_routes(server, ctx);
    routes::register_projects_routes(server, ctx);
    routes::register_export_routes(server, ctx);

    // Clean JSON fallback for unknown /api/* routes
    server.Get(R"(/api/.*)", [](const httplib::Request& req, httplib::Response& res) {
        send_json(res, {{"detail", "API route not found: " + req.path}}, 404);
    });
    server.Post(R"(/api/.*)", [](const httplib::Request& req, httplib::Response& res) {
        send_json(res, {{"detail", "API route not found: " + req.path}}, 404);
    });

    // Static frontend asset handler (`frontend/dist` mounted at `/`)
    server.Get(R"(/(.*))", [&ctx](const httplib::Request& req, httplib::Response& res) {
        std::string rel = req.path;
        if (!rel.empty() && rel.front() == '/') {
            rel.erase(rel.begin());
        }

        if (rel == "api" || rel.rfind("api/", 0) == 0) {
            send_json(res, {{"detail", "Not found"}}, 404);
            return;
        }

        fs::path target = rel.empty()
            ? (ctx.frontend_dist_dir / L"index.html")
            : (ctx.frontend_dist_dir / util::utf8_to_wide(rel));

        std::error_code ec;
        fs::path canonical_target = fs::weakly_canonical(target, ec);
        if (ec || !util::is_path_within_root(ctx.frontend_dist_dir, canonical_target)) {
            res.status = 403;
            res.set_content("Forbidden", "text/plain; charset=utf-8");
            return;
        }

        if (fs::is_directory(canonical_target, ec)) {
            canonical_target /= L"index.html";
        }

        if (!fs::is_regular_file(canonical_target, ec)) {
            if (!target.has_extension()) {
                canonical_target = ctx.frontend_dist_dir / L"index.html";
            } else {
                res.status = 404;
                res.set_content("Not Found", "text/plain; charset=utf-8");
                return;
            }
        }

        if (!serve_file_from_disk(canonical_target, req.path, res)) {
            res.status = 500;
            res.set_content("Failed to read static asset", "text/plain; charset=utf-8");
        }
    });
}

// -----------------------------------------------------------------------------
// Server Binding & Readiness Synchronization
// -----------------------------------------------------------------------------

bool is_loopback_port_available(const char* host, int port) {
    if (port <= 0 || port > 65535) {
        return false;
    }

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<u_short>(port));
    if (InetPtonA(AF_INET, host, &addr.sin_addr) != 1) {
        return false;
    }

    // Fast path: check exclusive bind first (<0.1 ms).
    SOCKET test_sock = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (test_sock == INVALID_SOCKET) {
        return false;
    }
    const int exclusive = 1;
    setsockopt(
        test_sock, SOL_SOCKET, SO_EXCLUSIVEADDRUSE,
        reinterpret_cast<const char*>(&exclusive), sizeof(exclusive));
    const bool can_bind =
        bind(test_sock, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) == 0;
    closesocket(test_sock);
    if (!can_bind) {
        return false;
    }

    // Secondary guard for listeners bound on 0.0.0.0 with SO_REUSEADDR.
    SOCKET probe = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (probe != INVALID_SOCKET) {
        u_long nonblocking = 1;
        ioctlsocket(probe, FIONBIO, &nonblocking);
        const int conn_res = connect(
            probe, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr));
        bool in_use = (conn_res == 0);
        if (!in_use && WSAGetLastError() == WSAEWOULDBLOCK) {
            fd_set write_fds{};
            fd_set except_fds{};
            FD_ZERO(&write_fds);
            FD_ZERO(&except_fds);
            FD_SET(probe, &write_fds);
            FD_SET(probe, &except_fds);
            timeval tv{};
            tv.tv_sec = 0;
            tv.tv_usec = 30000;  // 30 ms is plenty for loopback TCP SYN-ACK
            if (select(0, nullptr, &write_fds, &except_fds, &tv) > 0 &&
                FD_ISSET(probe, &write_fds)) {
                int so_err = 0;
                int opt_len = sizeof(so_err);
                if (getsockopt(
                        probe, SOL_SOCKET, SO_ERROR,
                        reinterpret_cast<char*>(&so_err), &opt_len) == 0 &&
                    so_err == 0) {
                    in_use = true;
                }
            }
        }
        closesocket(probe);
        if (in_use) {
            return false;
        }
    }

    return true;
}

int bind_server_port(httplib::Server& server, int preferred_port) {
    server.set_socket_options([](socket_t sock) {
        const int exclusive = 1;
        setsockopt(
            sock, SOL_SOCKET, SO_EXCLUSIVEADDRUSE,
            reinterpret_cast<const char*>(&exclusive), sizeof(exclusive));
    });

    if (is_loopback_port_available(kHost, preferred_port)) {
        if (server.bind_to_port(kHost, preferred_port)) {
            return preferred_port;
        }
        server.stop();
    }
    return server.bind_to_any_port(kHost);
}

bool wait_for_server_ready(int port, std::atomic<bool>& server_failed, int timeout_ms = 5000) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);

    while (std::chrono::steady_clock::now() < deadline) {
        if (server_failed.load()) {
            return false;
        }
        httplib::Client probe(kHost, port);
        probe.set_connection_timeout(0, 150000);
        probe.set_read_timeout(0, 250000);
        if (auto res = probe.Get("/api/ping"); res && res->status == 200) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
}

// -----------------------------------------------------------------------------
// Native Win32 Window Styling
// -----------------------------------------------------------------------------

void apply_dark_window_theme(void* native_window) {
    if (!native_window) return;
    HWND hwnd = static_cast<HWND>(native_window);
    const BOOL use_dark_mode = TRUE;
    if (FAILED(DwmSetWindowAttribute(hwnd, 20, &use_dark_mode, sizeof(use_dark_mode)))) {
        DwmSetWindowAttribute(hwnd, 19, &use_dark_mode, sizeof(use_dark_mode));
    }
}

void apply_window_icon(void* native_window) {
    if (!native_window) return;
    HWND hwnd = static_cast<HWND>(native_window);
    HINSTANCE hinst = GetModuleHandleW(nullptr);
    if (HICON hicon_big = static_cast<HICON>(LoadImageW(
            hinst, MAKEINTRESOURCEW(101), IMAGE_ICON,
            GetSystemMetrics(SM_CXICON), GetSystemMetrics(SM_CYICON), LR_DEFAULTCOLOR))) {
        SendMessageW(hwnd, WM_SETICON, ICON_BIG, reinterpret_cast<LPARAM>(hicon_big));
    }
    if (HICON hicon_small = static_cast<HICON>(LoadImageW(
            hinst, MAKEINTRESOURCEW(101), IMAGE_ICON,
            GetSystemMetrics(SM_CXSMICON), GetSystemMetrics(SM_CYSMICON), LR_DEFAULTCOLOR))) {
        SendMessageW(hwnd, WM_SETICON, ICON_SMALL, reinterpret_cast<LPARAM>(hicon_small));
    }
}

void show_error_dialog(const std::wstring& message) {
    MessageBoxW(
        nullptr,
        message.c_str(),
        L"Vellum - Startup Error",
        MB_OK | MB_ICONERROR);
}

}  // namespace mangaflow

void register_cuda_dll_paths(const fs::path& exe_dir) {
    std::vector<fs::path> roots;
    roots.push_back(exe_dir / "cuda");
    if (auto cuda_env = mangaflow::util::get_env_wide(L"CUDA_PATH"); cuda_env.has_value() && !cuda_env->empty()) {
        roots.emplace_back(*cuda_env);
    }
    roots.emplace_back(L"C:\\Program Files\\NVIDIA GPU Computing Toolkit\\CUDA");
    if (auto local_app = mangaflow::util::get_env_wide(L"LOCALAPPDATA"); local_app.has_value() && !local_app->empty()) {
        roots.emplace_back(fs::path(*local_app) / L"LM-Studio");
    }
    if (auto user_prof = mangaflow::util::get_env_wide(L"USERPROFILE"); user_prof.has_value() && !user_prof->empty()) {
        roots.emplace_back(fs::path(*user_prof) / L".lmstudio");
    }

    std::wstring extra_paths;
    std::error_code ec;
    for (const auto& root : roots) {
        if (!fs::is_directory(root, ec) || ec) continue;
        for (const auto& entry : fs::recursive_directory_iterator(
                 root, fs::directory_options::skip_permission_denied, ec)) {
            if (ec) break;
            if (!entry.is_directory(ec) || ec) continue;
            const std::wstring name = entry.path().filename().wstring();
            if (name == L"bin" || name == L"x86_64" || name == L"cuda12") {
                extra_paths += entry.path().wstring();
                extra_paths += L";";
            }
        }
    }

    if (!extra_paths.empty()) {
        const DWORD len = GetEnvironmentVariableW(L"PATH", nullptr, 0);
        std::wstring cur_path(len > 0 ? len : 0, L'\0');
        if (len > 0) {
            GetEnvironmentVariableW(L"PATH", cur_path.data(), len);
            if (!cur_path.empty() && cur_path.back() == L'\0') cur_path.pop_back();
        }
        const std::wstring combined = extra_paths + cur_path;
        SetEnvironmentVariableW(L"PATH", combined.c_str());
    }
}

// -----------------------------------------------------------------------------
// Win32 GUI Entry Point (Zero Black Console Window)
// -----------------------------------------------------------------------------

int WINAPI WinMain(
    HINSTANCE /*hInst*/,
    HINSTANCE /*hPrevInst*/,
    LPSTR lpCmdLine,
    int /*nCmdShow*/) {
    using namespace mangaflow;

    // Persistent 2 GB NVIDIA JIT disk cache (must be set before Ort::Env / CUDA DLLs load)
    _putenv_s("CUDA_CACHE_DISABLE", "0");
    _putenv_s("CUDA_CACHE_MAXSIZE", "2147483648");
    {
        const fs::path cuda_jit_dir = get_image_cache_dir().parent_path() / L"cuda_jit";
        std::error_code ec;
        fs::create_directories(cuda_jit_dir, ec);
        _wputenv_s(L"CUDA_CACHE_PATH", cuda_jit_dir.c_str());
    }

    const std::string cmd_line = lpCmdLine ? std::string(lpCmdLine) : std::string();

    if (cmd_line.find("--self-test-perf") != std::string::npos) {
        if (AttachConsole(ATTACH_PARENT_PROCESS)) {
            FILE* fp_out = nullptr;
            FILE* fp_err = nullptr;
            freopen_s(&fp_out, "CONOUT$", "w", stdout);
            freopen_s(&fp_err, "CONOUT$", "w", stderr);
        }
        const fs::path exe_dir_st = get_executable_dir();
        register_cuda_dll_paths(exe_dir_st);
        pipeline::ModelManager mm(std::nullopt, pipeline::ModelManager::find_workspace_models_dir(exe_dir_st));

        // 1. AsyncPngWriter test (3 atomic PNGs + stbi_info)
        bool async_ok = true;
        {
            AppContext test_ctx;
            test_ctx.start_async_png_writer();
            const fs::path tmp_dir = get_image_cache_dir() / L"selftest_perf_tmp";
            std::error_code ec;
            fs::create_directories(tmp_dir, ec);
            constexpr int tw = 64, th = 64;
            std::vector<std::string> ids = {"perf_t1", "perf_t2", "perf_t3"};
            for (size_t i = 0; i < ids.size(); ++i) {
                std::vector<uint8_t> rgb(static_cast<size_t>(tw) * static_cast<size_t>(th) * 3ULL,
                                         static_cast<uint8_t>(40 + i * 60));
                test_ctx.enqueue_async_png(
                    ids[i], tmp_dir / util::utf8_to_wide(ids[i] + ".png"), std::move(rgb), tw, th);
            }
            for (const auto& id : ids) {
                test_ctx.wait_for_pending_image(id);
                const fs::path p = tmp_dir / util::utf8_to_wide(id + ".png");
                int w = 0, h = 0, c = 0;
                const auto bytes = util::read_file_bytes(p);
                if (!bytes.has_value() || bytes->empty() ||
                    !stbi_info_from_memory(bytes->data(), static_cast<int>(bytes->size()), &w, &h, &c) ||
                    w != tw || h != th) {
                    async_ok = false;
                }
            }
            test_ctx.stop_async_png_writer();
            fs::remove_all(tmp_dir, ec);
        }

        // 2. Tier-3 tile batch equivalence
        bool batch_ok = true;
        pipeline::LamaInpainter inp(mm);
        if (auto lama = mm.resolve_lama_model("auto", true); lama.has_value()) {
            constexpr size_t kPlane = static_cast<size_t>(pipeline::LamaInpainter::kTileSize) *
                                      static_cast<size_t>(pipeline::LamaInpainter::kTileSize);
            std::vector<uint8_t> tile_rgb(3ULL * kPlane, 240);
            std::vector<uint8_t> tile_mask(kPlane, 0);
            for (int y = 200; y < 300; ++y) {
                for (int x = 200; x < 300; ++x) {
                    tile_mask[static_cast<size_t>(y) * 512ULL + static_cast<size_t>(x)] = 255;
                }
            }
            const auto b1 = inp.run_tiles_512_batch({tile_rgb.data()}, {tile_mask.data()}, *lama, /*force_cpu=*/false);
            const auto b2 = inp.run_tiles_512_batch(
                {tile_rgb.data(), tile_rgb.data()}, {tile_mask.data(), tile_mask.data()}, *lama, /*force_cpu=*/false);
            if (b1.size() != 1 || b2.size() != 2 || b1[0].size() != b2[0].size()) {
                batch_ok = false;
            } else {
                int max_diff = 0;
                for (size_t i = 0; i < b1[0].size(); ++i) {
                    const int d = std::abs(static_cast<int>(b1[0][i]) - static_cast<int>(b2[0][i]));
                    if (d > max_diff) max_diff = d;
                }
                if (max_diff > 4) batch_ok = false;
            }
        }

        // 3. Warm Detect -> OCR -> Inpaint on samples/sample_ja.jpg
        bool pipeline_ok = false;
        double dark_pct = 100.0;
        size_t ja_blocks = 0;
        fs::path sample_path;
        for (const fs::path& cand : {
                 fs::current_path() / L"samples" / L"sample_ja.jpg",
                 exe_dir_st / L"samples" / L"sample_ja.jpg",
                 exe_dir_st.parent_path() / L"samples" / L"sample_ja.jpg",
                 exe_dir_st.parent_path().parent_path() / L"samples" / L"sample_ja.jpg"}) {
            std::error_code ec;
            if (fs::is_regular_file(cand, ec) && !ec) {
                sample_path = cand;
                break;
            }
        }

        if (!sample_path.empty()) {
            const auto img_bytes = util::read_file_bytes(sample_path);
            int w = 0, h = 0, c = 0;
            std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> rgb(
                img_bytes.has_value()
                    ? stbi_load_from_memory(img_bytes->data(), static_cast<int>(img_bytes->size()), &w, &h, &c, 3)
                    : nullptr,
                &stbi_image_free);
            if (rgb && w > 0 && h > 0) {
                pipeline::TextDetector det(mm);
                pipeline::DetectionOptions dopts;
                dopts.source_language = "ja";
                dopts.auto_unload = false;
                const auto det_res = det.detect_rgb(rgb.get(), w, h, dopts);

                std::vector<pipeline::OcrBubbleInput> ocr_in;
                std::vector<vellum::detector::BubbleDetection> v2_dets;
                std::vector<std::array<int, 4>> bboxes;
                for (size_t i = 0; i < det_res.bubbles.size(); ++i) {
                    const auto& b = det_res.bubbles[i];
                    pipeline::OcrBubbleInput oi;
                    oi.id = "b" + std::to_string(i);
                    oi.order = static_cast<int>(i + 1);
                    oi.bbox = b.bbox;
                    oi.text_direction = b.text_direction;
                    ocr_in.push_back(std::move(oi));

                    vellum::detector::BubbleDetection bd;
                    bd.id = static_cast<int>(i);
                    bd.class_id = vellum::detector::ClassId::SpeechBubble;
                    bd.bbox = {static_cast<float>(b.bbox[0]), static_cast<float>(b.bbox[1]),
                               static_cast<float>(b.bbox[2]), static_cast<float>(b.bbox[3])};
                    bd.safe_bbox = {static_cast<float>(b.safe_bbox[0]), static_cast<float>(b.safe_bbox[1]),
                                    static_cast<float>(b.safe_bbox[2]), static_cast<float>(b.safe_bbox[3])};
                    v2_dets.push_back(std::move(bd));
                    bboxes.push_back(b.bbox);
                }

                pipeline::OcrEngine ocr(mm);
                pipeline::OcrOptions oopts;
                oopts.source_lang = "ja";
                oopts.ocr_model = "auto";
                oopts.auto_unload = false;
                const auto ocr_res = ocr.recognize_rgb(rgb.get(), w, h, ocr_in, oopts);
                for (const auto& blk : ocr_res.blocks) {
                    const std::string t = util::trim_ascii(blk.source_text);
                    // Check for non-ASCII UTF-8 bytes (Japanese kana/kanji)
                    bool has_jp = false;
                    for (unsigned char ch : t) {
                        if (ch >= 0x80) { has_jp = true; break; }
                    }
                    if (has_jp) ++ja_blocks;
                }

                const auto stroke_mask = vellum::detector::buildTextStrokeInpaintMask(rgb.get(), w, h, v2_dets);
                pipeline::InpaintOptions iopts;
                iopts.enable_3tier_inpaint = true;
                iopts.refine_mask = false;
                iopts.auto_unload = false;
                iopts.bboxes = bboxes;
                const auto inp_res = inp.inpaint_rgb(rgb.get(), w, h, stroke_mask, iopts);

                int dark_rem = 0, masked_tot = 0;
                for (size_t i = 0; i < stroke_mask.size(); ++i) {
                    if (stroke_mask[i] > 0) {
                        const int lum = (299 * inp_res.rgb[i * 3 + 0] +
                                         587 * inp_res.rgb[i * 3 + 1] +
                                         114 * inp_res.rgb[i * 3 + 2]) / 1000;
                        if (lum < 100) ++dark_rem;
                        ++masked_tot;
                    }
                }
                dark_pct = 100.0 * static_cast<double>(dark_rem) / static_cast<double>(std::max(1, masked_tot));
                pipeline_ok = (ja_blocks > 0) && (dark_pct < 5.0);
            }
        }

        const bool all_ok = async_ok && batch_ok && pipeline_ok;
        std::printf("[SELF-TEST-PERF] %s | async_png=%s batch_equiv=%s ja_blocks=%zu dark_rem=%.2f%%\n",
                    all_ok ? "PASS" : "FAIL",
                    async_ok ? "OK" : "FAIL",
                    batch_ok ? "OK" : "FAIL",
                    ja_blocks,
                    dark_pct);
        std::fflush(stdout);
        return all_ok ? 0 : 1;
    }

    if (cmd_line.find("--self-test-inpaint") != std::string::npos) {
        if (GetFileType(GetStdHandle(STD_OUTPUT_HANDLE)) == FILE_TYPE_UNKNOWN &&
            AttachConsole(ATTACH_PARENT_PROCESS)) {
            FILE* fp_out = nullptr;
            FILE* fp_err = nullptr;
            freopen_s(&fp_out, "CONOUT$", "w", stdout);
            freopen_s(&fp_err, "CONOUT$", "w", stderr);
        }
        const fs::path exe_dir_st = get_executable_dir();
        pipeline::ModelManager mm(std::nullopt, pipeline::ModelManager::find_workspace_models_dir(exe_dir_st));
        pipeline::LamaInpainter inp(mm);
        pipeline::InpaintOptions iopts;
        iopts.enable_3tier_inpaint = true;
        iopts.refine_mask = false;
        iopts.force_cpu = true;

        constexpr int W = 200;
        constexpr int H = 240;

        // Test 1: 200x240 white speech bubble with black border and black vertical text columns
        std::vector<uint8_t> img1(static_cast<size_t>(W) * static_cast<size_t>(H) * 3ULL, 255);
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const bool border = (x < 6 || x >= W - 6 || y < 6 || y >= H - 6);
                const bool text_col = ((x >= 55 && x < 65) || (x >= 95 && x < 105) || (x >= 135 && x < 145)) &&
                                      (y >= 40 && y < 200) && ((y / 14) % 2 == 0);
                if (border || text_col) {
                    const size_t off = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3ULL;
                    img1[off + 0] = 10; img1[off + 1] = 10; img1[off + 2] = 10;
                }
            }
        }
        vellum::detector::BubbleDetection d1;
        d1.id = 0;
        d1.class_id = vellum::detector::ClassId::SpeechBubble;
        d1.bbox = {0.0f, 0.0f, static_cast<float>(W), static_cast<float>(H)};
        d1.safe_bbox = {16.0f, 16.0f, static_cast<float>(W - 16), static_cast<float>(H - 16)};
        const auto m1 = vellum::detector::buildTextStrokeInpaintMask(img1.data(), W, H, {d1});
        iopts.bboxes = std::vector<std::array<int, 4>>{{0, 0, W, H}};
        const auto r1 = inp.inpaint_rgb(img1.data(), W, H, m1, iopts);
        int dark_rem = 0, tot1 = 0;
        for (int y = 16; y < H - 16; ++y) {
            for (int x = 16; x < W - 16; ++x) {
                const size_t off = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3ULL;
                const int lum = (299 * r1.rgb[off] + 587 * r1.rgb[off + 1] + 114 * r1.rgb[off + 2]) / 1000;
                if (lum < 120) ++dark_rem;
                ++tot1;
            }
        }
        const double dark_pct = 100.0 * static_cast<double>(dark_rem) / static_cast<double>(std::max(1, tot1));

        // Test 2: 200x240 dark brown box RGB(35,25,20) with white text RGB(250,250,250) + 3px black outline RGB(5,5,5)
        std::vector<uint8_t> img2(static_cast<size_t>(W) * static_cast<size_t>(H) * 3ULL);
        for (size_t i = 0; i < static_cast<size_t>(W) * static_cast<size_t>(H); ++i) {
            img2[i * 3 + 0] = 35; img2[i * 3 + 1] = 25; img2[i * 3 + 2] = 20;
        }
        auto is_white_glyph = [](int x, int y) {
            return ((x >= 65 && x < 75) || (x >= 120 && x < 130)) &&
                   (y >= 45 && y < 195) && ((y / 18) % 2 == 0);
        };
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const size_t off = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3ULL;
                if (is_white_glyph(x, y)) {
                    img2[off + 0] = 250; img2[off + 1] = 250; img2[off + 2] = 250;
                } else {
                    bool near_glyph = false;
                    for (int dy = -3; dy <= 3 && !near_glyph; ++dy) {
                        for (int dx = -3; dx <= 3; ++dx) {
                            if (is_white_glyph(x + dx, y + dy)) { near_glyph = true; break; }
                        }
                    }
                    if (near_glyph) {
                        img2[off + 0] = 5; img2[off + 1] = 5; img2[off + 2] = 5;
                    }
                }
            }
        }
        vellum::detector::BubbleDetection d2;
        d2.id = 0;
        d2.class_id = vellum::detector::ClassId::NarrationBox;
        d2.bbox = {0.0f, 0.0f, static_cast<float>(W), static_cast<float>(H)};
        d2.safe_bbox = {16.0f, 16.0f, static_cast<float>(W - 16), static_cast<float>(H - 16)};
        const auto m2 = vellum::detector::buildTextStrokeInpaintMask(img2.data(), W, H, {d2});
        const auto r2 = inp.inpaint_rgb(img2.data(), W, H, m2, iopts);
        int white_rem = 0, halo_rem = 0, tot2 = 0;
        for (int y = 16; y < H - 16; ++y) {
            for (int x = 16; x < W - 16; ++x) {
                const size_t off = (static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)) * 3ULL;
                const int lum = (299 * r2.rgb[off] + 587 * r2.rgb[off + 1] + 114 * r2.rgb[off + 2]) / 1000;
                if (lum > 180) ++white_rem;
                if (lum < 12) ++halo_rem;
                ++tot2;
            }
        }
        const double white_pct = 100.0 * static_cast<double>(white_rem) / static_cast<double>(std::max(1, tot2));
        const double halo_pct = 100.0 * static_cast<double>(halo_rem) / static_cast<double>(std::max(1, tot2));
        const bool ok = (dark_pct < 0.5) && (white_rem == 0) && (halo_pct < 1.0);
        std::printf("[SELF-TEST-INPAINT] %s | WhiteBubble dark_rem=%.3f%% | DarkBox white_rem=%.3f%% halo_rem=%.3f%%\n",
                    ok ? "PASS" : "FAIL", dark_pct, white_pct, halo_pct);
        std::fflush(stdout);
        return ok ? 0 : 1;
    }
    if (cmd_line.find("--self-test-geometry") != std::string::npos) {
        if (GetFileType(GetStdHandle(STD_OUTPUT_HANDLE)) == FILE_TYPE_UNKNOWN &&
            AttachConsole(ATTACH_PARENT_PROCESS)) {
            FILE* fp_out = nullptr;
            FILE* fp_err = nullptr;
            freopen_s(&fp_out, "CONOUT$", "w", stdout);
            freopen_s(&fp_err, "CONOUT$", "w", stderr);
        }
        auto drawEllipse = [](std::vector<uint8_t>& mask, int w, int h, float cx, float cy, float rx, float ry) {
            for (int y = 0; y < h; ++y) {
                const float dy = (static_cast<float>(y) + 0.5f - cy) / ry;
                for (int x = 0; x < w; ++x) {
                    const float dx = (static_cast<float>(x) + 0.5f - cx) / rx;
                    if (dx * dx + dy * dy <= 1.0f) {
                        mask[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] = 255;
                    }
                }
            }
        };
        auto drawVertText = [](std::vector<uint8_t>& rgb, int w, int h, int x0, int y0, int cols, int chars_per_col) {
            for (int c = 0; c < cols; ++c) {
                const int cx = x0 + c * 14;
                for (int r = 0; r < chars_per_col; ++r) {
                    const int cy = y0 + r * 14;
                    for (int dy = 0; dy < 9; ++dy) {
                        for (int dx = 0; dx < 8; ++dx) {
                            const int px = cx + dx;
                            const int py = cy + dy;
                            if (px >= 0 && px < w && py >= 0 && py < h) {
                                const size_t off = (static_cast<size_t>(py) * static_cast<size_t>(w) +
                                                    static_cast<size_t>(px)) * 3ULL;
                                rgb[off] = rgb[off + 1] = rgb[off + 2] = 20;
                            }
                        }
                    }
                }
            }
        };
        auto makeDetFromMask = [](int id, const std::vector<uint8_t>& m, int w, int h) {
            vellum::detector::BubbleDetection d;
            d.id = id;
            d.class_id = vellum::detector::ClassId::SpeechBubble;
            d.class_name = "speech_bubble";
            d.confidence = 0.92f;
            d.bbox = vellum::detector::BBox{0.0f, 0.0f, static_cast<float>(w), static_cast<float>(h)};
            d.bbox_norm = vellum::detector::BBox{0.0f, 0.0f, 1.0f, 1.0f};
            d.mask.offset_x = 0;
            d.mask.offset_y = 0;
            d.mask.width = w;
            d.mask.height = h;
            d.mask.data = m;
            double area = 0.0;
            for (uint8_t v : m) if (v != 0) area += 1.0;
            d.mask.area_px = area;
            return d;
        };

        // Test 1: Diagonal Figure-8 Double Bubble (240x280, upper-right + lower-left lobes)
        bool t1_ok = false;
        size_t t1_cnt = 0;
        {
            const int W = 240, H = 280;
            std::vector<uint8_t> rgb(static_cast<size_t>(W) * static_cast<size_t>(H) * 3ULL, 250);
            std::vector<uint8_t> mask(static_cast<size_t>(W) * static_cast<size_t>(H), 0);
            drawEllipse(mask, W, H, 165.0f, 82.0f, 62.0f, 70.0f);   // upper-right lobe
            drawEllipse(mask, W, H, 75.0f, 198.0f, 62.0f, 70.0f);   // lower-left lobe
            // Narrow diagonal bridge connecting the two lobes
            for (int t = 0; t <= 40; ++t) {
                const float f = static_cast<float>(t) / 40.0f;
                drawEllipse(mask, W, H, 75.0f + f * 90.0f, 198.0f - f * 116.0f, 16.0f, 16.0f);
            }
            drawVertText(rgb, W, H, 152, 46, 2, 5);  // upper-right text cluster
            drawVertText(rgb, W, H, 62, 162, 2, 5);  // lower-left text cluster

            std::vector<vellum::detector::BubbleDetection> dets{makeDetFromMask(1, mask, W, H)};
            vellum::detector::splitAndPruneConcaveBubbles(dets, rgb.data(), W, H);
            t1_cnt = dets.size();
            if (dets.size() == 2) {
                const auto& a = dets[0].safe_bbox;
                const auto& b = dets[1].safe_bbox;
                const bool a_ur = (a.cx() > 115.0f && a.cy() < 145.0f);
                const bool b_ll = (b.cx() < 125.0f && b.cy() > 135.0f);
                const bool a_ll = (a.cx() < 125.0f && a.cy() > 135.0f);
                const bool b_ur = (b.cx() > 115.0f && b.cy() < 145.0f);
                t1_ok = a.is_valid() && b.is_valid() && ((a_ur && b_ll) || (a_ll && b_ur));
            }
        }

        // Test 2: Open Bubble + Empty Left Bleeding Lobe (240x220)
        bool t2_ok = false;
        double t2_shrink_pct = 0.0;
        float t2_x1 = 0.0f;
        {
            const int W = 240, H = 220;
            std::vector<uint8_t> rgb(static_cast<size_t>(W) * static_cast<size_t>(H) * 3ULL, 250);
            std::vector<uint8_t> mask(static_cast<size_t>(W) * static_cast<size_t>(H), 0);
            drawEllipse(mask, W, H, 168.0f, 110.0f, 62.0f, 92.0f);  // populated right oval
            drawEllipse(mask, W, H, 46.0f, 110.0f, 40.0f, 48.0f);   // empty left bleeding lobe
            drawEllipse(mask, W, H, 96.0f, 110.0f, 22.0f, 18.0f);   // narrow neck
            drawVertText(rgb, W, H, 152, 62, 2, 6);                 // text ONLY in right oval

            auto d0 = makeDetFromMask(1, mask, W, H);
            const double orig_area = d0.mask.area_px;
            std::vector<vellum::detector::BubbleDetection> dets{std::move(d0)};
            vellum::detector::splitAndPruneConcaveBubbles(dets, rgb.data(), W, H);
            if (dets.size() == 1) {
                t2_shrink_pct = 100.0 * (orig_area - dets[0].mask.area_px) / std::max(1.0, orig_area);
                t2_x1 = dets[0].bbox.x1;
                t2_ok = (t2_shrink_pct >= 20.0) && (t2_x1 >= 85.0f);
            }
        }

        // Test 3: Normal Convex Oval Bubble (140x220) -> 1 untouched block, zero area loss
        bool t3_ok = false;
        double t3_area_diff = 0.0;
        {
            const int W = 140, H = 220;
            std::vector<uint8_t> rgb(static_cast<size_t>(W) * static_cast<size_t>(H) * 3ULL, 250);
            std::vector<uint8_t> mask(static_cast<size_t>(W) * static_cast<size_t>(H), 0);
            drawEllipse(mask, W, H, 70.0f, 110.0f, 58.0f, 96.0f);
            drawVertText(rgb, W, H, 56, 62, 2, 6);

            auto d0 = makeDetFromMask(1, mask, W, H);
            const double orig_area = d0.mask.area_px;
            std::vector<vellum::detector::BubbleDetection> dets{std::move(d0)};
            vellum::detector::splitAndPruneConcaveBubbles(dets, rgb.data(), W, H);
            if (dets.size() == 1) {
                t3_area_diff = std::abs(dets[0].mask.area_px - orig_area);
                t3_ok = (t3_area_diff < 1.0);
            }
        }

        const bool ok = t1_ok && t2_ok && t3_ok;
        std::printf("[SELF-TEST-GEOMETRY] %s | T1_Figure8=%s(n=%zu) | T2_EmptyLobe=%s(shrink=%.1f%%,x1=%.1f) | T3_NormalOval=%s(dArea=%.1f)\n",
                    ok ? "PASS" : "FAIL",
                    t1_ok ? "PASS" : "FAIL", t1_cnt,
                    t2_ok ? "PASS" : "FAIL", t2_shrink_pct, t2_x1,
                    t3_ok ? "PASS" : "FAIL", t3_area_diff);
        std::fflush(stdout);
        return ok ? 0 : 1;
    }
    if (cmd_line.find("--self-test-perf") != std::string::npos) {
        if (GetFileType(GetStdHandle(STD_OUTPUT_HANDLE)) == FILE_TYPE_UNKNOWN &&
            AttachConsole(ATTACH_PARENT_PROCESS)) {
            FILE* fp_out = nullptr;
            FILE* fp_err = nullptr;
            freopen_s(&fp_out, "CONOUT$", "w", stdout);
            freopen_s(&fp_err, "CONOUT$", "w", stderr);
        }
        const fs::path exe_dir_st = get_executable_dir();
        register_cuda_dll_paths(exe_dir_st);

        // 1. AsyncPngWriter: 3 synthetic images + atomic rename + wait_for_pending_image + clean join
        bool async_ok = true;
        {
            AppContext tmp_ctx;
            const fs::path tmp_dir = fs::temp_directory_path() / "vellum_selftest_async_png";
            std::error_code ec;
            fs::create_directories(tmp_dir, ec);
            std::vector<std::string> ids;
            for (int k = 0; k < 3; ++k) {
                std::vector<uint8_t> rgb(64 * 64 * 3, static_cast<uint8_t>(60 + k * 60));
                auto [id, url] = tmp_ctx.enqueue_async_png_to_cache(std::move(rgb), 64, 64, tmp_dir);
                ids.push_back(id);
            }
            for (const auto& id : ids) {
                tmp_ctx.wait_for_pending_image(id);
                const fs::path p = tmp_dir / (id + ".png");
                const auto bytes = util::read_file_bytes(p);
                if (!bytes.has_value() || bytes->size() < 16) {
                    async_ok = false;
                } else {
                    int w = 0, h = 0;
                    const auto dec = pipeline::LamaInpainter::decode_rgb_from_bytes(bytes->data(), bytes->size(), w, h);
                    if (w != 64 || h != 64 || dec.empty()) async_ok = false;
                }
            }
            tmp_ctx.stop_async_png_writer();
            fs::remove_all(tmp_dir, ec);
        }

        // 2. Batched Tier-3 tile helper pixel equivalence (MAE < 1.5)
        pipeline::ModelManager mm(std::nullopt, pipeline::ModelManager::find_workspace_models_dir(exe_dir_st));
        pipeline::LamaInpainter inp(mm);
        bool batch_tile_ok = true;
        double tile_mae = 0.0;
        if (const auto resolved_lama = mm.resolve_lama_model("lama-manga"); resolved_lama.has_value()) {
            constexpr int S = 512;
            std::vector<uint8_t> t1_rgb(S * S * 3, 240), t2_rgb(S * S * 3, 220);
            std::vector<uint8_t> t1_m(S * S, 0), t2_m(S * S, 0);
            for (int y = 200; y < 260; ++y) {
                for (int x = 200; x < 260; ++x) {
                    t1_m[static_cast<size_t>(y) * S + static_cast<size_t>(x)] = 255;
                    t2_m[static_cast<size_t>(y) * S + static_cast<size_t>(x)] = 255;
                }
            }
            const auto batched = inp.run_tiles_512_batched(
                {t1_rgb.data(), t2_rgb.data()}, {t1_m.data(), t2_m.data()}, *resolved_lama, /*force_cpu=*/false);
            const auto single = inp.run_tiles_512_batched(
                {t1_rgb.data()}, {t1_m.data()}, *resolved_lama, /*force_cpu=*/false);
            if (batched.size() == 2 && single.size() == 1 && batched[0].size() == single[0].size()) {
                double diff_sum = 0.0;
                for (size_t i = 0; i < single[0].size(); ++i) {
                    diff_sum += std::abs(static_cast<int>(batched[0][i]) - static_cast<int>(single[0][i]));
                }
                tile_mae = diff_sum / static_cast<double>(single[0].size());
                batch_tile_ok = (tile_mae < 1.5);
            } else {
                batch_tile_ok = false;
            }
        }

        // 3. Warm Detect + OCR (with IoBinding on CUDA) + Inpaint on samples/sample_ja.jpg
        bool sample_ok = true;
        double detect_ms = 0.0, ocr_ms = 0.0, inpaint_ms = 0.0;
        size_t ja_blocks_ok = 0;
        fs::path sample_path = fs::path("samples") / "sample_ja.jpg";
        if (!fs::exists(sample_path)) sample_path = exe_dir_st.parent_path() / "samples" / "sample_ja.jpg";
        if (fs::exists(sample_path)) {
            const auto bytes = util::read_file_bytes(sample_path);
            if (bytes.has_value() && !bytes->empty()) {
                int sw = 0, sh = 0;
                const auto srgb = pipeline::LamaInpainter::decode_rgb_from_bytes(bytes->data(), bytes->size(), sw, sh);
                pipeline::TextDetector det(mm);
                pipeline::OcrEngine ocr(mm);
                pipeline::DetectionOptions dopts;
                dopts.auto_unload = false;
                pipeline::OcrOptions oopts;
                oopts.source_lang = "ja";
                oopts.auto_unload = false;
                pipeline::InpaintOptions iopts;
                iopts.auto_unload = false;

                // Warmup + timed Detect
                auto dres = det.detect_rgb(srgb.data(), sw, sh, dopts);
                const auto t0 = std::chrono::steady_clock::now();
                dres = det.detect_rgb(srgb.data(), sw, sh, dopts);
                const auto t1 = std::chrono::steady_clock::now();
                detect_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

                std::vector<pipeline::OcrBubbleInput> obubs;
                std::vector<std::array<int, 4>> iboxes;
                for (size_t i = 0; i < dres.bubbles.size(); ++i) {
                    pipeline::OcrBubbleInput bi;
                    bi.id = "b" + std::to_string(i);
                    bi.order = static_cast<int>(i);
                    bi.bbox = dres.bubbles[i].bbox;
                    obubs.push_back(std::move(bi));
                    iboxes.push_back(dres.bubbles[i].bbox);
                }

                // Warmup + timed OCR
                auto ores = ocr.recognize_rgb(srgb.data(), sw, sh, obubs, oopts);
                const auto t2 = std::chrono::steady_clock::now();
                ores = ocr.recognize_rgb(srgb.data(), sw, sh, obubs, oopts);
                const auto t3 = std::chrono::steady_clock::now();
                ocr_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
                for (const auto& b : ores.blocks) {
                    if (!b.source_text.empty()) ++ja_blocks_ok;
                }

                // Timed Inpaint
                iopts.bboxes = iboxes;
                const auto imask = pipeline::LamaInpainter::synthesize_mask_from_bboxes(iboxes, sw, sh);
                const auto t4 = std::chrono::steady_clock::now();
                auto ires = inp.inpaint_rgb(srgb.data(), sw, sh, imask, iopts);
                const auto t5 = std::chrono::steady_clock::now();
                inpaint_ms = std::chrono::duration<double, std::milli>(t5 - t4).count();

                sample_ok = (!dres.bubbles.empty() && ja_blocks_ok > 0 && !ires.rgb.empty());
                det.unload();
                ocr.unload();
                inp.unload();
            }
        }

        const bool ok = async_ok && batch_tile_ok && sample_ok;
        std::printf("[SELF-TEST-PERF] %s | AsyncPng=%s | TileBatch=%s(MAE=%.3f) | SampleJA=%s(ocr_blocks=%zu) | detect_ms=%.1f ocr_ms=%.1f inpaint_ms=%.1f\n",
                    ok ? "PASS" : "FAIL",
                    async_ok ? "PASS" : "FAIL",
                    batch_tile_ok ? "PASS" : "FAIL", tile_mae,
                    sample_ok ? "PASS" : "FAIL", ja_blocks_ok,
                    detect_ms, ocr_ms, inpaint_ms);
        std::fflush(stdout);
        return ok ? 0 : 1;
    }
    if (cmd_line.find("--self-test-upscale") != std::string::npos) {
        if (GetFileType(GetStdHandle(STD_OUTPUT_HANDLE)) == FILE_TYPE_UNKNOWN &&
            AttachConsole(ATTACH_PARENT_PROCESS)) {
            FILE* fp_out = nullptr;
            FILE* fp_err = nullptr;
            freopen_s(&fp_out, "CONOUT$", "w", stdout);
            freopen_s(&fp_err, "CONOUT$", "w", stderr);
        }
        const fs::path exe_dir_st = get_executable_dir();
        register_cuda_dll_paths(exe_dir_st);

        // 1. classify_page_color
        bool t1_ok = false;
        {
            constexpr int W = 200, H = 200;
            // Clean B&W halftone
            std::vector<uint8_t> bw_img(W * H * 3, 245);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    if (((x + y) % 4) == 0) {
                        const size_t o = (static_cast<size_t>(y) * W + static_cast<size_t>(x)) * 3ULL;
                        bw_img[o] = bw_img[o + 1] = bw_img[o + 2] = 30;
                    }
                }
            }
            const auto c_bw = pipeline::ImageUpscaler::classify_page_color(bw_img.data(), W, H);

            // Yellowed sepia 1990s B&W scan RGB(238,224,195) + dark ink
            std::vector<uint8_t> sepia_img(W * H * 3);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const size_t o = (static_cast<size_t>(y) * W + static_cast<size_t>(x)) * 3ULL;
                    if (((x % 12) < 2) && ((y % 12) < 6)) {
                        sepia_img[o] = 28; sepia_img[o + 1] = 24; sepia_img[o + 2] = 20;
                    } else {
                        sepia_img[o] = 238; sepia_img[o + 1] = 224; sepia_img[o + 2] = 195;
                    }
                }
            }
            const auto c_sepia = pipeline::ImageUpscaler::classify_page_color(sepia_img.data(), W, H);

            // B&W page with 5% red duotone accent
            std::vector<uint8_t> red_img = bw_img;
            for (int y = 40; y < 80; ++y) {
                for (int x = 40; x < 140; ++x) {
                    const size_t o = (static_cast<size_t>(y) * W + static_cast<size_t>(x)) * 3ULL;
                    red_img[o] = 220; red_img[o + 1] = 30; red_img[o + 2] = 30;
                }
            }
            const auto c_red = pipeline::ImageUpscaler::classify_page_color(red_img.data(), W, H);
            t1_ok = c_bw.is_bw && c_sepia.is_bw && (!c_red.is_bw);
        }

        // 2. compute_upscale_target
        bool t2_ok = false;
        {
            const auto g_port = pipeline::ImageUpscaler::compute_upscale_target(700, 1050, "commercial", true);
            const auto g_spread = pipeline::ImageUpscaler::compute_upscale_target(1600, 1100, "commercial", true);
            const auto g_web = pipeline::ImageUpscaler::compute_upscale_target(800, 10000, "commercial", true);
            const auto g_skip = pipeline::ImageUpscaler::compute_upscale_target(2000, 3000, "commercial", true);
            t2_ok = (!g_port.skipped && g_port.target_width == 1800 && g_port.target_height == 2700) &&
                    (!g_spread.skipped && g_spread.is_spread && g_spread.target_height == 2700) &&
                    (!g_web.skipped && g_web.is_webtoon && g_web.target_width <= 1600 &&
                     static_cast<uint64_t>(g_web.target_width) * static_cast<uint64_t>(g_web.target_height) <= 36000000ULL) &&
                    (g_skip.skipped);
        }

        // 3. Classic fallback + linear-light downscale + Zero-Chroma guard
        pipeline::ModelManager mm(std::nullopt, pipeline::ModelManager::find_workspace_models_dir(exe_dir_st));
        pipeline::ImageUpscaler upscaler(mm);
        bool t3_ok = false;
        int max_chroma = 999;
        int max_seam_diff = 999;
        {
            constexpr int W = 640, H = 960;
            std::vector<uint8_t> synth(W * H * 3);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const uint8_t v = static_cast<uint8_t>(40 + (x * 160) / W + (y * 40) / H);
                    const size_t o = (static_cast<size_t>(y) * W + static_cast<size_t>(x)) * 3ULL;
                    synth[o] = v; synth[o + 1] = static_cast<uint8_t>(std::min(255, v + 3)); synth[o + 2] = static_cast<uint8_t>(std::max(0, v - 3));
                }
            }
            pipeline::UpscaleOptions copts;
            copts.preset = "compact";
            copts.model_routing = "classic";
            copts.zero_chroma = true;
            const auto cres = upscaler.upscale_rgb(synth.data(), W, H, copts);
            max_chroma = 0;
            for (size_t i = 0; i < static_cast<size_t>(cres.width) * static_cast<size_t>(cres.height); ++i) {
                const int r = cres.rgb[i * 3 + 0];
                const int g = cres.rgb[i * 3 + 1];
                const int b = cres.rgb[i * 3 + 2];
                max_chroma = std::max(max_chroma, std::max(std::abs(r - g), std::abs(g - b)));
            }
            max_seam_diff = 0;
            const int mid_x = cres.width / 2;
            for (int y = 10; y < cres.height - 10; ++y) {
                const size_t o1 = (static_cast<size_t>(y) * static_cast<size_t>(cres.width) + static_cast<size_t>(mid_x - 1)) * 3ULL;
                const size_t o2 = (static_cast<size_t>(y) * static_cast<size_t>(cres.width) + static_cast<size_t>(mid_x)) * 3ULL;
                max_seam_diff = std::max(max_seam_diff, std::abs(static_cast<int>(cres.rgb[o1]) - static_cast<int>(cres.rgb[o2])));
            }
            t3_ok = (cres.width == 1200 && cres.height == 1800 && max_chroma == 0 && max_seam_diff < 8);
        }

        // 4. True 1-channel 8-bit grayscale JPEG vs 3-channel RGB JPEG
        bool t4_ok = false;
        size_t gray_jpg_sz = 0, rgb_jpg_sz = 0;
        {
            constexpr int W = 256, H = 256;
            std::vector<uint8_t> rgb(W * H * 3);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const uint8_t v = static_cast<uint8_t>((x * 3 + y * 5) & 255);
                    const size_t o = (static_cast<size_t>(y) * W + static_cast<size_t>(x)) * 3ULL;
                    rgb[o] = v;
                    rgb[o + 1] = static_cast<uint8_t>((v + ((x * 7) & 31)) & 255);
                    rgb[o + 2] = static_cast<uint8_t>((v + ((y * 11) & 31)) & 255);
                }
            }
            const auto gray = pipeline::ImageUpscaler::rgb_to_gray8(rgb.data(), W, H);
            auto cb = [](void* ctx, void* data, int sz) {
                auto* v = static_cast<std::vector<uint8_t>*>(ctx);
                const auto* p = static_cast<const uint8_t*>(data);
                v->insert(v->end(), p, p + sz);
            };
            std::vector<uint8_t> g_buf, r_buf;
            stbi_write_jpg_to_func(cb, &g_buf, W, H, 1, gray.data(), 90);
            stbi_write_jpg_to_func(cb, &r_buf, W, H, 3, rgb.data(), 90);
            gray_jpg_sz = g_buf.size();
            rgb_jpg_sz = r_buf.size();
            t4_ok = (gray_jpg_sz > 100 && rgb_jpg_sz > 100 && gray_jpg_sz < rgb_jpg_sz);
        }

        // 5. LIVE ONNX GPU Inference Proof for BOTH models (bw + color)
        bool t5_ok = false;
        double bw_ms = 0.0, color_ms = 0.0;
        std::string bw_prov, color_prov;
        {
            constexpr int CW = 256, CH = 256;
            std::vector<uint8_t> crop(CW * CH * 3, 220);
            fs::path sample_path = fs::path("samples") / "sample_ja.jpg";
            if (!fs::exists(sample_path)) sample_path = exe_dir_st.parent_path() / "samples" / "sample_ja.jpg";
            if (fs::exists(sample_path)) {
                if (auto bytes = util::read_file_bytes(sample_path); bytes.has_value() && !bytes->empty()) {
                    int sw = 0, sh = 0;
                    const auto srgb = pipeline::LamaInpainter::decode_rgb_from_bytes(bytes->data(), bytes->size(), sw, sh);
                    if (sw >= CW && sh >= CH && !srgb.empty()) {
                        for (int y = 0; y < CH; ++y) {
                            std::memcpy(
                                crop.data() + static_cast<size_t>(y) * CW * 3ULL,
                                srgb.data() + static_cast<size_t>(y) * static_cast<size_t>(sw) * 3ULL,
                                static_cast<size_t>(CW) * 3ULL);
                        }
                    }
                }
            }

            pipeline::UpscaleOptions bw_opts;
            bw_opts.preset = "compact";
            bw_opts.model_routing = "force_bw";
            bw_opts.bw_model = "upscale-bw-2x";
            bw_opts.smart_skip = false;
            bw_opts.tile_size = 256;
            const auto bw_res = upscaler.upscale_rgb(crop.data(), CW, CH, bw_opts);
            bw_ms = bw_res.elapsed_ms;
            bw_prov = bw_res.active_provider;

            pipeline::UpscaleOptions col_opts;
            col_opts.preset = "compact";
            col_opts.model_routing = "force_color";
            col_opts.color_model = "upscale-color-2x";
            col_opts.smart_skip = false;
            col_opts.tile_size = 256;
            const auto col_res = upscaler.upscale_rgb(crop.data(), CW, CH, col_opts);
            color_ms = col_res.elapsed_ms;
            color_prov = col_res.active_provider;

            auto has_nonzero = [](const std::vector<uint8_t>& v) {
                for (uint8_t b : v) if (b != 0) return true;
                return false;
            };
            const bool bw_gpu = (bw_prov == "CUDAExecutionProvider" || bw_prov == "DmlExecutionProvider");
            const bool col_gpu = (color_prov == "CUDAExecutionProvider" || color_prov == "DmlExecutionProvider");

            // 6. Full-page 1200x1800 -> Commercial (1800x2700) RAM + Latency proof
            std::vector<uint8_t> cover_1200(1200 * 1800 * 3, 180);
            for (int y = 0; y < 1800; ++y) {
                for (int x = 0; x < 1200; ++x) {
                    const size_t o = (static_cast<size_t>(y) * 1200ULL + static_cast<size_t>(x)) * 3ULL;
                    cover_1200[o + 0] = static_cast<uint8_t>((x * 255) / 1200);
                    cover_1200[o + 1] = static_cast<uint8_t>((y * 255) / 1800);
                    cover_1200[o + 2] = 140;
                }
            }
            pipeline::UpscaleOptions cov_opts;
            cov_opts.preset = "commercial";
            cov_opts.model_routing = "force_color";
            cov_opts.color_model = "upscale-color-2x";
            cov_opts.smart_skip = false;
            cov_opts.tile_size = 256;
            cov_opts.tile_overlap = 16;
            const auto cov_res = upscaler.upscale_rgb(cover_1200.data(), 1200, 1800, cov_opts);
            PROCESS_MEMORY_COUNTERS pmc{};
            double peak_ram_mb = 0.0;
            if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
                peak_ram_mb = static_cast<double>(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0);
            }
            const bool cov_ok = (cov_res.width == 1800 && cov_res.height == 2700 &&
                                 cov_res.tiles_processed > 0 &&
                                 peak_ram_mb < 1500.0 && cov_res.elapsed_ms < 3000.0 &&
                                 (cov_res.active_provider == "CUDAExecutionProvider" || cov_res.active_provider == "DmlExecutionProvider"));
            std::printf("[SELF-TEST-UPSCALE-COVER] 1200x1800->%dx%d | provider=%s | tiles_processed=%d | elapsed_ms=%.1f | peak_ram_mb=%.1f\n",
                        cov_res.width, cov_res.height, cov_res.active_provider.c_str(), cov_res.tiles_processed, cov_res.elapsed_ms, peak_ram_mb);

            t5_ok = (bw_res.routed_slot == "bw" && bw_res.width == 1200 && bw_res.height == 1200 && has_nonzero(bw_res.rgb) && bw_gpu) &&
                    (col_res.routed_slot == "color" && col_res.width == 1200 && col_res.height == 1200 && has_nonzero(col_res.rgb) && col_gpu) &&
                    cov_ok;
            upscaler.unload_all();
        }

        // 6. Wave 1 Restoration & Spreads: Auto-Levels, De-Border, Split-Spread (RTL), Auto-Join (RTL)
        bool t6_levels_ok = false;
        bool t6_crop_ok = false;
        bool t6_split_ok = false;
        bool t6_join_ok = false;
        {
            // [A] Auto-Levels: yellowed RGB(235,220,190) paper -> >= 250 white
            constexpr int W = 200, H = 200;
            std::vector<uint8_t> yel(W * H * 3);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    const size_t o = (static_cast<size_t>(y) * W + static_cast<size_t>(x)) * 3ULL;
                    if (x >= 80 && x < 120 && y >= 80 && y < 120) {
                        yel[o] = 35; yel[o + 1] = 30; yel[o + 2] = 25;
                    } else {
                        yel[o] = 235; yel[o + 1] = 220; yel[o + 2] = 190;
                    }
                }
            }
            pipeline::ImageUpscaler::apply_auto_levels(yel, W, H, true);
            const size_t paper_off = (20ULL * W + 20ULL) * 3ULL;
            const size_t ink_off = (100ULL * W + 100ULL) * 3ULL;
            t6_levels_ok = (yel[paper_off] >= 250 && yel[paper_off + 1] >= 250 && yel[paper_off + 2] >= 250 &&
                            yel[ink_off] <= 10);

            // [C] De-Border: trims dark scanner margins (18px black border on 200x200)
            std::vector<uint8_t> bordered(W * H * 3, 240);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    if (x < 18 || x >= W - 18 || y < 18 || y >= H - 18) {
                        const size_t o = (static_cast<size_t>(y) * W + static_cast<size_t>(x)) * 3ULL;
                        bordered[o] = bordered[o + 1] = bordered[o + 2] = 8;
                    } else if (((x + y) % 7) == 0) {
                        const size_t o = (static_cast<size_t>(y) * W + static_cast<size_t>(x)) * 3ULL;
                        bordered[o] = bordered[o + 1] = bordered[o + 2] = 40;
                    }
                }
            }
            int cw = 0, ch = 0;
            const auto cropped = pipeline::ImageUpscaler::auto_crop_scanner_borders(bordered.data(), W, H, true, cw, ch);
            t6_crop_ok = (!cropped.empty() && cw == (W - 36 + 24) && ch == (H - 36 + 24) &&
                          cropped[0] == 255 && cropped[1] == 255 && cropped[2] == 255);

            // [F1] Split-Spread RTL: 400x200 (left=50, right=200) -> 2 pages [200, 50]
            constexpr int SW = 400, SH = 200;
            std::vector<uint8_t> spread(SW * SH * 3);
            for (int y = 0; y < SH; ++y) {
                for (int x = 0; x < SW; ++x) {
                    const uint8_t v = (x < SW / 2) ? 50 : 200;
                    const size_t o = (static_cast<size_t>(y) * SW + static_cast<size_t>(x)) * 3ULL;
                    spread[o] = spread[o + 1] = spread[o + 2] = v;
                }
            }
            const auto halves = pipeline::ImageUpscaler::split_wide_spread(spread.data(), SW, SH, true, "rtl");
            t6_split_ok = (halves.size() == 2 &&
                           halves[0].width == 200 && halves[0].height == 200 && halves[0].rgb[0] == 200 &&
                           halves[1].width == 200 && halves[1].height == 200 && halves[1].rgb[0] == 50);

            // [F2] Auto-Join RTL: p1(200) + p2(50) -> 200x200 (left=50, right=200)
            pipeline::PageImage p1{std::vector<uint8_t>(100 * 200 * 3, 200), 100, 200, true};
            pipeline::PageImage p2{std::vector<uint8_t>(100 * 200 * 3, 50), 100, 200, true};
            const auto joined = pipeline::ImageUpscaler::join_portrait_pages(p1, p2, "rtl");
            const size_t left_px = (10ULL * 200ULL + 10ULL) * 3ULL;
            const size_t right_px = (10ULL * 200ULL + 150ULL) * 3ULL;
            t6_join_ok = (joined.width == 200 && joined.height == 200 &&
                          joined.rgb[left_px] == 50 && joined.rgb[right_px] == 200);
        }
        const bool t6_ok = t6_levels_ok && t6_crop_ok && t6_split_ok && t6_join_ok;

        // 7. MVB v2 VolumeBudgetController: JPEG (q_floor=72 TL mode) & PNG (adaptive bit-depth)
        bool t7_ok = false;
        {
            constexpr int MW = 1200, MH = 1600;
            std::vector<uint8_t> manga_col(MW * MH * 3);
            for (int y = 0; y < MH; ++y) {
                for (int x = 0; x < MW; ++x) {
                    const size_t o = (static_cast<size_t>(y) * MW + static_cast<size_t>(x)) * 3ULL;
                    const uint8_t gr = static_cast<uint8_t>((x * 255) / MW);
                    const uint8_t gg = static_cast<uint8_t>((y * 255) / MH);
                    const uint8_t gb = static_cast<uint8_t>(((x + y) * 127) / (MW + MH));
                    const uint8_t detail = static_cast<uint8_t>(((x * 7 ^ y * 13) & 31));
                    manga_col[o + 0] = static_cast<uint8_t>(std::min(255, gr + detail));
                    manga_col[o + 1] = static_cast<uint8_t>(std::min(255, gg + (detail >> 1)));
                    manga_col[o + 2] = static_cast<uint8_t>(std::min(255, gb + detail));
                }
            }

            // (a) Small natural output under generous 10 MB budget -> untouched full_quality_pages == 1
            VolumeBudgetController mvb_generous(10, 1, true);
            const auto gen_jpg = mvb_generous.encode_page(manga_col.data(), 256, 256, false, false, "jpeg", 95, 0);
            const auto gen_st = mvb_generous.finalize_stats(gen_jpg.size());
            const bool generous_ok = (!gen_jpg.empty() && gen_st.full_quality_pages == 1 && gen_st.tuned_pages == 0 && gen_st.resized_pages == 0);

            // (b) Oversized JPEG under tight 1 MB / 10 pages (~100 KB/page) budget with has_rendered_text=true
            VolumeBudgetController mvb_jpg(1, 10, true);
            const auto tight_jpg = mvb_jpg.encode_page(manga_col.data(), MW, MH, false, false, "jpeg", 95, 0);
            const auto jpg_st = mvb_jpg.finalize_stats(tight_jpg.size());
            const bool jpg_ok = (!tight_jpg.empty() && (jpg_st.tuned_pages + jpg_st.resized_pages) == 1 && tight_jpg.size() <= 1024ULL * 1024ULL);

            // (c) Oversized PNG under tight 1 MB / 1 page budget -> stays valid PNG & fits <= 1 MB
            VolumeBudgetController mvb_png(1, 1, true);
            const auto tight_png = mvb_png.encode_page(manga_col.data(), MW, MH, false, false, "png", 95, 0);
            const auto png_st = mvb_png.finalize_stats(tight_png.size());
            const bool is_png_magic = (tight_png.size() > 8 && tight_png[0] == 0x89 && tight_png[1] == 'P' && tight_png[2] == 'N' && tight_png[3] == 'G');
            const bool png_ok = (is_png_magic && (png_st.tuned_pages + png_st.resized_pages) == 1 && tight_png.size() <= 1024ULL * 1024ULL);

            t7_ok = generous_ok && jpg_ok && png_ok;
        }

        const bool ok = t1_ok && t2_ok && t3_ok && t4_ok && t5_ok && t6_ok && t7_ok;
        std::printf(
            "[SELF-TEST-UPSCALE] %s | T1_ColorRouter=%s | T2_Geometry=%s | T3_ClassicZeroChroma=%s(chroma=%d,seam=%d) | T4_GrayJpg=%s(%zu<%zu) | T5_LiveGPU=%s(bw=%s %.1fms, color=%s %.1fms) | T6_Wave1=%s(lvl=%d,crop=%d,split=%d,join=%d) | T7_MVBv2=%s\n",
            ok ? "PASS" : "FAIL",
            t1_ok ? "PASS" : "FAIL",
            t2_ok ? "PASS" : "FAIL",
            t3_ok ? "PASS" : "FAIL", max_chroma, max_seam_diff,
            t4_ok ? "PASS" : "FAIL", gray_jpg_sz, rgb_jpg_sz,
            t5_ok ? "PASS" : "FAIL", bw_prov.c_str(), bw_ms, color_prov.c_str(), color_ms,
            t6_ok ? "PASS" : "FAIL", t6_levels_ok ? 1 : 0, t6_crop_ok ? 1 : 0, t6_split_ok ? 1 : 0, t6_join_ok ? 1 : 0,
            t7_ok ? "PASS" : "FAIL");
        std::fflush(stdout);
        return ok ? 0 : 1;
    }
    const bool headless = util::env_flag_enabled(L"VELLUM_HEADLESS") ||
                          util::env_flag_enabled(L"MANGAFLOW_HEADLESS") ||
                          cmd_line.find("--headless") != std::string::npos;

    const fs::path exe_dir = get_executable_dir();
    register_cuda_dll_paths(exe_dir);
    const auto frontend_dist = resolve_frontend_dist(exe_dir);
    if (!frontend_dist.has_value() && !headless) {
        show_error_dialog(
            L"Compiled React v2 frontend bundle (`frontend/dist/index.html`) was not found.\n\n"
            L"Please run `npm run build` inside the `frontend/` directory first.");
        return 1;
    }

    AppContext ctx;
    ctx.exe_dir = exe_dir;
    ctx.frontend_dist_dir = frontend_dist.value_or(exe_dir);
    ctx.ort_version = pipeline::ModelManager::get_ort_version();
    ctx.available_providers = pipeline::ModelManager::get_available_providers();
    ctx.model_manager = std::make_unique<pipeline::ModelManager>(
        std::nullopt,
        pipeline::ModelManager::find_workspace_models_dir(exe_dir));
    ctx.detector = std::make_unique<pipeline::TextDetector>(*ctx.model_manager);
    ctx.ocr_engine = std::make_unique<pipeline::OcrEngine>(*ctx.model_manager);
    ctx.inpainter = std::make_unique<pipeline::LamaInpainter>(*ctx.model_manager);
    ctx.upscaler = std::make_unique<pipeline::ImageUpscaler>(*ctx.model_manager);
    ctx.start_unload_watchdog();

    // Pre-load persistent settings so execution_mode (`MANGA_FORCE_CPU`) & preferred_backend are synced at startup
    const json initial_settings = ctx.settings_manager.load();
    const std::string init_exec_mode = initial_settings.value("execution_mode", std::string("hybrid"));
    if (init_exec_mode == "cpu_only" || init_exec_mode == "cpu") {
        util::set_env_utf8(L"MANGA_FORCE_CPU", "1");
    }
    pipeline::set_preferred_backend(
        initial_settings.value("preferred_backend", std::string("auto")));

    // Set fast PNG compression level once at startup (thread-safe across AsyncPngWriter & MVB v2)
    stbi_write_png_compression_level = 1;

    // Prune orphan `./cache/exports/exp_*` directories left by prior crashed sessions
    // (safe at startup because no export session is active yet; never touches `./cache/cuda_jit/`).
    {
        const fs::path exports_root = get_export_sessions_dir();
        std::error_code exp_ec;
        if (fs::is_directory(exports_root, exp_ec) && !exp_ec) {
            for (const auto& entry : fs::directory_iterator(
                     exports_root, fs::directory_options::skip_permission_denied, exp_ec)) {
                if (exp_ec) break;
                std::error_code d_ec;
                if (!entry.is_directory(d_ec) || d_ec) continue;
                const std::string name = util::path_to_utf8(entry.path().filename());
                if (name.rfind("exp_", 0) == 0) {
                    fs::remove_all(entry.path(), d_ec);
                }
            }
        }
    }

    httplib::Server server;
    server.set_read_timeout(300, 0);
    server.set_write_timeout(600, 0);
    server.set_keep_alive_max_count(10000);
    server.set_payload_max_length(16ULL * 1024ULL * 1024ULL * 1024ULL);  // 16 GiB for multi-GB 10,000-page archives & exports
    server.set_exception_handler([](const httplib::Request& req, httplib::Response& res, std::exception_ptr ep) {
        std::string msg = "Internal server error";
        try {
            if (ep) {
                std::rethrow_exception(ep);
            }
        } catch (const Ort::Exception& ex) {
            msg = std::string("ONNX Runtime error: ") + ex.what();
        } catch (const std::exception& ex) {
            msg = ex.what();
        } catch (...) {
            msg = "Unknown internal server error";
        }
        std::fprintf(stderr, "[Vellum] Unhandled HTTP exception on %s %s: %s\n",
                     req.method.c_str(), req.path.c_str(), msg.c_str());
        send_json(res, {{"detail", msg}}, 500);
    });
    server.set_post_routing_handler([](const httplib::Request& req, httplib::Response& res) {
        if (req.has_header("Origin")) {
            const std::string origin = req.get_header_value("Origin");
            const bool is_loopback =
                origin.rfind("http://127.0.0.1:", 0) == 0 ||
                origin.rfind("http://localhost:", 0) == 0 ||
                origin == "http://127.0.0.1" ||
                origin == "http://localhost" ||
                origin == "https://appassets.example";
            if (is_loopback) {
                res.set_header("Access-Control-Allow-Origin", origin);
                res.set_header("Vary", "Origin");
            }
        }
    });
    register_routes(server, ctx);

    int preferred_port = kDefaultPort;
    auto env_port = util::get_env_utf8(L"VELLUM_PORT");
    if (!env_port) {
        env_port = util::get_env_utf8(L"MANGAFLOW_PORT");
    }
    if (env_port) {
        try {
            preferred_port = std::stoi(*env_port);
        } catch (...) {
            preferred_port = kDefaultPort;
        }
    }

    const int bound_port = bind_server_port(server, preferred_port);
    if (bound_port <= 0) {
        if (!headless) {
            show_error_dialog(L"Failed to bind local loopback HTTP server on 127.0.0.1.");
        }
        return 1;
    }

    std::atomic<bool> server_failed{false};
    std::thread server_thread([&server, &server_failed]() {
        try {
            if (!server.listen_after_bind()) {
                server_failed.store(true);
            }
        } catch (...) {
            server_failed.store(true);
        }
    });

    auto stop_server = [&server, &server_thread, &ctx]() {
        server.stop();
        if (server_thread.joinable()) {
            server_thread.join();
        }
        ctx.main_hwnd.store(nullptr);
        SetThreadExecutionState(ES_CONTINUOUS);
        ctx.cancel_and_join_upscale_jobs();
        ctx.stop_unload_watchdog();
    };

    if (!wait_for_server_ready(bound_port, server_failed)) {
        stop_server();
        if (!headless) {
            show_error_dialog(L"Embedded C++ HTTP backend failed to respond on /api/health.");
        }
        return 1;
    }

    if (headless) {
        // Pure HTTP backend mode for automated verification / CLI hosting
        if (server_thread.joinable()) {
            server_thread.join();
        }
        ctx.cancel_and_join_upscale_jobs();
        ctx.stop_unload_watchdog();
        return server_failed.load() ? 1 : 0;
    }

    const std::string app_url =
        "http://" + std::string(kHost) + ":" + std::to_string(bound_port) + "/";

    int exit_code = 0;
    try {
        // WebView2 Memory & Multitasking Discipline:
        // Cap V8 old-space heap and disable background timer/renderer throttling so
        // focusing Chrome/Edge/YouTube or minimizing Vellum never stalls JS batch scheduling.
        {
            std::wstring cur_args;
            if (auto existing = util::get_env_wide(L"WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS");
                existing.has_value() && !existing->empty()) {
                cur_args = *existing;
            }
            bool modified = false;
            auto append_flag = [&](const std::wstring& needle, const std::wstring& flag) {
                if (cur_args.find(needle) == std::wstring::npos) {
                    if (!cur_args.empty()) cur_args.push_back(L' ');
                    cur_args += flag;
                    modified = true;
                }
            };
            append_flag(L"--max-old-space-size=", L"--js-flags=--max-old-space-size=1024");
            append_flag(L"--disable-background-timer-throttling", L"--disable-background-timer-throttling");
            append_flag(L"--disable-renderer-backgrounding", L"--disable-renderer-backgrounding");
            append_flag(L"--disable-backgrounding-occluded-windows", L"--disable-backgrounding-occluded-windows");
            if (modified) {
                SetEnvironmentVariableW(L"WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS", cur_args.c_str());
            }
        }

        const bool debug_devtools = util::env_flag_enabled(L"VELLUM_DEBUG") ||
                                    util::env_flag_enabled(L"MANGAFLOW_DEBUG");
        webview::webview window(debug_devtools, nullptr);

        if (auto native_win = window.window(); native_win.ok()) {
            ctx.main_hwnd.store(native_win.value());
            apply_dark_window_theme(native_win.value());
            apply_window_icon(native_win.value());
        }

        window.set_title(kWindowTitle);
        window.set_size(kWindowMinWidth, kWindowMinHeight, WEBVIEW_HINT_MIN);
        window.set_size(kWindowWidth, kWindowHeight, WEBVIEW_HINT_NONE);
        window.navigate(app_url);
        window.run();
    } catch (const webview::exception& ex) {
        show_error_dialog(
            L"Failed to initialize native Edge WebView2 window:\n\n" +
            util::utf8_to_wide(ex.what()));
        exit_code = 1;
    } catch (const std::exception& ex) {
        show_error_dialog(
            L"Unexpected runtime error:\n\n" +
            util::utf8_to_wide(ex.what()));
        exit_code = 1;
    }

    stop_server();
    return exit_code;
}
