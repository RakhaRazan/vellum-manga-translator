#pragma once

// Shared lightweight Windows/UTF-8/filesystem/encoding utilities for Vellum C++17 modules.

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <objbase.h>
#include <wincodec.h>
#ifdef _MSC_VER
#pragma comment(lib, "ole32.lib")
#pragma comment(lib, "windowscodecs.lib")
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace mangaflow::util {

namespace fs = std::filesystem;

inline std::string wide_to_utf8(const std::wstring& wide) {
    if (wide.empty()) {
        return {};
    }
    const int needed = WideCharToMultiByte(
        CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()),
        nullptr, 0, nullptr, nullptr);
    if (needed <= 0) {
        return {};
    }
    std::string out(static_cast<size_t>(needed), '\0');
    WideCharToMultiByte(
        CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()),
        out.data(), needed, nullptr, nullptr);
    return out;
}

inline std::wstring utf8_to_wide(std::string_view utf8) {
    if (utf8.empty()) {
        return {};
    }
    const int needed = MultiByteToWideChar(
        CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
    if (needed <= 0) {
        return {};
    }
    std::wstring out(static_cast<size_t>(needed), L'\0');
    MultiByteToWideChar(
        CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()),
        out.data(), needed);
    return out;
}

inline std::string path_to_utf8(const fs::path& path) {
    return wide_to_utf8(path.wstring());
}

inline std::optional<std::wstring> get_env_wide(const wchar_t* name) {
    const DWORD len = GetEnvironmentVariableW(name, nullptr, 0);
    if (len == 0) {
        return std::nullopt;
    }
    std::wstring buffer(static_cast<size_t>(len), L'\0');
    const DWORD written = GetEnvironmentVariableW(name, buffer.data(), len);
    if (written == 0) {
        return std::nullopt;
    }
    buffer.resize(static_cast<size_t>(written));
    return buffer;
}

inline std::optional<std::string> get_env_utf8(const wchar_t* name) {
    auto wide = get_env_wide(name);
    if (!wide.has_value()) {
        return std::nullopt;
    }
    return wide_to_utf8(*wide);
}

inline void set_env_utf8(const wchar_t* name, const std::string& value) {
    const std::wstring wide_val = utf8_to_wide(value);
    SetEnvironmentVariableW(name, wide_val.c_str());
}

inline std::string to_lower_ascii(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    return s;
}

inline std::string trim_ascii(std::string_view sv) {
    size_t start = 0;
    while (start < sv.size() && std::isspace(static_cast<unsigned char>(sv[start]))) {
        ++start;
    }
    size_t end = sv.size();
    while (end > start && std::isspace(static_cast<unsigned char>(sv[end - 1]))) {
        --end;
    }
    return std::string(sv.substr(start, end - start));
}

inline bool env_flag_enabled(const wchar_t* name) {
    auto val = get_env_utf8(name);
    if (!val.has_value()) {
        return false;
    }
    const std::string lowered = to_lower_ascii(trim_ascii(*val));
    return lowered == "1" || lowered == "true" || lowered == "yes" || lowered == "on";
}

inline fs::path get_local_app_data_dir() {
    if (auto lad = get_env_wide(L"LOCALAPPDATA")) {
        return fs::path(*lad);
    }
    if (auto profile = get_env_wide(L"USERPROFILE")) {
        return fs::path(*profile) / L"AppData" / L"Local";
    }
    std::error_code ec;
    return fs::temp_directory_path(ec);
}

inline fs::path get_executable_dir() {
    std::wstring buffer(MAX_PATH, L'\0');
    while (true) {
        const DWORD len = GetModuleFileNameW(
            nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (len == 0) {
            std::error_code ec;
            return fs::current_path(ec);
        }
        if (len < buffer.size()) {
            buffer.resize(static_cast<size_t>(len));
            break;
        }
        buffer.resize(buffer.size() * 2);
    }
    std::error_code ec;
    fs::path exe_path = fs::weakly_canonical(fs::path(buffer), ec);
    if (ec) {
        exe_path = fs::path(buffer);
    }
    return exe_path.parent_path();
}

inline bool is_directory_writable(const fs::path& dir);

inline fs::path get_portable_root_dir() {
    const fs::path exe_dir = get_executable_dir();
    auto has_root_markers = [](const fs::path& dir) -> bool {
        std::error_code ec;
        return fs::is_directory(dir / L"models", ec) ||
               fs::is_regular_file(dir / L"settings.json", ec) ||
               fs::is_directory(dir / L"backend-cpp", ec);
    };

    const std::string leaf_lower = to_lower_ascii(wide_to_utf8(exe_dir.filename().wstring()));
    // Always resolve portable root when running inside `Vellum_Runtime\` or `Vellum_Runtime\dml\`
    // even on a fresh portable ZIP extract without pre-existing `models/` or `settings.json`.
    if (leaf_lower == "vellum_runtime") {
        const fs::path parent = exe_dir.parent_path();
        if (!parent.empty() && parent != exe_dir) {
            return parent;
        }
    } else if (leaf_lower == "dml") {
        const fs::path parent = exe_dir.parent_path();
        const std::string parent_lower = to_lower_ascii(wide_to_utf8(parent.filename().wstring()));
        if (parent_lower == "vellum_runtime") {
            const fs::path grand = parent.parent_path();
            if (!grand.empty() && grand != parent) {
                return grand;
            }
        }
    }

    if (has_root_markers(exe_dir)) {
        return exe_dir;
    }

    // Support running from Vellum directory or backend-cpp/build/Release/
    // by walking up to the portable root directory if present.
    fs::path cursor = exe_dir;
    for (int depth = 0; depth < 4; ++depth) {
        fs::path parent = cursor.parent_path();
        if (parent.empty() || parent == cursor) {
            break;
        }
        if (has_root_markers(parent)) {
            return parent;
        }
        cursor = parent;
    }

    if (is_directory_writable(exe_dir)) {
        return exe_dir;
    }
    if (auto local_app_data = get_env_wide(L"LOCALAPPDATA")) {
        fs::path fallback = fs::path(*local_app_data) / L"Vellum";
        std::error_code ec;
        fs::create_directories(fallback, ec);
        if (!ec) {
            return fallback;
        }
    }
    return exe_dir;
}

inline bool is_directory_writable(const fs::path& dir) {
    std::error_code ec;
    fs::create_directories(dir, ec);
    const fs::path probe = dir / (L".vellum_write_probe_" + std::to_wstring(GetCurrentProcessId()) + L".tmp");
    HANDLE h = CreateFileW(
        probe.c_str(),
        GENERIC_WRITE,
        0,
        nullptr,
        CREATE_ALWAYS,
        FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE,
        nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        return false;
    }
    CloseHandle(h);
    return true;
}

inline fs::path get_writable_data_dir() {
    static const fs::path resolved = []() -> fs::path {
        const fs::path portable = get_portable_root_dir();
        if (is_directory_writable(portable)) {
            return portable;
        }
        if (auto local_app_data = get_env_wide(L"LOCALAPPDATA")) {
            fs::path fallback = fs::path(*local_app_data) / L"Vellum";
            std::error_code ec;
            fs::create_directories(fallback, ec);
            if (!ec) {
                return fallback;
            }
        }
        return portable;
    }();
    return resolved;
}

inline fs::path get_comic_translator_app_dir() {
    return get_writable_data_dir();
}

inline std::string generate_uuid_hex() {
    thread_local std::mt19937_64 rng([]() {
        std::random_device rd;
        std::seed_seq seq{rd(), rd(), rd(), rd()};
        return std::mt19937_64(seq);
    }());
    std::uniform_int_distribution<uint64_t> dist;
    const uint64_t hi = dist(rng);
    const uint64_t lo = dist(rng);

    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(32, '0');
    for (int i = 0; i < 16; ++i) {
        out[static_cast<size_t>(i)] = kHex[(hi >> (60 - i * 4)) & 0xF];
        out[static_cast<size_t>(i + 16)] = kHex[(lo >> (60 - i * 4)) & 0xF];
    }
    return out;
}

inline fs::path to_win32_extended_path(const fs::path& p) {
    if (p.empty()) {
        return p;
    }
    std::wstring w = p.lexically_normal().wstring();
    std::replace(w.begin(), w.end(), L'/', L'\\');
    if (w.rfind(L"\\\\?\\", 0) == 0 || w.rfind(L"\\\\.\\", 0) == 0) {
        return fs::path(w);
    }
    if (w.size() < 240) {
        return fs::path(w);
    }
    if (w.rfind(L"\\\\", 0) == 0) {
        return fs::path(L"\\\\?\\UNC\\" + w.substr(2));
    }
    if (w.size() >= 2 && w[1] == L':') {
        return fs::path(L"\\\\?\\" + w);
    }
    std::error_code ec;
    const fs::path abs_p = fs::absolute(p, ec);
    if (!ec) {
        std::wstring aw = abs_p.lexically_normal().wstring();
        std::replace(aw.begin(), aw.end(), L'/', L'\\');
        if (aw.rfind(L"\\\\?\\", 0) == 0 || aw.rfind(L"\\\\.\\", 0) == 0) {
            return fs::path(aw);
        }
        if (aw.rfind(L"\\\\", 0) == 0) {
            return fs::path(L"\\\\?\\UNC\\" + aw.substr(2));
        }
        if (aw.size() >= 2 && aw[1] == L':') {
            return fs::path(L"\\\\?\\" + aw);
        }
    }
    return fs::path(w);
}

inline bool atomic_write_bytes(
    const fs::path& target_path,
    const void* data,
    size_t size,
    std::string* error_out = nullptr) {
    std::error_code ec;
    if (target_path.has_parent_path()) {
        fs::create_directories(to_win32_extended_path(target_path.parent_path()), ec);
        if (ec) {
            if (error_out) {
                *error_out = "Failed to create directory: " + ec.message();
            }
            return false;
        }
    }

    const fs::path ext_target = to_win32_extended_path(target_path);
    const fs::path tmp_path = to_win32_extended_path(
        fs::path(target_path.wstring() + L"." + utf8_to_wide(generate_uuid_hex().substr(0, 8)) + L".tmp"));
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            if (error_out) {
                *error_out = "Failed to open temporary file for writing: " + path_to_utf8(tmp_path);
            }
            return false;
        }
        if (size > 0) {
            ofs.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
        }
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            fs::remove(tmp_path, ec);
            if (error_out) {
                *error_out = "Failed while writing temporary file: " + path_to_utf8(tmp_path);
            }
            return false;
        }
    }

    if (!MoveFileExW(
            tmp_path.c_str(),
            ext_target.c_str(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        const DWORD win_err = GetLastError();
        fs::remove(tmp_path, ec);
        if (error_out) {
            *error_out = "Atomic replace failed (Win32 error " + std::to_string(win_err) + ")";
        }
        return false;
    }
    return true;
}

inline std::optional<std::vector<uint8_t>> read_file_bytes(const fs::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return std::nullopt;
    }
    const auto sz = ifs.tellg();
    if (sz < 0) {
        return std::nullopt;
    }
    std::vector<uint8_t> data(static_cast<size_t>(sz));
    ifs.seekg(0, std::ios::beg);
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(data.data()), sz)) {
        return std::nullopt;
    }
    return data;
}

inline std::string url_encode_component(std::string_view input) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string out;
    out.reserve(input.size() * 2);
    for (unsigned char c : input) {
        if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
            (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '~') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(kHex[(c >> 4) & 0xF]);
            out.push_back(kHex[c & 0xF]);
        }
    }
    return out;
}

inline std::string url_decode_component(std::string_view input) {
    auto hex_val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    std::string out;
    out.reserve(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        if (input[i] == '%' && i + 2 < input.size()) {
            const int hi = hex_val(input[i + 1]);
            const int lo = hex_val(input[i + 2]);
            if (hi >= 0 && lo >= 0) {
                out.push_back(static_cast<char>((hi << 4) | lo));
                i += 2;
                continue;
            }
        }
        out.push_back(input[i]);
    }
    return out;
}

inline bool is_blank_ascii(std::string_view sv) noexcept {
    for (unsigned char c : sv) {
        if (c != ' ' && c != '\t' && c != '\r' && c != '\n' && c != '\v' && c != '\f') {
            return false;
        }
    }
    return true;
}

inline std::string base64_encode(const uint8_t* data, size_t len) {
    static constexpr char kAlphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    const size_t out_len = ((len + 2) / 3) * 4;
    std::string out(out_len, '=');
    char* dst = out.data();
    size_t i = 0;
    while (i + 3 <= len) {
        const uint32_t n = (static_cast<uint32_t>(data[i]) << 16) |
                           (static_cast<uint32_t>(data[i + 1]) << 8) |
                           static_cast<uint32_t>(data[i + 2]);
        dst[0] = kAlphabet[(n >> 18) & 0x3F];
        dst[1] = kAlphabet[(n >> 12) & 0x3F];
        dst[2] = kAlphabet[(n >> 6) & 0x3F];
        dst[3] = kAlphabet[n & 0x3F];
        dst += 4;
        i += 3;
    }
    const size_t rem = len - i;
    if (rem == 1) {
        const uint32_t n = static_cast<uint32_t>(data[i]) << 16;
        dst[0] = kAlphabet[(n >> 18) & 0x3F];
        dst[1] = kAlphabet[(n >> 12) & 0x3F];
    } else if (rem == 2) {
        const uint32_t n = (static_cast<uint32_t>(data[i]) << 16) |
                           (static_cast<uint32_t>(data[i + 1]) << 8);
        dst[0] = kAlphabet[(n >> 18) & 0x3F];
        dst[1] = kAlphabet[(n >> 12) & 0x3F];
        dst[2] = kAlphabet[(n >> 6) & 0x3F];
    }
    return out;
}

inline std::optional<std::vector<uint8_t>> base64_decode(std::string_view encoded) {
    // -1 = invalid, -2 = ASCII whitespace, -3 = '=' padding
    static const std::array<int8_t, 256> kTable = []() {
        std::array<int8_t, 256> t{};
        t.fill(-1);
        for (int i = 0; i < 26; ++i) {
            t[static_cast<size_t>('A' + i)] = static_cast<int8_t>(i);
            t[static_cast<size_t>('a' + i)] = static_cast<int8_t>(26 + i);
        }
        for (int i = 0; i < 10; ++i) {
            t[static_cast<size_t>('0' + i)] = static_cast<int8_t>(52 + i);
        }
        t[static_cast<size_t>('+')] = 62;
        t[static_cast<size_t>('/')] = 63;
        t[static_cast<size_t>('-')] = 62;  // URL-safe tolerance
        t[static_cast<size_t>('_')] = 63;
        t[static_cast<size_t>(' ')] = -2;
        t[static_cast<size_t>('\t')] = -2;
        t[static_cast<size_t>('\r')] = -2;
        t[static_cast<size_t>('\n')] = -2;
        t[static_cast<size_t>('\v')] = -2;
        t[static_cast<size_t>('\f')] = -2;
        t[static_cast<size_t>('=')] = -3;
        return t;
    }();

    std::vector<uint8_t> out;
    out.reserve((encoded.size() * 3) / 4);

    uint32_t accum = 0;
    int bits = -8;
    for (unsigned char c : encoded) {
        const int8_t val = kTable[c];
        if (val < 0) {
            if (val == -2) continue;
            if (val == -3) break;
            return std::nullopt;
        }
        accum = (accum << 6) | static_cast<uint32_t>(val);
        bits += 6;
        if (bits >= 0) {
            out.push_back(static_cast<uint8_t>((accum >> bits) & 0xFF));
            bits -= 8;
        }
    }
    return out;
}

template <typename T>
struct ComPtrGuard {
    T* ptr = nullptr;
    ~ComPtrGuard() {
        if (ptr) {
            ptr->Release();
        }
    }
    ComPtrGuard() = default;
    ComPtrGuard(const ComPtrGuard&) = delete;
    ComPtrGuard& operator=(const ComPtrGuard&) = delete;
};

inline bool is_webp_bytes(const uint8_t* data, size_t size) {
    return data != nullptr && size >= 12 &&
           std::memcmp(data, "RIFF", 4) == 0 &&
           std::memcmp(data + 8, "WEBP", 4) == 0;
}

inline bool decode_image_wic(
    const uint8_t* data,
    size_t size,
    int desired_channels,
    std::vector<uint8_t>& out_pixels,
    int& out_w,
    int& out_h) {
    out_pixels.clear();
    out_w = 0;
    out_h = 0;
    if (!data || size == 0 || size > 0xFFFFFFFFULL ||
        (desired_channels != 1 && desired_channels != 3 && desired_channels != 4)) {
        return false;
    }

    const HRESULT hr_com = CoInitializeEx(nullptr, COINIT_MULTITHREADED | COINIT_DISABLE_OLE1DDE);
    const bool should_uninit = (hr_com == S_OK || hr_com == S_FALSE);
    if (FAILED(hr_com) && hr_com != RPC_E_CHANGED_MODE) {
        return false;
    }
    struct ComScope {
        bool uninit;
        ~ComScope() {
            if (uninit) {
                CoUninitialize();
            }
        }
    } com_scope{should_uninit};

    ComPtrGuard<IWICImagingFactory> factory;
    if (FAILED(CoCreateInstance(
            CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory.ptr))) ||
        !factory.ptr) {
        return false;
    }

    ComPtrGuard<IWICStream> stream;
    if (FAILED(factory.ptr->CreateStream(&stream.ptr)) || !stream.ptr) {
        return false;
    }
    if (FAILED(stream.ptr->InitializeFromMemory(
            const_cast<BYTE*>(reinterpret_cast<const BYTE*>(data)),
            static_cast<DWORD>(size)))) {
        return false;
    }

    ComPtrGuard<IWICBitmapDecoder> decoder;
    if (FAILED(factory.ptr->CreateDecoderFromStream(
            stream.ptr, nullptr, WICDecodeMetadataCacheOnLoad, &decoder.ptr)) ||
        !decoder.ptr) {
        return false;
    }

    ComPtrGuard<IWICBitmapFrameDecode> frame;
    if (FAILED(decoder.ptr->GetFrame(0, &frame.ptr)) || !frame.ptr) {
        return false;
    }

    UINT w = 0;
    UINT h = 0;
    if (FAILED(frame.ptr->GetSize(&w, &h)) || w == 0 || h == 0) {
        return false;
    }
    const uint64_t total_bytes =
        static_cast<uint64_t>(w) * static_cast<uint64_t>(h) * static_cast<uint64_t>(desired_channels);
    if (total_bytes > 512ULL * 1024ULL * 1024ULL) {
        return false;
    }

    ComPtrGuard<IWICFormatConverter> converter;
    if (FAILED(factory.ptr->CreateFormatConverter(&converter.ptr)) || !converter.ptr) {
        return false;
    }

    REFWICPixelFormatGUID target_fmt = (desired_channels == 1)
        ? GUID_WICPixelFormat8bppGray
        : (desired_channels == 4 ? GUID_WICPixelFormat32bppRGBA : GUID_WICPixelFormat24bppRGB);
    if (FAILED(converter.ptr->Initialize(
            frame.ptr,
            target_fmt,
            WICBitmapDitherTypeNone,
            nullptr,
            0.0,
            WICBitmapPaletteTypeCustom))) {
        return false;
    }

    const UINT stride = w * static_cast<UINT>(desired_channels);
    const UINT buf_size = static_cast<UINT>(total_bytes);
    out_pixels.resize(buf_size);
    if (FAILED(converter.ptr->CopyPixels(nullptr, stride, buf_size, out_pixels.data()))) {
        out_pixels.clear();
        return false;
    }

    out_w = static_cast<int>(w);
    out_h = static_cast<int>(h);
    return true;
}

inline bool is_path_within_root(const fs::path& root_canonical, const fs::path& candidate_canonical) {
    auto root_it = root_canonical.begin();
    auto cand_it = candidate_canonical.begin();
    for (; root_it != root_canonical.end(); ++root_it, ++cand_it) {
        if (cand_it == candidate_canonical.end()) {
            return false;
        }
        if (to_lower_ascii(path_to_utf8(*root_it)) != to_lower_ascii(path_to_utf8(*cand_it))) {
            return false;
        }
    }
    return true;
}

}  // namespace mangaflow::util
