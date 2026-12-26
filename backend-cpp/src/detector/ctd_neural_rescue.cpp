#include "ctd_neural_rescue.hpp"

#include "geometry_postproc.hpp"
#include "yolo_seg_backend.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <unordered_map>

namespace vellum::detector {

namespace {

inline int rgbLumaRec601(uint8_t r, uint8_t g, uint8_t b) noexcept {
    return (77 * static_cast<int>(r) + 150 * static_cast<int>(g) + 29 * static_cast<int>(b)) >> 8;
}

bool decodeUtf8Next(const std::string& s, size_t& i, uint32_t& out_cp) noexcept {
    if (i >= s.size()) return false;
    const unsigned char c0 = static_cast<unsigned char>(s[i]);
    if (c0 < 0x80u) {
        out_cp = c0;
        ++i;
        return true;
    }
    if ((c0 & 0xE0u) == 0xC0u && i + 1 < s.size()) {
        const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
        if ((c1 & 0xC0u) == 0x80u) {
            out_cp = ((static_cast<uint32_t>(c0 & 0x1Fu) << 6) | static_cast<uint32_t>(c1 & 0x3Fu));
            i += 2;
            return true;
        }
    } else if ((c0 & 0xF0u) == 0xE0u && i + 2 < s.size()) {
        const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
        const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
        if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u) {
            out_cp = ((static_cast<uint32_t>(c0 & 0x0Fu) << 12) |
                      (static_cast<uint32_t>(c1 & 0x3Fu) << 6) |
                      static_cast<uint32_t>(c2 & 0x3Fu));
            i += 3;
            return true;
        }
    } else if ((c0 & 0xF8u) == 0xF0u && i + 3 < s.size()) {
        const unsigned char c1 = static_cast<unsigned char>(s[i + 1]);
        const unsigned char c2 = static_cast<unsigned char>(s[i + 2]);
        const unsigned char c3 = static_cast<unsigned char>(s[i + 3]);
        if ((c1 & 0xC0u) == 0x80u && (c2 & 0xC0u) == 0x80u && (c3 & 0xC0u) == 0x80u) {
            out_cp = ((static_cast<uint32_t>(c0 & 0x07u) << 18) |
                      (static_cast<uint32_t>(c1 & 0x3Fu) << 12) |
                      (static_cast<uint32_t>(c2 & 0x3Fu) << 6) |
                      static_cast<uint32_t>(c3 & 0x3Fu));
            i += 4;
            return true;
        }
    }
    out_cp = 0xFFFDu;
    ++i;
    return true;
}

bool isWhitespaceCp(uint32_t cp) noexcept {
    return cp <= 0x20u || cp == 0x00A0u || cp == 0x3000u || cp == 0xFEFFu ||
           (cp >= 0x2000u && cp <= 0x200Bu);
}

bool isKanjiCp(uint32_t cp) noexcept {
    return (cp >= 0x4E00u && cp <= 0x9FFFu) ||
           (cp >= 0x3400u && cp <= 0x4DBFu) ||
           (cp >= 0xF900u && cp <= 0xFAFFu);
}

bool isTrivialLineKanji(uint32_t cp) noexcept {
    // 1-2 stroke kanji commonly hallucinated on straight panel lines, eyebrows, or hair creases
    switch (cp) {
        case 0x4E00u:  // 一
        case 0x4E8Cu:  // 二
        case 0x4E09u:  // 三
        case 0x4E28u:  // 丨
        case 0x4E36u:  // 丶
        case 0x4E3Fu:  // 丿
        case 0x4E59u:  // 乙
        case 0x4EBAu:  // 人
        case 0x5165u:  // 入
        case 0x516Bu:  // 八
        case 0x5341u:  // 十
        case 0x53E3u:  // 口
        case 0x5382u:  // 厂
            return true;
        default:
            return false;
    }
}

bool isKanaCp(uint32_t cp) noexcept {
    // Hiragana & Katakana letters (excluding prolonged sound mark 0x30FC and middle dot 0x30FB)
    return (cp >= 0x3041u && cp <= 0x3096u) ||
           (cp >= 0x30A1u && cp <= 0x30FAu);
}

bool isHangulCp(uint32_t cp) noexcept {
    return (cp >= 0xAC00u && cp <= 0xD7AFu) ||
           (cp >= 0x3131u && cp <= 0x3163u);
}

bool isLatinAlphaCp(uint32_t cp) noexcept {
    return (cp >= 'A' && cp <= 'Z') ||
           (cp >= 'a' && cp <= 'z') ||
           (cp >= 0xFF21u && cp <= 0xFF3Au) ||
           (cp >= 0xFF41u && cp <= 0xFF5Au);
}

bool isDigitCp(uint32_t cp) noexcept {
    return (cp >= '0' && cp <= '9') ||
           (cp >= 0xFF10u && cp <= 0xFF19u);
}

std::vector<Point2f> buildSimpleMaskPolygon(const InstanceMask& mask) {
    if (mask.empty()) return {};
    const int w = mask.width;
    const int h = mask.height;
    int min_x = w, min_y = h, max_x = -1, max_y = -1;
    for (int y = 0; y < h; ++y) {
        const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w);
        for (int x = 0; x < w; ++x) {
            if (mask.data[row + static_cast<size_t>(x)] != 0) {
                min_x = std::min(min_x, x);
                max_x = std::max(max_x, x);
                min_y = std::min(min_y, y);
                max_y = std::max(max_y, y);
            }
        }
    }
    if (max_x < min_x || max_y < min_y) return {};
    const float fx1 = static_cast<float>(mask.offset_x + min_x);
    const float fy1 = static_cast<float>(mask.offset_y + min_y);
    const float fx2 = static_cast<float>(mask.offset_x + max_x + 1);
    const float fy2 = static_cast<float>(mask.offset_y + max_y + 1);
    return {
        Point2f{fx1, fy1},
        Point2f{fx2, fy1},
        Point2f{fx2, fy2},
        Point2f{fx1, fy2}
    };
}

}  // namespace

size_t fuseCtdBorderlessRescue(
    PageDetectionResult& yolo_result,
    const std::vector<CtdRawBox>& ctd_boxes,
    const std::vector<uint8_t>& ctd_page_mask,
    const uint8_t* rgb_data,
    int width,
    int height,
    const DetectorConfig& config) {
    if (ctd_boxes.empty() || !rgb_data || width <= 0 || height <= 0) {
        return 0;
    }

    const size_t page_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    const double page_area = static_cast<double>(page_pixels);
    const bool has_ctd_mask = (ctd_page_mask.size() == page_pixels);

    // Modest 3px (scaled up to 4px on ultra-HD) dilation radius to cover white text outlines tightly
    // without creating giant rectangular patches over manga artwork.
    const float scale = std::clamp(static_cast<float>(std::max(width, height)) / 1400.0f, 0.7f, 2.0f);
    const int dilate_r = std::clamp(static_cast<int>(std::lround(3.0f * scale)), 3, 4);
    const int dilate_r2 = dilate_r * dilate_r + 1;

    constexpr float kMaxOverlapIoU = 0.20f;
    constexpr float kMaxOverlapIoA = 0.35f;

    int next_id = 0;
    for (const auto& existing : yolo_result.detections) {
        next_id = std::max(next_id, existing.id + 1);
    }

    size_t added_count = 0;
    for (const auto& cb : ctd_boxes) {
        if (!cb.bbox.is_valid()) continue;
        const float bw = cb.bbox.width();
        const float bh = cb.bbox.height();
        if (bw < 10.0f || bh < 10.0f) continue;
        if (static_cast<double>(cb.bbox.area()) > 0.45 * page_area) continue;

        // Non-overlapping check against all existing YOLO dialogue/text boxes (classes 0..6)
        // and any previously added rescued boxes.
        bool overlaps_existing = false;
        for (const auto& existing : yolo_result.detections) {
            const int cid = static_cast<int>(existing.class_id);
            if (cid < 0 || cid > 6 || !existing.bbox.is_valid()) continue;
            const float iou = computeIoU(cb.bbox, existing.bbox);
            const float ioa_ctd = computeIoA(cb.bbox, existing.bbox);
            if (iou >= kMaxOverlapIoU || ioa_ctd >= kMaxOverlapIoA) {
                overlaps_existing = true;
                break;
            }
        }
        if (overlaps_existing) continue;

        // Extract tight pixel-level text segmentation mask from CTD inside cb.bbox (+ dilate_r margin)
        const int pad = dilate_r + 1;
        const int mx1 = std::clamp(static_cast<int>(std::floor(cb.bbox.x1)) - pad, 0, width - 1);
        const int my1 = std::clamp(static_cast<int>(std::floor(cb.bbox.y1)) - pad, 0, height - 1);
        const int mx2 = std::clamp(static_cast<int>(std::ceil(cb.bbox.x2)) + pad, mx1 + 1, width);
        const int my2 = std::clamp(static_cast<int>(std::ceil(cb.bbox.y2)) + pad, my1 + 1, height);
        const int mw = mx2 - mx1;
        const int mh = my2 - my1;
        if (mw < 4 || mh < 4) continue;

        const size_t mtotal = static_cast<size_t>(mw) * static_cast<size_t>(mh);
        std::vector<uint8_t> raw_local(mtotal, 0);
        int seed_px = 0;

        if (has_ctd_mask) {
            const int bx1 = std::clamp(static_cast<int>(std::floor(cb.bbox.x1)), mx1, mx2);
            const int by1 = std::clamp(static_cast<int>(std::floor(cb.bbox.y1)), my1, my2);
            const int bx2 = std::clamp(static_cast<int>(std::ceil(cb.bbox.x2)), bx1, mx2);
            const int by2 = std::clamp(static_cast<int>(std::ceil(cb.bbox.y2)), by1, my2);
            for (int gy = by1; gy < by2; ++gy) {
                const size_t srow = static_cast<size_t>(gy) * static_cast<size_t>(width);
                const size_t drow = static_cast<size_t>(gy - my1) * static_cast<size_t>(mw);
                for (int gx = bx1; gx < bx2; ++gx) {
                    if (ctd_page_mask[srow + static_cast<size_t>(gx)] != 0) {
                        raw_local[drow + static_cast<size_t>(gx - mx1)] = 1;
                        ++seed_px;
                    }
                }
            }
        }

        // If CTD's own pixel-level text segmentation mask is available and found < 16 text pixels
        // inside this candidate box, reject it as a non-text artwork false positive rather than
        // fabricating a noisy luma mask over artwork.
        if (has_ctd_mask && seed_px < 16) {
            continue;
        }

        // Fallback ONLY when no CTD page mask buffer was supplied at all:
        if (!has_ctd_mask && seed_px < 16) {
            std::fill(raw_local.begin(), raw_local.end(), 0);
            seed_px = 0;
            const int bx1 = std::clamp(static_cast<int>(std::floor(cb.bbox.x1)), mx1, mx2 - 1);
            const int by1 = std::clamp(static_cast<int>(std::floor(cb.bbox.y1)), my1, my2 - 1);
            const int bx2 = std::clamp(static_cast<int>(std::ceil(cb.bbox.x2)), bx1 + 1, mx2);
            const int by2 = std::clamp(static_cast<int>(std::ceil(cb.bbox.y2)), by1 + 1, my2);
            std::array<int, 256> hist{};
            int cnt = 0;
            for (int gy = by1; gy < by2; ++gy) {
                const size_t srow = static_cast<size_t>(gy) * static_cast<size_t>(width) * 3ULL;
                for (int gx = bx1; gx < bx2; ++gx) {
                    const size_t off = srow + static_cast<size_t>(gx) * 3ULL;
                    ++hist[static_cast<size_t>(rgbLumaRec601(rgb_data[off], rgb_data[off + 1], rgb_data[off + 2]))];
                    ++cnt;
                }
            }
            int bg_med = 128;
            if (cnt > 0) {
                int acc = 0;
                const int half = cnt / 2;
                for (int b = 0; b < 256; ++b) {
                    acc += hist[static_cast<size_t>(b)];
                    if (acc >= half) {
                        bg_med = b;
                        break;
                    }
                }
            }
            for (int gy = by1; gy < by2; ++gy) {
                const size_t srow = static_cast<size_t>(gy) * static_cast<size_t>(width) * 3ULL;
                const size_t drow = static_cast<size_t>(gy - my1) * static_cast<size_t>(mw);
                for (int gx = bx1; gx < bx2; ++gx) {
                    const size_t off = srow + static_cast<size_t>(gx) * 3ULL;
                    const int lum = rgbLumaRec601(rgb_data[off], rgb_data[off + 1], rgb_data[off + 2]);
                    if (std::abs(lum - bg_med) >= 42) {
                        raw_local[drow + static_cast<size_t>(gx - mx1)] = 1;
                        ++seed_px;
                    }
                }
            }
        }

        if (seed_px < 12) {
            continue;
        }

        // Modest circular dilation (2-3px scaled) to cover white text outlines tightly
        std::vector<uint8_t> dilated(mtotal, 0);
        double area_px = 0.0;
        for (int ly = 0; ly < mh; ++ly) {
            const size_t rrow = static_cast<size_t>(ly) * static_cast<size_t>(mw);
            for (int lx = 0; lx < mw; ++lx) {
                if (raw_local[rrow + static_cast<size_t>(lx)] == 0) continue;
                for (int dy = -dilate_r; dy <= dilate_r; ++dy) {
                    const int ny = ly + dy;
                    if (ny < 0 || ny >= mh) continue;
                    const size_t nrow = static_cast<size_t>(ny) * static_cast<size_t>(mw);
                    for (int dx = -dilate_r; dx <= dilate_r; ++dx) {
                        if (dx * dx + dy * dy > dilate_r2) continue;
                        const int nx = lx + dx;
                        if (nx < 0 || nx >= mw) continue;
                        uint8_t& dst = dilated[nrow + static_cast<size_t>(nx)];
                        if (dst == 0) {
                            dst = 255;
                            area_px += 1.0;
                        }
                    }
                }
            }
        }

        if (area_px < 64.0) {
            continue;
        }

        BubbleDetection det;
        det.id = next_id++;
        det.reading_order = next_id;
        det.class_id = ClassId::BorderlessDialogue;
        det.class_name = class_id_to_string(ClassId::BorderlessDialogue);
        det.is_neural_rescue = true;
        det.confidence = std::max(cb.confidence, 0.35f);
        det.bbox = cb.bbox;
        det.bbox_norm = BBox{
            cb.bbox.x1 / static_cast<float>(width),
            cb.bbox.y1 / static_cast<float>(height),
            cb.bbox.x2 / static_cast<float>(width),
            cb.bbox.y2 / static_cast<float>(height)
        };
        det.safe_bbox = cb.safe_bbox.is_valid() ? cb.safe_bbox : cb.bbox;
        det.mask.offset_x = mx1;
        det.mask.offset_y = my1;
        det.mask.width = mw;
        det.mask.height = mh;
        det.mask.data = std::move(dilated);
        det.mask.area_px = area_px;
        det.mask.polygon = buildSimpleMaskPolygon(det.mask);

        yolo_result.detections.push_back(std::move(det));
        ++added_count;
    }

    if (added_count > 0) {
        for (size_t i = 0; i < yolo_result.detections.size(); ++i) {
            yolo_result.detections[i].id = static_cast<int>(i);
        }
        runGeometryPostproc(yolo_result, config, rgb_data);
        Yolo11SegBackend::applyV25CvStack(yolo_result, rgb_data, width, height, config);
    }

    return added_count;
}

OcrGateDecision evaluateNeuralRescueOcrGate(
    const std::string& text,
    float ocr_entropy,
    bool low_ocr_confidence,
    const std::string& source_lang) noexcept {
    OcrGateDecision res;

    if (text.empty()) {
        res.keep = false;
        res.reason = "empty";
        return res;
    }

    int kanji_cnt = 0;
    int non_trivial_kanji_cnt = 0;
    int kana_cnt = 0;
    int hangul_cnt = 0;
    int latin_cnt = 0;
    int digit_cnt = 0;
    int punct_cnt = 0;
    int total_non_ws = 0;

    std::unordered_map<uint32_t, int> script_freq;
    std::unordered_map<uint32_t, int> all_freq;

    size_t idx = 0;
    uint32_t cp = 0;
    while (decodeUtf8Next(text, idx, cp)) {
        if (isWhitespaceCp(cp) || cp == 0xFFFDu) continue;
        ++total_non_ws;
        ++all_freq[cp];
        if (isKanjiCp(cp)) {
            ++kanji_cnt;
            if (!isTrivialLineKanji(cp)) ++non_trivial_kanji_cnt;
            ++script_freq[cp];
        } else if (isKanaCp(cp)) {
            ++kana_cnt;
            ++script_freq[cp];
        } else if (isHangulCp(cp)) {
            ++hangul_cnt;
            ++script_freq[cp];
        } else if (isLatinAlphaCp(cp)) {
            ++latin_cnt;
            ++script_freq[cp];
        } else if (isDigitCp(cp)) {
            ++digit_cnt;
        } else {
            ++punct_cnt;
        }
    }

    const int cjk_kana_hangul = kanji_cnt + kana_cnt + hangul_cnt;
    const int real_script = cjk_kana_hangul + latin_cnt;
    res.real_script_chars = real_script;
    res.total_non_ws_chars = total_non_ws;

    if (total_non_ws == 0) {
        res.keep = false;
        res.reason = "whitespace_only";
        return res;
    }
    if (real_script == 0) {
        res.keep = false;
        res.reason = "no_script_chars";
        return res;
    }

    // High-entropy gibberish / low-confidence OCR rejection
    if (low_ocr_confidence || ocr_entropy > 1.55f) {
        res.keep = false;
        res.reason = "high_entropy_gibberish";
        return res;
    }

    // Single-character noise rejection: reject lone kana/Latin/trivial line-kanji
    if (real_script == 1) {
        const bool sharp_standalone_kanji =
            (non_trivial_kanji_cnt == 1) && (total_non_ws >= 2) && (ocr_entropy <= 0.85f);
        if (!sharp_standalone_kanji) {
            res.keep = false;
            res.reason = "single_char_noise";
            return res;
        }
    }

    // Reject short Latin-only artifacts on CJK manga pages (e.g. "II", "oo", "lv")
    const bool is_cjk_lang = (source_lang == "ja" || source_lang == "ko" || source_lang == "zh");
    if (is_cjk_lang && cjk_kana_hangul == 0 && latin_cnt < 3) {
        res.keep = false;
        res.reason = "short_latin_noise";
        return res;
    }

    // Repetitive character hallucination guard (e.g., "あああああ", "ーーーーー", "llllll")
    int max_script_freq = 0;
    for (const auto& kv : script_freq) {
        max_script_freq = std::max(max_script_freq, kv.second);
    }
    if (real_script >= 4 && max_script_freq * 4 >= real_script * 3) {
        res.keep = false;
        res.reason = "repetitive_hallucination";
        return res;
    }
    if (total_non_ws >= 6 && all_freq.size() <= 2 && real_script <= 2) {
        res.keep = false;
        res.reason = "repetitive_symbol_noise";
        return res;
    }

    // Punctuation/symbol-dominated gibberish guard
    if (real_script <= 2 && punct_cnt >= 4) {
        res.keep = false;
        res.reason = "symbol_dominated";
        return res;
    }

    res.keep = true;
    res.reason = "ok";
    return res;
}

}  // namespace vellum::detector
