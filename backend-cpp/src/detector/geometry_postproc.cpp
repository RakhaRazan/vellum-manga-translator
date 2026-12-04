#include "geometry_postproc.hpp"
#include "cv_geometry.hpp"
#include "math_det_ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <numeric>
#include <unordered_map>
#include <utility>
#include <vector>

namespace vellum::detector {

namespace {

constexpr float kMinBoxDimensionPx = 12.0f;
constexpr double kMinMaskAreaRatio = 0.00015;  // 0.015% of page area
constexpr float kSafeBoxInnerPadding = 0.05f;
constexpr float kPanelIoAAssignThreshold = 0.45f;
constexpr float kPanelIoACrossThreshold = 0.20f;
constexpr float kDagOverlapTolerance = 0.15f;

float intersectionArea(const BBox& a, const BBox& b) noexcept {
    const float ix1 = std::max(a.x1, b.x1);
    const float iy1 = std::max(a.y1, b.y1);
    const float ix2 = std::min(a.x2, b.x2);
    const float iy2 = std::min(a.y2, b.y2);
    if (ix2 <= ix1 || iy2 <= iy1) {
        return 0.0f;
    }
    return (ix2 - ix1) * (iy2 - iy1);
}

BBox fallbackInsetBBox(const BBox& bbox) noexcept {
    const float w = bbox.width();
    const float h = bbox.height();
    if (w <= 0.0f || h <= 0.0f) {
        return bbox;
    }
    const float pad_x = w * kSafeBoxInnerPadding;
    const float pad_y = h * kSafeBoxInnerPadding;
    BBox safe{
        bbox.x1 + pad_x,
        bbox.y1 + pad_y,
        bbox.x2 - pad_x,
        bbox.y2 - pad_y
    };
    if (safe.x2 <= safe.x1) {
        const float mid_x = bbox.cx();
        safe.x1 = std::max(bbox.x1, mid_x - 0.5f);
        safe.x2 = std::min(bbox.x2, mid_x + 0.5f);
    }
    if (safe.y2 <= safe.y1) {
        const float mid_y = bbox.cy();
        safe.y1 = std::max(bbox.y1, mid_y - 0.5f);
        safe.y2 = std::min(bbox.y2, mid_y + 0.5f);
    }
    return safe;
}

double effectiveMaskAreaPx(const BubbleDetection& det) noexcept {
    if (det.mask.area_px > 0.0) {
        return det.mask.area_px;
    }
    if (!det.mask.empty()) {
        double count = 0.0;
        const size_t total = static_cast<size_t>(det.mask.width) *
                             static_cast<size_t>(det.mask.height);
        const size_t n = std::min(total, det.mask.data.size());
        for (size_t i = 0; i < n; ++i) {
            if (det.mask.data[i] != 0) {
                count += 1.0;
            }
        }
        return count;
    }
    return static_cast<double>(det.bbox.area());
}

Point2f computeMaskCentroid(const BubbleDetection& det) noexcept {
    if (!det.mask.empty()) {
        const int w = det.mask.width;
        const int h = det.mask.height;
        const size_t expected = static_cast<size_t>(w) * static_cast<size_t>(h);
        if (det.mask.data.size() >= expected) {
            double sum_x = 0.0;
            double sum_y = 0.0;
            double count = 0.0;
            for (int y = 0; y < h; ++y) {
                const size_t row_off = static_cast<size_t>(y) * static_cast<size_t>(w);
                for (int x = 0; x < w; ++x) {
                    if (det.mask.data[row_off + static_cast<size_t>(x)] != 0) {
                        sum_x += static_cast<double>(x) + 0.5;
                        sum_y += static_cast<double>(y) + 0.5;
                        count += 1.0;
                    }
                }
            }
            if (count > 0.0) {
                return Point2f{
                    static_cast<float>(det.mask.offset_x) + static_cast<float>(sum_x / count),
                    static_cast<float>(det.mask.offset_y) + static_cast<float>(sum_y / count)
                };
            }
        }
    }
    return Point2f{det.bbox.cx(), det.bbox.cy()};
}

struct DagNode {
    size_t original_index = 0;
    BBox bbox;
    Point2f centroid;
};

// Cycle-safe DAG topological sort with deterministic tie-breaking.
std::vector<size_t> topologicalSortDag(
    const std::vector<DagNode>& nodes,
    ReadingDirection direction) {
    const size_t n = nodes.size();
    if (n == 0) {
        return {};
    }
    if (n == 1) {
        return {0};
    }

    std::vector<std::vector<size_t>> adj(n);
    std::vector<int> in_degree(n, 0);
    std::vector<float> dp_weights;
    const bool use_bitmask_dp = (n <= 12);
    if (use_bitmask_dp) {
        dp_weights.assign(n * n, 0.0f);
    }

    for (size_t i = 0; i < n; ++i) {
        for (size_t j = i + 1; j < n; ++j) {
            const BBox& a = nodes[i].bbox;
            const BBox& b = nodes[j].bbox;
            const Point2f& ca = nodes[i].centroid;
            const Point2f& cb = nodes[j].centroid;

            const float h_min = std::min(a.height(), b.height());
            const float v_overlap = std::max(0.0f, std::min(a.y2, b.y2) - std::max(a.y1, b.y1));

            if (h_min <= 0.0f || v_overlap <= kDagOverlapTolerance * h_min) {
                // Vertical dominance
                const float dy_norm = std::clamp(std::abs(ca.y - cb.y) / std::max(1.0f, h_min), 0.0f, 3.0f);
                const float w_vert = 2.0f + 0.25f * dy_norm;
                if (ca.y < cb.y) {
                    adj[i].push_back(j);
                    ++in_degree[j];
                    if (use_bitmask_dp) dp_weights[i * n + j] = w_vert;
                } else if (cb.y < ca.y) {
                    adj[j].push_back(i);
                    ++in_degree[i];
                    if (use_bitmask_dp) dp_weights[j * n + i] = w_vert;
                }
            } else {
                // Same horizontal band: apply reading direction
                const float w_min = std::max(1.0f, std::min(a.width(), b.width()));
                const float dx_norm = std::clamp(std::abs(ca.x - cb.x) / w_min, 0.0f, 3.0f);
                const float w_horiz = 1.0f + 0.25f * dx_norm;
                if (direction == ReadingDirection::RTL) {
                    if (ca.x > cb.x) {
                        adj[i].push_back(j);
                        ++in_degree[j];
                        if (use_bitmask_dp) dp_weights[i * n + j] = w_horiz;
                    } else if (cb.x > ca.x) {
                        adj[j].push_back(i);
                        ++in_degree[i];
                        if (use_bitmask_dp) dp_weights[j * n + i] = w_horiz;
                    }
                } else {
                    if (ca.x < cb.x) {
                        adj[i].push_back(j);
                        ++in_degree[j];
                        if (use_bitmask_dp) dp_weights[i * n + j] = w_horiz;
                    } else if (cb.x < ca.x) {
                        adj[j].push_back(i);
                        ++in_degree[i];
                        if (use_bitmask_dp) dp_weights[j * n + i] = w_horiz;
                    }
                }
            }
        }
    }

    auto tieBreakBefore = [direction, &nodes](size_t lhs, size_t rhs) noexcept {
        const Point2f& ca = nodes[lhs].centroid;
        const Point2f& cb = nodes[rhs].centroid;
        if (std::abs(ca.y - cb.y) > 1e-3f) {
            return ca.y < cb.y;  // Top-to-bottom
        }
        if (direction == ReadingDirection::RTL) {
            if (std::abs(ca.x - cb.x) > 1e-3f) {
                return ca.x > cb.x;  // Right-to-left
            }
        } else {
            if (std::abs(ca.x - cb.x) > 1e-3f) {
                return ca.x < cb.x;  // Left-to-right
            }
        }
        return nodes[lhs].original_index < nodes[rhs].original_index;
    };

    // Exact Bitmask DP (Minimum Feedback Arc Set) for N <= 12.
    if (use_bitmask_dp) {
        std::vector<size_t> rank_sorted(n);
        std::iota(rank_sorted.begin(), rank_sorted.end(), size_t{0});
        std::sort(rank_sorted.begin(), rank_sorted.end(), tieBreakBefore);
        std::vector<size_t> tie_order(n, 0);
        for (size_t r = 0; r < n; ++r) {
            tie_order[rank_sorted[r]] = r;
        }
        auto exact_order = solveReadingOrderBitmaskDP(n, dp_weights, tie_order);
        if (exact_order.size() == n) {
            return exact_order;
        }
    }

    std::vector<bool> visited(n, false);
    std::vector<size_t> order;
    order.reserve(n);

    while (order.size() < n) {
        // Pick an unvisited node with in_degree == 0 (or minimum in_degree if a cycle exists).
        size_t best = n;
        int best_deg = 0;

        for (size_t i = 0; i < n; ++i) {
            if (visited[i]) {
                continue;
            }
            const int deg = std::max(0, in_degree[i]);
            if (best == n || deg < best_deg || (deg == best_deg && tieBreakBefore(i, best))) {
                best = i;
                best_deg = deg;
            }
        }

        if (best == n) {
            break;
        }

        visited[best] = true;
        order.push_back(best);
        for (size_t nxt : adj[best]) {
            if (!visited[nxt] && in_degree[nxt] > 0) {
                --in_degree[nxt];
            }
        }
    }

    return order;
}

}  // namespace

float computeIoU(const BBox& a, const BBox& b) noexcept {
    const float inter = intersectionArea(a, b);
    if (inter <= 0.0f) {
        return 0.0f;
    }
    const float uni = a.area() + b.area() - inter;
    return (uni > 0.0f) ? (inter / uni) : 0.0f;
}

float computeIoA(const BBox& inner, const BBox& outer) noexcept {
    const float inner_area = inner.area();
    if (inner_area <= 0.0f) {
        return 0.0f;
    }
    const float inter = intersectionArea(inner, outer);
    return inter / inner_area;
}

void filterSfxAndMicroArtifacts(
    std::vector<BubbleDetection>& detections,
    int imageWidth,
    int imageHeight,
    const DetectorConfig& config) {
    const double page_area =
        (imageWidth > 0 && imageHeight > 0)
            ? static_cast<double>(imageWidth) * static_cast<double>(imageHeight)
            : 0.0;
    const double min_mask_area = page_area * kMinMaskAreaRatio;

    // Collect SfxIgnore references before filtering so suppression checks all SFX boxes.
    std::vector<BubbleDetection> sfx_boxes;
    for (const auto& det : detections) {
        if (det.class_id == ClassId::SfxIgnore && det.bbox.is_valid()) {
            sfx_boxes.push_back(det);
        }
    }

    std::vector<BubbleDetection> kept;
    kept.reserve(detections.size());

    for (auto& det : detections) {
        if (!det.bbox.is_valid()) {
            continue;
        }

        // Micro-artifact filtering
        if (det.bbox.width() < kMinBoxDimensionPx || det.bbox.height() < kMinBoxDimensionPx) {
            continue;
        }
        if (min_mask_area > 0.0 && effectiveMaskAreaPx(det) < min_mask_area) {
            continue;
        }

        // SFX suppression for dialogue candidates (0..5)
        if (is_dialogue_class(det.class_id)) {
            bool suppressed = false;
            for (const auto& sfx : sfx_boxes) {
                if (sfx.confidence > det.confidence &&
                    computeIoU(det.bbox, sfx.bbox) > config.sfx_suppress_iou) {
                    suppressed = true;
                    break;
                }
            }
            if (suppressed) {
                continue;
            }
        }

        kept.push_back(std::move(det));
    }

    detections = std::move(kept);
}

BBox computeSafeBBox(const BBox& bbox, const InstanceMask& mask) noexcept {
    if (!bbox.is_valid()) {
        return bbox;
    }
    if (mask.empty()) {
        return fallbackInsetBBox(bbox);
    }

    const int w = mask.width;
    const int h = mask.height;
    const size_t total = static_cast<size_t>(w) * static_cast<size_t>(h);
    if (mask.data.size() < total) {
        return fallbackInsetBBox(bbox);
    }

    // 3x3 morphological closing: dilation followed by erosion.
    std::vector<uint8_t> dilated(total, 0);
    for (int y = 0; y < h; ++y) {
        const int y0 = std::max(0, y - 1);
        const int y1 = std::min(h - 1, y + 1);
        for (int x = 0; x < w; ++x) {
            const int x0 = std::max(0, x - 1);
            const int x1 = std::min(w - 1, x + 1);
            uint8_t any_fg = 0;
            for (int ny = y0; ny <= y1 && !any_fg; ++ny) {
                const size_t row = static_cast<size_t>(ny) * static_cast<size_t>(w);
                for (int nx = x0; nx <= x1; ++nx) {
                    if (mask.data[row + static_cast<size_t>(nx)] != 0) {
                        any_fg = 1;
                        break;
                    }
                }
            }
            dilated[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] = any_fg;
        }
    }

    std::vector<uint8_t> closed(total, 0);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            uint8_t all_fg = 1;
            for (int dy = -1; dy <= 1 && all_fg; ++dy) {
                const int ny = y + dy;
                if (ny < 0 || ny >= h) {
                    all_fg = 0;
                    break;
                }
                const size_t row = static_cast<size_t>(ny) * static_cast<size_t>(w);
                for (int dx = -1; dx <= 1; ++dx) {
                    const int nx = x + dx;
                    if (nx < 0 || nx >= w || dilated[row + static_cast<size_t>(nx)] == 0) {
                        all_fg = 0;
                        break;
                    }
                }
            }
            closed[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] = all_fg;
        }
    }

    // Erode the closed bubble mask inward proportionally so narrow vertical narration strips
    // (30-55px wide) and capsule boxes never collapse, while standard bubbles stay off ink walls.
    // Also strip thin outward sunburst radial rays via L_inf opening (radius 3-4px) when spiky.
    {
        int fg_cnt = 0;
        for (size_t i = 0; i < total; ++i) fg_cnt += (closed[i] != 0) ? 1 : 0;
        const float fill_ratio = (total > 0) ? (static_cast<float>(fg_cnt) / static_cast<float>(total)) : 1.0f;
        const int min_dim = std::min(w, h);
        if (min_dim >= 48 && fill_ratio < 0.72f) {
            const int open_r = std::clamp(min_dim / 18, 3, 4);
            std::vector<uint8_t> tmp_e(total, 0), tmp_o(total, 0);
            for (int y = open_r; y < h - open_r; ++y) {
                for (int x = open_r; x < w - open_r; ++x) {
                    uint8_t ok = 1;
                    for (int dy = -open_r; dy <= open_r && ok; ++dy) {
                        const size_t row = static_cast<size_t>(y + dy) * static_cast<size_t>(w);
                        for (int dx = -open_r; dx <= open_r; ++dx) {
                            if (closed[row + static_cast<size_t>(x + dx)] == 0) { ok = 0; break; }
                        }
                    }
                    tmp_e[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] = ok;
                }
            }
            int open_cnt = 0;
            for (int y = 0; y < h; ++y) {
                const int y0 = std::max(0, y - open_r);
                const int y1 = std::min(h - 1, y + open_r);
                for (int x = 0; x < w; ++x) {
                    const int x0 = std::max(0, x - open_r);
                    const int x1 = std::min(w - 1, x + open_r);
                    uint8_t any = 0;
                    for (int ny = y0; ny <= y1 && !any; ++ny) {
                        const size_t row = static_cast<size_t>(ny) * static_cast<size_t>(w);
                        for (int nx = x0; nx <= x1; ++nx) {
                            if (tmp_e[row + static_cast<size_t>(nx)] != 0) { any = 1; break; }
                        }
                    }
                    tmp_o[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] = any;
                    open_cnt += any;
                }
            }
            if (open_cnt >= static_cast<int>(0.25f * static_cast<float>(fg_cnt))) {
                closed = std::move(tmp_o);
            }
        }
    }

    const int erode_r = std::clamp(static_cast<int>(std::lround(0.08f * static_cast<float>(std::min(w, h)))), 1, 3);
    const int erode_r2 = erode_r * erode_r;
    std::vector<uint8_t> eroded(total, 0);
    int mask_x_min = w, mask_y_min = h, mask_x_max = -1, mask_y_max = -1;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            if (closed[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] == 0) {
                continue;
            }
            uint8_t keep = 1;
            for (int dy = -erode_r; dy <= erode_r && keep; ++dy) {
                const int ny = y + dy;
                if (ny < 0 || ny >= h) {
                    keep = 0;
                    break;
                }
                const size_t row = static_cast<size_t>(ny) * static_cast<size_t>(w);
                for (int dx = -erode_r; dx <= erode_r; ++dx) {
                    if (dx * dx + dy * dy > erode_r2) continue;
                    const int nx = x + dx;
                    if (nx < 0 || nx >= w || closed[row + static_cast<size_t>(nx)] == 0) {
                        keep = 0;
                        break;
                    }
                }
            }
            if (keep) {
                eroded[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] = 1;
                mask_x_min = std::min(mask_x_min, x);
                mask_y_min = std::min(mask_y_min, y);
                mask_x_max = std::max(mask_x_max, x);
                mask_y_max = std::max(mask_y_max, y);
            }
        }
    }

    // Fallback to closed mask if the bubble was too small for 3px erosion
    const std::vector<uint8_t>& active_mask = (mask_x_max > mask_x_min && mask_y_max > mask_y_min)
        ? eroded
        : closed;
    if (mask_x_max <= mask_x_min || mask_y_max <= mask_y_min) {
        mask_x_min = w;
        mask_y_min = h;
        mask_x_max = -1;
        mask_y_max = -1;
        for (int y = 0; y < h; ++y) {
            const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w);
            for (int x = 0; x < w; ++x) {
                if (closed[row + static_cast<size_t>(x)] != 0) {
                    mask_x_min = std::min(mask_x_min, x);
                    mask_y_min = std::min(mask_y_min, y);
                    mask_x_max = std::max(mask_x_max, x);
                    mask_y_max = std::max(mask_y_max, y);
                }
            }
        }
    }

    // Fast row-histogram largest inscribed axis-aligned rectangle over active_mask.
    std::vector<int> heights(static_cast<size_t>(w), 0);
    std::vector<int> stack;
    stack.reserve(static_cast<size_t>(w) + 1);

    int best_area = 0;
    int best_x1 = 0;
    int best_y1 = 0;
    int best_x2 = 0;
    int best_y2 = 0;

    for (int y = 0; y < h; ++y) {
        const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w);
        for (int x = 0; x < w; ++x) {
            heights[static_cast<size_t>(x)] =
                (active_mask[row + static_cast<size_t>(x)] != 0)
                    ? (heights[static_cast<size_t>(x)] + 1)
                    : 0;
        }

        stack.clear();
        for (int x = 0; x <= w; ++x) {
            const int cur_h = (x < w) ? heights[static_cast<size_t>(x)] : 0;
            while (!stack.empty() && heights[static_cast<size_t>(stack.back())] > cur_h) {
                const int rect_h = heights[static_cast<size_t>(stack.back())];
                stack.pop_back();
                const int left = stack.empty() ? 0 : (stack.back() + 1);
                const int right = x - 1;
                const int rect_w = right - left + 1;
                const int area = rect_w * rect_h;
                if (area > best_area) {
                    best_area = area;
                    best_x1 = left;
                    best_x2 = right + 1;
                    best_y1 = y - rect_h + 1;
                    best_y2 = y + 1;
                }
            }
            stack.push_back(x);
        }
    }

    if (best_area <= 0 || mask_x_max <= mask_x_min || mask_y_max <= mask_y_min) {
        return fallbackInsetBBox(bbox);
    }

    // Oval and jagged shout bubbles often have a conservative largest-inscribed-rectangle
    // (~65-70% of mask span). Relax safe_bbox proportions so it covers ~80% (78%-82%) of the
    // eroded bubble_mask interior width & height, while remaining strictly inside the eroded
    // mask at its horizontal and vertical mid-bands.
    const float eroded_w = static_cast<float>(mask_x_max - mask_x_min + 1);
    const float eroded_h = static_cast<float>(mask_y_max - mask_y_min + 1);
    const float target_w = eroded_w * 0.80f;
    const float target_h = eroded_h * 0.80f;

    // Measure actual eroded mask span across the central 50% band so we never cross concave walls
    int band_x1 = mask_x_min;
    int band_x2 = mask_x_max + 1;
    const int cy_mid = (mask_y_min + mask_y_max) / 2;
    const int band_y_half = std::max(1, static_cast<int>(eroded_h * 0.22f));
    for (int y = std::max(mask_y_min, cy_mid - band_y_half);
         y <= std::min(mask_y_max, cy_mid + band_y_half); ++y) {
        const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w);
        int row_l = -1, row_r = -1;
        for (int x = mask_x_min; x <= mask_x_max; ++x) {
            if (active_mask[row + static_cast<size_t>(x)] != 0) {
                if (row_l < 0) row_l = x;
                row_r = x;
            }
        }
        if (row_l >= 0 && row_r >= row_l) {
            band_x1 = std::max(band_x1, row_l);
            band_x2 = std::min(band_x2, row_r + 1);
        }
    }

    int band_y1 = mask_y_min;
    int band_y2 = mask_y_max + 1;
    const int cx_mid = (mask_x_min + mask_x_max) / 2;
    const int band_x_half = std::max(1, static_cast<int>(eroded_w * 0.22f));
    for (int x = std::max(mask_x_min, cx_mid - band_x_half);
         x <= std::min(mask_x_max, cx_mid + band_x_half); ++x) {
        int col_t = -1, col_b = -1;
        for (int y = mask_y_min; y <= mask_y_max; ++y) {
            if (active_mask[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] != 0) {
                if (col_t < 0) col_t = y;
                col_b = y;
            }
        }
        if (col_t >= 0 && col_b >= col_t) {
            band_y1 = std::max(band_y1, col_t);
            band_y2 = std::min(band_y2, col_b + 1);
        }
    }

    const float center_x = 0.5f * static_cast<float>(mask_x_min + mask_x_max + 1);
    const float center_y = 0.5f * static_cast<float>(mask_y_min + mask_y_max + 1);

    float fx1 = std::min(static_cast<float>(best_x1), center_x - 0.5f * target_w);
    float fx2 = std::max(static_cast<float>(best_x2), center_x + 0.5f * target_w);
    float fy1 = std::min(static_cast<float>(best_y1), center_y - 0.5f * target_h);
    float fy2 = std::max(static_cast<float>(best_y2), center_y + 0.5f * target_h);

    // Clamp strictly inside the eroded mask bounds and central band limits
    const float lim_x1 = static_cast<float>((band_x2 > band_x1 + 4) ? band_x1 : mask_x_min);
    const float lim_x2 = static_cast<float>((band_x2 > band_x1 + 4) ? band_x2 : (mask_x_max + 1));
    const float lim_y1 = static_cast<float>((band_y2 > band_y1 + 4) ? band_y1 : mask_y_min);
    const float lim_y2 = static_cast<float>((band_y2 > band_y1 + 4) ? band_y2 : (mask_y_max + 1));

    fx1 = std::clamp(fx1, lim_x1, lim_x2 - 1.0f);
    fx2 = std::clamp(fx2, fx1 + 1.0f, lim_x2);
    fy1 = std::clamp(fy1, lim_y1, lim_y2 - 1.0f);
    fy2 = std::clamp(fy2, fy1 + 1.0f, lim_y2);

    // Cap safe_bbox inset from true bubble interior wall at clamp(round(0.05 * min(w, h)), 3, 8) px
    // and ensure safe_bbox width/height never shrinks below 80% of the bubble mask's interior bounds.
    const float min_dim_f = static_cast<float>(std::min(w, h));
    const float max_inset = static_cast<float>(std::clamp(static_cast<int>(std::lround(0.05f * min_dim_f)), 3, 8));
    const float min_span_w = eroded_w * 0.80f;
    const float min_span_h = eroded_h * 0.80f;
    if ((fx2 - fx1) < min_span_w) {
        fx1 = std::max(static_cast<float>(mask_x_min), center_x - 0.5f * min_span_w);
        fx2 = std::min(static_cast<float>(mask_x_max + 1), center_x + 0.5f * min_span_w);
    }
    if ((fy2 - fy1) < min_span_h) {
        fy1 = std::max(static_cast<float>(mask_y_min), center_y - 0.5f * min_span_h);
        fy2 = std::min(static_cast<float>(mask_y_max + 1), center_y + 0.5f * min_span_h);
    }
    fx1 = std::min(fx1, static_cast<float>(mask_x_min) + max_inset);
    fx2 = std::max(fx2, static_cast<float>(mask_x_max + 1) - max_inset);
    fy1 = std::min(fy1, static_cast<float>(mask_y_min) + max_inset);
    fy2 = std::max(fy2, static_cast<float>(mask_y_max + 1) - max_inset);

    BBox safe{
        static_cast<float>(mask.offset_x) + fx1,
        static_cast<float>(mask.offset_y) + fy1,
        static_cast<float>(mask.offset_x) + fx2,
        static_cast<float>(mask.offset_y) + fy2
    };

    // Clamp safely inside the outer bbox.
    safe.x1 = std::max(bbox.x1, safe.x1);
    safe.y1 = std::max(bbox.y1, safe.y1);
    safe.x2 = std::min(bbox.x2, safe.x2);
    safe.y2 = std::min(bbox.y2, safe.y2);

    // Invariant Guard: never allow safe_bbox area to collapse below 35% of the bubble
    // mask's bounding area (eliminates tiny boxes stuck at a pinched figure-8 waist).
    const float bbox_area = bbox.area();
    if (!safe.is_valid() || (bbox_area > 0.0f && safe.area() < 0.35f * bbox_area)) {
        const float pad_x = bbox.width() * 0.10f;
        const float pad_y = bbox.height() * 0.10f;
        BBox inset10{
            bbox.x1 + pad_x,
            bbox.y1 + pad_y,
            bbox.x2 - pad_x,
            bbox.y2 - pad_y
        };
        if (inset10.is_valid()) {
            return inset10;
        }
        return fallbackInsetBBox(bbox);
    }
    return safe;
}

void associateBubblesWithPanels(
    std::vector<BubbleDetection>& detections,
    const std::vector<PanelDetection>& panels) noexcept {
    constexpr float kPanelIoAFallbackThreshold = 0.15f;
    for (auto& det : detections) {
        if (panels.empty()) {
            det.panel_id = -1;
            det.is_cross_panel = false;
            continue;
        }

        int best_panel_id = -1;
        float best_ioa = 0.0f;
        int significant_overlaps = 0;

        for (const auto& panel : panels) {
            const float ioa = computeIoA(det.bbox, panel.bbox);
            if (ioa >= kPanelIoACrossThreshold) {
                ++significant_overlaps;
            }
            if (ioa > best_ioa) {
                best_ioa = ioa;
                best_panel_id = panel.id;
            }
        }

        if (best_ioa >= kPanelIoAAssignThreshold) {
            det.panel_id = best_panel_id;
            det.is_cross_panel = (significant_overlaps >= 2);
        } else if (best_ioa >= kPanelIoAFallbackThreshold) {
            det.panel_id = best_panel_id;
            det.is_cross_panel = true;
        } else {
            // Associate to nearest panel by centroid distance so cross-panel/floating bubbles
            // stay in natural reading position instead of being dumped at the end of the page.
            const Point2f bc = computeMaskCentroid(det);
            int nearest_panel_id = panels.front().id;
            double best_dist_sq = std::numeric_limits<double>::infinity();
            for (const auto& panel : panels) {
                const double dx = static_cast<double>(bc.x - panel.bbox.cx());
                const double dy = static_cast<double>(bc.y - panel.bbox.cy());
                const double d2 = dx * dx + dy * dy;
                if (d2 < best_dist_sq) {
                    best_dist_sq = d2;
                    nearest_panel_id = panel.id;
                }
            }
            det.panel_id = nearest_panel_id;
            det.is_cross_panel = true;
        }
    }
}

void sortReadingOrder(
    std::vector<PanelDetection>& panels,
    std::vector<BubbleDetection>& detections,
    ReadingDirection direction,
    int imageWidth,
    int imageHeight) {
    const bool is_rtl_spread =
        (direction == ReadingDirection::RTL) &&
        (imageWidth > 0) && (imageHeight > 0) &&
        (static_cast<double>(imageWidth) > static_cast<double>(imageHeight) * 1.25);
    const float spread_mid_x = static_cast<float>(imageWidth) * 0.5f;

    // 1. Sort panels via cycle-safe DAG topological sort (with RTL double-page spread split).
    if (!panels.empty()) {
        auto sortPanelSubset = [&](const std::vector<size_t>& subset_indices) {
            std::vector<DagNode> panel_nodes;
            panel_nodes.reserve(subset_indices.size());
            for (size_t idx : subset_indices) {
                panel_nodes.push_back(DagNode{
                    idx,
                    panels[idx].bbox,
                    Point2f{panels[idx].bbox.cx(), panels[idx].bbox.cy()}
                });
            }
            const std::vector<size_t> local_order = topologicalSortDag(panel_nodes, direction);
            std::vector<size_t> out;
            out.reserve(local_order.size());
            for (size_t k : local_order) {
                out.push_back(subset_indices[k]);
            }
            return out;
        };

        std::vector<size_t> panel_order;
        panel_order.reserve(panels.size());
        if (is_rtl_spread) {
            std::vector<size_t> right_panels;
            std::vector<size_t> left_panels;
            for (size_t i = 0; i < panels.size(); ++i) {
                if (panels[i].bbox.cx() >= spread_mid_x) {
                    right_panels.push_back(i);
                } else {
                    left_panels.push_back(i);
                }
            }
            auto right_sorted = sortPanelSubset(right_panels);
            auto left_sorted = sortPanelSubset(left_panels);
            panel_order.insert(panel_order.end(), right_sorted.begin(), right_sorted.end());
            panel_order.insert(panel_order.end(), left_sorted.begin(), left_sorted.end());
        } else {
            std::vector<size_t> all_panels(panels.size());
            std::iota(all_panels.begin(), all_panels.end(), size_t{0});
            panel_order = sortPanelSubset(all_panels);
        }

        std::vector<PanelDetection> sorted_panels;
        sorted_panels.reserve(panels.size());
        for (size_t rank = 0; rank < panel_order.size(); ++rank) {
            PanelDetection p = std::move(panels[panel_order[rank]]);
            p.reading_order = static_cast<int>(rank);
            sorted_panels.push_back(std::move(p));
        }
        panels = std::move(sorted_panels);
    }

    if (detections.empty()) {
        return;
    }

    // 2. Partition detections by panel_id.
    std::unordered_map<int, std::vector<size_t>> by_panel;
    std::vector<size_t> unassociated;
    for (size_t i = 0; i < detections.size(); ++i) {
        if (detections[i].panel_id >= 0) {
            by_panel[detections[i].panel_id].push_back(i);
        } else {
            unassociated.push_back(i);
        }
    }

    auto sortGroup = [&detections, direction](const std::vector<size_t>& indices) {
        std::vector<DagNode> nodes;
        nodes.reserve(indices.size());
        for (size_t idx : indices) {
            nodes.push_back(DagNode{
                idx,
                detections[idx].bbox,
                computeMaskCentroid(detections[idx])
            });
        }
        const std::vector<size_t> local_order = topologicalSortDag(nodes, direction);
        std::vector<size_t> result;
        result.reserve(local_order.size());
        for (size_t k : local_order) {
            result.push_back(indices[k]);
        }
        return result;
    };

    std::vector<size_t> final_indices;
    final_indices.reserve(detections.size());

    // Emit detections panel-by-panel in sorted panel reading_order.
    for (const auto& panel : panels) {
        auto it = by_panel.find(panel.id);
        if (it != by_panel.end()) {
            auto sorted_group = sortGroup(it->second);
            final_indices.insert(final_indices.end(), sorted_group.begin(), sorted_group.end());
            by_panel.erase(it);
        }
    }

    // Fallback for any panel_id not present in `panels`.
    for (const auto& kv : by_panel) {
        auto sorted_group = sortGroup(kv.second);
        final_indices.insert(final_indices.end(), sorted_group.begin(), sorted_group.end());
    }

    // Order unassociated bubbles (panel-less pages), respecting RTL double-page spreads.
    if (!unassociated.empty()) {
        if (is_rtl_spread) {
            std::vector<size_t> right_unassoc;
            std::vector<size_t> left_unassoc;
            for (size_t idx : unassociated) {
                if (computeMaskCentroid(detections[idx]).x >= spread_mid_x) {
                    right_unassoc.push_back(idx);
                } else {
                    left_unassoc.push_back(idx);
                }
            }
            auto sorted_right = sortGroup(right_unassoc);
            auto sorted_left = sortGroup(left_unassoc);
            final_indices.insert(final_indices.end(), sorted_right.begin(), sorted_right.end());
            final_indices.insert(final_indices.end(), sorted_left.begin(), sorted_left.end());
        } else {
            auto sorted_unassoc = sortGroup(unassociated);
            final_indices.insert(final_indices.end(), sorted_unassoc.begin(), sorted_unassoc.end());
        }
    }

    std::vector<BubbleDetection> sorted_detections;
    sorted_detections.reserve(detections.size());
    for (size_t rank = 0; rank < final_indices.size(); ++rank) {
        BubbleDetection d = std::move(detections[final_indices[rank]]);
        d.reading_order = static_cast<int>(rank);
        sorted_detections.push_back(std::move(d));
    }
    detections = std::move(sorted_detections);
}

void runGeometryPostproc(
    PageDetectionResult& result,
    const DetectorConfig& config,
    const uint8_t* rgbData) {
    filterSfxAndMicroArtifacts(result.detections, result.image_width, result.image_height, config);

    // #16: Anisotropic DBSCAN + Bresenham Line-of-Sight barrier merging for fragmented
    // BorderlessDialogue / TextRegion detections.
    mergeFragmentedTextRegionsDBSCAN(
        result.detections,
        rgbData,
        result.image_width,
        result.image_height,
        result.reading_direction);

    // #2: Radon/Hough white/black gutter panel fallback when neural detector provides no panels.
    if (result.panels.empty() && rgbData != nullptr &&
        result.image_width >= 64 && result.image_height >= 64) {
        result.panels = detectPanelsRadonHough(rgbData, result.image_width, result.image_height);
    }

    // Multi-Cluster Otsu Waist-Cutting:
    // If a single merged mask (e.g., figure-8 or conjoined double-lobe balloon) encloses >= 2
    // distinct Otsu ink clusters separated by a pinched waist, split it into separate lobes.
    if (config.enable_waist_cut && rgbData != nullptr &&
        result.image_width >= 64 && result.image_height >= 64) {
        std::vector<BubbleDetection> waist_split;
        waist_split.reserve(result.detections.size() + 4);

        auto lumaPx = [rgbData, w = result.image_width, h = result.image_height](int x, int y) noexcept -> int {
            const int cx = std::clamp(x, 0, w - 1);
            const int cy = std::clamp(y, 0, h - 1);
            const size_t off = (static_cast<size_t>(cy) * static_cast<size_t>(w) + static_cast<size_t>(cx)) * 3ULL;
            return (77 * static_cast<int>(rgbData[off]) +
                    150 * static_cast<int>(rgbData[off + 1]) +
                    29 * static_cast<int>(rgbData[off + 2])) >> 8;
        };

        for (auto& det : result.detections) {
            const float bw = det.bbox.width();
            const float bh = det.bbox.height();
            if (!is_dialogue_class(det.class_id) || det.mask.empty() ||
                std::max(bw, bh) < 95.0f || std::min(bw, bh) < 36.0f) {
                waist_split.push_back(std::move(det));
                continue;
            }

            const int mw = det.mask.width;
            const int mh = det.mask.height;
            const bool horiz_major = (mw >= mh);
            const int major_len = horiz_major ? mw : mh;
            const int minor_len = horiz_major ? mh : mw;
            if (major_len < 64 || static_cast<float>(major_len) / static_cast<float>(std::max(1, minor_len)) < 1.35f) {
                waist_split.push_back(std::move(det));
                continue;
            }

            // Compute mask cross-section profile along the major axis
            std::vector<int> profile(static_cast<size_t>(major_len), 0);
            for (int i = 0; i < major_len; ++i) {
                int cnt = 0;
                for (int j = 0; j < minor_len; ++j) {
                    const int mx = horiz_major ? i : j;
                    const int my = horiz_major ? j : i;
                    if (det.mask.data[static_cast<size_t>(my) * static_cast<size_t>(mw) + static_cast<size_t>(mx)] != 0) {
                        ++cnt;
                    }
                }
                profile[static_cast<size_t>(i)] = cnt;
            }

            // Search for a pinched waist in the central 25%..75% band
            const int s0 = major_len / 4;
            const int s1 = (major_len * 3) / 4;
            int min_idx = -1;
            int min_val = minor_len + 1;
            for (int i = s0; i <= s1; ++i) {
                if (profile[static_cast<size_t>(i)] < min_val) {
                    min_val = profile[static_cast<size_t>(i)];
                    min_idx = i;
                }
            }
            int left_peak = 0, right_peak = 0;
            for (int i = 0; i < min_idx; ++i) left_peak = std::max(left_peak, profile[static_cast<size_t>(i)]);
            for (int i = min_idx + 1; i < major_len; ++i) right_peak = std::max(right_peak, profile[static_cast<size_t>(i)]);
            const int min_peak = std::min(left_peak, right_peak);

            bool do_split = false;
            if (min_idx > 12 && min_idx + 12 < major_len && min_peak >= 24 &&
                static_cast<float>(min_val) <= 0.64f * static_cast<float>(min_peak)) {
                // Verify both lobes contain distinct text ink clusters
                auto lobeHasInk = [&](int a0, int a1) -> bool {
                    std::array<int, 256> hst{};
                    int tot = 0;
                    for (int i = a0; i < a1; i += 2) {
                        for (int j = 0; j < minor_len; j += 2) {
                            const int mx = horiz_major ? i : j;
                            const int my = horiz_major ? j : i;
                            if (det.mask.data[static_cast<size_t>(my) * static_cast<size_t>(mw) + static_cast<size_t>(mx)] == 0) continue;
                            ++hst[static_cast<size_t>(lumaPx(det.mask.offset_x + mx, det.mask.offset_y + my))];
                            ++tot;
                        }
                    }
                    if (tot < 20) return false;
                    int acc = 0, med = 240;
                    for (int v = 0; v < 256; ++v) { acc += hst[static_cast<size_t>(v)]; if (acc >= tot / 2) { med = v; break; } }
                    int ink = 0;
                    for (int v = 0; v < 256; ++v) {
                        if (std::abs(v - med) >= 40) ink += hst[static_cast<size_t>(v)];
                    }
                    return (static_cast<float>(ink) / static_cast<float>(tot)) >= 0.012f;
                };
                if (lobeHasInk(0, min_idx) && lobeHasInk(min_idx + 1, major_len)) {
                    do_split = true;
                }
            }

            if (!do_split) {
                waist_split.push_back(std::move(det));
                continue;
            }

            // Split into two separate lobe detections at `min_idx`
            for (int side = 0; side < 2; ++side) {
                const int a0 = (side == 0) ? 0 : min_idx;
                const int a1 = (side == 0) ? min_idx : major_len;
                const int lx1 = horiz_major ? a0 : 0;
                const int lx2 = horiz_major ? a1 : mw;
                const int ly1 = horiz_major ? 0 : a0;
                const int ly2 = horiz_major ? mh : a1;
                const int cw = lx2 - lx1;
                const int ch = ly2 - ly1;
                if (cw < 12 || ch < 12) continue;

                BubbleDetection child = det;
                child.mask.offset_x = det.mask.offset_x + lx1;
                child.mask.offset_y = det.mask.offset_y + ly1;
                child.mask.width = cw;
                child.mask.height = ch;
                child.mask.data.assign(static_cast<size_t>(cw) * static_cast<size_t>(ch), 0);
                double area_px = 0.0;
                for (int cy = 0; cy < ch; ++cy) {
                    const size_t srow = static_cast<size_t>(ly1 + cy) * static_cast<size_t>(mw);
                    const size_t drow = static_cast<size_t>(cy) * static_cast<size_t>(cw);
                    for (int cx = 0; cx < cw; ++cx) {
                        const uint8_t v = det.mask.data[srow + static_cast<size_t>(lx1 + cx)];
                        if (v != 0) {
                            child.mask.data[drow + static_cast<size_t>(cx)] = 255;
                            area_px += 1.0;
                        }
                    }
                }
                child.mask.area_px = area_px;
                child.mask.polygon.clear();
                child.room_polygon.clear();
                child.bbox = BBox{
                    static_cast<float>(child.mask.offset_x),
                    static_cast<float>(child.mask.offset_y),
                    static_cast<float>(child.mask.offset_x + cw),
                    static_cast<float>(child.mask.offset_y + ch)
                };
                child.bbox_norm = BBox{
                    child.bbox.x1 / static_cast<float>(result.image_width),
                    child.bbox.y1 / static_cast<float>(result.image_height),
                    child.bbox.x2 / static_cast<float>(result.image_width),
                    child.bbox.y2 / static_cast<float>(result.image_height)
                };
                waist_split.push_back(std::move(child));
            }
        }
        result.detections = std::move(waist_split);
    }

    // Only compute mask-inscribed safe_bbox when the backend produces solid interior
    // bubble masks (YOLO11m-Seg). RF-DETR-Seg / Legacy CTD store thin text-stroke
    // inpainting masks in `det.mask`, so running largest-inscribed-rectangle over them
    // would collapse `safe_bbox` to a tiny stroke fragment.
    const bool has_solid_bubble_mask =
        (result.runtime_meta.backend == BackendType::Yolo11Seg);
    for (auto& det : result.detections) {
        if (has_solid_bubble_mask && !det.mask.empty()) {
            det.safe_bbox = computeSafeBBox(det.bbox, det.mask);
        } else if (!det.safe_bbox.is_valid()) {
            const float bw = det.bbox.width();
            const float bh = det.bbox.height();
            const float pad_x = bw * 0.08f;
            const float pad_y = bh * 0.08f;
            BBox inset{
                det.bbox.x1 + pad_x,
                det.bbox.y1 + pad_y,
                det.bbox.x2 - pad_x,
                det.bbox.y2 - pad_y
            };
            det.safe_bbox = inset.is_valid() ? inset : det.bbox;
        }

        // Ultra-Narrow Vertical Narration Strips & Capsule Boxes:
        // Scale wall inset proportionally: wall_inset = clamp(round(0.10 * min(w, h)), 2, 6)
        const float min_dim = std::min(det.bbox.width(), det.bbox.height());
        const float wall_inset = static_cast<float>(
            std::clamp(static_cast<int>(std::lround(0.10f * min_dim)), 2, 6));
        const float lim_x1 = det.bbox.x1 + wall_inset;
        const float lim_y1 = det.bbox.y1 + wall_inset;
        const float lim_x2 = det.bbox.x2 - wall_inset;
        const float lim_y2 = det.bbox.y2 - wall_inset;
        if (lim_x2 > lim_x1 && lim_y2 > lim_y1) {
            BBox clamped{
                std::clamp(det.safe_bbox.x1, lim_x1, lim_x2 - 1.0f),
                std::clamp(det.safe_bbox.y1, lim_y1, lim_y2 - 1.0f),
                std::clamp(det.safe_bbox.x2, lim_x1 + 1.0f, lim_x2),
                std::clamp(det.safe_bbox.y2, lim_y1 + 1.0f, lim_y2)
            };
            if (clamped.is_valid()) {
                det.safe_bbox = clamped;
            }
        }
    }

    // Contour & Polygon Hardening for Extreme Balloon Shapes:
    //   1) Invoke cv_geometry computePageRoomPolygons (with waist-cut watershed) for any
    //      rescued / waist-cut detections missing room_polygon.
    //   2) Apply Dashed/Dotted Whisper border closing (L_inf r=5), Cut-to-Frame / Panel-Edge
    //      boundary closure, Sunburst Radial-Ray Stripping (L_inf opening r=3..4), inverted
    //      dark-bubble polarity support, and proportional narrow-strip wall_inset.
    if (rgbData != nullptr && result.image_width >= 16 && result.image_height >= 16 && !result.detections.empty()) {
        const int img_w = result.image_width;
        const int img_h = result.image_height;

        bool any_missing_room = false;
        for (const auto& det : result.detections) {
            if (is_dialogue_class(det.class_id) && det.room_polygon.size() < 4) {
                any_missing_room = true;
                break;
            }
        }
        if (any_missing_room) {
            std::vector<RoomSeedBlock> seeds;
            std::vector<RectI> bubble_rects;
            seeds.reserve(result.detections.size());
            bubble_rects.reserve(result.detections.size());
            for (size_t i = 0; i < result.detections.size(); ++i) {
                const auto& d = result.detections[i];
                const BBox& core = d.safe_bbox.is_valid() ? d.safe_bbox : d.bbox;
                RoomSeedBlock seed;
                seed.block_index = static_cast<int>(i);
                seed.bbox = RectI{
                    static_cast<int>(std::floor(core.x1)),
                    static_cast<int>(std::floor(core.y1)),
                    static_cast<int>(std::ceil(core.x2)),
                    static_cast<int>(std::ceil(core.y2))
                }.clamped(img_w, img_h);
                seeds.push_back(seed);
                const RectI fr = RectI{
                    static_cast<int>(std::floor(d.bbox.x1)),
                    static_cast<int>(std::floor(d.bbox.y1)),
                    static_cast<int>(std::ceil(d.bbox.x2)),
                    static_cast<int>(std::ceil(d.bbox.y2))
                }.clamped(img_w, img_h);
                if (!fr.empty()) bubble_rects.push_back(fr);
            }
            const auto room_polys = computePageRoomPolygons(
                rgbData, img_w, img_h, seeds, bubble_rects, nullptr, config.enable_waist_cut);
            for (size_t i = 0; i < result.detections.size() && i < room_polys.size(); ++i) {
                if (result.detections[i].room_polygon.size() < 4 && room_polys[i].size() >= 4) {
                    result.detections[i].room_polygon = room_polys[i];
                }
            }
        }

        auto lumaAt = [rgbData, img_w, img_h](int x, int y) noexcept -> int {
            const int cx = std::clamp(x, 0, img_w - 1);
            const int cy = std::clamp(y, 0, img_h - 1);
            const size_t off = (static_cast<size_t>(cy) * static_cast<size_t>(img_w) + static_cast<size_t>(cx)) * 3ULL;
            return (77 * static_cast<int>(rgbData[off]) +
                    150 * static_cast<int>(rgbData[off + 1]) +
                    29 * static_cast<int>(rgbData[off + 2])) >> 8;
        };

        auto morphLInf = [](const std::vector<uint8_t>& src, int w, int h, int r, bool is_dilate) -> std::vector<uint8_t> {
            const size_t tot = static_cast<size_t>(w) * static_cast<size_t>(h);
            std::vector<uint8_t> tmp(tot, 0), dst(tot, 0);
            if (r <= 0 || w <= 0 || h <= 0) return src;
            const int need = 2 * r + 1;
            // Horizontal pass
            for (int y = 0; y < h; ++y) {
                const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w);
                int cnt = 0;
                const int init_hi = std::min(w - 1, r);
                for (int x = 0; x <= init_hi; ++x) cnt += (src[row + static_cast<size_t>(x)] != 0) ? 1 : 0;
                for (int x = 0; x < w; ++x) {
                    if (is_dilate) {
                        if (cnt > 0) tmp[row + static_cast<size_t>(x)] = 1;
                    } else {
                        if (x >= r && x + r < w && cnt == need) tmp[row + static_cast<size_t>(x)] = 1;
                    }
                    const int ox = x - r;
                    const int ix = x + r + 1;
                    if (ox >= 0 && src[row + static_cast<size_t>(ox)] != 0) --cnt;
                    if (ix < w && src[row + static_cast<size_t>(ix)] != 0) ++cnt;
                }
            }
            // Vertical pass
            for (int x = 0; x < w; ++x) {
                int cnt = 0;
                const int init_hi = std::min(h - 1, r);
                for (int y = 0; y <= init_hi; ++y) {
                    cnt += (tmp[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] != 0) ? 1 : 0;
                }
                for (int y = 0; y < h; ++y) {
                    if (is_dilate) {
                        if (cnt > 0) dst[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] = 1;
                    } else {
                        if (y >= r && y + r < h && cnt == need) {
                            dst[static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)] = 1;
                        }
                    }
                    const int oy = y - r;
                    const int iy = y + r + 1;
                    if (oy >= 0 && tmp[static_cast<size_t>(oy) * static_cast<size_t>(w) + static_cast<size_t>(x)] != 0) --cnt;
                    if (iy < h && tmp[static_cast<size_t>(iy) * static_cast<size_t>(w) + static_cast<size_t>(x)] != 0) ++cnt;
                }
            }
            return dst;
        };

        auto extractContourPoly = [](const std::vector<uint8_t>& bin, int w, int h, int off_x, int off_y) -> std::vector<Point2f> {
            std::vector<Point2f> left_edge, right_edge;
            const int step = std::max(1, h / 14);
            for (int y = 0; y < h; y += step) {
                const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w);
                int lx = -1, rx = -1;
                for (int x = 0; x < w; ++x) {
                    if (bin[row + static_cast<size_t>(x)] != 0) {
                        if (lx < 0) lx = x;
                        rx = x;
                    }
                }
                if (lx >= 0) {
                    left_edge.push_back(Point2f{static_cast<float>(off_x + lx), static_cast<float>(off_y + y)});
                    if (rx > lx) {
                        right_edge.push_back(Point2f{static_cast<float>(off_x + rx), static_cast<float>(off_y + y)});
                    }
                }
            }
            std::vector<Point2f> poly;
            poly.reserve(left_edge.size() + right_edge.size());
            for (const auto& p : left_edge) poly.push_back(p);
            for (auto it = right_edge.rbegin(); it != right_edge.rend(); ++it) poly.push_back(*it);
            return poly;
        };

        for (auto& det : result.detections) {
            if (!is_dialogue_class(det.class_id) || !det.bbox.is_valid()) continue;

            const int rx1 = std::clamp(static_cast<int>(std::floor(det.bbox.x1)), 0, img_w - 1);
            const int ry1 = std::clamp(static_cast<int>(std::floor(det.bbox.y1)), 0, img_h - 1);
            const int rx2 = std::clamp(static_cast<int>(std::ceil(det.bbox.x2)), rx1 + 1, img_w);
            const int ry2 = std::clamp(static_cast<int>(std::ceil(det.bbox.y2)), ry1 + 1, img_h);
            const int rw = rx2 - rx1;
            const int rh = ry2 - ry1;
            if (rw < 12 || rh < 12 || static_cast<int64_t>(rw) * static_cast<int64_t>(rh) > 900000) {
                continue;
            }

            // Compute interior fill polarity
            std::array<int, 256> hist{};
            const int ix1 = rx1 + std::min(rw / 5, 10);
            const int iy1 = ry1 + std::min(rh / 5, 10);
            const int ix2 = std::max(ix1 + 1, rx2 - std::min(rw / 5, 10));
            const int iy2 = std::max(iy1 + 1, ry2 - std::min(rh / 5, 10));
            int icnt = 0;
            for (int y = iy1; y < iy2; y += 2) {
                for (int x = ix1; x < ix2; x += 2) {
                    ++hist[static_cast<size_t>(lumaAt(x, y))];
                    ++icnt;
                }
            }
            int bg_med = 240;
            if (icnt > 0) {
                int acc = 0;
                for (int v = 0; v < 256; ++v) {
                    acc += hist[static_cast<size_t>(v)];
                    if (acc >= icnt / 2) { bg_med = v; break; }
                }
            }

            const bool is_dark_bubble = (bg_med < 85);
            const bool touches_frame_edge = (rx1 <= 2 || ry1 <= 2 || rx2 >= img_w - 2 || ry2 >= img_h - 2);
            const bool is_narrow_strip = (std::min(rw, rh) <= 60 && std::max(rw, rh) >= 2 * std::min(rw, rh));
            const bool needs_hardening =
                (det.room_polygon.size() < 4) || is_dark_bubble || touches_frame_edge || is_narrow_strip ||
                det.class_id == ClassId::WhisperBubble || det.class_id == ClassId::ShoutBubble ||
                det.class_id == ClassId::ThoughtBubble || det.class_id == ClassId::NarrationBox ||
                det.class_id == ClassId::BorderlessDialogue;

            if (!needs_hardening) continue;

            const size_t rtot = static_cast<size_t>(rw) * static_cast<size_t>(rh);
            const int wall_inset = std::clamp(static_cast<int>(std::lround(0.10f * static_cast<float>(std::min(rw, rh)))), 2, 6);

            // Build interior mask:
            //  - If det.mask exists, start from it; otherwise build polarity-matched core with
            //    dashed-border closing (radius = 5px) and cut-to-frame / panel-edge closure.
            std::vector<uint8_t> core_mask(rtot, 0);
            int core_cnt = 0;

            if (!det.mask.empty() && det.mask.width == rw && det.mask.height == rh &&
                det.mask.data.size() >= rtot) {
                for (size_t i = 0; i < rtot; ++i) {
                    if (det.mask.data[i] != 0) {
                        core_mask[i] = 1;
                        ++core_cnt;
                    }
                }
            } else {
                // Build exterior border contour map and apply L_inf closing (r = 5px) to bridge dashed/dotted outlines
                std::vector<uint8_t> border_map(rtot, 0);
                for (int y = 0; y < rh; ++y) {
                    const size_t row = static_cast<size_t>(y) * static_cast<size_t>(rw);
                    for (int x = 0; x < rw; ++x) {
                        const int lum = lumaAt(rx1 + x, ry1 + y);
                        // Exterior border: contrasts strongly with interior fill
                        if (is_dark_bubble) {
                            if (lum > 110) border_map[row + static_cast<size_t>(x)] = 1;
                        } else if (bg_med >= 210) {
                            if (lum < 175) border_map[row + static_cast<size_t>(x)] = 1;
                        }
                    }
                }
                // Bridge dashed/dotted whisper outlines with L_inf closing radius = 5px
                const int close_r = std::min(5, std::max(1, std::min(rw, rh) / 8));
                std::vector<uint8_t> border_closed = morphLInf(
                    morphLInf(border_map, rw, rh, close_r, /*is_dilate=*/true),
                    rw, rh, close_r, /*is_dilate=*/false);

                // Flood-fill exterior from non-page/non-panel-boundary ROI edges; treat the 4
                // page boundaries as closed contour walls so cut-to-frame balloons stay closed.
                std::vector<uint8_t> exterior(rtot, 0);
                std::vector<int> q;
                q.reserve(static_cast<size_t>(2 * (rw + rh)));
                auto pushExt = [&](int x, int y) {
                    const int idx = y * rw + x;
                    if (!exterior[static_cast<size_t>(idx)] && !border_closed[static_cast<size_t>(idx)]) {
                        exterior[static_cast<size_t>(idx)] = 1;
                        q.push_back(idx);
                    }
                };
                if (ry1 > 2) for (int x = 0; x < rw; ++x) pushExt(x, 0);
                if (ry2 < img_h - 2) for (int x = 0; x < rw; ++x) pushExt(x, rh - 1);
                if (rx1 > 2) for (int y = 0; y < rh; ++y) pushExt(0, y);
                if (rx2 < img_w - 2) for (int y = 0; y < rh; ++y) pushExt(rw - 1, y);

                size_t head = 0;
                while (head < q.size()) {
                    const int cur = q[head++];
                    const int cx = cur % rw;
                    const int cy = cur / rw;
                    if (cx > 0) pushExt(cx - 1, cy);
                    if (cx + 1 < rw) pushExt(cx + 1, cy);
                    if (cy > 0) pushExt(cx, cy - 1);
                    if (cy + 1 < rh) pushExt(cx, cy + 1);
                }

                for (size_t i = 0; i < rtot; ++i) {
                    if (!exterior[i]) {
                        core_mask[i] = 1;
                        ++core_cnt;
                    }
                }
            }

            // Fallback to clean inset rectangle if borderless/open background leaked
            if (core_cnt < static_cast<int>(0.15 * static_cast<double>(rtot))) {
                const float x1 = det.bbox.x1 + static_cast<float>(wall_inset);
                const float y1 = det.bbox.y1 + static_cast<float>(wall_inset);
                const float x2 = det.bbox.x2 - static_cast<float>(wall_inset);
                const float y2 = det.bbox.y2 - static_cast<float>(wall_inset);
                if (x2 > x1 + 2.0f && y2 > y1 + 2.0f) {
                    det.room_polygon = {
                        Point2f{x1, y1}, Point2f{x2, y1},
                        Point2f{x2, y2}, Point2f{x1, y2}
                    };
                }
                continue;
            }

            // Sunburst Radial-Ray Stripping: L_inf morphological opening (radius 3-4px)
            // strips thin outward radial rays so translated text stays inside the clean central core.
            const float fill_ratio = static_cast<float>(core_cnt) / static_cast<float>(rtot);
            if (std::min(rw, rh) >= 48 && fill_ratio < 0.75f) {
                const int open_r = std::clamp(std::min(rw, rh) / 18, 3, 4);
                std::vector<uint8_t> opened = morphLInf(
                    morphLInf(core_mask, rw, rh, open_r, /*is_dilate=*/false),
                    rw, rh, open_r, /*is_dilate=*/true);
                int open_cnt = 0;
                for (uint8_t v : opened) open_cnt += (v != 0) ? 1 : 0;
                if (open_cnt >= static_cast<int>(0.22f * static_cast<float>(core_cnt))) {
                    core_mask = std::move(opened);
                    core_cnt = open_cnt;
                }
            }

            // Apply proportional wall_inset erosion (clamped so narrow strips never collapse)
            const int er = std::min(wall_inset, std::max(1, std::min(rw, rh) / 6));
            std::vector<uint8_t> inset_mask = morphLInf(core_mask, rw, rh, er, /*is_dilate=*/false);
            int inset_cnt = 0;
            for (uint8_t v : inset_mask) inset_cnt += (v != 0) ? 1 : 0;
            const std::vector<uint8_t>& final_core = (inset_cnt >= 16) ? inset_mask : core_mask;

            auto poly = extractContourPoly(final_core, rw, rh, rx1, ry1);
            if (poly.size() >= 4) {
                det.room_polygon = std::move(poly);
            } else if (det.room_polygon.size() < 4) {
                const float x1 = det.safe_bbox.x1;
                const float y1 = det.safe_bbox.y1;
                const float x2 = det.safe_bbox.x2;
                const float y2 = det.safe_bbox.y2;
                det.room_polygon = {
                    Point2f{x1, y1}, Point2f{x2, y1},
                    Point2f{x2, y2}, Point2f{x1, y2}
                };
            }
        }
    }

    associateBubblesWithPanels(result.detections, result.panels);
    sortReadingOrder(
        result.panels,
        result.detections,
        result.reading_direction,
        result.image_width,
        result.image_height);
}

std::vector<uint8_t> buildTextStrokeInpaintMask(
    const uint8_t* rgbImage,
    int width,
    int height,
    const std::vector<BubbleDetection>& detections,
    const std::vector<uint8_t>* optionalCtdStrokeMask) {
    if (!rgbImage || width <= 0 || height <= 0) {
        return {};
    }

    const size_t total = static_cast<size_t>(width) * static_cast<size_t>(height);
    std::vector<uint8_t> out_mask(total, 0);

    auto lumaAt = [rgbImage, width, height](int x, int y) noexcept -> int {
        const int cx = std::clamp(x, 0, width - 1);
        const int cy = std::clamp(y, 0, height - 1);
        const size_t off = (static_cast<size_t>(cy) * static_cast<size_t>(width) + static_cast<size_t>(cx)) * 3ULL;
        const int r = rgbImage[off + 0];
        const int g = rgbImage[off + 1];
        const int b = rgbImage[off + 2];
        return (299 * r + 587 * g + 114 * b + 500) / 1000;
    };

    static constexpr int kDx[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static constexpr int kDy[8] = {-1, -1, -1, 0, 0, 1, 1, 1};

    for (const auto& det : detections) {
        if (!is_dialogue_class(det.class_id)) {
            continue;
        }
        if (!det.bbox.is_valid()) {
            continue;
        }

        const bool is_borderless = (det.class_id == ClassId::BorderlessDialogue);
        const int roi_pad = is_borderless ? 2 : 0;

        // Outer ROI spanned by det.bbox (+2px margin for BorderlessDialogue so outer strokes are never clipped)
        const int rx1 = std::clamp(static_cast<int>(std::floor(det.bbox.x1)) - roi_pad, 0, width - 1);
        const int ry1 = std::clamp(static_cast<int>(std::floor(det.bbox.y1)) - roi_pad, 0, height - 1);
        const int rx2 = std::clamp(static_cast<int>(std::ceil(det.bbox.x2)) + roi_pad, rx1 + 1, width);
        const int ry2 = std::clamp(static_cast<int>(std::ceil(det.bbox.y2)) + roi_pad, ry1 + 1, height);

        const int rw = rx2 - rx1;
        const int rh = ry2 - ry1;
        if (rw < 8 || rh < 8) {
            continue;
        }

        const size_t roi_total = static_cast<size_t>(rw) * static_cast<size_t>(rh);

        // Precompute grayscale luma across the full det.bbox ROI
        std::vector<uint8_t> roi_luma(roi_total, 255);
        for (int ly = 0; ly < rh; ++ly) {
            const int gy = ry1 + ly;
            const size_t rrow = static_cast<size_t>(ly) * static_cast<size_t>(rw);
            for (int lx = 0; lx < rw; ++lx) {
                roi_luma[rrow + static_cast<size_t>(lx)] = static_cast<uint8_t>(lumaAt(rx1 + lx, gy));
            }
        }

        // Optional bubble segmentation mask aligned to ROI
        const bool has_valid_mask =
            !det.mask.empty() &&
            det.mask.data.size() >= static_cast<size_t>(det.mask.width) * static_cast<size_t>(det.mask.height) &&
            effectiveMaskAreaPx(det) >= 0.25 * static_cast<double>(det.bbox.area());

        std::vector<uint8_t> raw_bubble_mask(roi_total, 1);
        if (has_valid_mask) {
            std::fill(raw_bubble_mask.begin(), raw_bubble_mask.end(), 0);
            for (int ly = 0; ly < rh; ++ly) {
                const int gy = ry1 + ly;
                const int my = gy - det.mask.offset_y;
                if (my < 0 || my >= det.mask.height) continue;
                const size_t mrow = static_cast<size_t>(my) * static_cast<size_t>(det.mask.width);
                const size_t rrow = static_cast<size_t>(ly) * static_cast<size_t>(rw);
                for (int lx = 0; lx < rw; ++lx) {
                    const int gx = rx1 + lx;
                    const int mx = gx - det.mask.offset_x;
                    if (mx < 0 || mx >= det.mask.width) continue;
                    if (det.mask.data[mrow + static_cast<size_t>(mx)] != 0) {
                        raw_bubble_mask[rrow + static_cast<size_t>(lx)] = 1;
                    }
                }
            }
        }

        // Pre-estimate interior background median so dark/colored boxes (bg_median < 120)
        // never get flood-filled as "dark bubble walls" and skipped.
        int prelim_bg_median = 255;
        {
            std::array<int, 256> phist{};
            int pcnt = 0;
            const int px1 = std::min(rw - 1, rw / 5);
            const int py1 = std::min(rh - 1, rh / 5);
            const int px2 = std::max(px1 + 1, rw - rw / 5);
            const int py2 = std::max(py1 + 1, rh - rh / 5);
            for (int ly = py1; ly < py2; ++ly) {
                const size_t rrow = static_cast<size_t>(ly) * static_cast<size_t>(rw);
                for (int lx = px1; lx < px2; ++lx) {
                    ++phist[roi_luma[rrow + static_cast<size_t>(lx)]];
                    ++pcnt;
                }
            }
            if (pcnt > 0) {
                int acc = 0;
                const int half_p = pcnt / 2;
                for (int b = 0; b < 256; ++b) {
                    acc += phist[static_cast<size_t>(b)];
                    if (acc >= half_p) {
                        prelim_bg_median = b;
                        break;
                    }
                }
            }
        }
        const bool is_dark_or_colored_box = (prelim_bg_median < 120);

        // 1. True Outer Bubble-Wall Protection:
        //    For light bubbles, run an 8-connected flood-fill on dark pixels (luma < 170) seeded from
        //    the outer perimeter of det.bbox (and dark pixels outside raw_bubble_mask if valid).
        //    For dark/colored boxes (prelim_bg_median < 120), skip dark wall flood-fill so the dark
        //    interior is never shielded from white-text erasure.
        std::vector<uint8_t> wall_core(roi_total, 0);
        std::vector<int> wall_queue;
        wall_queue.reserve(static_cast<size_t>(2 * (rw + rh)));

        auto seed_wall = [&](int lx, int ly) {
            const size_t idx = static_cast<size_t>(ly) * static_cast<size_t>(rw) + static_cast<size_t>(lx);
            if (!wall_core[idx] && roi_luma[idx] < 170) {
                wall_core[idx] = 1;
                wall_queue.push_back(static_cast<int>(idx));
            }
        };

        // For BorderlessDialogue (floating text with NO bubble border), apply 0px inward wall erosion
        // so outer character strokes and white-text black outlines are never clipped.
        if (!is_dark_or_colored_box && !is_borderless) {
            for (int lx = 0; lx < rw; ++lx) {
                seed_wall(lx, 0);
                seed_wall(lx, rh - 1);
            }
            for (int ly = 0; ly < rh; ++ly) {
                seed_wall(0, ly);
                seed_wall(rw - 1, ly);
            }
            if (has_valid_mask) {
                for (int ly = 0; ly < rh; ++ly) {
                    const size_t rrow = static_cast<size_t>(ly) * static_cast<size_t>(rw);
                    for (int lx = 0; lx < rw; ++lx) {
                        if (raw_bubble_mask[rrow + static_cast<size_t>(lx)] == 0) {
                            seed_wall(lx, ly);
                        }
                    }
                }
            }

            size_t wq_head = 0;
            while (wq_head < wall_queue.size()) {
                const int cur = wall_queue[wq_head++];
                const int cx = cur % rw;
                const int cy = cur / rw;
                for (int k = 0; k < 8; ++k) {
                    const int nx = cx + kDx[k];
                    const int ny = cy + kDy[k];
                    if (nx < 0 || nx >= rw || ny < 0 || ny >= rh) continue;
                    seed_wall(nx, ny);
                }
            }
        }

        // Dilate wall_core by 2px (circular radius=2) into `protected_wall`
        std::vector<uint8_t> protected_wall(roi_total, 0);
        for (int ly = 0; ly < rh; ++ly) {
            const size_t rrow = static_cast<size_t>(ly) * static_cast<size_t>(rw);
            for (int lx = 0; lx < rw; ++lx) {
                if (wall_core[rrow + static_cast<size_t>(lx)] == 0) continue;
                for (int dy = -2; dy <= 2; ++dy) {
                    const int ny = ly + dy;
                    if (ny < 0 || ny >= rh) continue;
                    const size_t nrow = static_cast<size_t>(ny) * static_cast<size_t>(rw);
                    for (int dx = -2; dx <= 2; ++dx) {
                        if (dx * dx + dy * dy > 4) continue;
                        const int nx = lx + dx;
                        if (nx < 0 || nx >= rw) continue;
                        protected_wall[nrow + static_cast<size_t>(nx)] = 1;
                    }
                }
            }
        }
        // Also exclude the 1px ROI boundary itself from interior text erasure (container bubbles only)
        if (!is_borderless) {
            for (int lx = 0; lx < rw; ++lx) {
                protected_wall[static_cast<size_t>(lx)] = 1;
                protected_wall[static_cast<size_t>(rh - 1) * static_cast<size_t>(rw) + static_cast<size_t>(lx)] = 1;
            }
            for (int ly = 0; ly < rh; ++ly) {
                protected_wall[static_cast<size_t>(ly) * static_cast<size_t>(rw)] = 1;
                protected_wall[static_cast<size_t>(ly) * static_cast<size_t>(rw) + static_cast<size_t>(rw - 1)] = 1;
            }
        }

        // Build interior_zone = unprotected interior (and within 2px-dilated bubble mask if valid)
        std::vector<uint8_t> interior_zone(roi_total, 0);
        int zone_pixels = 0;
        for (int ly = 0; ly < rh; ++ly) {
            const size_t rrow = static_cast<size_t>(ly) * static_cast<size_t>(rw);
            for (int lx = 0; lx < rw; ++lx) {
                const size_t idx = rrow + static_cast<size_t>(lx);
                if (protected_wall[idx] != 0) continue;
                if (has_valid_mask && raw_bubble_mask[idx] == 0) {
                    bool near_mask = false;
                    for (int dy = -2; dy <= 2 && !near_mask; ++dy) {
                        const int ny = ly + dy;
                        if (ny < 0 || ny >= rh) continue;
                        const size_t nrow = static_cast<size_t>(ny) * static_cast<size_t>(rw);
                        for (int dx = -2; dx <= 2; ++dx) {
                            const int nx = lx + dx;
                            if (nx >= 0 && nx < rw && raw_bubble_mask[nrow + static_cast<size_t>(nx)] != 0) {
                                near_mask = true;
                                break;
                            }
                        }
                    }
                    if (!near_mask) continue;
                }
                interior_zone[idx] = 1;
                ++zone_pixels;
            }
        }

        if (zone_pixels < 16) {
            continue;
        }

        // 2. Compute mode/dominant background RGB (`bg_rgb`): find the most populated luminance
        //    histogram bin inside `interior_zone`, then take median RGB of pixels within +-28
        //    of that dominant bin so thick black bubble borders or dark text halos never corrupt bg_rgb.
        std::array<int, 256> hist{};
        for (size_t idx = 0; idx < roi_total; ++idx) {
            if (interior_zone[idx] == 0) continue;
            ++hist[roi_luma[idx]];
        }
        int dom_bin = 255;
        int dom_cnt = -1;
        for (int b = 0; b < 256; ++b) {
            int win_cnt = 0;
            for (int k = std::max(0, b - 4); k <= std::min(255, b + 4); ++k) {
                win_cnt += hist[static_cast<size_t>(k)];
            }
            if (win_cnt > dom_cnt) {
                dom_cnt = win_cnt;
                dom_bin = b;
            }
        }
        std::array<int, 256> r_hist{}, g_hist{}, b_hist{};
        int dom_rgb_cnt = 0;
        for (int ly = 0; ly < rh; ++ly) {
            const int gy = ry1 + ly;
            const size_t rrow = static_cast<size_t>(ly) * static_cast<size_t>(rw);
            const size_t img_row = static_cast<size_t>(gy) * static_cast<size_t>(width) * 3ULL;
            for (int lx = 0; lx < rw; ++lx) {
                const size_t idx = rrow + static_cast<size_t>(lx);
                if (interior_zone[idx] == 0) continue;
                if (std::abs(static_cast<int>(roi_luma[idx]) - dom_bin) <= 28) {
                    const size_t off = img_row + static_cast<size_t>(rx1 + lx) * 3ULL;
                    ++r_hist[rgbImage[off + 0]];
                    ++g_hist[rgbImage[off + 1]];
                    ++b_hist[rgbImage[off + 2]];
                    ++dom_rgb_cnt;
                }
            }
        }
        auto medianFromHistN = [](const std::array<int, 256>& h, int n) -> int {
            if (n <= 0) return 255;
            int acc = 0;
            const int half_p = n / 2;
            for (int b = 0; b < 256; ++b) {
                acc += h[static_cast<size_t>(b)];
                if (acc >= half_p) return b;
            }
            return 255;
        };
        const int bg_median = dom_bin;
        const int bg_med_r = (dom_rgb_cnt > 0) ? medianFromHistN(r_hist, dom_rgb_cnt) : dom_bin;
        const int bg_med_g = (dom_rgb_cnt > 0) ? medianFromHistN(g_hist, dom_rgb_cnt) : dom_bin;
        const int bg_med_b = (dom_rgb_cnt > 0) ? medianFromHistN(b_hist, dom_rgb_cnt) : dom_bin;

        // Measure background stddev using pixels within +-35 of bg_median so text ink does not inflate bg_stddev
        double bg_sum = 0.0;
        double bg_sq_sum = 0.0;
        int bg_cnt = 0;
        for (size_t idx = 0; idx < roi_total; ++idx) {
            if (interior_zone[idx] == 0) continue;
            const int lum = static_cast<int>(roi_luma[idx]);
            if (std::abs(lum - bg_median) <= 35) {
                bg_sum += static_cast<double>(lum);
                bg_sq_sum += static_cast<double>(lum) * static_cast<double>(lum);
                ++bg_cnt;
            }
        }
        double bg_stddev = 0.0;
        if (bg_cnt > 1) {
            const double mean = bg_sum / static_cast<double>(bg_cnt);
            const double var = std::max(0.0, (bg_sq_sum / static_cast<double>(bg_cnt)) - mean * mean);
            bg_stddev = std::sqrt(var);
        }
        const bool is_flat_tier1 = (bg_stddev <= 14.0);

        // 3. Mark ALL text/punctuation ink pixels inside the unprotected bubble interior using
        //    3D Euclidean RGB distance (sqrt(dR^2 + dG^2 + dB^2) > 30) from dominant `bg_rgb`
        //    (catching dark ink, white text, colored text, and dark outlines/halos), plus union
        //    any optional CTD glyph/stroke mask.
        const bool dark_bg = (bg_median < 110);
        constexpr int kRgbDistSqThresh = 30 * 30;
        std::vector<uint8_t> raw_strokes(roi_total, 0);

        for (int ly = 0; ly < rh; ++ly) {
            const int gy = ry1 + ly;
            const size_t row_off = static_cast<size_t>(ly) * static_cast<size_t>(rw);
            const size_t img_row = static_cast<size_t>(gy) * static_cast<size_t>(width) * 3ULL;
            for (int lx = 0; lx < rw; ++lx) {
                const size_t idx = row_off + static_cast<size_t>(lx);
                if (interior_zone[idx] == 0) {
                    continue;
                }
                const int gx = rx1 + lx;
                const size_t off = img_row + static_cast<size_t>(gx) * 3ULL;
                const int dr = static_cast<int>(rgbImage[off + 0]) - bg_med_r;
                const int dg = static_cast<int>(rgbImage[off + 1]) - bg_med_g;
                const int db = static_cast<int>(rgbImage[off + 2]) - bg_med_b;
                const int rgb_dist_sq = dr * dr + dg * dg + db * db;
                const int luma = static_cast<int>(roi_luma[idx]);
                bool is_stroke = (rgb_dist_sq > kRgbDistSqThresh);
                if (!is_stroke && !dark_bg && !is_borderless) {
                    is_stroke = (luma < 150);
                }
                if (!is_stroke && optionalCtdStrokeMask && optionalCtdStrokeMask->size() == total) {
                    if ((*optionalCtdStrokeMask)[static_cast<size_t>(gy) * static_cast<size_t>(width) + static_cast<size_t>(gx)] > 0) {
                        is_stroke = true;
                    }
                }
                if (is_stroke) {
                    raw_strokes[idx] = 1;
                }
            }
        }

        // 4. Tier-aware component filtering:
        //    - Inside flat/uniform bubbles (Tier 1, bg_stddev <= 14), NEVER filter out small dark
        //      components (area >= 1px) so `…`, `・`, `。`, dakuten `゛`/`゜`, and thin furigana are 100% erased.
        //    - Only filter isolated 1-2px screentone speckles on genuinely textured/halftone backgrounds.
        //    - Never drop components for touching safe_bbox/interior edges since `protected_wall` already
        //      shields the true outer bubble ink border.
        std::vector<uint8_t> clean_strokes(roi_total, 0);
        if (is_flat_tier1) {
            clean_strokes = raw_strokes;
        } else {
            std::vector<uint8_t> visited(roi_total, 0);
            std::vector<int> comp;
            std::vector<int> queue;
            for (int sy = 0; sy < rh; ++sy) {
                for (int sx = 0; sx < rw; ++sx) {
                    const size_t start = static_cast<size_t>(sy) * static_cast<size_t>(rw) + static_cast<size_t>(sx);
                    if (visited[start] || raw_strokes[start] == 0) continue;

                    comp.clear();
                    queue.clear();
                    visited[start] = 1;
                    queue.push_back(static_cast<int>(start));
                    size_t q_head = 0;
                    while (q_head < queue.size()) {
                        const int cur = queue[q_head++];
                        comp.push_back(cur);
                        const int cx = cur % rw;
                        const int cy = cur / rw;
                        for (int k = 0; k < 8; ++k) {
                            const int nx = cx + kDx[k];
                            const int ny = cy + kDy[k];
                            if (nx < 0 || nx >= rw || ny < 0 || ny >= rh) continue;
                            const size_t nidx = static_cast<size_t>(ny) * static_cast<size_t>(rw) + static_cast<size_t>(nx);
                            if (!visited[nidx] && raw_strokes[nidx] != 0) {
                                visited[nidx] = 1;
                                queue.push_back(static_cast<int>(nidx));
                            }
                        }
                    }
                    if (comp.size() <= 2) continue;
                    for (int idx : comp) {
                        clean_strokes[static_cast<size_t>(idx)] = 1;
                    }
                }
            }
        }

        // 5. Dilate clean text strokes (6px on dark backgrounds to completely cover dark outer
        //    halos around white-outlined text, 4px on light backgrounds) and subtract `protected_wall`.
        const int dilate_r = dark_bg ? 6 : 4;
        const int r2_lim = dilate_r * dilate_r + 1;
        int emitted_px = 0;
        for (int ly = 0; ly < rh; ++ly) {
            const size_t row_off = static_cast<size_t>(ly) * static_cast<size_t>(rw);
            for (int lx = 0; lx < rw; ++lx) {
                if (clean_strokes[row_off + static_cast<size_t>(lx)] == 0) {
                    continue;
                }
                for (int dy = -dilate_r; dy <= dilate_r; ++dy) {
                    const int ny = ly + dy;
                    if (ny < 0 || ny >= rh) continue;
                    const int gy = ry1 + ny;
                    const size_t nrow = static_cast<size_t>(ny) * static_cast<size_t>(rw);
                    for (int dx = -dilate_r; dx <= dilate_r; ++dx) {
                        if (dx * dx + dy * dy > r2_lim) continue;
                        const int nx = lx + dx;
                        if (nx < 0 || nx >= rw) continue;
                        if (protected_wall[nrow + static_cast<size_t>(nx)] != 0) continue;
                        const int gx = rx1 + nx;
                        if (gx < 0 || gx >= width || gy < 0 || gy >= height) continue;
                        out_mask[static_cast<size_t>(gy) * static_cast<size_t>(width) + static_cast<size_t>(gx)] = 255;
                        ++emitted_px;
                    }
                }
            }
        }

        // 6. Zero-Mask Invariant Guard: if a dialogue block produced < 16 masked pixels,
        //    run a fallback pass inside safe_bbox with RGB distance > 18 + 4px dilation
        //    so a dialogue block NEVER passes an all-zero mask to inpainter.cpp.
        if (emitted_px < 16) {
            const BBox& fb = det.safe_bbox.is_valid() ? det.safe_bbox : det.bbox;
            const int fx1 = std::clamp(static_cast<int>(std::floor(fb.x1)), rx1, rx2 - 1);
            const int fy1 = std::clamp(static_cast<int>(std::floor(fb.y1)), ry1, ry2 - 1);
            const int fx2 = std::clamp(static_cast<int>(std::ceil(fb.x2)), fx1 + 1, rx2);
            const int fy2 = std::clamp(static_cast<int>(std::ceil(fb.y2)), fy1 + 1, ry2);
            constexpr int kFallbackDistSq = 18 * 18;
            constexpr int kFbDilate = 4;
            for (int gy = fy1; gy < fy2; ++gy) {
                const size_t img_row = static_cast<size_t>(gy) * static_cast<size_t>(width) * 3ULL;
                for (int gx = fx1; gx < fx2; ++gx) {
                    const size_t off = img_row + static_cast<size_t>(gx) * 3ULL;
                    const int dr = static_cast<int>(rgbImage[off + 0]) - bg_med_r;
                    const int dg = static_cast<int>(rgbImage[off + 1]) - bg_med_g;
                    const int db = static_cast<int>(rgbImage[off + 2]) - bg_med_b;
                    if (dr * dr + dg * dg + db * db > kFallbackDistSq) {
                        for (int dy = -kFbDilate; dy <= kFbDilate; ++dy) {
                            const int ny = gy + dy;
                            if (ny < fy1 || ny >= fy2) continue;
                            for (int dx = -kFbDilate; dx <= kFbDilate; ++dx) {
                                if (dx * dx + dy * dy > kFbDilate * kFbDilate + 1) continue;
                                const int nx = gx + dx;
                                if (nx < fx1 || nx >= fx2) continue;
                                out_mask[static_cast<size_t>(ny) * static_cast<size_t>(width) + static_cast<size_t>(nx)] = 255;
                            }
                        }
                    }
                }
            }
        }
    }

    return out_mask;
}

}  // namespace vellum::detector
