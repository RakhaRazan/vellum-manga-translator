#pragma once

#include "detector_types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vellum::detector {

/// Lightweight CTD candidate passed from lazy-loaded ComicTextDetector into non-overlapping fusion.
struct CtdRawBox {
    BBox bbox;
    BBox safe_bbox;
    float confidence = 0.0f;
};

/// Result of the Anti-Damage OCR Sanity Gate for a neural-rescued BorderlessDialogue block.
struct OcrGateDecision {
    bool keep = false;
    std::string reason;
    int real_script_chars = 0;
    int total_non_ws_chars = 0;
};

/// Fuse lazy-loaded ComicTextDetector detections outside existing YOLO11m-Seg detections.
/// Keeps ONLY CTD text blocks with IoU < 0.20 and IoA (inter / ctd_area) < 0.35 against
/// all existing YOLO dialogue/text boxes (classes 0..6), emits them as
/// ClassId::BorderlessDialogue (class 5, is_neural_rescue = true) using CTD's tight
/// pixel-level text segmentation mask dilated modestly by 2-3px (scaled) to cover white outlines.
/// Returns the number of surviving BorderlessDialogue detections added to `yolo_result`.
size_t fuseCtdBorderlessRescue(
    PageDetectionResult& yolo_result,
    const std::vector<CtdRawBox>& ctd_boxes,
    const std::vector<uint8_t>& ctd_page_mask,
    const uint8_t* rgb_data,
    int width,
    int height,
    const DetectorConfig& config);

/// Anti-Damage Shield: OCR-Before-Inpaint Sanity Gate for neural-rescued BorderlessDialogue.
/// Rejects empty outputs, zero real script characters (punctuation/symbol-only),
/// single-character noise, repetitive hallucinations, and high-entropy gibberish
/// so LaMa NEVER patches non-text artwork.
OcrGateDecision evaluateNeuralRescueOcrGate(
    const std::string& text,
    float ocr_entropy,
    bool low_ocr_confidence,
    const std::string& source_lang) noexcept;

}  // namespace vellum::detector
