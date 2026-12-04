## Vellum v3.1.0

**Vellum v3.1.0** upgrades complex balloon detection and text erasure, introduces 1-click comic workflow presets, adds non-destructive Pause/Resume batch control, and streamlines the C++/React codebase following a full system audit.

---

### Downloads (Windows 10/11 x64 — Portable)

| Package | Recommended For | Notes |
| :--- | :--- | :--- |
| **`Vellum-v3.1.0-Windows-x64-Universal.zip`** | AMD, Intel, older NVIDIA GTX, or CPU-only PCs | Lightweight DirectML + CPU runtime. Zero CUDA toolkit required. |
| **`Vellum-v3.1.0-Windows-x64-CUDA.zip`** | NVIDIA RTX GPUs (RTX 20/30/40/50 series) | Self-contained CUDA runtime for maximum detection, OCR, and inpainting speed (with automatic CPU fallback). |

> Extract the `.zip` anywhere and launch **`Vellum.exe`**. Existing `settings.json`, `models/`, `fonts/`, and `series_profiles/` folders are preserved when upgrading.

---

### What's New in v3.1.0

#### Irregular Balloon Detection (`0%–100%` Hybrid Slider)
- **5-Stop `Irregular Balloon Detection` Control (`Settings → Pipeline`):** Tune detection sensitivity smoothly from `0% Off` to `100% Maximum` (default `50% Balanced`).
- **Active Hybrid Fusion (`YOLO11m-Seg` + `ComicTextDetector`):** Rescues sunbursts, spiky shout bubbles, dashed whispers, panel-edge (*cut-to-frame*) balloons, narrow vertical narration strips, and solid black inverted bubbles with zero extra VRAM.
- **Multi-Lobe Splitting & Pixel-Accurate Erasure:** Splits conjoined figure-8 bubbles into independent text rooms via waist-cutting/watershed, uses 3D RGB contrast masking to cleanly erase white-outlined text on dark/colored backgrounds without halo ghosting, and prevents right-edge character clipping on curved bubbles.

#### 7 One-Click Comic Presets (`Settings → 02 Presets`)
- Added a dedicated **Presets** tab between **Appearance** and **Pipeline** with 7 curated profiles:
  - **Manga:** `Manga · JP`, `Manga · KR`, `Manga · CN`
  - **Manhwa:** `Manhwa · KR`, `Manhwa · CN`
  - **Manhua:** `Manhua · CN`, `Manhua · KR`
- Applies optimal Pipeline, OCR, Inpainting, Translation, and Typesetting defaults in one click while strictly preserving your active LLM Provider, API keys, selected model, target language, and glossaries.

#### Non-Destructive Batch Pause & Resume
- Added **Pause / Resume** controls beside active **Running / Stop** controls across the top control bar, **Batch Series Queue** modal, and minimized floating pill—allowing active stages to finish cleanly, holding the queue without data loss, and updating the Windows Taskbar progress state.

#### System Audit Cleanup & Studio Polish
- **Wired & Fixed Controls:** Connected `auto_mask_furigana_ocr` end-to-end across settings and OCR routes, fixed a silent post-batch `ReferenceError`, deduplicated queue autosave writes, and unified LLM telemetry polling into a single flicker-free timer.
- **Leaner Pipeline:** Pruned unused and low-ROI legacy heuristics (unused SSIM/colorfulness dead functions, Perona-Malik crop blur, Criminisi/periodic CPU fallback tiers, and noisy Mahalanobis false-alarm QC) and added explicit loop bounds in C++ geometry/OCR loops.
- **Cleaner UI & Metadata:** Simplified source language selectors to pure language names (`Japanese`, `Korean`, `Chinese`), simplified accent color labels (`Orange`, `Green`, `Red`, `Blue`), and completed Windows binary metadata cleanup to **Vellum**.

---

## Key Capabilities (v3.1.0)

### 1. Hybrid Irregular Balloon Detection (`0%–100%` 5-Stop Slider)
- **Dual-Model Fusion (`YOLO11m-Seg` + `ComicTextDetector`):** Active hybrid fusion on every page in `Balanced` / `High Precision` modes with `SAHI+WBF` adaptive tiling for tall webtoon strips, interior mask-inscribed `safe_bbox`, IoA panel association, SFX suppression, and cycle-safe DAG topological reading order (`RTL` for Japanese, `LTR` for Korean/Chinese).
- **Irregular & Extreme-Balloon Rescue:** Bidirectional contrast detection (dark inverted bubbles, radial sunbursts, spiky shouts, dashed whispers, panel-edge balloons), multi-lobe waist-cutting/watershed splitting, and **3D RGB pixel-accurate text-stroke erasure** (`buildTextStrokeInpaintMask`) that separates container `bubble_mask` (typesetting) from the eroded interior text-stroke mask (inpainting) to keep bubble borders crisp.

### 2. 7 One-Click Comic Presets (`Settings → 02 Presets`)
- Instant optimal **Pipeline + Translation + Typesetting** profiles for **Manga (`JP` / `KR` / `CN`)**, **Manhwa (`KR` / `CN`)**, and **Manhua (`CN` / `KR`)**.
- **Safe Profile Switching:** Applying a preset updates source language, reading order, detector precision, OCR, inpainting model (with automatic `aot-inpainting` → `lama-standard` fallback), furigana masking, honorifics policy, tone, and hyphenation—**never** overwriting your active LLM provider, API keys, selected model, target language, glossary, or custom instructions.

### 3. Non-Destructive Pause / Resume & Batch Endurance
- **Pause / Resume Controls:** Non-destructive `Pause` / `Resume` controls across Single-Page, Project Batch, and Multi-Manga **Batch Series Queue** (including the minimized floating pill and Windows Taskbar `paused` progress state), completing any in-flight request cleanly before holding at the next stage boundary and waking immediately on `Stop`.
- **EWMA/AIMD Pipelining & Anti-Sleep:** Adaptive Little's Law pipelined scheduling paired with Win32 `SetThreadExecutionState` wake-lock for overnight multi-volume runs.

### 4. Multi-Engine OCR, 3-Tier Inpainting & Provider-Agnostic LLM Translation
- **Multi-Engine OCR:** Routes across `Manga OCR` (`JA` vertical tategaki with end-to-end wired `auto_mask_furigana_ocr`), `RapidOCR PP-OCRv4` (`KO`/`ZH`), `Baberu OCR` (`JA`/`ZH`/`EN`), `Hayai OCR` (`JA`/`ZH`/`KO`/`EN`), and `PaddleOCR-VL-1.6` (local GGUF VLM) with CUDA/DirectML dynamic mini-batching.
- **3-Tier Inpainting:** **Tier 1** (Flat Median Fill) and **Tier 2** (Pure-C++ Telea FMM) erase solid and smooth-gradient bubbles directly on CPU, while **Tier 3** routes textured/screentone regions to `LaMa Manga`, `AOT Inpainting`, `FLUX.2 Klein`, or `RORem Mixed` with Poisson SOR seam blending and affine tone matching.
- **Zero-Lock-In LLM Translation & DPAPI Security:** Works with **Cloud APIs** (`OpenAI`, `Google Gemini`, `Anthropic Claude`, `DeepSeek`, `OpenRouter`), **Local LLMs** (`LM Studio`, `Ollama`), **Custom OpenAI-Compatible** endpoints, or **`None` (Manual / No-LLM)** mode. API keys are encrypted at rest via Windows `CryptProtectData` (`"dpapi:..."`), while project files and autosaves redact keys. Includes LLM Refusal Guard, `<think>` tag stripping, `O(N)` JSON salvage, Aho-Corasick + Okapi BM25 glossaries/memory, and optional page vision.

### 5. Cleaner Studio UX, Layered `.psd` & 10,000-Page Endurance
- **Cleaner UI & Core Reliability:** Pure language selectors (`Japanese` / `Korean` / `Chinese`), simplified accent color names (`Orange` / `Green` / `Red` / `Blue`), single deduplicated telemetry polling, consolidated queue autosaves, and pruned dead/low-ROI heuristics for faster, leaner execution.
- **Scanlator Studio Tools:** **Restore-to-Raw Brush & Spot Clean**, **1-Click `Fix Bubble`** (OCR → Region Inpaint → Translate), inline `**bold**` & `*italic*` runs on Konva, Loupe (`Z`), Reading Preview (`F11`), Click-to-Order, Token Telemetry, and Portable Backup (`.zip`).
- **Native Layered `.psd` & Volume I/O:** Exports editable Photoshop documents (`Background`, `Cleanup` diff patch, `Text` with `luni` Unicode names, `TySh` vector type, and `lfx2`/`FrFX` outline stroke), `O(1)`-RAM streaming `.cbz` import (up to `25,000` pages / `32 GiB`), explicit **ZIP64 (`>4 GB`)** `.cbz` export, and lossless `/DCTDecode` **PDF 1.4** export.

---

## Supported Models

| Stage | Model | ID / Weights | Languages / Role | Execution Target |
| :--- | :--- | :--- | :--- | :--- |
| **Detection** | **Vellum YOLO11m-Seg (FP16)** | `vellum-det-yolo11m-seg-1024-fp16.onnx` | 9-class bubble, panel & SFX segmentation (`SAHI+WBF`, `safe_bbox`, IoA, DAG order) | GPU (`CUDA` / `DirectML`) |
| **Detection** | **Vellum YOLO11m-Seg (INT8)** | `vellum-det-yolo11m-seg-1024-int8.onnx` | 9-class static QDQ INT8 detector for CPU-only systems | CPU AVX2 |
| **Detection** | **ComicTextDetector** | `comictextdetector.pt.onnx` | 1024px text box & stroke mask detector | GPU (`CUDA` / `DirectML`) / CPU |
| **OCR** | **Manga OCR** | `manga-ocr/` (`encoder` + `decoder`) | Japanese (`JA`) vertical tategaki, furigana & Kanji specialist | CPU AVX2 (Hybrid) / GPU |
| **OCR** | **Baberu OCR** | `baberu-ocr/` (`vision_int4` + `decoder_int8`) | Fast `JA` / `ZH` / `EN` dialogue & stylized SFX OCR | CPU AVX2 (Hybrid) / GPU |
| **OCR** | **Hayai OCR** | `hayai-ocr/` (`encoder` + `decoder`) | Aspect-ratio-preserving `JA` / `ZH` / `KO` / `EN` comic OCR | GPU / CPU |
| **OCR** | **RapidOCR PP-OCRv4** | `rapidocr/` (`det` + `cls` + `rec`) | Korean (`KO`) & Chinese (`ZH`) manhwa/manhua line recognition | CPU AVX2 (Hybrid) / GPU |
| **OCR** | **PaddleOCR-VL-1.6** | `paddleocr-vl-gguf/` (`.gguf` + `mmproj`) | Multilingual Vision-Language OCR (`JA` / `KO` / `ZH` / `EN`) | Local VLM (`llama-server` / LM Studio) |
| **Inpainting** | **LaMa Manga** | `lama_manga.onnx` / `lama_fp32.onnx` | 512×512 tile-based screentone & line-art text-stroke erasure | GPU (`CUDA` / `DirectML`) / CPU |
| **Inpainting** | **AOT Inpainting** | `aot-inpainting.onnx` | Fast 10-block AOT-GAN comic text-stroke inpainter | GPU (`CUDA` / `DirectML`) / CPU |
| **Inpainting** | **FLUX.2 Klein** | `flux-2-klein` (Diffusion API + LaMa fallback) | Generative diffusion ROI inpainter for complex backgrounds | Local Diffusion API (8GB+ VRAM) |
| **Inpainting** | **RORem Mixed** | `rorem-mixed` (Diffusion API + LaMa/AOT fallback) | Generative comic text/object removal GGUF adapter | Local Diffusion API |

---

## Recommended Settings by Comic Type

Use the presets below to get the best balance of OCR accuracy, clean inpainting, and natural localization across Japanese, Korean, and Chinese comics.

### 1. Pipeline & Execution (`Top Bar` & `Settings → Pipeline`)

| Setting | Manga JP (B&W / Tankobon) | Manga KR (Print B&W) | Manga CN (B&W Vertical / TW–HK) | Manhwa (Full-Color Webtoon) | Manhua (Full-Color Horizontal) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Source Language** *(Top Bar)* | **`JA · Manga`** | **`KO · Manhwa`** | **`ZH · Manhua`** | **`KO · Manhwa`** | **`ZH · Manhua`** |
| **Reading Order** | **`RTL`** *(Auto)* | **`LTR`** *(or `RTL` for classic print)* | **`RTL`** *(if panels follow JP layout)* | **`LTR`** *(Auto)* | **`LTR`** *(Auto)* |
| **Detector & Preset** | **`YOLO11m-Seg FP16`** · `Balanced` *(`High Precision` for spreads)* | **`YOLO11m-Seg FP16`** · `Balanced` | **`YOLO11m-Seg FP16`** · `Balanced` *(`High Precision` for dense scans)* | **`YOLO11m-Seg FP16`** · `Balanced` *(auto SAHI + Seam DP)* | **`YOLO11m-Seg FP16`** · `Balanced` |
| **Primary OCR Engine** | **`Auto`** (`Manga OCR`) | **`Auto`** (`RapidOCR PP-OCRv4`) | **`Auto`** (`RapidOCR PP-OCRv4` vertical) or **`Baberu OCR`** | **`Auto`** (`RapidOCR PP-OCRv4`) | **`Auto`** (`RapidOCR PP-OCRv4`) |
| **Fallback OCR** *(Stylized fonts)* | `Baberu OCR` / `Hayai OCR` | `Hayai OCR` *(avoid `Manga OCR`/`Baberu`)* | `Hayai OCR` / `PaddleOCR-VL 1.6` | `Hayai OCR` / `PaddleOCR-VL 1.6` | `Hayai OCR` / `PaddleOCR-VL 1.6` |
| **Inpainting Engine** | **`LaMa Manga (Screentone)`** | **`LaMa Manga (Screentone)`** | **`LaMa Manga (Screentone)`** | **`AOT Inpainting`** or **`LaMa Standard (FP32)`** | **`AOT Inpainting`** or **`LaMa Standard (FP32)`** |
| **3-Tier CPU + Tone Match** | **ON** *(Tier 2.5 FFT preserves screentones)* | **ON** | **ON** | **ON** *(smooth color/gradient blends)* | **ON** |
| **Auto-Mask Furigana (OCR)** | **ON** *(for furigana manga)* | **OFF** | **OFF** | **OFF** | **OFF** |
| **Auto-Deskew Physical Scans** | **OFF** *(**ON** for tilted book scans only)* | **OFF** *(**ON** for tilted scans)* | **OFF** *(**ON** for tilted scans)* | **OFF** | **OFF** |
| **Skip Blank & Duplicate (pHash)** | **ON** | **ON** | **ON** | **ON** *(skips spacers & credit pages)* | **ON** *(skips repeated credit pages)* |
| **Smart Grayscale & SSIM Export** | **ON** *(compact 8-bit grayscale)* | **ON** | **ON** | **ON** *(keeps full color)* | **ON** *(keeps full color)* |
| **Batch Schedule** | **`Auto`** *(Pipelined / Stage-First)* | **`Auto`** | **`Auto`** | **`Auto`** | **`Auto`** |

### 2. Translation & Typesetting (`Settings → Translation` & `Typesetting`)

| Setting | Manga JP | Manga KR | Manga CN | Manhwa (Webtoon) | Manhua (Full-Color) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Honorifics Policy** | **`Keep`** *(-san, -kun, -senpai)* or `Localize` | **`Keep`** *(Hyung, Oppa, Sunbae)* or `Localize` | **`Localize`** *(modern)* / **`Keep`** *(Wuxia)* | **`Keep`** or **`Localize`** | **`Keep`** + Glossary *(cultivation)* / **`Localize`** *(modern)* |
| **Translation Tone** | Genre-matched (`Standard` / `Shonen` / `Romcom` / `Adult`) | `Standard` / `Casual` / `Shonen` | `Formal / Historical` *(Wuxia)* or `Standard` | **`Casual`** *(slice/romcom)* or **`Action / Shonen`** | **`Formal / Historical`** *(cultivation)* or **`Casual`** |
| **Series Profile & Glossary** | Recommended *(character names & terms)* | **Recommended** *(locks Korean romanization)* | **Recommended** *(locks names & titles)* | **Recommended** *(locks names & skills)* | **Recommended** *(locks sects, ranks & terms)* |
| **Use Vision (LLM)** | **OFF** for batches *(**ON** manually if needed)* | **OFF** for batches | **OFF** for batches | **OFF** for batches | **OFF** for batches |
| **Font Fallback Chain** | `CC Wild Words` → `Segoe UI Symbol` → `sans-serif` | `CC Wild Words` → `Segoe UI Symbol` → `sans-serif` | `CC Wild Words` → `Segoe UI Symbol` → `sans-serif` | `CC Wild Words` → `Segoe UI Symbol` → `sans-serif` | `CC Wild Words` → `Segoe UI Symbol` → `sans-serif` |
| **Auto-Fit & Hyphenation** | **ON** *(essential for narrow vertical bubbles)* | **ON** | **ON** *(essential for narrow vertical bubbles)* | **ON** *(Hyphenation optional for wide bubbles)* | **ON** *(Hyphenation optional for wide bubbles)* |
| **Auto-Tilt Text Boxes** | **OFF** *(upright `0°`, tilt SFX manually)* | **OFF** | **OFF** | **OFF** | **OFF** |

### 3. Hardware & Execution Mode Guide (All Languages)

| PC Setup / Active LLM | Backend (`Settings → Pipeline`) | Execution Mode |
| :--- | :--- | :--- |
| **NVIDIA RTX + Cloud API or light local LLM (≤ 4B)** | **`NVIDIA CUDA`** | **`Full GPU`** |
| **NVIDIA RTX 8 GB + heavy local LLM (≥ 7B)** | **`NVIDIA CUDA`** | **`Smart Hybrid`** *(reserves VRAM for LLM)* |
| **AMD / Intel / older NVIDIA GTX GPU** | **`Universal GPU`** *(DirectML)* | **`Smart Hybrid`** |
| **No dedicated GPU / tight RAM** | **`CPU`** *(with `YOLO11m-Seg INT8`)* | **`CPU Only`** |

## Building from Source

### Prerequisites
- Windows 10/11 (x64)
- Visual Studio 2022 (or Build Tools) with **Desktop development with C++** and CMake
- Node.js 18+
- *(Optional, for CUDA variant)* NVIDIA CUDA Toolkit 12.x + cuDNN 9.x

All C++ dependencies (`cpp-httplib`, `nlohmann/json`, `webview`, WebView2, ONNX Runtime, `miniz`, `stb`) are fetched automatically by CMake. No `vcpkg` required.

### Dual-Core Release Build
```bat
REM Build Unified Dual-Core (CUDA + DirectML + CPU) distribution:
packaging\build_cpp_release.bat ALL

REM Build CUDA-only or DirectML-only distribution:
packaging\build_cpp_release.bat CUDA
packaging\build_cpp_release.bat DML
```

---

## Acknowledgments / Model & Library Credits

Vellum is built upon open-source models and libraries from the community:

- **[YOLO11m-Seg](https://huggingface.co/ogkalu)** (`ogkalu` / Ultralytics datasets) — Comic speech-bubble, panel, and SFX segmentation research.
- **[comic-text-detector](https://github.com/dmMaze/comic-text-detector)** (`dmMaze`) — Text block and stroke mask detection weights.
- **[manga-ocr](https://github.com/kha-white/manga-ocr)** (`kha-white`) — Japanese vertical/horizontal manga OCR model.
- **[RapidOCR](https://github.com/RapidAI/RapidOCR)** & **[PaddleOCR / PaddleOCR-VL-1.6](https://github.com/PaddlePaddle/PaddleOCR)** (`PaddlePaddle`) — PP-OCRv4 Korean/Chinese recognition and PaddleOCR-VL-1.6 GGUF Vision-Language OCR models.
- **[baberu-ocr](https://huggingface.co/genshiai-daichi/baberu-ocr)** (`genshiai-daichi/baberu-ocr`) — Lightweight quantized `JA`/`ZH`/`EN` and SFX OCR weights.
- **[hayai-ocr-v2](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2)** (`JustANormalTinkerer/hayai-ocr-v2`) — Aspect-ratio-preserving multilingual comic OCR architecture.
- **[LaMa](https://github.com/advimman/lama)** (`advimman/lama` & `lama-manga`) — Resolution-robust Large Mask Inpainting architecture.
- **[aot-inpainting](https://huggingface.co/mayocream/aot-inpainting)** (`mayocream/aot-inpainting`) — Fast AOT-GAN comic text-stroke inpainting model.
- **[RORem-mixed-GGUF](https://huggingface.co/mayocream/RORem-mixed-GGUF)** (`mayocream/RORem-mixed-GGUF`) — Generative comic text and object removal diffusion weights.
- **[FLUX.2-klein-4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)** (`black-forest-labs/FLUX.2-klein-4B`) — High-speed rectified-flow generative inpainting model.
- **Core Stack:** [ONNX Runtime](https://onnxruntime.ai/), [cpp-httplib](https://github.com/yhirose/cpp-httplib), [nlohmann/json](https://github.com/nlohmann/json), [miniz](https://github.com/richgel999/miniz), [stb](https://github.com/nothings/stb), [React](https://react.dev/), [Konva](https://konvajs.org/), and [Zustand](https://zustand-demo.pmnd.rs/).
