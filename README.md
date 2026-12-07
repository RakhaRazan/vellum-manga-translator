# Vellum v3.2.0

A 100% portable, local-first desktop studio for translating, cleaning, typesetting, restoring, and AI-upscaling Japanese (`ja`), Korean (`ko`), and Chinese (`zh`) comics on Windows.

Built with a pure modern **C++17** backend (**ONNX Runtime C++ API** + **Microsoft Edge WebView2**) and a **React 19 + Konva + Zustand** 60fps canvas editor, `Vellum.exe` runs completely standalone with **zero Python runtime dependency** (no Python, PyTorch, CUDA toolkit, or Electron installation required).

---

### Downloads (Windows 10/11 x64 - Portable)

Download the latest portable archive from [Releases](https://github.com/HoldMyAss/vellum-manga-translator/releases), extract anywhere, and double-click `Vellum.exe`:

| Variant                               | Archive                                   | Backends Included              | Best For                                                                                                                                                                                                                           |
| :------------------------------------ | :---------------------------------------- | :----------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Universal Dual-Core** (Recommended) | `Vellum-v3.2.0-Windows-x64-Universal.zip` | **CUDA 12.9 + DirectML + CPU** | All Windows x64 PCs — automatically launches `Vellum_Core.exe` (CUDA) on NVIDIA RTX GPUs or `Vellum_Core_DML.exe` (DirectML) on AMD Radeon, Intel Arc/iGPU, GTX, or CPU-only desktops, with 1-click backend switching in Settings. |
| **CUDA Edition**                      | `Vellum-v3.2.0-Windows-x64-CUDA.zip`      | **CUDA 12.9 + CPU**            | Dedicated NVIDIA RTX systems looking for a smaller single-core footprint.                                                                                                                                                          |

- **Requirements:** Windows 10/11 (x64) with Microsoft Edge WebView2 Runtime (pre-installed on Windows 11).
- **100% Portable with Read-Only Fallback:** All runtime data resolves relative to `Vellum.exe` (`./models/`, `./fonts/`, `./cache/`, `./projects_cache/`, and `./settings.json`) with zero Registry clutter. If extracted into a read-only folder (such as `C:\Program Files`), Vellum automatically redirects writable config/cache files to `%LOCALAPPDATA%\Vellum`.
- **Dynamic VRAM & Idle Auto-Release:** Configures ONNX Runtime CUDA with `kSameAsRequested` allocation (`arena_extend_strategy = 1`), CuDNN heuristic search, physical-core CPU thread pinning, live DXGI 1.4 VRAM monitoring, and an **Idle VRAM Watchdog (180s)** that automatically unloads unused GPU sessions so resting VRAM drops back to `~0 MB` alongside local LLMs.
- On first launch, Vellum checks `./models/` (organized cleanly into per-model subfolders) and lets you download ONNX models directly from **Settings → Pipeline** and **Settings → 07 Upscale**.

---

## Key Capabilities (v3.2.0)

### 1. Hybrid Irregular Balloon Detection (`0%–100%` 5-Stop Slider)

- **Dual-Model Fusion (`YOLO11m-Seg` + `ComicTextDetector`):** Active hybrid fusion on every page in `Balanced` / `High Precision` modes with `SAHI+WBF` adaptive tiling for tall webtoon strips, interior mask-inscribed `safe_bbox`, IoA panel association, SFX suppression, and cycle-safe DAG topological reading order (`RTL` for Japanese, `LTR` for Korean/Chinese).
- **Irregular & Extreme-Balloon Rescue:** Bidirectional contrast detection (dark inverted bubbles, radial sunbursts, spiky shouts, dashed whispers, panel-edge balloons), multi-lobe waist-cutting/watershed splitting, and **3D RGB pixel-accurate text-stroke erasure** (`buildTextStrokeInpaintMask`) that separates container `bubble_mask` (typesetting) from the eroded interior text-stroke mask (inpainting) to keep bubble borders crisp.

### 2. 7 One-Click Comic Presets (`Settings → 02 Presets`)

- Instant optimal **Pipeline + Translation + Typesetting** profiles for **Manga (`JP` / `KR` / `CN`)**, **Manhwa (`KR` / `CN`)**, and **Manhua (`CN` / `KR`)**.
- **Safe Profile Switching:** Applying a preset updates source language, reading order, detector precision, OCR, inpainting model (with automatic `aot-inpainting` → `lama-standard` fallback), furigana masking, honorifics policy, tone, and hyphenation—**never** overwriting your active LLM provider, API keys, selected model, target language, glossary, or custom instructions.

### 3. AI Upscaler Studio & Vintage Scan Restoration (`Settings → 07 Upscale`)

- **Dual-Slot Smart Routing & Custom `.onnx` Drop-In:** Automatically routes B&W manga pages to **`Ani4Kv2 2x`** (fast, sharp ink & screentones) and color covers/illustrations to **`RealESRGAN x4plus Anime 6B`**, plus automatic discovery of custom `2x`/`4x` `.onnx` models placed in `./models/upscale/` and **Smart Skip** (`0 ms` bypass for pages already meeting target resolution).
- **4 Commercial Remaster Presets:** `Compact` (`1200×1800`), `Commercial` (`1800×2700`), `Collector` (`2560×3840`), and `Archival` (`2800×4200`), backed by tiled ONNX inference, smart pre-scale capping, oversampled linear-light Lanczos3 downscaling, and **Auto 8-bit Grayscale** for B&W pages.
- **0-VRAM CPU Scan Restoration (`< 15 ms`/page):**
  - **Auto-Levels & Paper De-Yellowing:** Restores yellowed 1990s scan paper to crisp white and faded ink to solid black while preserving midtone screentones.
  - **Vintage De-Moiré Filter:** Precomputed-LUT edge-preserving bilateral pass to suppress halftone interference waves on re-scanned magazine pages before upscaling.
  - **Auto-Crop Scanner Borders:** Trims dark scanner-lid bars and asymmetric blank margins, then symmetrically re-centers B&W pages.
- **Spread Layout & Visual Verification:** **Split Wide Spreads (`RTL`/`LTR`)** for phones/e-readers, **Auto-Join Paired Pages (`RTL`/`LTR`)** for two-page tablet/desktop reading, **Per-Page Upscale Override** (`Auto` / `Force B&W` / `Force Color` / `Skip`) via filmstrip right-click, **Before/After Split-Curtain & Loupe (`Z`)** resolution comparison, **Batch Series Upscaling (Remaster)**, **Batch Remaster Report**, and 1-click **`Generate 2x2 Comparison Sheet`**.

### 4. Global Max Volume Budget (`MVB v2` · Format-Preserving Rate Control)

- **Applies Globally Across All Exports:** Enforces your target size ceiling (`0` to `100,000 MB` / 100 GB, with Quick Chips: `Off (0)`, `50 MB`, `100 MB`, `250 MB`, `400 MB`) across **Batch Series Upscaling**, **Batch Series Queue (`TL Only` & `TL + Upscale`)**, and **Manual `.cbz` / `.pdf` Exports**, complete with an MVB-aware **Live Volume Estimator** (`Uncapped` vs `Capped`).
- **Strict Ceiling, Never Floor (Zero Artificial Overscaling):** Never inflates small chapters—a 30-page chapter naturally ~25 MB under a 400 MB budget stays 100% untouched at full quality.
- **Running Surplus Byte Pool & Format Preservation:** Dynamically redistributes saved bytes from light dialogue pages to dense covers/spreads while strictly keeping your chosen format (`JPEG`, `WebP`, or `PNG` via adaptive bit-depth quantization, with a text-safe `Q72` floor on translated pages) and reporting per-volume completion telemetry (`MVB X MB → Final: Y MB`).

### 5. Non-Destructive Pause / Resume & Sub-Second Pipeline Acceleration

- **Pause / Resume & Minimize-to-Pill:** Non-destructive `Pause` / `Resume` controls across Single-Page, Project Batch, **Batch Series Queue (`TL` / `TL + Upscale`)**, and **Batch Upscale** (including the minimized floating pill and Windows Taskbar `paused` progress state), completing any in-flight request cleanly before holding and waking immediately on `Stop` with atomic `.part` cleanup on cancel.
- **Accelerated Inference & Async I/O:** Zero-copy GPU **`Ort::IoBinding`** for CUDA OCR, cross-page **`Stage-First` OCR batching** (`/api/stage/ocr-batch`), parallel Perona-Malik denoising, **Tier-3 neural tile mini-batching**, non-blocking **`AsyncPngWriter`** (atomic `.tmp` + rename with zero-404 read guard), EWMA/AIMD pipelining, and Win32 `SetThreadExecutionState` anti-sleep wake-lock.

### 6. Multi-Engine OCR, 3-Tier Inpainting & Provider-Agnostic LLM Translation

- **Multi-Engine OCR:** Routes across `Manga OCR` (`JA` vertical tategaki with end-to-end wired `auto_mask_furigana_ocr`), `RapidOCR PP-OCRv4` (`KO`/`ZH`), `Baberu OCR` (`JA`/`ZH`/`EN`), `Hayai OCR` (`JA`/`ZH`/`KO`/`EN`), and `PaddleOCR-VL-1.6` (local GGUF VLM) with CUDA & DirectML dynamic mini-batching.
- **3-Tier Inpainting:** **Tier 1** (Flat Median Fill) and **Tier 2** (Pure-C++ Telea FMM) erase solid and smooth-gradient bubbles directly on CPU, **Tier 2.5 2D FFT** reconstructs halftone screentones, and **Tier 3** routes textured regions to `LaMa Manga`, `AOT Inpainting`, `FLUX.2 Klein`, or `RORem Mixed` with Poisson SOR seam blending and affine tone matching.
- **Zero-Lock-In LLM Translation & DPAPI Security:** Works with **Cloud APIs** (`OpenAI`, `Google Gemini`, `Anthropic Claude`, `DeepSeek`, `OpenRouter`), **Local LLMs** (`LM Studio`, `Ollama`), **Custom OpenAI-Compatible** endpoints, or **`None` (Manual / No-LLM)** mode. API keys are encrypted at rest via Windows `CryptProtectData` (`"dpapi:..."`), while project files, autosaves, and default Backup `.zip` exports redact keys. Includes LLM Refusal Guard, `<think>` tag stripping, `O(N)` JSON salvage, Aho-Corasick + Okapi BM25 glossaries/memory, and optional page vision.

### 7. Studio UX, Layered `.psd` & 10,000-Page Endurance

- **60fps Hardened Frontend:** GPU-composited `translate3d` virtualized filmstrip (`O(1)` selection lookup), `React.lazy()` modals, zero-leak offscreen `<canvas>` & `blob:` URL cleanup, Windows NTFS filename sanitization, double-submit export guard, and drag-safe modal backdrops.
- **Scanlator Studio Tools:** **Restore-to-Raw Brush & Spot Clean**, **1-Click `Fix Bubble`** (OCR → Region Inpaint → Translate), inline `**bold**` & `*italic*` runs on Konva, **Loupe Magnifier** (`Hold Z`), **Reading Preview** (`F11`), Click-to-Order (`1-2-3`), Ignore/Keep-Original zones, Dual-Subtitle mode, Revert-to-AI, Project-Wide Find & Replace (`Ctrl+H`), Token Telemetry, and Portable Backup (`.zip`).
- **Native Layered `.psd` & Volume I/O:** Exports full-Unicode-path editable Photoshop documents (`Background`, `Cleanup` diff patch, `Text` with `luni` Unicode names, `TySh` vector type, and `lfx2`/`FrFX` outline stroke), `O(1)`-RAM streaming `.cbz` import (up to `25,000` pages / `32 GiB`), explicit **ZIP64 (`>4 GB`)** `.cbz` export, and lossless `/DCTDecode` **PDF 1.4** export.

---

## Quick Start & Daily Workflow

1. **Pick a Preset & Download Models:** Launch `Vellum.exe`, open **Settings → `02 Presets`**, and select your comic profile (`Manga · JP/KR/CN`, `Manhwa · KR/CN`, or `Manhua · CN/KR`). Download any missing ONNX weights from **Settings → `03 Pipeline`** and **`07 Upscale`**.
2. **Connect a Translator _(Optional)_:**
   - **LM Studio (Default):** Load a model, open **Developer / Local Server**, set port `1235`, enable **CORS**, and start the server.
   - **Ollama / Cloud APIs:** Configure under **Settings → `04 Providers`** and click **Test Connection** (or set provider to **`None`** for cleaning/manual typesetting/upscaling only).
3. **Translate & Polish a Project:**
   - Drag-and-drop images, a folder, or a `.cbz` archive, select the source language (`JA` / `KO` / `ZH`), and press **`Ctrl+Shift+Enter`** (or run stages individually via **`Alt+1`** Detect → **`Alt+2`** OCR → **`Alt+3`** Inpaint → **`Alt+4`** Translate → **`Alt+5`** Upscale).
   - Jump between Auto-QC flags with **`Alt+]`**, compare resolution/cleanup with **Split-Curtain** or **`Hold Z` (Loupe)**, preview in **`F11`**, then export to `.cbz`, `.pdf`, `.psd`, or PNG/JPG via the native Windows **Save As** dialog.
4. **Batch Translate or Batch Upscale Multiple Volumes:**
   - Open **Batch Series Queue** (`TL Only` / `TL + Upscale`) or **Batch Upscale (Remaster)** (`Upscale Only`) from the process menu, add `.cbz` files or folders, choose your output folder & optional **MVB** cap, and click **Start**.
   - Use **Pause / Resume** or **Minimize (`—`)** to inspect pages on the canvas while overnight jobs run. On completion, inspect **Batch Remaster Report** telemetry or click **`Generate 2x2 Comparison Sheet`**.

---

## Supported Models

Every model is stored inside its own dedicated subfolder under `./models/`:

| Stage          | Model                         | Subfolder / Weights (`./models/...`)                                     | Languages / Role                                                                   | Execution Target                       |
| :------------- | :---------------------------- | :----------------------------------------------------------------------- | :--------------------------------------------------------------------------------- | :------------------------------------- |
| **Detection**  | **Vellum YOLO11m-Seg (FP16)** | `vellum-det-yolo11m-seg-1024-fp16/vellum-det-yolo11m-seg-1024-fp16.onnx` | 9-class bubble, panel & SFX segmentation (`SAHI+WBF`, `safe_bbox`, IoA, DAG order) | GPU (`CUDA` / `DirectML`)              |
| **Detection**  | **Vellum YOLO11m-Seg (INT8)** | `vellum-det-yolo11m-seg-1024-int8/vellum-det-yolo11m-seg-1024-int8.onnx` | 9-class static QDQ INT8 detector for CPU-only systems                              | CPU AVX2                               |
| **Detection**  | **ComicTextDetector**         | `comic-text-detector/comictextdetector.pt.onnx`                          | 1024px text box & stroke mask detector                                             | GPU (`CUDA` / `DirectML`) / CPU        |
| **OCR**        | **Manga OCR**                 | `manga-ocr/` (`encoder` + `decoder`)                                     | Japanese (`JA`) vertical tategaki, furigana & Kanji specialist                     | CPU AVX2 (Hybrid) / GPU (`IoBinding`)  |
| **OCR**        | **Baberu OCR**                | `baberu-ocr/` (`vision_int4` + `decoder_int8`)                           | Fast `JA` / `ZH` / `EN` dialogue & stylized SFX OCR                                | CPU AVX2 (Hybrid) / GPU (`IoBinding`)  |
| **OCR**        | **Hayai OCR**                 | `hayai-ocr/` (`encoder` + `decoder`)                                     | Aspect-ratio-preserving `JA` / `ZH` / `KO` / `EN` comic OCR                        | GPU / CPU                              |
| **OCR**        | **RapidOCR PP-OCRv4**         | `rapidocr/` (`det` + `cls` + `rec`)                                      | Korean (`KO`) & Chinese (`ZH`) manhwa/manhua line recognition                      | CPU AVX2 (Hybrid) / GPU                |
| **OCR**        | **PaddleOCR-VL-1.6**          | `paddleocr-vl-gguf/` (`.gguf` + `mmproj`)                                | Multilingual Vision-Language OCR (`JA` / `KO` / `ZH` / `EN`)                       | Local VLM (`llama-server` / LM Studio) |
| **Inpainting** | **LaMa Manga**                | `lama-manga/lama_manga.onnx` / `lama-fp32/lama_fp32.onnx`                | 512×512 tile-based screentone & line-art text-stroke erasure                       | GPU (`CUDA` / `DirectML`) / CPU        |
| **Inpainting** | **AOT Inpainting**            | `aot-inpainting/aot-inpainting.onnx`                                     | Fast 10-block AOT-GAN comic text-stroke inpainter                                  | GPU (`CUDA` / `DirectML`) / CPU        |
| **Inpainting** | **FLUX.2 Klein**              | `flux-2-klein` (Diffusion API + LaMa fallback)                           | Generative diffusion ROI inpainter for complex backgrounds                         | Local Diffusion API (8GB+ VRAM)        |
| **Inpainting** | **RORem Mixed**               | `rorem-mixed` (Diffusion API + LaMa/AOT fallback)                        | Generative comic text/object removal GGUF adapter                                  | Local Diffusion API                    |
| **Upscaling**  | **Ani4Kv2 2x Fast**           | `upscale/ani4kv2-2x/Ani4Kv2_2x.onnx`                                     | Default Manga B&W upscaler (sharp ink & halftone preservation)                     | GPU (`CUDA` / `DirectML`) / CPU        |
| **Upscaling**  | **RealESRGAN Anime 6B**       | `upscale/realesrgan-x4plus-anime-6b/RealESRGAN_x4plus_anime_6B.onnx`     | Default Color / Cover / Illustration `4x` upscaler                                 | GPU (`CUDA` / `DirectML`) / CPU        |
| **Upscaling**  | **Custom `.onnx` Drop-Ins**   | `upscale/<model>/` or `upscale/*.onnx`                                   | Any compatible `2x`/`4x` ONNX model (e.g., MangaJaNai, UniScale)                   | GPU (`CUDA` / `DirectML`) / CPU        |

---

## Recommended Settings by Comic Type

Use the presets below to get the best balance of OCR accuracy, clean inpainting, remaster sharpness, and natural localization across Japanese, Korean, and Chinese comics.

### 1. Pipeline & Execution (`Top Bar` & `Settings → 03 Pipeline`)

| Setting                             | Manga JP (B&W / Tankobon)                                            | Manga KR (Print B&W)                       | Manga CN (B&W Vertical / TW–HK)                                          | Manhwa (Full-Color Webtoon)                                 | Manhua (Full-Color Horizontal)                     |
| :---------------------------------- | :------------------------------------------------------------------- | :----------------------------------------- | :----------------------------------------------------------------------- | :---------------------------------------------------------- | :------------------------------------------------- |
| **Source Language** _(Top Bar)_     | **`JA · Manga`**                                                     | **`KO · Manhwa`**                          | **`ZH · Manhua`**                                                        | **`KO · Manhwa`**                                           | **`ZH · Manhua`**                                  |
| **Reading Order**                   | **`RTL`** _(Auto)_                                                   | **`LTR`** _(or `RTL` for classic print)_   | **`RTL`** _(if panels follow JP layout)_                                 | **`LTR`** _(Auto)_                                          | **`LTR`** _(Auto)_                                 |
| **Detector & Preset**               | **`YOLO11m-Seg FP16`** · `Balanced` _(`High Precision` for spreads)_ | **`YOLO11m-Seg FP16`** · `Balanced`        | **`YOLO11m-Seg FP16`** · `Balanced` _(`High Precision` for dense scans)_ | **`YOLO11m-Seg FP16`** · `Balanced` _(auto SAHI + Seam DP)_ | **`YOLO11m-Seg FP16`** · `Balanced`                |
| **Primary OCR Engine**              | **`Auto`** (`Manga OCR`)                                             | **`Auto`** (`RapidOCR PP-OCRv4`)           | **`Auto`** (`RapidOCR PP-OCRv4` vertical) or **`Baberu OCR`**            | **`Auto`** (`RapidOCR PP-OCRv4`)                            | **`Auto`** (`RapidOCR PP-OCRv4`)                   |
| **Fallback OCR** _(Stylized fonts)_ | `Baberu OCR` / `Hayai OCR`                                           | `Hayai OCR` _(avoid `Manga OCR`/`Baberu`)_ | `Hayai OCR` / `PaddleOCR-VL 1.6`                                         | `Hayai OCR` / `PaddleOCR-VL 1.6`                            | `Hayai OCR` / `PaddleOCR-VL 1.6`                   |
| **Inpainting Engine**               | **`LaMa Manga (Screentone)`**                                        | **`LaMa Manga (Screentone)`**              | **`LaMa Manga (Screentone)`**                                            | **`AOT Inpainting`** or **`LaMa Standard (FP32)`**          | **`AOT Inpainting`** or **`LaMa Standard (FP32)`** |
| **3-Tier CPU + Tone Match**         | **ON** _(Tier 2.5 FFT preserves screentones)_                        | **ON**                                     | **ON**                                                                   | **ON** _(smooth color/gradient blends)_                     | **ON**                                             |
| **Auto-Mask Furigana (OCR)**        | **ON** _(for furigana manga)_                                        | **OFF**                                    | **OFF**                                                                  | **OFF**                                                     | **OFF**                                            |
| **Auto-Deskew Physical Scans**      | **OFF** _(**ON** for tilted book scans only)_                        | **OFF** _(**ON** for tilted scans)_        | **OFF** _(**ON** for tilted scans)_                                      | **OFF**                                                     | **OFF**                                            |
| **Skip Blank & Duplicate (pHash)**  | **ON**                                                               | **ON**                                     | **ON**                                                                   | **ON** _(skips spacers & credit pages)_                     | **ON** _(skips repeated credit pages)_             |
| **Smart Grayscale & SSIM Export**   | **ON** _(compact 8-bit grayscale)_                                   | **ON**                                     | **ON**                                                                   | **ON** _(keeps full color)_                                 | **ON** _(keeps full color)_                        |
| **Batch Schedule**                  | **`Auto`** _(Pipelined / Stage-First)_                               | **`Auto`**                                 | **`Auto`**                                                               | **`Auto`**                                                  | **`Auto`**                                         |

### 2. Translation & Typesetting (`Settings → 05 Translation` & `06 Typesetting`)

| Setting                       | Manga JP                                                   | Manga KR                                           | Manga CN                                           | Manhwa (Webtoon)                                       | Manhua (Full-Color)                                               |
| :---------------------------- | :--------------------------------------------------------- | :------------------------------------------------- | :------------------------------------------------- | :----------------------------------------------------- | :---------------------------------------------------------------- |
| **Honorifics Policy**         | **`Keep`** _(-san, -kun, -senpai)_ or `Localize`           | **`Keep`** _(Hyung, Oppa, Sunbae)_ or `Localize`   | **`Localize`** _(modern)_ / **`Keep`** _(Wuxia)_   | **`Keep`** or **`Localize`**                           | **`Keep`** + Glossary _(cultivation)_ / **`Localize`** _(modern)_ |
| **Translation Tone**          | Genre-matched (`Standard` / `Shonen` / `Romcom` / `Adult`) | `Standard` / `Casual` / `Shonen`                   | `Formal / Historical` _(Wuxia)_ or `Standard`      | **`Casual`** _(slice/romcom)_ or **`Action / Shonen`** | **`Formal / Historical`** _(cultivation)_ or **`Casual`**         |
| **Series Profile & Glossary** | Recommended _(character names & terms)_                    | **Recommended** _(locks Korean romanization)_      | **Recommended** _(locks names & titles)_           | **Recommended** _(locks names & skills)_               | **Recommended** _(locks sects, ranks & terms)_                    |
| **Use Vision (LLM)**          | **OFF** for batches _(**ON** manually if needed)_          | **OFF** for batches                                | **OFF** for batches                                | **OFF** for batches                                    | **OFF** for batches                                               |
| **Font Fallback Chain**       | `CC Wild Words` → `Segoe UI Symbol` → `sans-serif`         | `CC Wild Words` → `Segoe UI Symbol` → `sans-serif` | `CC Wild Words` → `Segoe UI Symbol` → `sans-serif` | `CC Wild Words` → `Segoe UI Symbol` → `sans-serif`     | `CC Wild Words` → `Segoe UI Symbol` → `sans-serif`                |
| **Auto-Fit & Hyphenation**    | **ON** _(essential for narrow vertical bubbles)_           | **ON**                                             | **ON** _(essential for narrow vertical bubbles)_   | **ON** _(Hyphenation optional for wide bubbles)_       | **ON** _(Hyphenation optional for wide bubbles)_                  |
| **Auto-Tilt Text Boxes**      | **OFF** _(upright `0°`, tilt SFX manually)_                | **OFF**                                            | **OFF**                                            | **OFF**                                                | **OFF**                                                           |

### 3. Scan Restoration, Spread Layout & MVB v2 (`Settings → 07 Upscale`)

| Real-World Scenario                                   | Auto-Levels |        De-Moiré        | Auto-Crop  | Split Spreads | Auto-Join | Max Volume Budget |
| :---------------------------------------------------- | :---------: | :--------------------: | :--------: | :-----------: | :-------: | :---------------: |
| **1990s Print Scans (Yellowed Paper + Dark Borders)** |   **ON**    | **OFF** _(ON if wavy)_ |   **ON**   |  Per device   |  **OFF**  |     `0` (Off)     |
| **Modern Low-Res Digital Manga / Manhwa**             |   **OFF**   |        **OFF**         |  **OFF**   |  Per device   |  **OFF**  |     `0` (Off)     |
| **Phone / Kindle / Portrait E-Reader**                | Per source  |        **OFF**         | Per source |    **ON**     |  **OFF**  |  `80` – `120 MB`  |
| **Tablet / PC Two-Page Book View**                    | Per source  |        **OFF**         | Per source |    **OFF**    |  **ON**   |  `0` or `250 MB`  |
| **Telegram / Quota-Friendly Sharing**                 | Per source  |        **OFF**         | Per source |    **ON**     |  **OFF**  |  `50` – `100 MB`  |

### 4. Hardware & Execution Mode Guide (All Languages)

| PC Setup / Active LLM                                | Backend (`Settings → 03 Pipeline`)    | Execution Mode                               |
| :--------------------------------------------------- | :------------------------------------ | :------------------------------------------- |
| **NVIDIA RTX + Cloud API or light local LLM (≤ 4B)** | **`NVIDIA CUDA`**                     | **`Full GPU`**                               |
| **NVIDIA RTX 8 GB + heavy local LLM (≥ 7B)**         | **`NVIDIA CUDA`**                     | **`Smart Hybrid`** _(reserves VRAM for LLM)_ |
| **AMD / Intel / older NVIDIA GTX GPU**               | **`Universal GPU`** _(DirectML)_      | **`Smart Hybrid`**                           |
| **No dedicated GPU / tight RAM**                     | **`CPU`** _(with `YOLO11m-Seg INT8`)_ | **`CPU Only`**                               |

---

## Building from Source

### Prerequisites

- Windows 10/11 (x64)
- Visual Studio 2022 (or Build Tools) with **Desktop development with C++** and CMake
- Node.js 18+
- _(Optional, for CUDA variant)_ NVIDIA CUDA Toolkit 12.x + cuDNN 9.x

All C++ dependencies (`cpp-httplib`, `nlohmann/json`, `webview`, WebView2, ONNX Runtime, `miniz`, `stb`) are fetched automatically by CMake. No `vcpkg` required.

### Dual-Core Release Build

```bat
REM Build Unified Dual-Core (CUDA + DirectML + CPU) distribution:
packaging\build_cpp_release.bat ALL

REM Build CUDA-only or DirectML-only distribution:
packaging\build_cpp_release.bat CUDA
packaging\build_cpp_release.bat DML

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
- **[Ani4Kv2 2x](https://huggingface.co/Thanawanit/Upscale)** & **[Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN)** (`RealESRGAN_x4plus_anime_6B`) — Fast `2x` B&W manga and `4x` anime/color illustration upscaling weights.
- **Core Stack:** [ONNX Runtime](https://onnxruntime.ai/), [cpp-httplib](https://github.com/yhirose/cpp-httplib), [nlohmann/json](https://github.com/nlohmann/json), [miniz](https://github.com/richgel999/miniz), [stb](https://github.com/nothings/stb), [React](https://react.dev/), [Konva](https://konvajs.org/), and [Zustand](https://zustand-demo.pmnd.rs/).
```
