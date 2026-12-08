import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  CheckCircle2,
  ChevronDown,
  ChevronRight,
  Download,
  Gauge,
  Image as ImageIcon,
  Loader2,
  RefreshCw,
  Sparkles,
  Wand2,
} from 'lucide-react';
import { useShallow } from 'zustand/react/shallow';
import useEditorStore, {
  DEFAULT_UPSCALE_BW_MODEL,
  DEFAULT_UPSCALE_COLOR_MODEL,
  DEFAULT_UPSCALE_TILE_SIZE,
  migrateUpscaleModelId,
} from '../../store/useEditorStore.js';
import { fetchUpscaleModels } from '../../utils/pipelineApi.js';

export const UPSCALE_PRESETS = [
  {
    id: 'compact',
    label: 'Compact',
    dims: '~1200×1800 px (Low)',
    sizeRange: '~45–65 MB / 180p',
    tag: 'Lightweight / Small',
    defaultFormat: 'jpeg',
    defaultQuality: 85,
    mbPerPageJpg: 0.31,
    mbPerPageWebp: 0.23,
    mbPerPagePng: 1.45,
    secPerPageGpu: 0.16,
  },
  {
    id: 'commercial',
    label: 'Commercial',
    recommended: true,
    dims: '~1800×2700 px (Medium)',
    sizeRange: '~115–155 MB / 180p',
    tag: 'E-Book Standard',
    defaultFormat: 'jpeg',
    defaultQuality: 90,
    mbPerPageJpg: 0.75,
    mbPerPageWebp: 0.56,
    mbPerPagePng: 2.85,
    secPerPageGpu: 0.24,
  },
  {
    id: 'collector',
    label: 'Collector',
    dims: '~2560×3840 px (High)',
    sizeRange: '~235–310 MB / 180p',
    tag: 'Large / Very High',
    defaultFormat: 'jpeg',
    defaultQuality: 93,
    mbPerPageJpg: 1.52,
    mbPerPageWebp: 1.12,
    mbPerPagePng: 4.8,
    secPerPageGpu: 0.38,
  },
  {
    id: 'archival',
    label: 'Archival',
    dims: '~2800×4200 px (Max)',
    sizeRange: '~530–880 MB / 180p',
    tag: 'Huge / Lossless',
    defaultFormat: 'png',
    defaultQuality: 96,
    mbPerPageJpg: 2.1,
    mbPerPageWebp: 1.55,
    mbPerPagePng: 3.9,
    secPerPageGpu: 0.45,
  },
];

const MODE_OPTIONS = [
  { id: 'off', label: 'Off' },
  { id: 'on_export', label: 'On Export Only (Recommended)' },
  { id: 'after_translate', label: 'After Translate (Editable Preview)' },
];

const FORMAT_OPTIONS = [
  { id: 'jpeg', label: 'JPEG (Universal)' },
  { id: 'webp', label: 'WebP (Compact)' },
  { id: 'png', label: 'PNG (Lossless)' },
];

const ROUTING_OPTIONS = [
  { id: 'auto', label: 'Auto (Smart B&W + Color)' },
  { id: 'force_bw', label: 'Force B&W' },
  { id: 'force_color', label: 'Force Color' },
  { id: 'classic', label: 'Classic (No AI)' },
];

function classifyVolumeSize(mb) {
  if (mb < 50) return 'Lightweight (<50 MB)';
  if (mb < 100) return 'Small (50–100 MB)';
  if (mb < 200) return 'Medium (100–200 MB)';
  if (mb < 350) return 'Large (200–350 MB)';
  if (mb < 500) return 'Very Large (350–500 MB)';
  return 'Huge (500 MB–1 GB+)';
}

function PillToggle({ checked, onToggle, className = '' }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={() => onToggle(!checked)}
      className={`relative inline-flex h-5 w-9 shrink-0 cursor-pointer items-center rounded-full border transition-colors duration-200 focus:outline-none ${
        checked
          ? 'bg-studio-accent border-studio-accent'
          : 'bg-studio-canvas border-studio-border'
      } ${className}`}
    >
      <span
        className={`pointer-events-none inline-block h-3.5 w-3.5 transform rounded-full bg-white shadow transition-transform duration-200 ${
          checked ? 'translate-x-4' : 'translate-x-0.5'
        }`}
      />
    </button>
  );
}

export default function UpscaleTab({ ctx }) {
  const { draftPipeline, setDraftPipeline, apiBaseUrl } = ctx;
  const { pagesCount, openModal } = useEditorStore(
    useShallow((s) => ({
      pagesCount: s.pages.length,
      openModal: s.openModal,
    }))
  );

  const [modelsData, setModelsData] = useState({ models: [], active_provider: '' });
  const [loadingModels, setLoadingModels] = useState(false);
  const [advancedOpen, setAdvancedOpen] = useState(false);

  const refreshModels = useCallback(async () => {
    setLoadingModels(true);
    try {
      const data = await fetchUpscaleModels(apiBaseUrl);
      setModelsData(data || { models: [], active_provider: '' });
    } catch {
      // ignore
    } finally {
      setLoadingModels(false);
    }
  }, [apiBaseUrl]);

  useEffect(() => {
    refreshModels();
  }, [refreshModels]);

  const mode = draftPipeline.upscaleMode || 'off';
  const preset = draftPipeline.upscalePreset || 'commercial';
  const routing = draftPipeline.upscaleModelRouting || 'auto';
  const bwModel = draftPipeline.upscaleBwModel || DEFAULT_UPSCALE_BW_MODEL;
  const colorModel = draftPipeline.upscaleColorModel || DEFAULT_UPSCALE_COLOR_MODEL;
  const smartSkip = draftPipeline.upscaleSmartSkip !== false;
  const format = draftPipeline.upscaleFormat || 'jpeg';
  const rawQuality = Number(draftPipeline.upscaleQuality ?? 90);
  const quality = Number.isFinite(rawQuality) ? rawQuality : 90;
  const autoGrayscale = draftPipeline.upscaleAutoGrayscale !== false;
  const zeroChroma = draftPipeline.upscaleZeroChroma !== false;
  const rawTileSize = Number(draftPipeline.upscaleTileSize ?? DEFAULT_UPSCALE_TILE_SIZE);
  const tileSize = Number.isFinite(rawTileSize) ? rawTileSize : DEFAULT_UPSCALE_TILE_SIZE;
  const autoLevels = Boolean(draftPipeline.upscaleAutoLevels);
  const demoire = Boolean(draftPipeline.upscaleDemoire);
  const autoCrop = Boolean(draftPipeline.upscaleAutoCrop);
  const splitSpreads = Boolean(draftPipeline.upscaleSplitSpreads);
  const joinSpreads = Boolean(draftPipeline.upscaleJoinSpreads);
  const rawMvb = Number(draftPipeline.upscaleTargetVolumeMb ?? 0);
  const targetVolumeMb = Number.isFinite(rawMvb) ? Math.max(0, Math.min(100000, rawMvb)) : 0;

  const updateField = (patch) => {
    setDraftPipeline((prev) => ({ ...prev, ...patch }));
  };

  const handleSelectPreset = (p) => {
    updateField({
      upscalePreset: p.id,
      upscaleFormat: p.defaultFormat,
      upscaleQuality: p.defaultQuality,
    });
  };

  const estimator = useMemo(() => {
    const count = pagesCount > 0 ? pagesCount : 180;
    const p = UPSCALE_PRESETS.find((x) => x.id === preset) || UPSCALE_PRESETS[1];
    let mbPerPage = p.mbPerPageJpg;
    if (format === 'webp') mbPerPage = p.mbPerPageWebp;
    else if (format === 'png') mbPerPage = p.mbPerPagePng;
    else {
      const qFactor = 0.55 + ((Math.max(60, Math.min(100, quality)) - 60) / 40) * 0.75;
      mbPerPage = p.mbPerPageJpg * qFactor;
    }
    if (autoGrayscale) mbPerPage *= 0.84;
    const totalMb = Math.max(1, Math.round(count * mbPerPage));
    const estSeconds = Math.max(1, Math.round(count * p.secPerPageGpu));
    const timeLabel =
      estSeconds >= 60
        ? `~${Math.floor(estSeconds / 60)}m ${estSeconds % 60}s`
        : `~${estSeconds}s`;
    return {
      count,
      isDefaultCount: pagesCount === 0,
      totalMb,
      sizeClass: classifyVolumeSize(totalMb),
      timeLabel,
    };
  }, [pagesCount, preset, format, quality, autoGrayscale]);

  const bwSlotModel = useMemo(
    () => modelsData.models?.find((m) => m.id === bwModel),
    [modelsData.models, bwModel]
  );
  const colorSlotModel = useMemo(
    () => modelsData.models?.find((m) => m.id === colorModel),
    [modelsData.models, colorModel]
  );

  return (
    <div className="space-y-4">
      {/* 1. Workflow & Trigger Card */}
      <section className="rounded-studio border border-studio-border bg-studio-surface p-3.5 space-y-3">
        <div className="flex items-center gap-2">
          <Wand2 className="h-4 w-4 text-studio-accent" />
          <div>
            <h3 className="text-xs font-semibold text-studio-text">Workflow & Trigger</h3>
            <p className="text-[11px] text-studio-text-muted">
              Choose when Vellum remasters pages with the native ONNX upscaler.
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-1.5">
          {MODE_OPTIONS.map((opt) => {
            const active = mode === opt.id;
            return (
              <button
                key={opt.id}
                type="button"
                onClick={() => updateField({ upscaleMode: opt.id })}
                className={`px-2.5 py-2 rounded-studio border text-left text-[11px] font-medium transition-colors cursor-pointer ${
                  active
                    ? 'border-studio-accent bg-studio-accent/15 text-studio-text'
                    : 'border-studio-border bg-studio-panel text-studio-text-secondary hover:bg-studio-hover hover:text-studio-text'
                }`}
              >
                {opt.label}
              </button>
            );
          })}
        </div>

        <p className="text-[10px] text-studio-text-muted">
          {mode === 'on_export'
            ? 'Zero extra SSD cache: pages are upscaled on the fly during export and vector text is composited sharply at full output resolution.'
            : mode === 'after_translate'
            ? 'Creates an editable high-resolution preview canvas after translation while keeping Restore-to-Raw aligned.'
            : 'Upscaling is off during regular translation. You can still run Upscale Current Project, Alt+5, or Batch Series Upscaling anytime.'}
        </p>

        <label className="flex items-start justify-between gap-3 pt-1 border-t border-studio-border/60 cursor-pointer select-none">
          <div>
            <div className="text-xs font-medium text-studio-text">Smart Skip</div>
            <div className="text-[10px] text-studio-text-muted">
              Skip pages already at or above target resolution — ideal for mixed old & modern collections.
            </div>
          </div>
          <PillToggle
            checked={smartSkip}
            onToggle={(next) => updateField({ upscaleSmartSkip: next })}
            className="mt-0.5"
          />
        </label>
      </section>

      {/* 2. Remaster Quality & Commercial Size Presets (2x2 Grid) */}
      <section className="rounded-studio border border-studio-border bg-studio-surface p-3.5 space-y-2.5">
        <div className="flex items-center gap-2">
          <Sparkles className="h-4 w-4 text-studio-accent" />
          <div>
            <h3 className="text-xs font-semibold text-studio-text">
              Remaster Quality & Commercial Size Presets
            </h3>
            <p className="text-[11px] text-studio-text-muted">
              Selecting a preset applies balanced resolution, format, and quality defaults.
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 gap-2">
          {UPSCALE_PRESETS.map((p) => {
            const active = preset === p.id;
            return (
              <button
                key={p.id}
                type="button"
                onClick={() => handleSelectPreset(p)}
                className={`p-3 rounded-studio border text-left transition-colors cursor-pointer ${
                  active
                    ? 'border-studio-accent bg-studio-accent/12 shadow-sm'
                    : 'border-studio-border bg-studio-panel hover:bg-studio-hover'
                }`}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-studio-text">{p.label}</span>
                  {p.recommended ? (
                    <span className="px-1.5 py-0.5 rounded text-[9px] font-semibold uppercase tracking-wider bg-studio-accent text-studio-accent-fg">
                      Recommended
                    </span>
                  ) : (
                    <span className="text-[10px] font-mono text-studio-text-muted">{p.tag}</span>
                  )}
                </div>
                <div className="mt-1 text-[11px] font-mono text-studio-text-secondary">
                  {p.dims}
                </div>
                <div className="mt-0.5 text-[10px] text-studio-text-muted">
                  {p.sizeRange} · {p.tag}
                </div>
              </button>
            );
          })}
        </div>
      </section>

      {/* 3. Output Format & Color Optimization */}
      <section className="rounded-studio border border-studio-border bg-studio-surface p-3.5 space-y-3">
        <div className="flex items-center gap-2">
          <ImageIcon className="h-4 w-4 text-studio-accent" />
          <div>
            <h3 className="text-xs font-semibold text-studio-text">
              Output Format & Color Optimization
            </h3>
            <p className="text-[11px] text-studio-text-muted">
              Fine-tune archive format, compression quality, and B&W ink purity.
            </p>
          </div>
        </div>

        <div className="grid grid-cols-3 gap-1.5">
          {FORMAT_OPTIONS.map((opt) => {
            const active = format === opt.id;
            return (
              <button
                key={opt.id}
                type="button"
                onClick={() => updateField({ upscaleFormat: opt.id })}
                className={`px-2.5 py-1.5 rounded-studio border text-[11px] font-medium transition-colors cursor-pointer ${
                  active
                    ? 'border-studio-accent bg-studio-accent/15 text-studio-text'
                    : 'border-studio-border bg-studio-panel text-studio-text-secondary hover:bg-studio-hover'
                }`}
              >
                {opt.label}
              </button>
            );
          })}
        </div>

        {format !== 'png' && (
          <div className="space-y-1">
            <div className="flex items-center justify-between text-[11px]">
              <span className="inline-flex items-center gap-1.5 text-studio-text-secondary">
                <span>Compression Quality</span>
                {targetVolumeMb > 0 && (
                  <span className="px-1.5 py-0.5 rounded text-[9px] font-semibold bg-studio-accent/20 text-studio-accent border border-studio-accent/40">
                    Managed by MVB
                  </span>
                )}
              </span>
              <span className="font-mono text-studio-text font-semibold">{quality}</span>
            </div>
            <input
              type="range"
              min={60}
              max={100}
              step={1}
              value={quality}
              onChange={(e) => updateField({ upscaleQuality: Number(e.target.value) })}
              className="w-full accent-studio-accent cursor-pointer"
            />
          </div>
        )}

        <div className="space-y-2 pt-1 border-t border-studio-border/60">
          <label className="flex items-center justify-between gap-3 cursor-pointer select-none">
            <div>
              <div className="text-xs font-medium text-studio-text">
                Auto 8-bit Grayscale for B&W Pages
              </div>
              <div className="text-[10px] text-studio-text-muted">
                Encodes B&W manga pages as 1-channel grayscale while preserving full RGB color covers & spreads.
              </div>
            </div>
            <PillToggle
              checked={autoGrayscale}
              onToggle={(next) => updateField({ upscaleAutoGrayscale: next })}
            />
          </label>

          <label className="flex items-center justify-between gap-3 cursor-pointer select-none">
            <div>
              <div className="text-xs font-medium text-studio-text">
                Zero-Chroma Clean Guard
              </div>
              <div className="text-[10px] text-studio-text-muted">
                Prevents color tinting on halftone screentones and black ink during AI upscaling.
              </div>
            </div>
            <PillToggle
              checked={zeroChroma}
              onToggle={(next) => updateField({ upscaleZeroChroma: next })}
            />
          </label>
        </div>
      </section>

      {/* 4. Scan Restoration & Export Rules */}
      <section className="rounded-studio border border-studio-border bg-studio-surface p-3.5 space-y-2.5">
        <div className="flex items-center gap-2">
          <Sparkles className="h-4 w-4 text-studio-accent" />
          <div>
            <h3 className="text-xs font-semibold text-studio-text">
              Scan Restoration & Export Rules
            </h3>
            <p className="text-[11px] text-studio-text-muted">
              CPU-only vintage scan cleanup, double-page spread layout, and archive size budget.
            </p>
          </div>
        </div>

        <div className="space-y-2">
          <label className="flex items-center justify-between gap-3 cursor-pointer select-none">
            <div>
              <div className="text-xs font-medium text-studio-text">
                Auto-Levels & Paper De-Yellowing
              </div>
              <div className="text-[10px] text-studio-text-muted">
                Restores yellowed 1990s scan paper to crisp white and faded ink to solid black.
              </div>
            </div>
            <PillToggle
              checked={autoLevels}
              onToggle={(next) => updateField({ upscaleAutoLevels: next })}
            />
          </label>

          <label className="flex items-center justify-between gap-3 cursor-pointer select-none">
            <div>
              <div className="text-xs font-medium text-studio-text">
                Vintage De-Moiré Filter
              </div>
              <div className="text-[10px] text-studio-text-muted">
                Edge-preserving bilateral pass to suppress halftone moiré waves before upscaling.
              </div>
            </div>
            <PillToggle
              checked={demoire}
              onToggle={(next) => updateField({ upscaleDemoire: next })}
            />
          </label>

          <label className="flex items-center justify-between gap-3 cursor-pointer select-none">
            <div>
              <div className="text-xs font-medium text-studio-text">
                Auto-Crop Scanner Borders
              </div>
              <div className="text-[10px] text-studio-text-muted">
                Trims dark scanner-lid bars and asymmetric blank margins, then re-centers B&W pages.
              </div>
            </div>
            <PillToggle
              checked={autoCrop}
              onToggle={(next) => updateField({ upscaleAutoCrop: next })}
            />
          </label>

          <div className="pt-2 border-t border-studio-border/60 space-y-2">
            <label className="flex items-center justify-between gap-3 cursor-pointer select-none">
              <div>
                <div className="text-xs font-medium text-studio-text">
                  Split Wide Spreads (RTL/LTR)
                </div>
                <div className="text-[10px] text-studio-text-muted">
                  Splits double-page spreads cleanly into two sequential pages in reading order.
                </div>
              </div>
              <PillToggle
                checked={splitSpreads}
                onToggle={(next) =>
                  updateField({
                    upscaleSplitSpreads: next,
                    ...(next ? { upscaleJoinSpreads: false } : {}),
                  })
                }
              />
            </label>

            <label className="flex items-center justify-between gap-3 cursor-pointer select-none">
              <div>
                <div className="text-xs font-medium text-studio-text">
                  Auto-Join Paired Pages (RTL/LTR)
                </div>
                <div className="text-[10px] text-studio-text-muted">
                  Keeps cover standalone and pairs consecutive portrait pages into spreads.
                </div>
              </div>
              <PillToggle
                checked={joinSpreads}
                onToggle={(next) =>
                  updateField({
                    upscaleJoinSpreads: next,
                    ...(next ? { upscaleSplitSpreads: false } : {}),
                  })
                }
              />
            </label>

            <div className="space-y-2 pt-1">
              <div className="flex items-center justify-between gap-3">
                <div>
                  <div className="text-xs font-medium text-studio-text">
                    Max Volume Budget (MB)
                  </div>
                  <div className="text-[10px] text-studio-text-muted">
                    Applies globally across Upscale &amp; Translation exports (JPEG, WebP, or PNG) as a strict size ceiling without artificial upscaling (0 = Off).
                  </div>
                </div>
                <input
                  type="number"
                  min={0}
                  max={100000}
                  step={5}
                  value={targetVolumeMb}
                  onFocus={(e) => e.target.select()}
                  onChange={(e) => {
                    const val = Math.max(0, Math.min(100000, Math.round(Number(e.target.value) || 0)));
                    updateField({ upscaleTargetVolumeMb: val });
                  }}
                  className="w-20 h-7 px-2 rounded-studio border border-studio-border bg-studio-panel text-xs font-mono text-right text-studio-text shrink-0"
                />
              </div>
              <div className="flex flex-wrap items-center gap-1.5">
                {[
                  { val: 0, label: 'Off (0)' },
                  { val: 50, label: '50 MB' },
                  { val: 100, label: '100 MB' },
                  { val: 250, label: '250 MB' },
                  { val: 400, label: '400 MB' },
                ].map((chip) => {
                  const active = targetVolumeMb === chip.val;
                  return (
                    <button
                      key={chip.val}
                      type="button"
                      onClick={() => updateField({ upscaleTargetVolumeMb: chip.val })}
                      className={`px-2 py-0.5 rounded-full border text-[10px] font-medium transition-colors cursor-pointer ${
                        active
                          ? 'bg-studio-accent text-studio-accent-fg border-studio-accent'
                          : 'bg-studio-panel text-studio-text-secondary border-studio-border hover:bg-studio-hover hover:text-studio-text'
                      }`}
                    >
                      {chip.label}
                    </button>
                  );
                })}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* 5. Live Volume Estimator Banner */}
      <section className="rounded-studio border border-studio-accent/40 bg-studio-accent/10 px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <Gauge className="h-4 w-4 text-studio-accent shrink-0" />
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <div className="text-xs font-semibold text-studio-text">
                Est. Volume Size: ~{estimator.totalMb} MB · {estimator.sizeClass}
              </div>
              {targetVolumeMb > 0 && (
                estimator.totalMb <= targetVolumeMb ? (
                  <span className="px-2 py-0.5 rounded-full text-[10px] font-medium bg-studio-success/15 text-studio-success border border-studio-success/40">
                    Uncapped · Natural ~{estimator.totalMb} MB (Full Quality)
                  </span>
                ) : (
                  <span className="px-2 py-0.5 rounded-full text-[10px] font-medium bg-studio-accent/20 text-studio-accent border border-studio-accent/40">
                    Capped at ≤ {targetVolumeMb} MB · Auto-tuned across {estimator.count} pages
                  </span>
                )
              )}
            </div>
            <div className="text-[10px] font-mono text-studio-text-muted">
              Based on {estimator.count} pages{estimator.isDefaultCount ? ' (standard volume)' : ' (active project)'} · Extra GPU time: {estimator.timeLabel}
            </div>
          </div>
        </div>
      </section>

      {/* 5. Model & Hardware Controls (Collapsible Advanced Card) */}
      <section className="rounded-studio border border-studio-border bg-studio-surface overflow-hidden">
        <button
          type="button"
          onClick={() => setAdvancedOpen((v) => !v)}
          className="w-full px-3.5 py-2.5 flex items-center justify-between text-left hover:bg-studio-hover transition-colors cursor-pointer"
        >
          <div>
            <div className="text-xs font-semibold text-studio-text">
              Advanced: ONNX Models & Hardware Controls
            </div>
            <div className="text-[10px] text-studio-text-muted">
              Model routing, custom drop-in .onnx slots, and tile size ({tileSize} px)
            </div>
          </div>
          {advancedOpen ? (
            <ChevronDown className="h-4 w-4 text-studio-text-muted" />
          ) : (
            <ChevronRight className="h-4 w-4 text-studio-text-muted" />
          )}
        </button>

        {advancedOpen && (
          <div className="p-3.5 pt-2 border-t border-studio-border space-y-3">
            <div className="space-y-1.5">
              <div className="text-[11px] font-medium text-studio-text-secondary">
                Model Routing
              </div>
              <div className="grid grid-cols-2 sm:grid-cols-4 gap-1.5">
                {ROUTING_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => updateField({ upscaleModelRouting: opt.id })}
                    className={`px-2 py-1.5 rounded-studio border text-[11px] font-medium cursor-pointer transition-colors ${
                      routing === opt.id
                        ? 'border-studio-accent bg-studio-accent/15 text-studio-text'
                        : 'border-studio-border bg-studio-panel text-studio-text-secondary hover:bg-studio-hover'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>

            {/* Model Slots */}
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
              {[
                {
                  label: 'Manga B&W Slot',
                  field: 'upscaleBwModel',
                  value: bwModel,
                  meta: bwSlotModel,
                },
                {
                  label: 'Color / Illustration Slot',
                  field: 'upscaleColorModel',
                  value: colorModel,
                  meta: colorSlotModel,
                },
              ].map((slot) => (
                <div
                  key={slot.field}
                  className="rounded-studio border border-studio-border bg-studio-panel p-2.5 space-y-2"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-[11px] font-semibold text-studio-text">
                      {slot.label}
                    </span>
                    {slot.meta?.installed ? (
                      <span className="inline-flex items-center gap-1 text-[10px] font-mono text-studio-success">
                        <CheckCircle2 className="h-3 w-3" />
                        Ready ({slot.meta.size_mb} MB)
                      </span>
                    ) : (
                      <button
                        type="button"
                        onClick={() => openModal('models')}
                        className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-studio-accent text-studio-accent-fg text-[10px] font-medium cursor-pointer"
                      >
                        <Download className="h-3 w-3" />
                        Download
                      </button>
                    )}
                  </div>
                  <select
                    value={slot.value}
                    onChange={(e) => updateField({ [slot.field]: e.target.value })}
                    className="w-full h-7 px-2 rounded-studio border border-studio-border bg-studio-surface text-[11px] text-studio-text"
                  >
                    {(() => {
                      const isBwSlot = slot.field === 'upscaleBwModel';
                      const targetRole = isBwSlot ? 'bw' : 'color';
                      const allModels = modelsData.models || [];
                      const recommended = allModels.filter((m) => m.role === targetRole);
                      const others = allModels.filter((m) => m.role !== targetRole);
                      return (
                        <>
                          <optgroup
                            label={
                              isBwSlot
                                ? 'Recommended for Manga B&W'
                                : 'Recommended for Color & Covers'
                            }
                          >
                            {recommended.map((m) => (
                              <option key={m.id} value={m.id}>
                                {m.name}
                              </option>
                            ))}
                          </optgroup>
                          {others.length > 0 && (
                            <optgroup label="Custom & Other Models">
                              {others.map((m) => (
                                <option key={m.id} value={m.id}>
                                  {m.name}
                                </option>
                              ))}
                            </optgroup>
                          )}
                        </>
                      );
                    })()}
                  </select>
                </div>
              ))}
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
              <p className="text-[10px] text-studio-text-muted">
                Tip: Drop any custom MangaJaNai / IllustrationJaNai .onnx into{' '}
                <code className="font-mono text-studio-text">./models/upscale/</code>.
              </p>
              <button
                type="button"
                onClick={refreshModels}
                disabled={loadingModels}
                className="studio-btn h-7 px-2.5 text-[11px]"
              >
                {loadingModels ? (
                  <Loader2 className="h-3 w-3 animate-spin" />
                ) : (
                  <RefreshCw className="h-3 w-3" />
                )}
                <span>Refresh Custom Models</span>
              </button>
            </div>

            <div className="flex items-center justify-between gap-3 pt-2 border-t border-studio-border/60">
              <div>
                <div className="text-xs font-medium text-studio-text">ONNX Tile Size</div>
                <div className="text-[10px] text-studio-text-muted">
                  Use 256 px on 4 GB GPUs to stay comfortably under VRAM limits.
                </div>
              </div>
              <div className="flex items-center gap-1.5">
                {[
                  { size: 256, label: '256 px (Recommended)' },
                  { size: 512, label: '512 px (High VRAM)' },
                ].map((opt) => (
                  <button
                    key={opt.size}
                    type="button"
                    onClick={() => updateField({ upscaleTileSize: opt.size })}
                    className={`px-2.5 py-1 rounded-studio border text-[11px] font-medium cursor-pointer ${
                      tileSize === opt.size
                        ? 'border-studio-accent bg-studio-accent/15 text-studio-text'
                        : 'border-studio-border bg-studio-panel text-studio-text-secondary hover:bg-studio-hover'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
