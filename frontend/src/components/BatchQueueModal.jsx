import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ArrowDown,
  ArrowUp,
  CheckCircle2,
  Download,
  FileArchive,
  FolderOpen,
  FolderSearch,
  Layers,
  Loader2,
  Maximize2,
  Minus,
  Pause,
  Pencil,
  Play,
  Sliders,
  Square,
  Trash2,
  Wand2,
  X,
} from 'lucide-react';
import { useShallow } from 'zustand/react/shallow';
import useEditorStore from '../store/useEditorStore.js';
import { inspectUpscaleSource } from '../utils/pipelineApi.js';
import { UPSCALE_PRESETS } from './settings/UpscaleTab.jsx';

const PRESET_LABELS = {
  compact: 'Compact (~1200x1800)',
  commercial: 'Commercial (~1800x2700)',
  collector: 'Collector (~2560x3840)',
  archival: 'Archival (~2800x4200)',
};

const STATUS_BADGES = {
  queued: 'border-studio-border bg-studio-surface text-studio-text-muted',
  importing: 'border-studio-accent/40 bg-studio-accent/10 text-studio-accent',
  processing: 'border-studio-accent/50 bg-studio-accent/15 text-studio-accent',
  ready: 'border-emerald-500/40 bg-emerald-500/10 text-emerald-400',
  exporting: 'border-studio-accent/40 bg-studio-accent/10 text-studio-accent',
  done: 'border-studio-success/40 bg-studio-success/10 text-studio-success',
  skipped: 'border-studio-border bg-studio-surface text-studio-text-secondary',
  error: 'border-studio-danger/40 bg-studio-danger/10 text-studio-danger',
};

function stripArchiveExt(name) {
  return String(name || '').replace(/\.(cbz|zip|cbr|rar|pdf)$/i, '');
}

export default function BatchQueueModal({
  isOpen,
  batchMode = 'tl',
  isMinimized = false,
  mode = 'tl',
  upscaleTargetHeight = 2700,
  onMinimize,
  onRestore,
  onClose,
  onOpenUpscaleSettings,
  apiBaseUrl,
  queueItems,
  setQueueItems,
  runMode,
  setRunMode,
  exportFormat,
  setExportFormat,
  outputDir,
  setOutputDir,
  filenamePattern,
  setFilenamePattern,
  skipExisting,
  setSkipExisting,
  purgeCacheBetween,
  setPurgeCacheBetween,
  shareSeriesContinuity,
  setShareSeriesContinuity,
  activeProjectId,
  isQueueRunning,
  isPaused = false,
  onTogglePause,
  onStartQueue,
  onStopQueue,
  onEditItem,
  onBatchExportSelected,
  onClearAndPurgeCaches,
}) {
  const backdropMouseDownRef = useRef(false);
  const [profiles, setProfiles] = useState([]);
  const [busyAdd, setBusyAdd] = useState(false);
  const [sheetBusyId, setSheetBusyId] = useState(null);
  const [sheetDoneId, setSheetDoneId] = useState(null);
  const [sheetBusy, setSheetBusy] = useState(false);
  const [sheetFeedback, setSheetFeedback] = useState(null);

  const {
    upscalePreset,
    upscaleSmartSkip,
    autoDeleteTitleCacheAfterExport,
    updatePipelineConfig,
    persistSettingsToBackend,
  } = useEditorStore(
    useShallow((s) => ({
      upscalePreset: s.pipelineConfig.upscalePreset || 'commercial',
      upscaleSmartSkip: s.pipelineConfig.upscaleSmartSkip !== false,
      autoDeleteTitleCacheAfterExport: Boolean(
        s.pipelineConfig.autoDeleteTitleCacheAfterExport
      ),
      updatePipelineConfig: s.updatePipelineConfig,
      persistSettingsToBackend: s.persistSettingsToBackend,
    }))
  );
  const activePresetMeta = useMemo(
    () => UPSCALE_PRESETS.find((p) => p.id === upscalePreset) || UPSCALE_PRESETS[1],
    [upscalePreset]
  );
  const isTlUpscale = batchMode === 'tl_upscale';

  const isUpscaleOnly = mode === 'upscale';
  const isTlPlusUpscale = mode === 'tl_upscale';
  const presetBadgeLabel = PRESET_LABELS[upscalePreset] || `Custom (~${upscaleTargetHeight}px)`;
  const base = String(apiBaseUrl || '').replace(/\/+$/, '');

  const upscaleSummary = useMemo(() => {
    if (!isUpscaleOnly) return null;
    const completed = (queueItems || []).filter(
      (it) => it && (it.status === 'done' || it.status === 'exported' || it.status === 'completed')
    );
    if (completed.length === 0) return null;
    let processed = 0;
    let skipped = 0;
    let bw = 0;
    let color = 0;
    let totalBytes = 0;
    let totalMs = 0;
    let sampleItem = null;
    for (const it of completed) {
      const r = it.upscaleReport || it.upscaleStats || it;
      processed += Number(r.processed_pages ?? r.processedPages ?? it.totalPages ?? 0) || 0;
      skipped += Number(r.skipped_pages ?? r.skippedPages ?? 0) || 0;
      bw += Number(r.bw_pages ?? r.bwPages ?? 0) || 0;
      color += Number(r.color_pages ?? r.colorPages ?? 0) || 0;
      totalBytes += Number(r.output_size_bytes ?? r.outputSizeBytes ?? 0) || 0;
      totalMs += Number(r.elapsed_ms ?? r.elapsedMs ?? 0) || 0;
      if (!sampleItem && (it.sourcePath || it.path) && (it.outputPath || r.output_path)) {
        sampleItem = {
          sourcePath: it.sourcePath || it.path,
          outputPath: it.outputPath || r.output_path,
        };
      }
    }
    return {
      completedCount: completed.length,
      processed,
      skipped,
      bw,
      color,
      outputMb: totalBytes > 0 ? (totalBytes / (1024 * 1024)).toFixed(1) : null,
      avgMs: processed > 0 && totalMs > 0 ? Math.round(totalMs / processed) : null,
      sampleItem,
    };
  }, [isUpscaleOnly, queueItems]);

  const handleGenerateComparisonSheet = useCallback(async () => {
    if (!upscaleSummary?.sampleItem || sheetBusy) return;
    setSheetBusy(true);
    setSheetFeedback(null);
    try {
      const resp = await fetch(`${base}/api/upscale/comparison-sheet`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          source_path: upscaleSummary.sampleItem.sourcePath,
          output_path: upscaleSummary.sampleItem.outputPath,
          reveal: true,
        }),
      });
      const data = await resp.json().catch(() => ({}));
      if (!resp.ok) {
        throw new Error(data?.detail || `HTTP ${resp.status}`);
      }
      setSheetFeedback({ type: 'ok', text: `Saved 2x2 sheet: ${data.sheet_path || 'done'}` });
    } catch (err) {
      setSheetFeedback({ type: 'err', text: err?.message || 'Failed to generate comparison sheet' });
    } finally {
      setSheetBusy(false);
    }
  }, [base, upscaleSummary, sheetBusy]);

  const fetchProfiles = useCallback(async () => {
    if (isUpscaleOnly) return;
    try {
      const resp = await fetch(`${base}/api/series-profiles`, {
        headers: { Accept: 'application/json' },
      });
      if (!resp.ok) return;
      const data = await resp.json();
      if (Array.isArray(data?.profiles)) {
        setProfiles(data.profiles);
      }
    } catch {
      // ignore
    }
  }, [base, isUpscaleOnly]);

  const matchProfileForTitle = useCallback(
    async (title) => {
      if (isUpscaleOnly) return '';
      try {
        const resp = await fetch(`${base}/api/series-profiles/match`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ title }),
        });
        if (!resp.ok) return '';
        const data = await resp.json();
        return data?.matched && data?.profile?.slug ? data.profile.slug : '';
      } catch {
        return '';
      }
    },
    [base, isUpscaleOnly]
  );

  const inspectSourceForUpscale = useCallback(
    async (path, kind) => {
      try {
        const resp = await fetch(`${base}/api/upscale/inspect-source`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            path,
            kind,
            target_height: Number(upscaleTargetHeight || 2700),
          }),
        });
        if (!resp.ok) return null;
        const data = await resp.json();
        const srcW = data?.source_width || data?.width || 0;
        const srcH = data?.source_height || data?.height || 0;
        const tgtW = data?.target_width || 0;
        const tgtH = data?.target_height || Number(upscaleTargetHeight || 2700);
        const autoSkip = Boolean(data?.auto_skip || data?.skip);
        return {
          sourceRes: srcW > 0 && srcH > 0 ? `${srcW}x${srcH}` : null,
          targetRes: tgtW > 0 && tgtH > 0 ? `${tgtW}x${tgtH}` : null,
          autoSkip,
          pageCount: data?.page_count ?? null,
        };
      } catch {
        return null;
      }
    },
    [base, upscaleTargetHeight]
  );

  const enqueueEntries = useCallback(
    async (rawItems) => {
      if (!rawItems || rawItems.length === 0) return;
      const existingPaths = new Set(queueItems.map((q) => q.path));
      const newOnes = [];
      for (let i = 0; i < rawItems.length; i += 1) {
        const raw = rawItems[i];
        if (!raw?.path || existingPaths.has(raw.path)) continue;
        existingPaths.add(raw.path);
        const title = raw.name || raw.path.split(/[\\/]/).pop() || `Item_${i + 1}`;
        const matchedSlug = isUpscaleOnly ? '' : await matchProfileForTitle(title);
        let inspectInfo = null;
        if (isUpscaleOnly) {
          try {
            inspectInfo = await inspectUpscaleSource(raw.path, {
              apiBaseUrl: base,
              preset: upscalePreset,
              smartSkip: upscaleSmartSkip,
            });
          } catch {
            inspectInfo = null;
          }
        }
        const uid = `q_${Date.now()}_${i}_${Math.random().toString(36).slice(2, 6)}`;
        const kind = raw.kind === 'folder' ? 'folder' : 'archive';
        newOnes.push({
          id: uid,
          projectId: `qproj_${uid}`,
          kind,
          name: title,
          stem: stripArchiveExt(title),
          path: raw.path,
          pageCount: inspectInfo?.page_count ?? raw.page_count ?? null,
          inspectInfo,
          profileSlug: matchedSlug,
          inspectPreview: inspectInfo,
          status: 'queued',
          progressText: 'Queued',
          exportStatus: null,
          selected: true,
          error: null,
        });
      }
      if (newOnes.length > 0) {
        setQueueItems((prev) => [...prev, ...newOnes]);
      }
    },
    [queueItems, matchProfileForTitle, setQueueItems, isUpscaleOnly, base, upscalePreset, upscaleSmartSkip]
  );

  useEffect(() => {
    if (isOpen && !isUpscaleOnly) {
      fetchProfiles();
    }
  }, [isOpen, isUpscaleOnly, fetchProfiles]);

  const pickPaths = async (mode, title) => {
    const resp = await fetch(`${base}/api/system/pick-paths`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ mode, ...(title ? { title } : {}) }),
    });
    if (!resp.ok) return [];
    const data = await resp.json();
    if (data?.cancelled || !Array.isArray(data?.paths)) return [];
    return data.paths;
  };

  const handleAddCbzFiles = async () => {
    if (busyAdd || isQueueRunning) return;
    setBusyAdd(true);
    try {
      const paths = await pickPaths('files');
      await enqueueEntries(
        paths.map((p) => ({
          kind: 'archive',
          name: p.split(/[\\/]/).pop() || p,
          path: p,
        }))
      );
    } finally {
      setBusyAdd(false);
    }
  };

  const handleAddFolder = async () => {
    if (busyAdd || isQueueRunning) return;
    setBusyAdd(true);
    try {
      const paths = await pickPaths('folder', 'Select Manga Folder');
      if (paths[0]) {
        await enqueueEntries([
          {
            kind: 'folder',
            name: paths[0].split(/[\\/]/).pop() || paths[0],
            path: paths[0],
          },
        ]);
      }
    } finally {
      setBusyAdd(false);
    }
  };

  const handleScanRoot = async () => {
    if (busyAdd || isQueueRunning) return;
    setBusyAdd(true);
    try {
      const paths = await pickPaths('folder', 'Select Root Folder to Scan');
      if (!paths[0]) return;
      const resp = await fetch(`${base}/api/import/scan-batch-root`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ folder: paths[0] }),
      });
      if (!resp.ok) return;
      const data = await resp.json();
      if (Array.isArray(data?.items)) {
        await enqueueEntries(data.items);
      }
    } finally {
      setBusyAdd(false);
    }
  };

  const handlePickOutputDir = async () => {
    if (isQueueRunning) return;
    const paths = await pickPaths('folder', 'Select Output Folder');
    if (paths[0]) {
      setOutputDir(paths[0]);
    }
  };

  const handleClickBatchExport = async () => {
    if (isQueueRunning) return;
    const exportable = queueItems.filter(
      (q) => q.selected !== false && (q.status === 'ready' || q.status === 'done')
    );
    if (exportable.length === 0) return;

    const paths = await pickPaths('folder', 'Save Batch Export To Folder');
    if (!paths[0]) return; // user cancelled cleanly
    setOutputDir(paths[0]);
    onBatchExportSelected?.(exportable, exportFormat, paths[0]);
  };

  const moveItem = (idx, delta) => {
    const target = idx + delta;
    if (target < 0 || target >= queueItems.length) return;
    setQueueItems((prev) => {
      const next = [...prev];
      const [item] = next.splice(idx, 1);
      next.splice(target, 0, item);
      return next;
    });
  };

  const toggleSelectAll = (checked) => {
    setQueueItems((prev) => prev.map((q) => ({ ...q, selected: checked })));
  };

  const checkedItems = useMemo(
    () => queueItems.filter((q) => q.selected !== false),
    [queueItems]
  );

  const stats = useMemo(() => {
    let ready = 0;
    let done = 0;
    let skipped = 0;
    let error = 0;
    let selectedCount = 0;
    let selectedExportable = 0;
    let allSelected = queueItems.length > 0;
    for (const q of queueItems) {
      if (q.status === 'ready') ready += 1;
      else if (q.status === 'done') done += 1;
      else if (q.status === 'skipped') skipped += 1;
      else if (q.status === 'error') error += 1;
      if (q.selected === false) {
        allSelected = false;
      } else {
        selectedCount += 1;
        if (q.status === 'ready' || q.status === 'done') {
          selectedExportable += 1;
        }
      }
    }
    return {
      ready,
      done,
      skipped,
      error,
      selectedCount,
      selectedExportable,
      allSelected,
      someSelected: selectedCount > 0 && selectedCount < queueItems.length,
      total: queueItems.length,
    };
  }, [queueItems]);

  const canStartQueue = !isQueueRunning && stats.selectedCount > 0;

  const handleClickStartQueue = async () => {
    if (isQueueRunning) return;
    if (checkedItems.length === 0) {
      setSheetFeedback({
        type: 'err',
        text: 'Select at least 1 manga row above before starting.',
      });
      return;
    }
    setSheetFeedback(null);
    const selectedIdList = checkedItems.map((q) => q.id);
    if ((runMode === 'auto_export' || isUpscaleOnly) && !outputDir.trim()) {
      const paths = await pickPaths(
        'folder',
        isUpscaleOnly ? 'Select Upscaled Output Folder' : 'Select Auto-Export Output Folder'
      );
      if (!paths[0]) {
        setSheetFeedback({
          type: 'err',
          text: 'Output folder is required to start.',
        });
        return;
      }
      setOutputDir(paths[0]);
      onStartQueue?.(profiles, selectedIdList, paths[0], batchMode);
      return;
    }
    onStartQueue?.(profiles, selectedIdList, null, batchMode);
  };

  useEffect(() => {
    if (!isOpen || isMinimized) return;
    const handleKeyDown = (e) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        if (isQueueRunning) {
          onMinimize?.();
        } else {
          onClose?.();
        }
      }
    };
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [isOpen, isMinimized, isQueueRunning, onMinimize, onClose]);

  const activeQueueItem = useMemo(
    () =>
      queueItems.find((q) =>
        q.status === 'processing' || q.status === 'importing' || q.status === 'exporting'
      ) ||
      queueItems.find((q) => Boolean(activeProjectId) && q.projectId === activeProjectId) ||
      null,
    [queueItems, activeProjectId]
  );

  if (!isOpen) return null;

  const processedCount = stats.ready + stats.done + stats.skipped + stats.error;
  const targetTotalCount = stats.selectedCount > 0 ? stats.selectedCount : stats.total;

  return (
    <>
      {isMinimized && (
        <div
          data-testid="batch-queue-minimized-pill"
          onClick={() => onRestore?.()}
          role="button"
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === 'Enter' || e.key === ' ') {
              e.preventDefault();
              onRestore?.();
            }
          }}
          title="Click to restore Batch Series Queue"
          className="fixed bottom-10 right-4 z-40 pointer-events-auto flex items-center gap-2.5 px-3 py-2 bg-studio-panel border border-studio-accent/60 shadow-xl rounded-xl cursor-pointer hover:border-studio-accent transition-colors max-w-[360px]"
        >
          {isQueueRunning ? (
            <span
              className={`h-2.5 w-2.5 rounded-full shrink-0 ${
                isPaused ? 'bg-studio-accent' : 'bg-studio-accent animate-pulse'
              }`}
            />
          ) : (
            <CheckCircle2 className="h-3.5 w-3.5 text-studio-success shrink-0" />
          )}
          <div className="min-w-0 flex-1">
            <div className="flex items-center gap-1.5 text-[11px] font-semibold text-studio-text">
              <span className="shrink-0">Batch Queue</span>
              <span className="text-studio-text-muted">·</span>
              <span className="font-mono text-studio-accent tabular-nums shrink-0">
                {processedCount}/{targetTotalCount}
              </span>
              {isQueueRunning && isPaused && (
                <span className="rounded-studio-sm bg-studio-accent/20 text-studio-accent border border-studio-accent/40 px-1 py-0.2 font-mono text-[9px] uppercase shrink-0">
                  Paused
                </span>
              )}
              {activeQueueItem?.progressText && isQueueRunning && !isPaused && (
                <span className="font-mono text-[10px] text-studio-text-muted truncate">
                  ({activeQueueItem.progressText})
                </span>
              )}
            </div>
            {activeQueueItem?.name && (
              <div className="text-[10px] text-studio-text-muted truncate">
                {activeQueueItem.name}
              </div>
            )}
          </div>
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onRestore?.();
            }}
            title="Expand Batch Series Queue"
            aria-label="Expand Batch Queue"
            className="p-1 rounded-studio-sm text-studio-text-muted hover:text-studio-text hover:bg-studio-hover cursor-pointer shrink-0"
          >
            <Maximize2 className="h-3.5 w-3.5" />
          </button>
          {isQueueRunning && onTogglePause && (
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                onTogglePause();
              }}
              title={isPaused ? 'Resume batch queue' : 'Pause batch queue'}
              aria-label={isPaused ? 'Resume Batch Queue' : 'Pause Batch Queue'}
              className={`p-1 rounded-studio-sm cursor-pointer shrink-0 transition-colors ${
                isPaused
                  ? 'bg-studio-accent text-studio-accent-fg hover:opacity-90'
                  : 'border border-studio-border bg-studio-surface text-studio-text hover:bg-studio-hover'
              }`}
            >
              {isPaused ? (
                <Play className="h-3 w-3 fill-current" />
              ) : (
                <Pause className="h-3 w-3" />
              )}
            </button>
          )}
          {isQueueRunning && (
            <button
              type="button"
              onClick={(e) => {
                e.stopPropagation();
                onStopQueue?.();
              }}
              title="Stop active batch queue"
              aria-label="Stop Batch Queue"
              className="p-1 rounded-studio-sm bg-red-600/90 hover:bg-red-500 text-white cursor-pointer shrink-0"
            >
              <Square className="h-3 w-3 fill-current" />
            </button>
          )}
        </div>
      )}

      <div
        className={`fixed inset-0 z-50 flex items-center justify-center bg-black/60 p-4 ${
          isMinimized ? 'hidden' : ''
        }`}
        onMouseDown={(e) => {
          backdropMouseDownRef.current = e.target === e.currentTarget;
        }}
        onClick={(e) => {
          if (backdropMouseDownRef.current && e.target === e.currentTarget) {
            if (isQueueRunning) onMinimize?.();
            else onClose?.();
          }
          backdropMouseDownRef.current = false;
        }}
      >
        <div
          className="w-full max-w-5xl max-h-[88vh] flex flex-col rounded-studio-md border border-studio-border bg-studio-panel shadow-2xl overflow-hidden"
          onClick={(e) => e.stopPropagation()}
        >
          {/* Header */}
          <div className="px-4 py-3 border-b border-studio-border flex items-center justify-between gap-2 shrink-0">
            <div className="flex items-center gap-2 min-w-0">
              {isUpscaleOnly ? (
                <Wand2 className="h-4 w-4 text-studio-accent shrink-0" />
              ) : (
                <Layers className="h-4 w-4 text-studio-accent shrink-0" />
              )}
              <div className="min-w-0">
                <div className="flex flex-wrap items-center gap-2">
                  <h2 className="text-xs font-semibold uppercase tracking-wider text-studio-text">
                    {isUpscaleOnly
                      ? 'Batch Series Upscaling (Upscale Only)'
                      : isTlUpscale
                      ? 'Batch Series Queue (TL + Upscale)'
                      : 'Batch Series Queue (TL Only)'}
                  </h2>
                  {(isTlUpscale || isUpscaleOnly) && (
                    <button
                      type="button"
                      onClick={() => onOpenUpscaleSettings?.()}
                      title="Open Settings → 07 Upscale"
                      className="inline-flex items-center gap-1 px-2 py-0.5 rounded-studio-sm border border-studio-accent/40 bg-studio-accent/10 text-[10px] font-mono text-studio-accent hover:bg-studio-accent/20 cursor-pointer"
                    >
                      <Sliders className="h-2.5 w-2.5" />
                      <span>
                        {activePresetMeta.label} · {activePresetMeta.dims.split(' ')[0]}
                      </span>
                    </button>
                  )}
                </div>
                <p className="text-[11px] text-studio-text-muted truncate">
                  {isUpscaleOnly
                    ? 'Zero-cache streaming ONNX archive upscaler (works offline without LLM).'
                    : isTlUpscale
                    ? 'Translates each title completely, unloads TL VRAM, then stream-upscales & exports vector-sharp pages.'
                    : 'Queue multiple .cbz archives or folders, process 1-by-1, edit any title in Vellum, and batch-export to .cbz / .pdf.'}
                </p>
              </div>
            </div>
            <div className="flex items-center gap-1 shrink-0">
              <button
                type="button"
                onClick={() => onMinimize?.()}
                title="Minimize to inspect live canvas (keeps queue running)"
                aria-label="Minimize Batch Queue"
                className="p-1 rounded-studio-sm text-studio-text-muted hover:text-studio-text hover:bg-studio-hover cursor-pointer"
              >
                <Minus className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={() => (isQueueRunning ? onMinimize?.() : onClose?.())}
                title={isQueueRunning ? 'Minimize while queue runs' : 'Close Batch Queue'}
                className="p-1 rounded-studio-sm text-studio-text-muted hover:text-studio-text hover:bg-studio-hover cursor-pointer"
                aria-label="Close Batch Queue"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          </div>

        {/* Source Buttons + Mode/Format Controls */}
        <div className="px-4 py-3 border-b border-studio-border bg-studio-surface/50 space-y-2.5 shrink-0">
          <div className="flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={busyAdd || isQueueRunning}
              onClick={handleAddCbzFiles}
              className="studio-btn h-7 px-2.5 text-[11px] font-medium"
            >
              <FileArchive className="h-3.5 w-3.5 text-studio-accent" />
              <span>Add .cbz Files</span>
            </button>
            <button
              type="button"
              disabled={busyAdd || isQueueRunning}
              onClick={handleAddFolder}
              className="studio-btn h-7 px-2.5 text-[11px] font-medium"
            >
              <FolderOpen className="h-3.5 w-3.5 text-studio-accent" />
              <span>Add Manga Folder</span>
            </button>
            <button
              type="button"
              disabled={busyAdd || isQueueRunning}
              onClick={handleScanRoot}
              className="studio-btn h-7 px-2.5 text-[11px] font-medium"
            >
              {busyAdd ? (
                <Loader2 className="h-3.5 w-3.5 animate-spin text-studio-accent" />
              ) : (
                <FolderSearch className="h-3.5 w-3.5 text-studio-accent" />
              )}
              <span>Scan Root Folder</span>
            </button>

            <div className="ml-auto flex items-center gap-2 text-[11px] font-mono text-studio-text-secondary">
              <span>
                {stats.ready + stats.done}/{stats.total} processed
                {stats.ready > 0 ? ` · ${stats.ready} ready` : ''}
                {stats.done > 0 ? ` · ${stats.done} exported` : ''}
                {stats.skipped > 0 ? ` · ${stats.skipped} skipped` : ''}
                {stats.error > 0 ? ` · ${stats.error} err` : ''}
              </span>
            </div>
          </div>

          {/* [H] Remaster Summary Banner (Upscale Only) */}
          {upscaleSummary && (
            <div className="rounded-studio border border-studio-success/40 bg-studio-success/10 px-3 py-2 flex flex-wrap items-center justify-between gap-2 text-[11px]">
              <div className="font-semibold text-studio-success">
                Remaster Summary ({upscaleSummary.volumes} {upscaleSummary.volumes === 1 ? 'volume' : 'volumes'})
              </div>
              <div className="flex flex-wrap items-center gap-3 font-mono text-[10px] text-studio-text">
                <span>Pages: <strong>{upscaleSummary.totalPages}</strong></span>
                <span>Smart Skip: <strong>{upscaleSummary.skippedPages}</strong></span>
                <span>B&amp;W / Color: <strong>{upscaleSummary.bwPages}</strong> / <strong>{upscaleSummary.colorPages}</strong></span>
                <span>Output: <strong>{upscaleSummary.outputMb} MB</strong></span>
                <span>Avg: <strong>{upscaleSummary.avgMsPerPage} ms/p</strong></span>
              </div>
            </div>
          )}

          {/* Run Mode + Export Format Segmented Controls */}
          <div className="flex flex-wrap items-center gap-3">
            {!isUpscaleOnly && (
            <div className="flex items-center gap-1.5">
              <span className="text-[11px] text-studio-text-secondary shrink-0">
                Run Mode:
              </span>
              <div className="inline-flex rounded-studio-sm border border-studio-border bg-studio-panel p-0.5">
                {[
                  { id: 'review', label: 'Process & Keep Editable' },
                  { id: 'auto_export', label: 'Process & Auto-Export' },
                ].map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    disabled={isQueueRunning}
                    onClick={() => setRunMode(opt.id)}
                    className={`h-6 px-2.5 rounded-studio-sm text-[11px] font-medium transition-colors cursor-pointer ${
                      runMode === opt.id
                        ? 'bg-studio-accent/20 text-studio-accent border border-studio-accent/40'
                        : 'text-studio-text-secondary hover:text-studio-text border border-transparent'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>
            )}

            <div className="flex items-center gap-1.5">
              <span className="text-[11px] text-studio-text-secondary shrink-0">
                Format:
              </span>
              <div className="inline-flex rounded-studio-sm border border-studio-border bg-studio-panel p-0.5">
                {[
                  { id: 'cbz', label: 'CBZ' },
                  { id: 'pdf', label: 'PDF' },
                  { id: 'both', label: 'CBZ + PDF' },
                ].map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    disabled={isQueueRunning}
                    onClick={() => setExportFormat(opt.id)}
                    className={`h-6 px-2.5 rounded-studio-sm text-[11px] font-medium transition-colors cursor-pointer ${
                      exportFormat === opt.id
                        ? 'bg-studio-accent/20 text-studio-accent border border-studio-accent/40'
                        : 'text-studio-text-secondary hover:text-studio-text border border-transparent'
                    }`}
                  >
                    {opt.label}
                  </button>
                ))}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-12 gap-2 items-center">
            <div className="md:col-span-7 flex items-center gap-1.5">
              <span className="text-[11px] text-studio-text-secondary shrink-0">
                Output Folder:
              </span>
              <input
                type="text"
                value={outputDir}
                onChange={(e) => setOutputDir(e.target.value)}
                disabled={isQueueRunning}
                placeholder={
                  runMode === 'review'
                    ? 'Optional in Review Mode (chosen when you click Batch Export Selected)…'
                    : 'Required for Auto-Export (select destination folder)…'
                }
                className="studio-input flex-1 h-7 px-2 text-[11px] font-mono"
              />
              <button
                type="button"
                disabled={isQueueRunning}
                onClick={handlePickOutputDir}
                className="studio-btn h-7 px-2 text-[11px] shrink-0"
              >
                Browse…
              </button>
            </div>
            <div className="md:col-span-5 flex items-center gap-1.5">
              <span className="text-[11px] text-studio-text-secondary shrink-0">
                Name Pattern:
              </span>
              <input
                type="text"
                value={filenamePattern}
                onChange={(e) => setFilenamePattern(e.target.value)}
                disabled={isQueueRunning}
                placeholder="{name}"
                className="studio-input flex-1 h-7 px-2 text-[11px] font-mono"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-4 text-[11px] text-studio-text-secondary">
            {(isUpscaleOnly || runMode === 'auto_export') && (
              <>
                <label className="inline-flex items-center gap-1.5 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={skipExisting}
                    onChange={(e) => setSkipExisting(e.target.checked)}
                    disabled={isQueueRunning}
                    className="accent-[var(--color-accent)]"
                  />
                  Skip if output already exists (Resume Queue)
                </label>
                {!isUpscaleOnly && (
                  <label className="inline-flex items-center gap-1.5 cursor-pointer">
                    <input
                      type="checkbox"
                      checked={purgeCacheBetween}
                      onChange={(e) => setPurgeCacheBetween(e.target.checked)}
                      disabled={isQueueRunning}
                      className="accent-[var(--color-accent)]"
                    />
                    Purge temp image cache between titles
                  </label>
                )}
              </>
            )}
            {!isUpscaleOnly && (
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={shareSeriesContinuity}
                  onChange={(e) => setShareSeriesContinuity(e.target.checked)}
                  disabled={isQueueRunning}
                  className="accent-[var(--color-accent)]"
                />
                Share series continuity across volumes of same profile
              </label>
            )}
            <label
              className="inline-flex items-center gap-1.5 cursor-pointer"
              title="Automatically deletes each title's scoped temporary cache after verified export succeeds. Stops and preserves cache if export fails."
            >
              <input
                type="checkbox"
                checked={autoDeleteTitleCacheAfterExport}
                onChange={(e) => {
                  const next = e.target.checked;
                  updatePipelineConfig({ autoDeleteTitleCacheAfterExport: next });
                  persistSettingsToBackend().catch(() => {});
                }}
                disabled={isQueueRunning}
                className="accent-[var(--color-accent)]"
              />
              <span>Auto-Delete Title Cache After Export</span>
              {autoDeleteTitleCacheAfterExport && (
                <span className="px-1.5 py-0.5 rounded bg-studio-accent/15 text-studio-accent font-mono text-[9px] font-semibold">
                  ON
                </span>
              )}
            </label>
          </div>
        </div>

        {/* Queue Rows */}
        <div className="flex-1 overflow-y-auto p-3 space-y-1.5">
          {queueItems.length > 0 && (
            <div className="flex items-center justify-between px-2.5 pb-1 text-[10px] text-studio-text-muted">
              <label className="inline-flex items-center gap-1.5 cursor-pointer">
                <input
                  type="checkbox"
                  checked={stats.allSelected}
                  ref={(el) => {
                    if (el) el.indeterminate = stats.someSelected;
                  }}
                  onChange={(e) => toggleSelectAll(e.target.checked)}
                  disabled={isQueueRunning}
                  className="accent-[var(--color-accent)]"
                />
                Select all ({stats.selectedCount}/{stats.total} selected for process & export)
              </label>
              <span>Click Edit on any row to open it in the Vellum editor</span>
            </div>
          )}

          {queueItems.length === 0 ? (
            <div className="rounded-studio border border-dashed border-studio-border p-10 text-center space-y-1.5">
              <Layers className="h-6 w-6 text-studio-text-muted mx-auto" />
              <p className="text-xs font-medium text-studio-text-secondary">
                Queue is empty
              </p>
              <p className="text-[11px] text-studio-text-muted">
                Use &ldquo;Add .cbz Files&rdquo;, &ldquo;Add Manga Folder&rdquo;, or &ldquo;Scan Root Folder&rdquo; to batch-queue titles.
              </p>
            </div>
          ) : (
            queueItems.map((item, idx) => {
              const isActiveInEditor =
                Boolean(activeProjectId) && item.projectId === activeProjectId;
              return (
                <div
                  key={item.id}
                  className={`rounded-studio border px-2.5 py-2 flex items-center gap-2 text-[11px] ${
                    isActiveInEditor
                      ? 'border-studio-accent/60 bg-studio-accent/5'
                      : 'border-studio-border bg-studio-surface'
                  }`}
                >
                  <input
                    type="checkbox"
                    checked={item.selected !== false}
                    disabled={isQueueRunning}
                    onChange={(e) => {
                      const checked = e.target.checked;
                      setQueueItems((prev) =>
                        prev.map((q) => (q.id === item.id ? { ...q, selected: checked } : q))
                      );
                    }}
                    className="accent-[var(--color-accent)] shrink-0 cursor-pointer"
                    title="Include in Batch Export"
                  />

                  <span className="font-mono text-[10px] text-studio-text-muted w-6 shrink-0 tabular-nums">
                    {String(idx + 1).padStart(2, '0')}
                  </span>

                  <span className="rounded-studio-sm border border-studio-border bg-studio-panel px-1.5 py-0.5 font-mono text-[9px] uppercase text-studio-text-secondary shrink-0">
                    {item.kind === 'folder' ? 'Folder' : 'CBZ'}
                  </span>

                  <div className="min-w-0 flex-1">
                    <div className="font-medium text-studio-text truncate flex items-center gap-1.5" title={item.path}>
                      <span className="truncate">{item.name}</span>
                      {isActiveInEditor && (
                        <span className="rounded bg-studio-accent/20 text-studio-accent px-1 py-0.2 text-[9px] font-mono shrink-0">
                          OPEN
                        </span>
                      )}
                      {(item.resizedPages > 0 || item.skippedPages > 0) && (
                        <span
                          title={`${item.resizedPages || 0} oversized page(s) auto-scaled, ${item.skippedPages || 0} corrupt page(s) skipped`}
                          className="rounded bg-amber-500/15 text-amber-400 border border-amber-500/30 px-1 py-0.2 text-[9px] font-mono shrink-0"
                        >
                          {item.resizedPages > 0 ? `${item.resizedPages} scaled` : ''}
                          {item.resizedPages > 0 && item.skippedPages > 0 ? ' · ' : ''}
                          {item.skippedPages > 0 ? `${item.skippedPages} skipped` : ''}
                        </span>
                      )}
                    </div>
                    <div className="text-[10px] text-studio-text-muted truncate font-mono">
                      {item.path}
                    </div>
                    {item.status === 'done' && item.mvbStats?.target_mb > 0 && (
                      <div className="text-[10px] font-mono text-studio-accent truncate">
                        MVB {item.mvbStats.target_mb} MB → Final: {item.mvbStats.final_mb} MB ({item.mvbStats.full_quality_pages} full quality · {item.mvbStats.tuned_pages} auto-tuned · {item.mvbStats.resized_pages} resized)
                      </div>
                    )}
                  </div>

                  {/* Per-Row Profile Selector (hidden in Upscale Only mode) */}
                  {!isUpscaleOnly ? (
                    <select
                      value={item.profileSlug || ''}
                      disabled={isQueueRunning}
                      onChange={(e) => {
                        const nextSlug = e.target.value;
                        setQueueItems((prev) =>
                          prev.map((q) => (q.id === item.id ? { ...q, profileSlug: nextSlug } : q))
                        );
                      }}
                      className="studio-input h-6 px-1.5 text-[11px] w-36 shrink-0 cursor-pointer"
                      title="Series Profile for this title"
                    >
                      <option value="">No Profile</option>
                      {profiles.map((p) => (
                        <option key={p.slug} value={p.slug}>
                          {p.name}
                        </option>
                      ))}
                    </select>
                  ) : item.inspectInfo ? (
                    item.inspectInfo.would_skip_all ? (
                      <span className="rounded-studio-sm border border-studio-success/40 bg-studio-success/10 px-2 py-0.5 font-mono text-[10px] text-studio-success shrink-0">
                        Auto-Skip
                      </span>
                    ) : (
                      <span className="font-mono text-[10px] text-studio-text-secondary shrink-0">
                        {item.inspectInfo.median_width}×{item.inspectInfo.median_height} →{' '}
                        {item.inspectInfo.target_width}×{item.inspectInfo.target_height}
                      </span>
                    )
                  ) : null}

                  {/* Status Badge */}
                  <span
                    title={item.error || item.progressText}
                    className={`rounded-studio-sm border px-2 py-0.5 font-mono text-[10px] shrink-0 max-w-[180px] truncate ${
                      STATUS_BADGES[item.status] || STATUS_BADGES.queued
                    }`}
                  >
                    {item.progressText || item.status}
                  </span>

                  {/* Per-Row 2x2 Comparison Sheet Button (Upscale Only, completed rows) */}
                  {!isQueueRunning && isUpscaleOnly && item.status === 'done' && item.upscaleReport?.outputPath && (
                    <button
                      type="button"
                      disabled={sheetBusyId === item.id}
                      onClick={() => handleGenerateComparisonSheet(item)}
                      className="studio-btn h-6 px-2 text-[10px] font-medium shrink-0 inline-flex items-center gap-1 cursor-pointer"
                      title="Generate 2x2 Before/After Comparison Sheet PNG next to output archive"
                    >
                      {sheetBusyId === item.id ? (
                        <Loader2 className="h-3 w-3 animate-spin text-studio-accent" />
                      ) : null}
                      <span>{sheetDoneId === item.id ? 'Opened 2×2' : '2×2 Sheet'}</span>
                    </button>
                  )}

                  {/* Per-Row Edit Button (hidden in Upscale Only mode) */}
                  {!isQueueRunning && !isUpscaleOnly && (
                    <button
                      type="button"
                      onClick={() => onEditItem?.(item, profiles)}
                      className="studio-btn h-6 px-2 text-[10px] font-medium shrink-0 inline-flex items-center gap-1 cursor-pointer"
                      title="Open this manga in the Vellum editor"
                    >
                      <Pencil className="h-3 w-3 text-studio-accent" />
                      <span>Edit</span>
                    </button>
                  )}

                  {/* Reorder & Remove */}
                  {!isQueueRunning && (
                    <div className="flex items-center gap-0.5 shrink-0">
                      <button
                        type="button"
                        disabled={idx === 0}
                        onClick={() => moveItem(idx, -1)}
                        className="p-1 rounded hover:bg-studio-hover text-studio-text-muted hover:text-studio-text disabled:opacity-30 cursor-pointer"
                        title="Move up"
                      >
                        <ArrowUp className="h-3 w-3" />
                      </button>
                      <button
                        type="button"
                        disabled={idx === queueItems.length - 1}
                        onClick={() => moveItem(idx, 1)}
                        className="p-1 rounded hover:bg-studio-hover text-studio-text-muted hover:text-studio-text disabled:opacity-30 cursor-pointer"
                        title="Move down"
                      >
                        <ArrowDown className="h-3 w-3" />
                      </button>
                      <button
                        type="button"
                        onClick={() =>
                          setQueueItems((prev) => prev.filter((q) => q.id !== item.id))
                        }
                        className="p-1 rounded hover:bg-studio-hover text-studio-text-muted hover:text-studio-danger cursor-pointer"
                        title="Remove from queue"
                      >
                        <Trash2 className="h-3 w-3" />
                      </button>
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>

        {/* Feature H: Remaster Summary Banner + 2x2 Comparison Sheet */}
        {isUpscaleOnly && upscaleSummary && !isQueueRunning && (
          <div className="mx-4 mb-2 rounded-studio border border-studio-accent/40 bg-studio-accent/10 px-3.5 py-2.5 flex flex-wrap items-center justify-between gap-2 text-xs">
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[11px] font-mono text-studio-text">
              <span className="font-sans font-semibold text-studio-accent">Remaster Summary:</span>
              <span>Processed: {upscaleSummary.processed}</span>
              <span>Skipped: {upscaleSummary.skipped}</span>
              <span>B&amp;W: {upscaleSummary.bw} / Color: {upscaleSummary.color}</span>
              {upscaleSummary.outputMb && <span>Output: {upscaleSummary.outputMb} MB</span>}
              {upscaleSummary.avgMs !== null && <span>Avg: {upscaleSummary.avgMs} ms/p</span>}
            </div>
            <div className="flex items-center gap-2">
              {sheetFeedback && (
                <span
                  className={`text-[10px] font-mono ${
                    sheetFeedback.type === 'err' ? 'text-studio-danger' : 'text-studio-success'
                  }`}
                >
                  {sheetFeedback.text}
                </span>
              )}
              <button
                type="button"
                disabled={sheetBusy || !upscaleSummary.sampleItem}
                onClick={handleGenerateComparisonSheet}
                className="studio-btn h-7 px-2.5 text-[11px] font-medium inline-flex items-center gap-1.5 cursor-pointer disabled:opacity-40"
              >
                <span>{sheetBusy ? 'Generating…' : 'Generate 2x2 Comparison Sheet'}</span>
              </button>
            </div>
          </div>
        )}

        {/* Footer Actions */}
        <div className="px-4 py-2.5 border-t border-studio-border bg-studio-panel flex flex-wrap items-center justify-between gap-2 shrink-0">
          <div className="flex items-center gap-2">
            {queueItems.length > 0 && !isQueueRunning && (
              <button
                type="button"
                onClick={() => onClearAndPurgeCaches?.()}
                className="studio-btn h-7 px-2.5 text-[11px] text-studio-danger border-studio-danger/30 hover:bg-studio-danger/10 inline-flex items-center gap-1 cursor-pointer"
                title="Clear queue list and delete saved project caches from disk"
              >
                <Trash2 className="h-3 w-3" />
                <span>Clear Queue & Purge Saved Caches</span>
              </button>
            )}
          </div>

          <div className="flex items-center gap-2">
            {isQueueRunning ? (
              <>
                {onTogglePause && (
                  <button
                    type="button"
                    data-testid="batch-queue-pause-btn"
                    onClick={onTogglePause}
                    className={`h-7 px-3 rounded-studio-sm text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer transition-colors ${
                      isPaused
                        ? 'bg-studio-accent text-studio-accent-fg hover:opacity-90'
                        : 'border border-studio-border bg-studio-surface text-studio-text hover:bg-studio-hover'
                    }`}
                  >
                    {isPaused ? (
                      <>
                        <Play className="h-3 w-3 fill-current" />
                        <span>Resume</span>
                      </>
                    ) : (
                      <>
                        <Pause className="h-3 w-3" />
                        <span>Pause</span>
                      </>
                    )}
                  </button>
                )}
                <button
                  type="button"
                  onClick={onStopQueue}
                  className="h-7 px-3 rounded-studio-sm bg-red-600 hover:bg-red-500 text-white text-xs font-medium inline-flex items-center gap-1.5 cursor-pointer"
                >
                  <Square className="h-3 w-3 fill-current" />
                  <span>Stop Queue</span>
                </button>
              </>
            ) : (
              <>
                <button
                  type="button"
                  onClick={onClose}
                  className="studio-btn h-7 px-3 text-xs"
                >
                  Close
                </button>
                {!isUpscaleOnly && (
                  <button
                    type="button"
                    disabled={stats.selectedExportable === 0}
                    onClick={handleClickBatchExport}
                    className="studio-btn h-7 px-3 text-xs font-medium inline-flex items-center gap-1.5 disabled:opacity-40 cursor-pointer"
                    title="Pick one destination folder and export all selected Ready/Exported manga"
                  >
                    <Download className="h-3.5 w-3.5 text-studio-accent" />
                    <span>
                      Batch Export Selected ({stats.selectedExportable})…
                    </span>
                  </button>
                )}
                <button
                  type="button"
                  disabled={isQueueRunning}
                  onClick={handleClickStartQueue}
                  title={
                    stats.selectedCount === 0
                      ? 'Check at least 1 manga row above to process'
                      : (isUpscaleOnly || runMode === 'auto_export') && !outputDir.trim()
                        ? 'Will prompt for Output Folder, then start batch'
                        : 'Process selected manga'
                  }
                  className="studio-btn-accent h-7 px-3 text-xs font-medium inline-flex items-center gap-1.5 disabled:opacity-40 cursor-pointer"
                >
                  <Play className="h-3 w-3 fill-current" />
                  <span>
                    {stats.selectedCount === 0
                      ? 'Select at least 1 manga'
                      : isUpscaleOnly
                        ? `Upscale Selected (${stats.selectedCount})`
                        : isTlPlusUpscale
                          ? runMode === 'review'
                            ? `TL + Upscale (Keep Editable) (${stats.selectedCount})`
                            : `TL + Upscale & Export (${stats.selectedCount})`
                          : runMode === 'review'
                            ? `Process & Keep Editable Selected (${stats.selectedCount})`
                            : `Process & Auto-Export Selected (${stats.selectedCount})`}
                  </span>
                </button>
              </>
            )}
          </div>
        </div>
      </div>
      </div>
    </>
  );
}
