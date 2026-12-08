import { useCallback, useRef, useState } from 'react';
import { applySeriesProfileToStore } from '../components/SeriesProfilePicker.jsx';
import useEditorStore, {
  mergeRedetectedBlocks,
  normalizeBlocks,
} from '../store/useEditorStore.js';
import {
  BATCH_QUEUE_STORAGE_KEY,
  resolveBackendUrl,
  resolvePageImageFile,
  formatBatchExportFilename,
  fetchWithRetry,
  runStageUpscale,
  startUpscaleArchiveJob,
  getUpscaleJobStatus,
  controlUpscaleJob,
  unloadPipelineStage,
} from '../utils/pipelineApi.js';

/**
 * Encapsulates single-page processing, per-stage execution, Wave M5 Little's Law
 * EWMA+AIMD pipelined batch scheduling, autosave checkpointing, and multi-batch queue runs.
 */
export function useBatchProcessor({
  activePageId,
  activeQueueItemIdRef,
  activeQueueItemMetaRef,
  apiBaseUrl,
  batchAbortControllerRef,
  batchCancelRef,
  canvasRef,
  importBaseName,
  isQueueRunning,
  pages,
  pipelineConfig,
  projectCacheIdRef,
  queueCancelRef,
  queueExportFormat,
  queueFilenamePattern,
  queueItems,
  queueOutputDir,
  queuePurgeCache,
  queueRunMode,
  queueShareContinuity,
  queueSkipExisting,
  reimportedQueueItemIdsRef,
  replaceProjectState,
  setActiveProfileSlug,
  setImportBaseName,
  setIsBatchQueueOpen,
  setIsPipelineRunning,
  setIsQueueRunning,
  setIsStopping,
  setPageStatus,
  setPipelineProgress,
  setQueueItems,
  setQuickProviderPrompt,
  setStatusBanner,
  sourceLang,
  targetLang,
  updatePage,
  viewLayers,
  wakePipelineWaitersRef,
}) {
  const [isPaused, setIsPaused] = useState(false);
  const batchPausedRef = useRef(false);
  const resumeResolversRef = useRef([]);
  const activeUpscaleJobIdRef = useRef(null);

  const flushResumeWaiters = useCallback(() => {
    if (resumeResolversRef.current.length === 0) return;
    const resolvers = resumeResolversRef.current.splice(0);
    for (const resolve of resolvers) {
      try {
        resolve();
      } catch {
        // ignore
      }
    }
  }, []);

  const waitWhilePaused = useCallback(
    (signal) => {
      if (
        !batchPausedRef.current ||
        batchCancelRef.current ||
        queueCancelRef.current ||
        signal?.aborted
      ) {
        return Promise.resolve();
      }
      return new Promise((resolve) => {
        let settled = false;
        const done = () => {
          if (settled) return;
          settled = true;
          if (signal) {
            signal.removeEventListener('abort', onAbort);
          }
          resolve();
        };
        const onAbort = () => done();
        if (signal) {
          if (signal.aborted) {
            done();
            return;
          }
          signal.addEventListener('abort', onAbort, { once: true });
        }
        resumeResolversRef.current.push(done);
      });
    },
    [batchCancelRef, queueCancelRef]
  );

  const handleTogglePauseBatch = useCallback(() => {
    if (!batchPausedRef.current) {
      batchPausedRef.current = true;
      setIsPaused(true);
      if (activeUpscaleJobIdRef.current) {
        controlUpscaleJob(activeUpscaleJobIdRef.current, 'pause', { apiBaseUrl }).catch(() => {});
      }
      fetch(`${apiBaseUrl}/api/system/taskbar-progress`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ state: 'paused' }),
      }).catch(() => {});
    } else {
      batchPausedRef.current = false;
      setIsPaused(false);
      flushResumeWaiters();
      if (activeUpscaleJobIdRef.current) {
        controlUpscaleJob(activeUpscaleJobIdRef.current, 'resume', { apiBaseUrl }).catch(() => {});
      }
      fetch(`${apiBaseUrl}/api/system/taskbar-progress`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ state: 'normal' }),
      }).catch(() => {});
    }
  }, [apiBaseUrl, flushResumeWaiters]);
  // Process a full page in one call via POST /api/process-page
  const processSinglePage = useCallback(
    async (pageItem, overrideSourceLang, overrideTargetLang, batchOpts = null) => {
      const src = overrideSourceLang || pageItem.sourceLang || sourceLang;
      const tgt = overrideTargetLang || pageItem.targetLang || targetLang;
      const prevStatus = pageItem.status === 'processing' ? 'idle' : (pageItem.status || 'idle');
      const activeSignal = batchOpts?.signal || batchAbortControllerRef.current?.signal;

      setPageStatus(pageItem.id, 'processing', {
        error: null,
        sourceLang: src,
        targetLang: tgt,
      });

      try {
        const imageFile = await resolvePageImageFile(pageItem);
        if (!imageFile) {
          throw new Error(`No source image available for ${pageItem.name}`);
        }

        const cfg = useEditorStore.getState().pipelineConfig;
        const formData = new FormData();
        formData.append('image', imageFile, pageItem.name || 'page.png');
        formData.append('source_lang', src);
        formData.append('target_lang', tgt);
        formData.append('translation_tone', cfg.translationTone || 'standard');
        formData.append('honorifics_policy', cfg.honorificsPolicy || 'keep');
        formData.append('project_id', projectCacheIdRef.current);
        if (cfg.customInstructions && String(cfg.customInstructions).trim()) {
          formData.append('custom_instructions', String(cfg.customInstructions).trim());
        }
        if (cfg.glossary && typeof cfg.glossary === 'object' && Object.keys(cfg.glossary).length > 0) {
          formData.append('glossary', JSON.stringify(cfg.glossary));
        }
        if (batchOpts) {
          formData.append('keep_alive', batchOpts.keepAlive ? 'true' : 'false');
          formData.append('batch_is_last', batchOpts.isLastPage ? 'true' : 'false');
        }

        const response = await fetchWithRetry(
          `${apiBaseUrl}/api/process-page`,
          { method: 'POST', body: formData },
          {
            retries: batchOpts?.isBatch ? 3 : 1,
            signal: activeSignal,
            isCancelled: () => batchCancelRef.current,
          }
        );

        const data = await response.json();
        if (activeSignal?.aborted || batchCancelRef.current) {
          throw new DOMException('Aborted', 'AbortError');
        }
        const normalizedBlocks = normalizeBlocks(data.blocks || data.bubbles || [], {
          imgWidth: data.dimensions?.width || pageItem.dimensions?.width,
          imgHeight: data.dimensions?.height || pageItem.dimensions?.height,
          targetLang: data.target_lang || tgt,
          layoutBubbles: data.layout_bubbles || [],
          panels: data.panels || [],
        }).map((b) => ({
          ...b,
          initial_translated_text: b.initial_translated_text ?? b.translated_text ?? '',
        }));
        const rawCleaned =
          data.cleaned_image_url ||
          data.inpainted_image_url ||
          data.cleaned_image ||
          data.inpainted_image;
        const resolvedMaskUrl = resolveBackendUrl(
          data.mask_url || data.mask,
          apiBaseUrl
        );

        const resolvedCleaned = resolveBackendUrl(rawCleaned, apiBaseUrl);

        updatePage(
          pageItem.id,
          {
            status: 'done',
            activeStage: null,
            error: null,
            cleanedImage: resolvedCleaned,
            inpaintedUrl: resolvedCleaned,
            maskId: data.mask_id || pageItem.maskId || null,
            maskUrl: resolvedMaskUrl || pageItem.maskUrl || null,
            dimensions: data.dimensions || pageItem.dimensions || null,
            blocks: normalizedBlocks,
            sourceLang: data.source_lang || src,
            targetLang: data.target_lang || tgt,
            model: data.model || null,
            tilesInpainted: data.tiles_inpainted ?? 0,
            echoRetried: Boolean(data.echo_retried),
            refusalDetected: Boolean(data.refusal_detected),
            leakedBlockIds: Array.isArray(data.leaked_block_ids) ? data.leaked_block_ids : [],
            lowConfidenceOcrIds: Array.isArray(data.low_confidence_ocr_ids) ? data.low_confidence_ocr_ids : [],
            anomalyBlockIds: Array.isArray(data.anomaly_block_ids) ? data.anomaly_block_ids : [],
          },
          { recordHistory: !batchOpts?.isBatch }
        );
        if (data?.refusal_detected && !batchOpts?.isBatch) {
          setStatusBanner({
            type: 'error',
            message: 'LLM refusal detected on 1+ bubbles — check Issues badge and retry with a different prompt/model.',
          });
        }
        const urlsToPin = [
          pageItem.originalUrl,
          rawCleaned,
          data.mask_url || data.mask,
        ].filter((u) => typeof u === 'string' && u && !u.startsWith('blob:') && !u.startsWith('data:'));
        if (urlsToPin.length > 0) {
          fetch(`${apiBaseUrl}/api/projects_cache/pin`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
              project_id: projectCacheIdRef.current,
              image_urls: urlsToPin,
            }),
          }).catch(() => {});
        }
        return { ok: true };
      } catch (err) {
        if (err?.name === 'AbortError' || batchOpts?.signal?.aborted || batchCancelRef.current) {
          setPageStatus(pageItem.id, prevStatus, { activeStage: null, error: null });
          return { ok: false, aborted: true };
        }
        const msg = err?.message || 'Failed to process comic page.';
        setPageStatus(pageItem.id, 'error', { activeStage: null, error: msg });
        if (!batchOpts?.isBatch) {
          setStatusBanner({
            type: 'error',
            message: `Error processing ${pageItem.name}: ${msg}`,
          });
        }
        return { ok: false, error: msg };
      }
    },
    [apiBaseUrl, sourceLang, targetLang, setPageStatus, updatePage]
  );

  // Granular single-stage runner (`detect` | `ocr` | `inpaint` | `translate`)
  const runSingleStageOnPage = useCallback(
    async (pageId, stage, restrictedLayerIds = null, batchOpts = null) => {
      const currentPage = useEditorStore
        .getState()
        .pages.find((p) => p.id === pageId);
      if (!currentPage) return;

      const cfg = useEditorStore.getState().pipelineConfig;
      const src = cfg.sourceLang || 'ja';
      const tgt = cfg.targetLang || 'id';
      const prevStatus = currentPage.status === 'processing' ? 'idle' : (currentPage.status || 'idle');
      const activeSignal = batchOpts?.signal || batchAbortControllerRef.current?.signal;
      const isCancelled = () => batchCancelRef.current;

      setPageStatus(pageId, 'processing', { activeStage: stage, error: null });

      try {
        if (activeSignal?.aborted || isCancelled()) {
          throw new DOMException('Aborted', 'AbortError');
        }
        if (stage === 'upscale') {
          const sourceRef =
            currentPage.cleanedImageId ||
            currentPage.cleanedImage ||
            currentPage.originalImageId ||
            currentPage.originalUrl;
          if (!sourceRef) {
            throw new Error(`No cached image available to upscale for ${currentPage.name}`);
          }
          const pageOverride = currentPage.upscaleOverride || 'auto';
          const effectiveRouting =
            pageOverride === 'force_bw' || pageOverride === 'force_color'
              ? pageOverride
              : cfg.upscaleModelRouting || 'auto';
          const ures = await runStageUpscale(
            {
              image_id: sourceRef,
              preset: cfg.upscalePreset || 'commercial',
              model_routing: effectiveRouting,
              force_skip: pageOverride === 'skip',
              bw_model: cfg.upscaleBwModel || 'upscale-bw-2x',
              color_model: cfg.upscaleColorModel || 'upscale-color-2x',
              smart_skip: cfg.upscaleSmartSkip !== false,
              zero_chroma: cfg.upscaleZeroChroma !== false,
              tile_size: Number(cfg.upscaleTileSize ?? 256),
              auto_levels: Boolean(cfg.upscaleAutoLevels),
              demoire: Boolean(cfg.upscaleDemoire),
              auto_crop: Boolean(cfg.upscaleAutoCrop),
            },
            { apiBaseUrl, signal: activeSignal }
          );
          if (!ures?.skipped && ures?.url) {
            const upscaledUrl = resolveBackendUrl(ures.url, apiBaseUrl);
            const factor =
              ures.orig_width > 0 ? ures.width / ures.orig_width : 1;
            const preUrl =
              currentPage.preUpscaleUrl ||
              currentPage.cleanedImage ||
              currentPage.originalUrl ||
              null;
            updatePage(pageId, {
              preUpscaleUrl: preUrl,
              upscaledCleanUrl: upscaledUrl,
              upscaledWidth: ures.width,
              upscaledHeight: ures.height,
              upscaleFactor: factor,
            });
          }
          const provRaw = String(ures?.provider || ures?.active_provider || '');
          const provShort = provRaw.includes('CUDA')
            ? 'CUDA'
            : provRaw.includes('Dml')
            ? 'DirectML'
            : 'CPU';
          const rawModel = String(ures?.model_used || '');
          const friendlyModel = rawModel.includes('uniscale')
            ? '4x UniScale'
            : rawModel.includes('realesrgan')
            ? 'RealESRGAN Anime 6B'
            : rawModel === 'classic-lanczos3-usm'
            ? 'Classic Lanczos3'
            : rawModel || 'ONNX Upscaler';
          const modelLabel = `${friendlyModel} (${provShort})`;
          setPipelineProgress?.((prev) =>
            prev && prev.stage === 'upscale' ? { ...prev, modelLabel } : prev
          );
          setPageStatus(pageId, prevStatus === 'idle' ? 'done' : prevStatus, {
            activeStage: null,
            error: null,
          });
          return { ok: true, skipped: Boolean(ures?.skipped), modelLabel };
        }
        if (stage === 'detect') {
          let imageFile = null;
          try {
            imageFile = await resolvePageImageFile(currentPage);
          } catch (fetchErr) {
            const qMeta = activeQueueItemMetaRef.current;
            const is404 = String(fetchErr?.message || '').includes('404');
            if (
              is404 &&
              qMeta?.path &&
              !reimportedQueueItemIdsRef.current.has(qMeta.id)
            ) {
              reimportedQueueItemIdsRef.current.add(qMeta.id);
              const impUrl =
                qMeta.kind === 'folder'
                  ? `${apiBaseUrl}/api/import/folder-path`
                  : `${apiBaseUrl}/api/import/archive-path`;
              const impResp = await fetch(impUrl, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ path: qMeta.path }),
              });
              if (impResp.ok) {
                const impData = await impResp.json();
                const byName = new Map(
                  (impData?.pages || []).map((ep) => [
                    String(ep.filename || '').toLowerCase(),
                    resolveBackendUrl(ep.image_url, apiBaseUrl),
                  ])
                );
                const curAll = useEditorStore.getState().pages;
                const remapped = curAll.map((pg) => {
                  const freshUrl = byName.get(String(pg.name || '').toLowerCase());
                  return freshUrl ? { ...pg, originalUrl: freshUrl } : pg;
                });
                const pinnedRemapped = await pinPagesToProjectCache(
                  qMeta.projectId || projectCacheIdRef.current,
                  remapped
                );
                for (const pg of pinnedRemapped) {
                  if (pg.originalUrl) {
                    updatePage(pg.id, { originalUrl: pg.originalUrl }, { recordHistory: false });
                  }
                }
                const refreshed = pinnedRemapped.find((pg) => pg.id === pageId) || currentPage;
                imageFile = await resolvePageImageFile(refreshed);
              }
            }
            if (!imageFile) throw fetchErr;
          }
          if (!imageFile) throw new Error('Source image missing for detection.');

          const formData = new FormData();
          formData.append('image', imageFile, currentPage.name || 'page.png');
          if (batchOpts) {
            formData.append('keep_alive', batchOpts.keepAlive ? 'true' : 'false');
            formData.append('batch_is_last', batchOpts.isLastPage ? 'true' : 'false');
          }
          formData.append('source_lang', src);
          formData.append('detector_precision', cfg.detectorPrecision || 'balanced');
          formData.append('skip_blank_pages', cfg.skipBlankPages !== false ? 'true' : 'false');

          const resp = await fetchWithRetry(
            `${apiBaseUrl}/api/stage/detect`,
            { method: 'POST', body: formData },
            { retries: batchOpts?.isBatch ? 3 : 1, signal: activeSignal, isCancelled }
          );
          const data = await resp.json();
          if (activeSignal?.aborted || isCancelled()) {
            throw new DOMException('Aborted', 'AbortError');
          }
          const imgW = data.dimensions?.width || currentPage.dimensions?.width || data.width;
          const imgH = data.dimensions?.height || currentPage.dimensions?.height || data.height;
          const rawDetectedBlocks = data.skipped
            ? []
            : normalizeBlocks(data.blocks || data.bubbles || [], {
                imgWidth: imgW,
                imgHeight: imgH,
                targetLang: tgt,
                layoutBubbles: data.layout_bubbles || [],
                panels: data.panels || [],
              });
          const detectedBlocks =
            !data.skipped && (currentPage.blocks || []).length > 0
              ? mergeRedetectedBlocks(currentPage.blocks, rawDetectedBlocks, imgW, imgH)
              : rawDetectedBlocks;
          updatePage(
            pageId,
            {
              status: 'done',
              activeStage: null,
              error: null,
              dimensions: data.dimensions || currentPage.dimensions || null,
              maskId: data.mask_id || null,
              maskUrl: resolveBackendUrl(data.mask_url || data.mask, apiBaseUrl),
              blocks: detectedBlocks,
              detected: true,
              sourceLang: data.source_lang || src,
            },
            { recordHistory: !batchOpts?.isBatch }
          );
          return;
        }

        const rawTargetBlocks =
          restrictedLayerIds && restrictedLayerIds.length > 0
            ? (currentPage.blocks || []).filter((b) =>
                restrictedLayerIds.includes(b.id)
              )
            : currentPage.blocks || [];
        const targetBlocks = rawTargetBlocks.filter((b) => !b.ignored);

        if (stage === 'ocr') {
          if (targetBlocks.length === 0) {
            if (currentPage.detected || batchOpts?.isBatch || currentPage.maskUrl) {
              updatePage(
                pageId,
                { status: 'done', activeStage: null, error: null },
                { recordHistory: false }
              );
              return;
            }
            throw new Error('No bounding boxes available for OCR. Run Detection first.');
          }
          const imageFile = await resolvePageImageFile(currentPage);
          if (!imageFile) throw new Error('Source image missing for OCR.');

          const liveOcrBlocks = targetBlocks.map((b) => {
            const hasLiveGeom =
              typeof b.x === 'number' &&
              typeof b.y === 'number' &&
              typeof b.width === 'number' &&
              typeof b.height === 'number';
            const liveBbox = hasLiveGeom
              ? [
                  Math.max(0, Math.round(b.x)),
                  Math.max(0, Math.round(b.y)),
                  Math.max(1, Math.round(b.x + b.width)),
                  Math.max(1, Math.round(b.y + b.height)),
                ]
              : b.bbox;
            return { ...b, bbox: liveBbox };
          });

          const formData = new FormData();
          formData.append('image', imageFile, currentPage.name || 'page.png');
          if (batchOpts) {
            formData.append('keep_alive', batchOpts.keepAlive ? 'true' : 'false');
            formData.append('batch_is_last', batchOpts.isLastPage ? 'true' : 'false');
          }
          formData.append('source_lang', src);
          formData.append('detector_precision', cfg.detectorPrecision || 'balanced');
          formData.append('bboxes', JSON.stringify(liveOcrBlocks));

          const resp = await fetchWithRetry(
            `${apiBaseUrl}/api/stage/ocr`,
            { method: 'POST', body: formData },
            { retries: batchOpts?.isBatch ? 3 : 1, signal: activeSignal, isCancelled }
          );
          const data = await resp.json();
          if (activeSignal?.aborted || isCancelled()) {
            throw new DOMException('Aborted', 'AbortError');
          }
          const ocrById = Object.fromEntries(
            (data.blocks || data.bubbles || []).map((b) => [b.id, b])
          );
          updatePage(
            pageId,
            (existing) => ({
              status: 'done',
              activeStage: null,
              error: null,
              sourceLang: src,
              lowConfidenceOcrIds: Array.isArray(data.low_confidence_ocr_ids) ? data.low_confidence_ocr_ids : [],
              blocks: (existing.blocks || []).map((b) => {
                const hit = ocrById[b.id];
                if (!hit) return b;
                const text = hit.original_text ?? hit.source_text ?? b.original_text;
                return {
                  ...b,
                  original_text: text,
                  source_text: text,
                  ocr_entropy: hit.ocr_entropy,
                  low_ocr_confidence: Boolean(hit.low_ocr_confidence),
                };
              }),
            }),
            { recordHistory: !batchOpts?.isBatch }
          );
          return;
        }

        if (stage === 'inpaint') {
          const imageFile = await resolvePageImageFile(currentPage);
          if (!imageFile) throw new Error('Source image missing for inpainting.');

          const formData = new FormData();
          formData.append('image', imageFile, currentPage.name || 'page.png');
          if (batchOpts) {
            formData.append('keep_alive', batchOpts.keepAlive ? 'true' : 'false');
            formData.append('batch_is_last', batchOpts.isLastPage ? 'true' : 'false');
          }
          if (currentPage.maskId) {
            formData.append('mask_id', currentPage.maskId);
          } else if (currentPage.maskUrl) {
            formData.append('mask_url', currentPage.maskUrl);
          }
          if (targetBlocks.length > 0) {
            formData.append(
              'bboxes',
              JSON.stringify(targetBlocks.map((b) => b.bbox))
            );
            formData.append(
              'blocks',
              JSON.stringify(
                targetBlocks.map((b) => ({
                  id: b.id,
                  bbox: b.bbox,
                  safe_bbox: b.safe_bbox || undefined,
                  room_polygon: b.room_polygon || undefined,
                  class_name: b.class_name || b.bubble_class || undefined,
                }))
              )
            );
          } else if (!currentPage.maskId && !currentPage.maskUrl) {
            throw new Error('No mask or bounding boxes available for inpainting.');
          }

          const resp = await fetchWithRetry(
            `${apiBaseUrl}/api/stage/inpaint`,
            { method: 'POST', body: formData },
            { retries: batchOpts?.isBatch ? 3 : 1, signal: activeSignal, isCancelled }
          );
          const data = await resp.json();
          if (activeSignal?.aborted || isCancelled()) {
            throw new DOMException('Aborted', 'AbortError');
          }
          const cleanedUrl =
            data.cleaned_image_url ||
            data.inpainted_image_url ||
            data.cleaned_image ||
            data.inpainted_image;
          const resolvedCleaned = resolveBackendUrl(cleanedUrl, apiBaseUrl);
          updatePage(
            pageId,
            {
              status: 'done',
              activeStage: null,
              error: null,
              cleanedImage: resolvedCleaned,
              inpaintedUrl: resolvedCleaned,
              dimensions: data.dimensions || currentPage.dimensions || null,
              tilesInpainted: data.tiles_inpainted ?? currentPage.tilesInpainted,
            },
            { recordHistory: !batchOpts?.isBatch }
          );
          if (cleanedUrl && !String(cleanedUrl).startsWith('data:')) {
            fetch(`${apiBaseUrl}/api/projects_cache/pin`, {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({
                project_id: projectCacheIdRef.current,
                image_urls: [cleanedUrl],
              }),
            }).catch(() => {});
          }
          return;
        }

        if (stage === 'translate') {
          if (targetBlocks.length === 0) {
            throw new Error('No text blocks available to translate.');
          }
          const payload = {
            project_id: projectCacheIdRef.current,
            source_lang: src,
            target_lang: tgt,
            translation_tone: cfg.translationTone || 'standard',
            honorifics_policy: cfg.honorificsPolicy || 'keep',
            blocks: targetBlocks.map((b) => ({
              id: b.id,
              order: b.order,
              bbox: b.bbox,
              bubble_class: b.class_name || b.bubble_class || undefined,
              panel_id: typeof b.panel_id === 'number' ? b.panel_id : undefined,
              original_text: b.original_text || b.source_text || '',
              source_text: b.source_text || b.original_text || '',
              translated_text: b.translated_text || '',
            })),
            config: {
              provider: cfg.provider || undefined,
              model: cfg.model || undefined,
              temperature: cfg.temperature,
              top_p: cfg.topP ?? undefined,
              top_k: cfg.topK ?? undefined,
              max_tokens: cfg.maxTokens,
              frequency_penalty: cfg.frequencyPenalty ?? undefined,
              reasoning_effort: cfg.reasoningEffort || undefined,
              translation_tone: cfg.translationTone || 'standard',
              honorifics_policy: cfg.honorificsPolicy || 'keep',
              custom_instructions: cfg.customInstructions || undefined,
              glossary: cfg.glossary,
              use_vision: cfg.useVision,
              vision_max_side: cfg.visionMaxSide || undefined,
            },
          };

          const resp = await fetchWithRetry(
            `${apiBaseUrl}/api/stage/translate`,
            {
              method: 'POST',
              headers: {
                'Content-Type': 'application/json',
                Accept: 'application/json',
              },
              body: JSON.stringify(payload),
            },
            { retries: batchOpts?.isBatch ? 3 : 1, signal: activeSignal, isCancelled }
          );
          const data = await resp.json();
          if (activeSignal?.aborted || isCancelled()) {
            throw new DOMException('Aborted', 'AbortError');
          }
          const transMap = data.translations || {};
          const byId = Object.fromEntries(
            (data.blocks || data.bubbles || []).map((b) => [b.id, b])
          );
          updatePage(
            pageId,
            (existing) => ({
              status: 'done',
              activeStage: null,
              error: null,
              targetLang: data.target_lang || tgt,
              model: data.model || existing.model,
              echoRetried: Boolean(data.echo_retried),
              refusalDetected: Boolean(data.refusal_detected),
              leakedBlockIds: Array.isArray(data.leaked_block_ids) ? data.leaked_block_ids : [],
              anomalyBlockIds: Array.isArray(data.anomaly_block_ids) ? data.anomaly_block_ids : [],
              blocks: (existing.blocks || []).map((b) => {
                if (b.ignored) return b;
                const updated =
                  transMap[b.id] ?? byId[b.id]?.translated_text;
                if (updated === undefined) return b;
                return {
                  ...b,
                  translated_text: updated,
                  initial_translated_text: b.initial_translated_text ?? updated,
                };
              }),
            }),
            { recordHistory: !batchOpts?.isBatch }
          );
          if (data?.refusal_detected && !batchOpts?.isBatch) {
            setStatusBanner({
              type: 'error',
              message: 'LLM refusal detected on 1+ bubbles — check Issues badge and retry with a different prompt/model.',
            });
          }
        } else if (stage === 'upscale') {
          const srcUrl =
            currentPage.inpaintedUrl ||
            currentPage.cleanedImage ||
            currentPage.originalUrl;
          if (!srcUrl) {
            throw new Error('No image available to upscale on this page.');
          }
          if (!window.__vellumUpscaleWarmed && typeof setPipelineProgress === 'function') {
            setPipelineProgress((prev) =>
              prev ? { ...prev, upscaleModelLabel: 'Warming up GPU shaders (one-time)...' } : prev
            );
          }
          const resp = await fetch(`${apiBaseUrl}/api/stage/upscale`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            signal: activeSignal,
            body: JSON.stringify({
              image_url: srcUrl,
              preset: cfg.upscalePreset || 'commercial',
              target_height: Number(cfg.upscaleTargetHeight || 2700),
              model_routing: cfg.upscaleRouting || 'auto',
              bw_model: cfg.upscaleBwModel || 'upscale-bw-2x',
              color_model: cfg.upscaleColorModel || 'upscale-color-realesrgan-anime',
              tile_size: Number(cfg.upscaleTileSize || 256),
              smart_skip: Boolean(cfg.upscaleSmartSkip ?? true),
              format: cfg.upscaleOutputFormat || 'webp',
              quality: Number(cfg.upscaleQuality ?? 88),
              auto_grayscale: Boolean(cfg.upscaleAutoGrayscaleBw ?? true),
              zero_chroma: Boolean(cfg.upscaleZeroChromaGuard ?? true),
              auto_levels: Boolean(cfg.upscaleAutoLevels ?? false),
              demoire: Boolean(cfg.upscaleDemoire ?? false),
              auto_crop: Boolean(cfg.upscaleAutoCrop ?? false),
            }),
          });
          if (!resp.ok) {
            const errJ = await resp.json().catch(() => ({}));
            throw new Error(errJ?.detail || `Upscale HTTP ${resp.status}`);
          }
          const data = await resp.json();
          window.__vellumUpscaleWarmed = true;
          if (activeSignal?.aborted || isCancelled()) {
            throw new DOMException('Aborted', 'AbortError');
          }
          const rawUpscaledUrl = data.url || data.upscaled_url || data.image_url;
          let upscaledUrl = rawUpscaledUrl
            ? resolveBackendUrl(rawUpscaledUrl, apiBaseUrl)
            : srcUrl;
          if (rawUpscaledUrl && !data.skipped) {
            upscaledUrl += (upscaledUrl.includes('?') ? '&' : '?') + `v=${Date.now()}`;
          }
          const modelLabel = data.model_used
            ? data.provider
              ? `${data.model_used} (${data.provider})`
              : data.model_used
            : null;

          if (modelLabel && typeof setPipelineProgress === 'function') {
            setPipelineProgress((prev) =>
              prev ? { ...prev, upscaleModelLabel: modelLabel } : prev
            );
          }

          updatePage(
            pageId,
            (existing) => {
              const oldW = existing.dimensions?.width || 0;
              const oldH = existing.dimensions?.height || 0;
              const newW = data.width || data.dimensions?.width || oldW;
              const newH = data.height || data.dimensions?.height || oldH;
              const sx = oldW > 0 && newW > 0 ? newW / oldW : 1;
              const sy = oldH > 0 && newH > 0 ? newH / oldH : 1;
              const scaleChanged = Math.abs(sx - 1) > 0.001 || Math.abs(sy - 1) > 0.001;
              const scaledBlocks = scaleChanged
                ? (existing.blocks || []).map((b) => {
                    if (!Array.isArray(b.bbox) || b.bbox.length < 4) return b;
                    return {
                      ...b,
                      bbox: [
                        Math.round(b.bbox[0] * sx),
                        Math.round(b.bbox[1] * sy),
                        Math.round(b.bbox[2] * sx),
                        Math.round(b.bbox[3] * sy),
                      ],
                    };
                  })
                : existing.blocks;

              const hadCleaned = Boolean(existing.inpaintedUrl || existing.cleanedImage);
              return {
                status: 'done',
                activeStage: null,
                error: null,
                upscaleModelUsed: modelLabel || existing.upscaleModelUsed || null,
                preUpscaleUrl: existing.preUpscaleUrl || srcUrl,
                dimensions:
                  newW > 0 && newH > 0 ? { width: newW, height: newH } : existing.dimensions,
                ...(hadCleaned
                  ? { inpaintedUrl: upscaledUrl, cleanedImage: upscaledUrl }
                  : { originalUrl: upscaledUrl }),
                blocks: scaledBlocks,
              };
            },
            { recordHistory: !batchOpts?.isBatch }
          );
        }
      } catch (err) {
        if (err?.name === 'AbortError' || batchOpts?.signal?.aborted || batchCancelRef.current) {
          setPageStatus(pageId, prevStatus, { activeStage: null, error: null });
          throw err;
        }
        const msg = err?.message || `Stage ${stage} failed.`;
        setPageStatus(pageId, 'error', { activeStage: null, error: msg });
        setStatusBanner({
          type: 'error',
          message: `${stage.toUpperCase()} failed on ${currentPage.name}: ${msg}`,
        });
        throw err;
      }
    },
    [apiBaseUrl, setPageStatus, updatePage]
  );

  // Execute a sequence of stages across one or more target pages
  const runStagesForPages = useCallback(
    async (targetPageIds, stagesToRun, restrictedLayerIds = null) => {
      const storePages = useEditorStore.getState().pages || [];
      targetPageIds = targetPageIds.filter(
        (pid) => !storePages.find((p) => p.id === pid)?.locked
      );
      if (!targetPageIds.length || !stagesToRun.length) return;

      const activePid = useEditorStore.getState().pipelineConfig?.provider || 'none';
      if (stagesToRun.includes('translate') && activePid === 'none') {
        const nonTranslateStages = stagesToRun.filter((s) => s !== 'translate');
        setQuickProviderPrompt({
          onProceedTranslate: () => runStagesForPages(targetPageIds, stagesToRun, restrictedLayerIds),
          onProceedManual:
            nonTranslateStages.length > 0
              ? () => runStagesForPages(targetPageIds, nonTranslateStages, restrictedLayerIds)
              : null,
        });
        return;
      }

      const controller = new AbortController();
      batchAbortControllerRef.current = controller;
      batchCancelRef.current = false;
      setIsStopping(false);
      const { signal } = controller;

      setIsPipelineRunning(true);
      setStatusBanner(null);

      const allFourStages =
        stagesToRun.length === 4 &&
        ['detect', 'ocr', 'inpaint', 'translate'].every((s) =>
          stagesToRun.includes(s)
        );

      const startedAt = Date.now();
      const totalPages = targetPageIds.length;
      const totalStages = allFourStages && !restrictedLayerIds ? 1 : stagesToRun.length;

      setPipelineProgress({
        currentPageIndex: 1,
        totalPages,
        stage: allFourStages && !restrictedLayerIds ? 'pipeline' : stagesToRun[0],
        stageIndex: 1,
        totalStages,
        startedAt,
      });

      fetch(`${apiBaseUrl}/api/system/keep-awake`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled: true }),
      }).catch(() => {});
      fetch(`${apiBaseUrl}/api/system/taskbar-progress`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ state: 'normal', value: 0, max: Math.max(1, totalPages) }),
      }).catch(() => {});

      const isMultiPageBatch = totalPages > 1;
      let completedFinalPage = false;
      let succeededCount = 0;
      let failedCount = 0;
      let aborted = false;

      const persistAutosaveCheckpoint = () => {
        try {
          const state = useEditorStore.getState();
          if (!state.pages?.length) return;
          const { apiKey: _redactedKey, providerProfiles: rawProfiles, ...restPipelineConfig } = state.pipelineConfig;
          const safeProviderProfiles = rawProfiles && typeof rawProfiles === 'object'
            ? Object.fromEntries(
                Object.entries(rawProfiles).map(([pid, prof]) => [
                  pid,
                  prof && typeof prof === 'object' ? { ...prof, api_key: '' } : prof,
                ])
              )
            : undefined;
          const savedAt = new Date().toISOString();
          const snapshot = {
            format: 'vellum-autosave',
            savedAt,
            importBaseName,
            activePageId: state.activePageId,
            viewLayers: state.viewLayers,
            pipelineConfig: {
              ...restPipelineConfig,
              ...(safeProviderProfiles ? { providerProfiles: safeProviderProfiles } : {}),
            },
            typesetting: state.typesetting,
            pages: state.pages.map((p) => ({
              id: p.id,
              name: p.name,
              originalUrl:
                p.originalUrl && !p.originalUrl.startsWith('blob:')
                  ? p.originalUrl
                  : null,
              cleanedImage: p.cleanedImage || p.inpaintedUrl || null,
              inpaintedUrl: p.inpaintedUrl || p.cleanedImage || null,
              maskUrl: p.maskUrl || null,
              maskId: p.maskId || null,
              dimensions: p.dimensions || null,
              blocks: (p.blocks || []).map((b) => {
                const { polygon: _poly, mask: _mask, ...lightBlock } = b || {};
                if (b?.mask && typeof b.mask === 'object') {
                  const { polygon: _mpoly, ...lightMask } = b.mask;
                  lightBlock.mask = lightMask;
                }
                return lightBlock;
              }),
              status:
                p.status === 'processing' || p.status === 'queued'
                  ? 'idle'
                  : p.status,
              sourceLang: p.sourceLang,
              targetLang: p.targetLang,
              model: p.model,
              tilesInpainted: p.tilesInpainted ?? 0,
            })),
          };
          fetch(`${apiBaseUrl}/api/projects_cache/autosave`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(snapshot),
          }).catch(() => {});
        } catch {
          // ignore checkpoint serialization errors
        }
      };

      const resolveBatchSchedulePlan = async () => {
        const cfg = useEditorStore.getState().pipelineConfig || {};
        const configured = cfg.batchScheduleMode || 'auto';
        const execMode = String(cfg.executionMode || 'hybrid').toLowerCase();
        if (configured === 'stage-first') {
          return { mode: 'stage-first', ahead: 3, chunkSize: 50 };
        }
        const CLOUD_PROVIDERS = new Set([
          'openai',
          'gemini',
          'anthropic',
          'deepseek',
          'openrouter',
        ]);
        const LOCAL_LLM_PROVIDERS = new Set(['lmstudio', 'ollama']);
        let mode = configured === 'pipelined' ? 'pipelined' : 'pipelined';
        let ahead = 3;
        let chunkSize = 50;
        try {
          const hwResp = await fetch(`${apiBaseUrl}/api/system/hardware`, { signal });
          if (hwResp.ok) {
            const hw = await hwResp.json();
            const freeVramMb = Number(hw?.free_vram_mb ?? 0);
            const ramLoadPct = Number(hw?.ram_load_pct ?? hw?.memory_load_percent ?? 0);
            if (configured === 'auto') {
              if (
                execMode === 'force_gpu' &&
                LOCAL_LLM_PROVIDERS.has(activePid) &&
                freeVramMb < 2200
              ) {
                mode = 'stage-first';
                chunkSize = 25;
              } else if (activePid !== 'none' && !CLOUD_PROVIDERS.has(activePid) && freeVramMb < 1024) {
                mode = 'stage-first';
              }
              if (ramLoadPct >= 85) {
                ahead = 1;
              }
            }
          }
        } catch {
          // Fall back to pipelined if hardware probe fails
        }
        return { mode, ahead, chunkSize };
      };

      const unloadStageBestEffort = async (stage) => {
        if (batchCancelRef.current || signal.aborted) return;
        try {
          await fetch(`${apiBaseUrl}/api/system/unload-stage`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ stage }),
            signal,
          });
        } catch {
          // Best-effort VRAM release
        }
      };

      try {
        if (isMultiPageBatch) {
          const { mode: effectiveMode, ahead: batchAhead, chunkSize: stageChunkSize } =
            await resolveBatchSchedulePlan();
          if (signal.aborted) {
            aborted = true;
          } else if (effectiveMode === 'stage-first') {
            const CHUNK_SIZE = stageChunkSize || 50;
            const orderedStages = ['detect', 'ocr', 'inpaint', 'translate'].filter((s) =>
              stagesToRun.includes(s)
            );
            for (const s of stagesToRun) {
              if (!orderedStages.includes(s)) orderedStages.push(s);
            }

            for (let chunkStart = 0; chunkStart < totalPages; chunkStart += CHUNK_SIZE) {
              await waitWhilePaused(signal);
              if (batchCancelRef.current || signal.aborted) {
                aborted = true;
                break;
              }
              const chunkIds = targetPageIds.slice(chunkStart, chunkStart + CHUNK_SIZE);
              const chunkFailed = new Set();

              for (let sIdx = 0; sIdx < orderedStages.length; sIdx += 1) {
                await waitWhilePaused(signal);
                if (batchCancelRef.current || signal.aborted) {
                  aborted = true;
                  break;
                }
                const stage = orderedStages[sIdx];
                if (stage === 'ocr' && !restrictedLayerIds) {
                  // Cross-Page OCR Batching (groups of 3 pages -> POST /api/stage/ocr-batch)
                  for (let cIdx = 0; cIdx < chunkIds.length; cIdx += 3) {
                    await waitWhilePaused(signal);
                    if (batchCancelRef.current || signal.aborted) {
                      aborted = true;
                      break;
                    }
                    const groupIds = chunkIds
                      .slice(cIdx, cIdx + 3)
                      .filter((pid) => !chunkFailed.has(pid));
                    if (groupIds.length === 0) continue;

                    setPipelineProgress({
                      currentPageIndex: chunkStart + cIdx + 1,
                      totalPages,
                      stage,
                      stageIndex: sIdx + 1,
                      totalStages: orderedStages.length,
                      startedAt,
                    });

                    // Try cross-page batch endpoint when >= 2 pages have cached image URLs
                    const storeSnap = useEditorStore.getState();
                    const batchPayloadPages = [];
                    const batchPageIds = [];
                    let canBatchGroup = groupIds.length >= 2;
                    if (canBatchGroup) {
                      for (const pid of groupIds) {
                        const pg = storeSnap.pages.find((p) => p.id === pid);
                        const url = pg?.originalUrl || '';
                        const m = /\/api\/cache\/images\/([A-Za-z0-9_.-]+)/.exec(url);
                        const blocks = (pg?.blocks || []).filter((b) => !b.ignored && b.bbox?.length === 4);
                        if (!m || blocks.length === 0) {
                          canBatchGroup = false;
                          break;
                        }
                        batchPageIds.push(pid);
                        batchPayloadPages.push({
                          image_id: m[1],
                          blocks: blocks.map((b, idx) => ({
                            id: b.id,
                            order: b.order ?? idx,
                            bbox: b.bbox,
                            polygon: b.polygon || [],
                            confidence: b.confidence ?? 1.0,
                            text_direction: b.text_direction || 'horizontal',
                          })),
                        });
                      }
                    }

                    let batchSucceeded = false;
                    if (canBatchGroup) {
                      try {
                        const resp = await fetch(`${apiBaseUrl}/api/stage/ocr-batch`, {
                          method: 'POST',
                          headers: { 'Content-Type': 'application/json' },
                          signal,
                          body: JSON.stringify({
                            pages: batchPayloadPages,
                            source_lang: storeSnap.sourceLang || 'ja',
                            keep_alive: true,
                          }),
                        });
                        if (resp.ok) {
                          const data = await resp.json();
                          const results = Array.isArray(data?.results) ? data.results : [];
                          if (results.length === batchPageIds.length) {
                            for (let gi = 0; gi < batchPageIds.length; gi += 1) {
                              const pid = batchPageIds[gi];
                              const resBlocks = Array.isArray(results[gi]?.blocks) ? results[gi].blocks : [];
                              const byId = new Map(resBlocks.map((b) => [b.id, b]));
                              const latestPg = useEditorStore.getState().pages.find((p) => p.id === pid);
                              if (!latestPg) continue;
                              const updatedBlocks = (latestPg.blocks || []).map((b) => {
                                const hit = byId.get(b.id);
                                if (!hit) return b;
                                const txt = hit.original_text || hit.source_text || '';
                                return {
                                  ...b,
                                  original_text: txt,
                                  source_text: txt,
                                  ocr_entropy: hit.ocr_entropy ?? b.ocr_entropy,
                                  low_ocr_confidence: Boolean(hit.low_ocr_confidence),
                                };
                              });
                              useEditorStore.getState().updatePageData(pid, {
                                blocks: updatedBlocks,
                                stageStatus: { ...(latestPg.stageStatus || {}), ocr: 'done' },
                              });
                            }
                            batchSucceeded = true;
                          }
                        }
                      } catch (err) {
                        if (err?.name === 'AbortError' || signal.aborted || batchCancelRef.current) {
                          aborted = true;
                          break;
                        }
                        // Fall back cleanly to single-page OCR below
                      }
                    }

                    if (!batchSucceeded && !aborted) {
                      for (const pageId of groupIds) {
                        await waitWhilePaused(signal);
                        if (batchCancelRef.current || signal.aborted) {
                          aborted = true;
                          break;
                        }
                        try {
                          await runSingleStageOnPage(pageId, stage, restrictedLayerIds, {
                            keepAlive: true,
                            isLastPage: false,
                            isBatch: true,
                            signal,
                          });
                        } catch (err) {
                          if (err?.name === 'AbortError' || signal.aborted || batchCancelRef.current) {
                            aborted = true;
                            break;
                          }
                          chunkFailed.add(pageId);
                        }
                      }
                    }
                    if (aborted) break;
                  }
                } else {
                for (let cIdx = 0; cIdx < chunkIds.length; cIdx += 1) {
                  await waitWhilePaused(signal);
                  if (batchCancelRef.current || signal.aborted) {
                    aborted = true;
                    break;
                  }
                  const pageId = chunkIds[cIdx];
                  if (chunkFailed.has(pageId)) continue;
                  setPipelineProgress({
                    currentPageIndex: chunkStart + cIdx + 1,
                    totalPages,
                    stage,
                    stageIndex: sIdx + 1,
                    totalStages: orderedStages.length,
                    startedAt,
                  });
                  try {
                    await runSingleStageOnPage(pageId, stage, restrictedLayerIds, {
                      keepAlive: true,
                      isLastPage: false,
                      isBatch: true,
                      signal,
                    });
                  } catch (err) {
                    if (err?.name === 'AbortError' || signal.aborted || batchCancelRef.current) {
                      aborted = true;
                      break;
                    }
                    const groupIds = chunkIds
                      .slice(cIdx, cIdx + OCR_GROUP_SIZE)
                      .filter((pid) => !chunkFailed.has(pid));
                    if (groupIds.length === 0) continue;

                    setPipelineProgress({
                      currentPageIndex: chunkStart + cIdx + 1,
                      totalPages,
                      stage,
                      stageIndex: sIdx + 1,
                      totalStages: orderedStages.length,
                      startedAt,
                    });

                    let batchOk = false;
                    try {
                      const stateNow = useEditorStore.getState();
                      const batchPages = [];
                      for (const pid of groupIds) {
                        const pg = stateNow.pages.find((p) => p.id === pid);
                        if (!pg?.originalUrl || !String(pg.originalUrl).includes('/api/cache/images/')) {
                          batchPages.length = 0;
                          break;
                        }
                        const layers = Array.isArray(pg.layers) ? pg.layers : [];
                        const bubbles = layers.map((l, idx) => ({
                          id: l.id,
                          order: l.order ?? idx + 1,
                          bbox: l.bbox,
                          polygon: l.polygon || [],
                          text_direction: l.textDirection || 'horizontal',
                        }));
                        batchPages.push({ page_id: pid, image_url: pg.originalUrl, bubbles });
                      }
                      if (batchPages.length > 1) {
                        const resp = await fetch(`${apiBaseUrl}/api/stage/ocr-batch`, {
                          method: 'POST',
                          headers: { 'Content-Type': 'application/json' },
                          body: JSON.stringify({
                            source_lang: stateNow.pipelineConfig?.sourceLang || 'ja',
                            ocr_model: stateNow.pipelineConfig?.ocrModel || 'auto',
                            keep_alive: true,
                            pages: batchPages,
                          }),
                          signal,
                        });
                        if (resp.ok) {
                          const data = await resp.json();
                          const results = Array.isArray(data?.results) ? data.results : [];
                          const updatePageLayers = useEditorStore.getState().updatePageLayers;
                          for (const r of results) {
                            const pg = useEditorStore.getState().pages.find((p) => p.id === r.page_id);
                            if (!pg || !Array.isArray(r.blocks)) continue;
                            const byId = new Map(r.blocks.map((b) => [b.id, b]));
                            const nextLayers = (pg.layers || []).map((l) => {
                              const hit = byId.get(l.id);
                              if (!hit) return l;
                              return {
                                ...l,
                                originalText: hit.original_text ?? hit.source_text ?? l.originalText ?? '',
                                sourceText: hit.source_text ?? hit.original_text ?? l.sourceText ?? '',
                              };
                            });
                            if (typeof updatePageLayers === 'function') {
                              updatePageLayers(r.page_id, nextLayers);
                            }
                          }
                          batchOk = true;
                        }
                      }
                    } catch (err) {
                      if (err?.name === 'AbortError' || signal.aborted || batchCancelRef.current) {
                        aborted = true;
                        break;
                      }
                      batchOk = false;
                    }

                    if (!batchOk) {
                      for (let gIdx = 0; gIdx < groupIds.length; gIdx += 1) {
                        await waitWhilePaused(signal);
                        if (batchCancelRef.current || signal.aborted) {
                          aborted = true;
                          break;
                        }
                        const pageId = groupIds[gIdx];
                        try {
                          await runSingleStageOnPage(pageId, stage, restrictedLayerIds, {
                            keepAlive: true,
                            isLastPage: false,
                            isBatch: true,
                            signal,
                          });
                        } catch (err) {
                          if (err?.name === 'AbortError' || signal.aborted || batchCancelRef.current) {
                            aborted = true;
                            break;
                          }
                          chunkFailed.add(pageId);
                        }
                      }
                    }
                  }
                } else {
                  for (let cIdx = 0; cIdx < chunkIds.length; cIdx += 1) {
                    await waitWhilePaused(signal);
                    if (batchCancelRef.current || signal.aborted) {
                      aborted = true;
                      break;
                    }
                    const pageId = chunkIds[cIdx];
                    if (chunkFailed.has(pageId)) continue;
                    setPipelineProgress({
                      currentPageIndex: chunkStart + cIdx + 1,
                      totalPages,
                      stage,
                      stageIndex: sIdx + 1,
                      totalStages: orderedStages.length,
                      startedAt,
                    });
                    try {
                      await runSingleStageOnPage(pageId, stage, restrictedLayerIds, {
                        keepAlive: true,
                        isLastPage: false,
                        isBatch: true,
                        signal,
                      });
                    } catch (err) {
                      if (err?.name === 'AbortError' || signal.aborted || batchCancelRef.current) {
                        aborted = true;
                        break;
                      }
                      chunkFailed.add(pageId);
                    }
                  }
                }
                }
                if (aborted || batchCancelRef.current || signal.aborted) {
                  aborted = true;
                  break;
                }
                if (stage === 'detect' || stage === 'ocr' || stage === 'inpaint') {
                  await unloadStageBestEffort(stage);
                }
              }

              if (aborted) break;
              failedCount += chunkFailed.size;
              succeededCount += chunkIds.length - chunkFailed.size;
              if (chunkStart + chunkIds.length >= totalPages) {
                completedFinalPage = true;
              }
              persistAutosaveCheckpoint();
            }
          } else if (
            stagesToRun.includes('translate') &&
            stagesToRun.some((s) => s !== 'translate')
          ) {
            // #20 Little's Law + EWMA + AIMD Adaptive Pipeline Scheduler:
            // Tracks T_vision and T_llm via EWMA (alpha = 0.25), computes
            // L_target = clamp(ceil(T_llm / T_vision), 1, L_cap), and adapts L_cap in [1, 4] via AIMD.
            const EWMA_ALPHA = 0.25;
            let ewmaVisionMs = 450;
            let ewmaLlmMs = 900;
            let lCap = batchAhead <= 1 ? 1 : 3;
            let smoothPages = 0;
            let lastRamLoadPct = 0;
            let lastFreeVramMb = 4096;
            const getAdaptiveAhead = () => {
              const ratio = ewmaLlmMs / Math.max(50, ewmaVisionMs);
              return Math.max(1, Math.min(lCap, Math.ceil(ratio)));
            };
            const maybeProbeHardwareAimd = async (pageIdx) => {
              if (pageIdx % 4 !== 0) return;
              try {
                const hwResp = await fetch(`${apiBaseUrl}/api/system/hardware`, { signal });
                if (hwResp.ok) {
                  const hw = await hwResp.json();
                  lastFreeVramMb = Number(hw?.free_vram_mb ?? lastFreeVramMb);
                  lastRamLoadPct = Number(hw?.ram_load_pct ?? hw?.memory_load_percent ?? lastRamLoadPct);
                  if (lastRamLoadPct >= 85 || lastFreeVramMb < 900) {
                    lCap = Math.max(1, Math.floor(lCap / 2));
                    smoothPages = 0;
                  }
                }
              } catch {
                // Keep previous telemetry on transient probe failure
              }
            };

            const visionStages = ['detect', 'ocr', 'inpaint'].filter((s) =>
              stagesToRun.includes(s)
            );
            // Store only lightweight pageIdx/pageId/ok metadata in readyQueue (never blobs/base64).
            const readyQueue = [];
            let producerDone = false;
            const waiters = new Set();
            const notify = () => {
              if (waiters.size === 0) return;
              const pending = Array.from(waiters);
              waiters.clear();
              for (const fn of pending) fn();
            };
            wakePipelineWaitersRef.current = notify;
            const waitSignal = () =>
              new Promise((resolve) => {
                if (batchCancelRef.current || signal.aborted) {
                  resolve();
                  return;
                }
                waiters.add(resolve);
              });

            const producer = (async () => {
              try {
                for (let pageIdx = 0; pageIdx < totalPages; pageIdx += 1) {
                  await waitWhilePaused(signal);
                  while (readyQueue.length >= getAdaptiveAhead() && !signal.aborted && !batchCancelRef.current) {
                    await waitSignal();
                  }
                  await waitWhilePaused(signal);
                  if (batchCancelRef.current || signal.aborted) break;

                  await maybeProbeHardwareAimd(pageIdx);
                  const tVisStart = performance.now();
                  const pageId = targetPageIds[pageIdx];
                  let ok = true;
                  let zeroBubbles = false;
                  for (let sIdx = 0; sIdx < visionStages.length; sIdx += 1) {
                    await waitWhilePaused(signal);
                    if (batchCancelRef.current || signal.aborted) {
                      ok = false;
                      break;
                    }
                    const stage = visionStages[sIdx];
                    try {
                      await runSingleStageOnPage(pageId, stage, restrictedLayerIds, {
                        keepAlive: true,
                        isLastPage: false,
                        isBatch: true,
                        signal,
                      });
                      if (stage === 'upscale') {
          const sourceRef =
            currentPage.cleanedImageId ||
            currentPage.cleanedImage ||
            currentPage.originalImageId ||
            currentPage.originalUrl;
          if (!sourceRef) {
            throw new Error(`No cached image available to upscale for ${currentPage.name}`);
          }
          const pageOverride = currentPage.upscaleOverride || 'auto';
          const effectiveRouting =
            pageOverride === 'force_bw' || pageOverride === 'force_color'
              ? pageOverride
              : cfg.upscaleModelRouting || 'auto';
          const ures = await runStageUpscale(
            {
              image_id: sourceRef,
              preset: cfg.upscalePreset || 'commercial',
              model_routing: effectiveRouting,
              force_skip: pageOverride === 'skip',
              bw_model: cfg.upscaleBwModel || 'upscale-bw-2x',
              color_model: cfg.upscaleColorModel || 'upscale-color-2x',
              smart_skip: cfg.upscaleSmartSkip !== false,
              zero_chroma: cfg.upscaleZeroChroma !== false,
              tile_size: Number(cfg.upscaleTileSize ?? 256),
              auto_levels: Boolean(cfg.upscaleAutoLevels),
              demoire: Boolean(cfg.upscaleDemoire),
              auto_crop: Boolean(cfg.upscaleAutoCrop),
            },
            { apiBaseUrl, signal: activeSignal }
          );
          if (!ures?.skipped && ures?.url) {
            const upscaledUrl = resolveBackendUrl(ures.url, apiBaseUrl);
            const factor =
              ures.orig_width > 0 ? ures.width / ures.orig_width : 1;
            const preUrl =
              currentPage.preUpscaleUrl ||
              currentPage.cleanedImage ||
              currentPage.originalUrl ||
              null;
            updatePage(pageId, {
              preUpscaleUrl: preUrl,
              upscaledCleanUrl: upscaledUrl,
              upscaledWidth: ures.width,
              upscaledHeight: ures.height,
              upscaleFactor: factor,
            });
          }
          const provRaw = String(ures?.provider || ures?.active_provider || '');
          const provShort = provRaw.includes('CUDA')
            ? 'CUDA'
            : provRaw.includes('Dml')
            ? 'DirectML'
            : 'CPU';
          const rawModel = String(ures?.model_used || '');
          const friendlyModel = rawModel.includes('uniscale')
            ? '4x UniScale'
            : rawModel.includes('realesrgan')
            ? 'RealESRGAN Anime 6B'
            : rawModel === 'classic-lanczos3-usm'
            ? 'Classic Lanczos3'
            : rawModel || 'ONNX Upscaler';
          const modelLabel = `${friendlyModel} (${provShort})`;
          setPipelineProgress?.((prev) =>
            prev && prev.stage === 'upscale' ? { ...prev, modelLabel } : prev
          );
          setPageStatus(pageId, prevStatus === 'idle' ? 'done' : prevStatus, {
            activeStage: null,
            error: null,
          });
          return { ok: true, skipped: Boolean(ures?.skipped), modelLabel };
        }
        if (stage === 'detect') {
                        const detectedPage = useEditorStore
                          .getState()
                          .pages.find((p) => p.id === pageId);
                        if ((detectedPage?.blocks || []).length === 0) {
                          zeroBubbles = true;
                          break;
                        }
                      }
                    } catch (err) {
                      if (err?.name === 'AbortError' || signal.aborted || batchCancelRef.current) {
                        ok = false;
                        break;
                      }
                      ok = false;
                      break;
                    }
                  }
                  if (ok && !zeroBubbles) {
                    const dtVis = Math.max(10, performance.now() - tVisStart);
                    ewmaVisionMs = (1 - EWMA_ALPHA) * ewmaVisionMs + EWMA_ALPHA * dtVis;
                  }
                  if (batchCancelRef.current || signal.aborted) break;
                  readyQueue.push({ pageIdx, pageId, ok, zeroBubbles });
                  notify();
                }
              } finally {
                producerDone = true;
                notify();
              }
            })();

            const consumer = (async () => {
              while (!signal.aborted && !batchCancelRef.current) {
                while (
                  readyQueue.length === 0 &&
                  !producerDone &&
                  !signal.aborted &&
                  !batchCancelRef.current
                ) {
                  await waitSignal();
                }
                if (batchCancelRef.current || signal.aborted) break;
                if (readyQueue.length === 0 && producerDone) break;

                const item = readyQueue.shift();
                notify();
                if (!item) continue;

                const isLastPage = item.pageIdx === totalPages - 1;
                if (!item.ok) {
                  failedCount += 1;
                  smoothPages = 0;
                  if (isLastPage) completedFinalPage = true;
                  continue;
                }
                if (item.zeroBubbles) {
                  succeededCount += 1;
                  if (isLastPage) completedFinalPage = true;
                  continue;
                }

                await waitWhilePaused(signal);
                if (batchCancelRef.current || signal.aborted) break;

                setPipelineProgress({
                  currentPageIndex: item.pageIdx + 1,
                  totalPages,
                  stage: 'translate',
                  stageIndex: stagesToRun.length,
                  totalStages: stagesToRun.length,
                  startedAt,
                });
                const tLlmStart = performance.now();
                try {
                  await runSingleStageOnPage(item.pageId, 'translate', restrictedLayerIds, {
                    keepAlive: !isLastPage,
                    isLastPage,
                    isBatch: true,
                    signal,
                  });
                  const dtLlm = Math.max(10, performance.now() - tLlmStart);
                  ewmaLlmMs = (1 - EWMA_ALPHA) * ewmaLlmMs + EWMA_ALPHA * dtLlm;
                  succeededCount += 1;
                  smoothPages += 1;
                  if (smoothPages >= 5 && lastRamLoadPct < 78 && lastFreeVramMb >= 1200) {
                    lCap = Math.min(4, lCap + 1);
                    smoothPages = 0;
                  }
                } catch (err) {
                  if (err?.name === 'AbortError' || signal.aborted || batchCancelRef.current) {
                    aborted = true;
                    break;
                  }
                  failedCount += 1;
                  smoothPages = 0;
                }
                if (isLastPage) {
                  completedFinalPage = true;
                }
              }
            })();

            await Promise.all([producer, consumer]);
            wakePipelineWaitersRef.current = null;
            if (signal.aborted || batchCancelRef.current) {
              aborted = true;
            }
          } else {
            // Sequential fallback for single-stage/vision-only pipelined batches
            for (let pageIdx = 0; pageIdx < targetPageIds.length; pageIdx += 1) {
              await waitWhilePaused(signal);
              if (batchCancelRef.current || signal.aborted) {
                aborted = true;
                break;
              }
              const pageId = targetPageIds[pageIdx];
              const isLastPage = pageIdx === targetPageIds.length - 1;
              let pageFailed = false;
              for (let stageIdx = 0; stageIdx < stagesToRun.length; stageIdx += 1) {
                await waitWhilePaused(signal);
                if (batchCancelRef.current || signal.aborted) {
                  aborted = true;
                  break;
                }
                const stage = stagesToRun[stageIdx];
                const isFinalCall = isLastPage && stageIdx === stagesToRun.length - 1;
                setPipelineProgress({
                  currentPageIndex: pageIdx + 1,
                  totalPages,
                  stage,
                  stageIndex: stageIdx + 1,
                  totalStages,
                  startedAt,
                });
                try {
                  await runSingleStageOnPage(pageId, stage, restrictedLayerIds, {
                    keepAlive: !isFinalCall,
                    isLastPage: isFinalCall,
                    isBatch: true,
                    signal,
                  });
                  if (stage === 'detect' && stagesToRun.length > 1) {
                    const detectedPage = useEditorStore
                      .getState()
                      .pages.find((p) => p.id === pageId);
                    if ((detectedPage?.blocks || []).length === 0) {
                      break;
                    }
                  }
                } catch (err) {
                  if (err?.name === 'AbortError' || signal.aborted || batchCancelRef.current) {
                    aborted = true;
                    break;
                  }
                  pageFailed = true;
                  break;
                }
              }
              if (aborted) break;
              if (pageFailed) failedCount += 1;
              else succeededCount += 1;
              if (isLastPage) completedFinalPage = true;
            }
          }
        } else {
          for (let pageIdx = 0; pageIdx < targetPageIds.length; pageIdx += 1) {
            await waitWhilePaused(signal);
            if (signal.aborted) {
              aborted = true;
              break;
            }
            const pageId = targetPageIds[pageIdx];
            const liveState = useEditorStore.getState();
            const pageObj = liveState.pages.find((p) => p.id === pageId);
            if (!pageObj) continue;

            const isLastPage = pageIdx === targetPageIds.length - 1;
            const keepAlive = false;

            if (allFourStages && !restrictedLayerIds) {
              setPipelineProgress({
                currentPageIndex: pageIdx + 1,
                totalPages,
                stage: 'pipeline',
                stageIndex: 1,
                totalStages: 1,
                startedAt,
              });
              const pageRes = await processSinglePage(
                pageObj,
                liveState.pipelineConfig.sourceLang,
                liveState.pipelineConfig.targetLang,
                { keepAlive, isLastPage, isBatch: false, signal }
              );
              if (pageRes?.aborted || signal.aborted) {
                aborted = true;
                break;
              }
              if (pageRes?.ok) {
                succeededCount += 1;
              } else {
                failedCount += 1;
              }
            } else {
              let pageFailed = false;
              for (let stageIdx = 0; stageIdx < stagesToRun.length; stageIdx += 1) {
                await waitWhilePaused(signal);
                if (signal.aborted) {
                  aborted = true;
                  break;
                }
                const stage = stagesToRun[stageIdx];
                setPipelineProgress({
                  currentPageIndex: pageIdx + 1,
                  totalPages,
                  stage,
                  stageIndex: stageIdx + 1,
                  totalStages,
                  startedAt,
                });
                try {
                  await runSingleStageOnPage(pageId, stage, restrictedLayerIds, {
                    keepAlive: false,
                    isLastPage: true,
                    isBatch: false,
                    signal,
                  });
                  if (stage === 'detect' && stagesToRun.length > 1) {
                    const detectedPage = useEditorStore
                      .getState()
                      .pages.find((p) => p.id === pageId);
                    if ((detectedPage?.blocks || []).length === 0) {
                      break;
                    }
                  }
                } catch (err) {
                  if (err?.name === 'AbortError' || signal.aborted) {
                    aborted = true;
                    break;
                  }
                  pageFailed = true;
                  throw new Error('Single-page stage failed');
                }
              }
              if (aborted) break;
              if (pageFailed) {
                failedCount += 1;
              } else {
                succeededCount += 1;
              }
            }
            if (isLastPage) {
              completedFinalPage = true;
            }
          }
        }
        if (aborted || signal.aborted) {
          setStatusBanner({
            type: 'warning',
            message: `Batch stopped (${succeededCount}/${totalPages} completed - progress preserved).`,
          });
        } else if (failedCount > 0) {
          setStatusBanner({
            type: 'warning',
            message: `Completed ${succeededCount}/${totalPages} pages (${failedCount} failed - inspect error badges to retry).`,
          });
        } else {
          const singleZeroBubble =
            totalPages === 1 &&
            stagesToRun.includes('detect') &&
            (useEditorStore
              .getState()
              .pages.find((p) => p.id === targetPageIds[0])?.blocks?.length || 0) === 0;
          setStatusBanner(
            singleZeroBubble
              ? {
                  type: 'info',
                  message: 'Done (0 bubbles — draw boxes manually if needed).',
                }
              : {
                  type: 'success',
                  message: `Completed ${stagesToRun.join(' → ')} on ${totalPages} page${
                    totalPages === 1 ? '' : 's'
                  }.`,
                }
          );
        }
      } catch {
        // Error banner already reported by stage handler
      } finally {
        wakePipelineWaitersRef.current = null;
        batchCancelRef.current = false;
        if (!activeQueueItemIdRef.current) {
          batchPausedRef.current = false;
          setIsPaused(false);
          flushResumeWaiters();
        }
        if (batchAbortControllerRef.current === controller) {
          batchAbortControllerRef.current = null;
        }
        if (
          isMultiPageBatch &&
          (!completedFinalPage || failedCount > 0 || aborted) &&
          useEditorStore.getState().pipelineConfig.autoUnloadVram
        ) {
          fetch(`${apiBaseUrl}/api/pipeline/unload`, { method: 'POST' }).catch(() => {});
        }
        setIsStopping(false);
        setIsPipelineRunning(false);
        setPipelineProgress(null);
        if (!activeQueueItemIdRef.current) {
          fetch(`${apiBaseUrl}/api/system/keep-awake`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ enabled: false }),
          }).catch(() => {});
          fetch(`${apiBaseUrl}/api/system/taskbar-progress`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ state: 'none', value: 0, max: 100 }),
          }).catch(() => {});
        }
      }
      return { aborted: aborted || signal.aborted, failedCount, succeededCount };
    },
    [apiBaseUrl, processSinglePage, runSingleStageOnPage]
  );

  const handleCancelBatch = useCallback(() => {
    queueCancelRef.current = true;
    batchCancelRef.current = true;
    // CRITICAL STOP-WHILE-PAUSED GUARD: wake all paused waiters before aborting
    batchPausedRef.current = false;
    setIsPaused(false);
    flushResumeWaiters();
    setIsStopping(true);
    batchAbortControllerRef.current?.abort();
    wakePipelineWaitersRef.current?.();
  }, [flushResumeWaiters]);

  const handleStopBatchQueue = useCallback(() => {
    queueCancelRef.current = true;
    if (activeUpscaleJobIdRef.current) {
      controlUpscaleJob(activeUpscaleJobIdRef.current, 'cancel', { apiBaseUrl }).catch(() => {});
    }
    handleCancelBatch();
  }, [apiBaseUrl, handleCancelBatch]);

  const buildAutosaveSnapshot = useCallback(
    (overrideProjectId = null, overrideTitle = null, overridePages = null) => {
      const state = useEditorStore.getState();
      const targetPages = Array.isArray(overridePages) ? overridePages : state.pages;
      const { apiKey: _redactedKey, providerProfiles: rawProfiles, ...restPipelineConfig } =
        state.pipelineConfig;
      const safeProviderProfiles =
        rawProfiles && typeof rawProfiles === 'object'
          ? Object.fromEntries(
              Object.entries(rawProfiles).map(([pid, prof]) => [
                pid,
                prof && typeof prof === 'object' ? { ...prof, api_key: '' } : prof,
              ])
            )
          : undefined;
      const safePipelineConfig = {
        ...restPipelineConfig,
        ...(safeProviderProfiles ? { providerProfiles: safeProviderProfiles } : {}),
      };
      return {
        format: 'vellum-autosave',
        project_id: overrideProjectId || projectCacheIdRef.current || '',
        savedAt: new Date().toISOString(),
        importBaseName: overrideTitle ?? importBaseName,
        activePageId: state.activePageId,
        viewLayers: state.viewLayers,
        pipelineConfig: safePipelineConfig,
        typesetting: state.typesetting,
        pages: targetPages.map((p) => ({
          id: p.id,
          name: p.name,
          originalUrl:
            p.originalUrl && !p.originalUrl.startsWith('blob:')
              ? p.originalUrl
              : null,
          cleanedImage: p.cleanedImage || p.inpaintedUrl || null,
          inpaintedUrl: p.inpaintedUrl || p.cleanedImage || null,
          maskUrl: p.maskUrl || null,
          maskId: p.maskId || null,
          dimensions: p.dimensions || null,
          blocks: (p.blocks || []).map((b) => {
            const { polygon: _poly, mask: _mask, ...lightBlock } = b || {};
            if (b?.mask && typeof b.mask === 'object') {
              const { polygon: _mpoly, ...lightMask } = b.mask;
              lightBlock.mask = lightMask;
            }
            return lightBlock;
          }),
          status:
            p.status === 'processing' || p.status === 'queued'
              ? 'idle'
              : p.status,
          sourceLang: p.sourceLang,
          targetLang: p.targetLang,
          model: p.model,
          tilesInpainted: p.tilesInpainted ?? 0,
        })),
      };
    },
    [importBaseName]
  );

  const pinPagesToProjectCache = useCallback(
    async (projectId, pageList) => {
      if (!projectId || !Array.isArray(pageList) || pageList.length === 0) return pageList;
      const urls = new Set();
      for (const p of pageList) {
        for (const u of [p.originalUrl, p.cleanedImage, p.inpaintedUrl, p.maskUrl]) {
          if (u && typeof u === 'string' && !u.startsWith('data:') && !u.startsWith('blob:')) {
            urls.add(u);
          }
        }
      }
      if (urls.size === 0) return pageList;
      try {
        const resp = await fetch(`${apiBaseUrl}/api/projects_cache/pin`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            project_id: projectId,
            image_urls: Array.from(urls),
          }),
        });
        if (!resp.ok) return pageList;
        const data = await resp.json();
        const pinnedMap = data?.pinned_urls || {};
        const remap = (u) => {
          if (!u) return u;
          const mapped = pinnedMap[u];
          return mapped ? resolveBackendUrl(mapped, apiBaseUrl) : u;
        };
        return pageList.map((p) => ({
          ...p,
          originalUrl: remap(p.originalUrl),
          cleanedImage: remap(p.cleanedImage),
          inpaintedUrl: remap(p.inpaintedUrl),
          maskUrl: remap(p.maskUrl),
        }));
      } catch {
        return pageList;
      }
    },
    [apiBaseUrl]
  );

  const flushCurrentProjectAutosave = useCallback(async () => {
    const curPages = useEditorStore.getState().pages;
    const pid = projectCacheIdRef.current;
    if (!pid || curPages.length === 0) return false;
    try {
      const snapshot = buildAutosaveSnapshot(pid, importBaseName, curPages);
      const resp = await fetch(`${apiBaseUrl}/api/projects_cache/autosave`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(snapshot),
      });
      return resp.ok;
    } catch {
      return false;
    }
  }, [apiBaseUrl, buildAutosaveSnapshot, importBaseName]);

  const handleOpenQueueItemInEditor = useCallback(
    async (item, profilesList = []) => {
      if (!item || isQueueRunning) return;
      try {
        await flushCurrentProjectAutosave();

        const itemPid =
          item.projectId || `qproj_${String(item.id).replace(/[^a-zA-Z0-9_-]/g, '')}`;

        if (item.profileSlug) {
          const matchedProf = profilesList.find((p) => p.slug === item.profileSlug);
          if (matchedProf) {
            setActiveProfileSlug(matchedProf.slug);
            await applySeriesProfileToStore(matchedProf, apiBaseUrl, { syncBackend: true });
          }
        }

        // Try loading isolated per-project autosave first (with 404 auto-reimport guard)
        try {
          const resp = await fetch(
            `${apiBaseUrl}/api/projects_cache/autosave?project_id=${encodeURIComponent(itemPid)}`
          );
          if (resp.ok) {
            const parsed = await resp.json();
            if (parsed && Array.isArray(parsed.pages) && parsed.pages.length > 0) {
              const firstUrl = parsed.pages[0]?.originalUrl;
              let firstOk = true;
              if (firstUrl && !String(firstUrl).startsWith('data:')) {
                try {
                  const probe = await fetch(firstUrl, { method: 'HEAD' });
                  if (probe.status === 404) firstOk = false;
                } catch {
                  // ignore network probe error
                }
              }
              if (firstOk) {
                projectCacheIdRef.current = itemPid;
                replaceProjectState({
                  pages: parsed.pages,
                  activePageId: parsed.activePageId || parsed.pages[0]?.id || null,
                  viewLayers: parsed.viewLayers || null,
                  typesetting: parsed.typesetting || null,
                });
                setImportBaseName(item.stem || item.name);
                setIsBatchQueueOpen(false);
                setStatusBanner({
                  type: 'success',
                  message: `Opened "${item.name}" (${parsed.pages.length} pages) in editor.`,
                });
                return;
              }
            }
          }
        } catch {
          // Fall through to fresh import below
        }

        // Not imported yet -> import, pin, save initial autosave, and open in editor
        const impUrl =
          item.kind === 'folder'
            ? `${apiBaseUrl}/api/import/folder-path`
            : `${apiBaseUrl}/api/import/archive-path`;
        const impResp = await fetch(impUrl, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ path: item.path }),
        });
        if (!impResp.ok) {
          const errJ = await impResp.json().catch(() => ({}));
          throw new Error(errJ?.detail || `Import HTTP ${impResp.status}`);
        }
        const impData = await impResp.json();
        const extracted = impData.pages || [];
        if (extracted.length === 0) {
          throw new Error('No pages found in source');
        }
        const resizedPages = Number(impData.resized_pages || 0);
        const skippedPages = Number(impData.skipped_pages || 0);

        const ts = Date.now();
        const curCfg = useEditorStore.getState().pipelineConfig;
        const rawImported = extracted.map((p, idx) => ({
          id: `page_q_${ts}_${idx}_${Math.random().toString(36).slice(2, 6)}`,
          name: p.filename || `page_${String(idx + 1).padStart(3, '0')}.png`,
          file: null,
          originalUrl: resolveBackendUrl(p.image_url, apiBaseUrl),
          cleanedImage: null,
          inpaintedUrl: null,
          maskUrl: null,
          maskId: null,
          dimensions: p.dimensions || null,
          blocks: [],
          status: 'idle',
          error: null,
          sourceLang: curCfg.sourceLang || 'ja',
          targetLang: curCfg.targetLang || 'id',
          model: null,
          tilesInpainted: 0,
        }));
        const pinnedPages = await pinPagesToProjectCache(itemPid, rawImported);

        projectCacheIdRef.current = itemPid;
        replaceProjectState({
          pages: pinnedPages,
          activePageId: pinnedPages[0]?.id || null,
        });
        setImportBaseName(item.stem || item.name);

        const initialSnap = buildAutosaveSnapshot(itemPid, item.stem || item.name, pinnedPages);
        await fetch(`${apiBaseUrl}/api/projects_cache/autosave`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(initialSnap),
        }).catch(() => {});

        setQueueItems((prev) =>
          prev.map((q) =>
            q.id === item.id
              ? {
                  ...q,
                  projectId: itemPid,
                  pageCount: pinnedPages.length,
                  resizedPages,
                  skippedPages,
                  status: 'ready',
                  progressText: `Ready to Edit (${pinnedPages.length}p)`,
                  error: null,
                }
              : q
          )
        );
        setIsBatchQueueOpen(false);
        const normNotes = [];
        if (resizedPages > 0) normNotes.push(`${resizedPages} oversized auto-scaled`);
        if (skippedPages > 0) normNotes.push(`${skippedPages} corrupt skipped`);
        setStatusBanner({
          type: skippedPages > 0 ? 'warning' : 'success',
          message:
            normNotes.length > 0
              ? `Imported "${item.name}" (${pinnedPages.length}p · ${normNotes.join(', ')}).`
              : `Imported and opened "${item.name}" (${pinnedPages.length} pages) for editing.`,
        });
      } catch (err) {
        setStatusBanner({
          type: 'error',
          message: `Failed to open "${item.name}": ${err?.message || 'Unknown error'}`,
        });
      }
    },
    [
      isQueueRunning,
      flushCurrentProjectAutosave,
      apiBaseUrl,
      replaceProjectState,
      pinPagesToProjectCache,
      buildAutosaveSnapshot,
    ]
  );

  const handleBatchExportQueueItems = useCallback(
    async (selectedItems, format = 'cbz', outputDir = '') => {
      const targetDir = String(outputDir || '').trim();
      if (!targetDir || !Array.isArray(selectedItems) || selectedItems.length === 0 || isQueueRunning) {
        return;
      }
      if (!canvasRef.current?.exportArchive) {
        setStatusBanner({ type: 'error', message: 'Canvas archive exporter is not ready.' });
        return;
      }

      await flushCurrentProjectAutosave();
      queueCancelRef.current = false;
      setIsQueueRunning(true);

      const formats = format === 'both' ? ['cbz', 'pdf'] : [format === 'pdf' ? 'pdf' : 'cbz'];
      const updateQueueRow = (id, patch) => {
        setQueueItems((prev) => prev.map((q) => (q.id === id ? { ...q, ...patch } : q)));
      };

      let exportedCount = 0;
      try {
        for (let i = 0; i < selectedItems.length; i += 1) {
          await waitWhilePaused(null);
          if (queueCancelRef.current) break;
          const item = selectedItems[i];
          const itemPid =
            item.projectId || `qproj_${String(item.id).replace(/[^a-zA-Z0-9_-]/g, '')}`;
          const cleanStem = item.stem || item.name || `manga_${i + 1}`;

          try {
            updateQueueRow(item.id, {
              status: 'exporting',
              progressText: `Exporting (${formats.join('+').toUpperCase()})…`,
              error: null,
            });

            let itemPages = null;
            if (
              projectCacheIdRef.current === itemPid &&
              useEditorStore.getState().pages.length > 0
            ) {
              itemPages = useEditorStore.getState().pages;
            } else {
              const resp = await fetch(
                `${apiBaseUrl}/api/projects_cache/autosave?project_id=${encodeURIComponent(itemPid)}`
              );
              if (!resp.ok) {
                throw new Error(`Autosave load HTTP ${resp.status}`);
              }
              const parsed = await resp.json();
              itemPages = Array.isArray(parsed?.pages) ? parsed.pages : [];
            }

            if (!itemPages || itemPages.length === 0) {
              throw new Error('No saved pages found — process or open this title first.');
            }

            for (const ext of formats) {
              if (queueCancelRef.current) break;
              const outFilename = formatBatchExportFilename(queueFilenamePattern, cleanStem, ext);
              await canvasRef.current.exportArchive(itemPages, ext, {
                filename: cleanStem,
                imageFormat: 'png',
                quality: 0.98,
                outputDir: targetDir,
                outputFilename: outFilename,
                overwrite: true,
                silent: true,
              });
            }

            if (queueCancelRef.current) {
              updateQueueRow(item.id, { status: 'ready', progressText: 'Stopped' });
              break;
            }

            exportedCount += 1;
            updateQueueRow(item.id, {
              status: 'done',
              exportStatus: 'Exported',
              progressText: `Exported (${itemPages.length}p)`,
            });

            // Yield between titles so offscreen canvases release cleanly
            await new Promise((r) => setTimeout(r, 30));
          } catch (err) {
            updateQueueRow(item.id, {
              status: 'error',
              progressText: 'Export Error',
              error: err?.message || 'Batch export failed',
            });
          }
        }
      } finally {
        batchPausedRef.current = false;
        setIsPaused(false);
        flushResumeWaiters();
        setIsQueueRunning(false);
        setStatusBanner({
          type: queueCancelRef.current ? 'warning' : 'success',
          message: queueCancelRef.current
            ? `Batch export stopped (${exportedCount}/${selectedItems.length} exported).`
            : `Batch exported ${exportedCount}/${selectedItems.length} manga (${formats
                .join(' + ')
                .toUpperCase()}) to ${targetDir}.`,
        });
      }
    },
    [apiBaseUrl, flushCurrentProjectAutosave, isQueueRunning, queueFilenamePattern]
  );

  const handleClearQueueAndPurgeCaches = useCallback(async () => {
    if (isQueueRunning) return;
    if (
      typeof window !== 'undefined' &&
      !window.confirm(
        'Clear all items from the Batch Queue and delete their saved project caches from disk?'
      )
    ) {
      return;
    }
    const itemsToPurge = [...queueItems];
    for (const it of itemsToPurge) {
      if (!it.projectId) continue;
      await fetch(
        `${apiBaseUrl}/api/projects_cache/autosave?project_id=${encodeURIComponent(
          it.projectId
        )}&purge_dir=true`,
        { method: 'DELETE' }
      ).catch(() => {});
    }
    setQueueItems([]);
    try {
      localStorage.removeItem(BATCH_QUEUE_STORAGE_KEY);
    } catch {
      // ignore
    }
    setStatusBanner({
      type: 'info',
      message: `Cleared batch queue and purged ${itemsToPurge.length} saved project cache(s).`,
    });
  }, [apiBaseUrl, isQueueRunning, queueItems]);

  const handleStartBatchQueue = useCallback(
    async (profilesList = [], targetIds = null, overrideOutputDir = null, batchMode = 'tl') => {
      const isUpscaleOnly = batchMode === 'upscale';
      const isTlUpscale = batchMode === 'tl_upscale';
      const isAutoExport = queueRunMode === 'auto_export' || isUpscaleOnly;
      const targetDir = String(overrideOutputDir ?? queueOutputDir).trim();
      if (queueItems.length === 0 || isQueueRunning) return;
      if (isAutoExport && !targetDir) return;

      const idSet = Array.isArray(targetIds) ? new Set(targetIds) : null;
      const snapshotItems = idSet
        ? queueItems.filter((q) => idSet.has(q.id))
        : queueItems.filter((q) => q.selected !== false);
      if (snapshotItems.length === 0) return;

      // Mode 3: Zero-Cache Streaming Archive Upscaler (Upscale Only, offline, no LLM)
      if (isUpscaleOnly) {
        queueCancelRef.current = false;
        setIsQueueRunning(true);
        fetch(`${apiBaseUrl}/api/system/keep-awake`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ enabled: true }),
        }).catch(() => {});
        fetch(`${apiBaseUrl}/api/system/taskbar-progress`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ state: 'normal', value: 0, max: Math.max(1, snapshotItems.length) }),
        }).catch(() => {});

        const cfg = useEditorStore.getState().pipelineConfig;
        const sep = targetDir.includes('\\') ? '\\' : '/';
        const cleanDir = targetDir.replace(/[\\/]+$/, '');

        try {
          for (let i = 0; i < snapshotItems.length; i += 1) {
            if (queueCancelRef.current) break;
            const item = snapshotItems[i];
            const outExt = queueExportFormat === 'pdf' ? 'pdf' : 'cbz';
            const outName = formatBatchExportFilename(queueFilenamePattern, item.stem, outExt);
            const outPath = `${cleanDir}${sep}${outName}`;

            setQueueItems((prev) =>
              prev.map((q) =>
                q.id === item.id ? { ...q, status: 'processing', progressText: 'Starting…', error: null } : q
              )
            );

            try {
                const started = await startUpscaleArchiveJob(
                {
                  input_path: item.path,
                  output_path: outPath,
                  preset: cfg.upscalePreset || 'commercial',
                  model_routing: cfg.upscaleModelRouting || 'auto',
                  bw_model: cfg.upscaleBwModel || 'upscale-bw-2x',
                  color_model: cfg.upscaleColorModel || 'upscale-color-2x',
                  smart_skip: cfg.upscaleSmartSkip !== false,
                  zero_chroma: cfg.upscaleZeroChroma !== false,
                  tile_size: Number(cfg.upscaleTileSize ?? 256),
                  format: cfg.upscaleFormat || 'jpeg',
                  quality: Number(cfg.upscaleQuality ?? 90),
                  auto_grayscale: cfg.upscaleAutoGrayscale !== false,
                  auto_levels: Boolean(cfg.upscaleAutoLevels),
                  demoire: Boolean(cfg.upscaleDemoire),
                  auto_crop: Boolean(cfg.upscaleAutoCrop),
                  split_spreads: Boolean(cfg.upscaleSplitSpreads),
                  join_spreads: Boolean(cfg.upscaleJoinSpreads),
                  target_volume_mb: Number(cfg.upscaleTargetVolumeMb ?? 0),
                },
                { apiBaseUrl }
              );
              const jobId = started?.job_id;
              activeUpscaleJobIdRef.current = jobId || null;

              let finalStatus = null;
              while (jobId) {
                await new Promise((r) => setTimeout(r, 350));
                const st = await getUpscaleJobStatus(jobId, { apiBaseUrl });
                finalStatus = st;
                const cur = st?.current_page || 0;
                const tot = st?.total_pages || 0;
                const bw = st?.bw_pages || 0;
                const col = st?.color_pages || 0;
                const label =
                  st?.status === 'paused'
                    ? `Paused ${cur}/${tot}`
                    : `Upscaling ${cur}/${tot} · B&W: ${bw} · Color: ${col}`;
                setQueueItems((prev) =>
                  prev.map((q) => (q.id === item.id ? { ...q, progressText: label } : q))
                );
                if (tot > 0) {
                  fetch(`${apiBaseUrl}/api/system/taskbar-progress`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                      state: st?.status === 'paused' ? 'paused' : 'normal',
                      value: cur,
                      max: tot,
                    }),
                  }).catch(() => {});
                }
                if (
                  st?.status === 'done' ||
                  st?.status === 'cancelled' ||
                  st?.status === 'error'
                ) {
                  break;
                }
              }
              activeUpscaleJobIdRef.current = null;

              if (finalStatus?.status === 'done') {
                setQueueItems((prev) =>
                  prev.map((q) =>
                    q.id === item.id
                      ? {
                          ...q,
                          status: 'done',
                          progressText: `Done (${finalStatus.total_pages || 0}p)`,
                          upscaleReport: {
                            totalPages: finalStatus.total_pages || 0,
                            skippedPages: finalStatus.skipped_pages || 0,
                            bwPages: finalStatus.bw_pages || 0,
                            colorPages: finalStatus.color_pages || 0,
                            outputBytes: finalStatus.output_bytes || 0,
                            elapsedMs: finalStatus.elapsed_ms || 0,
                            outputPath: finalStatus.output_path || outPath,
                          },
                          mvbStats: finalStatus.mvb_stats || null,
                        }
                      : q
                  )
                );
              } else if (finalStatus?.status === 'cancelled') {
                setQueueItems((prev) =>
                  prev.map((q) =>
                    q.id === item.id ? { ...q, status: 'queued', progressText: 'Cancelled' } : q
                  )
                );
                break;
              } else {
                throw new Error(finalStatus?.error || 'Upscale job failed');
              }
            } catch (err) {
              activeUpscaleJobIdRef.current = null;
              setQueueItems((prev) =>
                prev.map((q) =>
                  q.id === item.id
                    ? { ...q, status: 'error', progressText: 'Error', error: err?.message || String(err) }
                    : q
                )
              );
            }
          }
        } finally {
          activeUpscaleJobIdRef.current = null;
          await unloadPipelineStage('upscale', { apiBaseUrl });
          setIsQueueRunning(false);
          fetch(`${apiBaseUrl}/api/system/keep-awake`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ enabled: false }),
          }).catch(() => {});
          fetch(`${apiBaseUrl}/api/system/taskbar-progress`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ state: 'none' }),
          }).catch(() => {});
        }
        return;
      }

      if (isTlUpscale) {
        const curCfg = useEditorStore.getState().pipelineConfig;
        if (curCfg.upscaleMode === 'off') {
          useEditorStore.getState().setPipelineConfig({ upscaleMode: 'on_export' });
        }
      }

      await flushCurrentProjectAutosave();
      queueCancelRef.current = false;
      reimportedQueueItemIdsRef.current.clear();
      setIsQueueRunning(true);
      fetch(`${apiBaseUrl}/api/system/keep-awake`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ enabled: true }),
      }).catch(() => {});
      fetch(`${apiBaseUrl}/api/system/taskbar-progress`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ state: 'normal', value: 0, max: Math.max(1, snapshotItems.length) }),
      }).catch(() => {});

      const formats =
        queueExportFormat === 'both'
          ? ['cbz', 'pdf']
          : [queueExportFormat === 'pdf' ? 'pdf' : 'cbz'];

      const existingOutNames = new Set();
      if (isAutoExport && queueSkipExisting && targetDir) {
        try {
          const scanResp = await fetch(`${apiBaseUrl}/api/import/scan-batch-root`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ folder: targetDir }),
          });
          if (scanResp.ok) {
            const scanData = await scanResp.json();
            for (const it of scanData?.items || []) {
              if (it?.name) existingOutNames.add(String(it.name).toLowerCase());
            }
          }
        } catch {
          // ignore if output dir does not exist yet
        }
      }

      const updateQueueRow = (id, patch) => {
        setQueueItems((prev) =>
          prev.map((q) => (q.id === id ? { ...q, ...patch } : q))
        );
      };

      let completedTitles = 0;

      try {
        for (let qIdx = 0; qIdx < snapshotItems.length; qIdx += 1) {
          await waitWhilePaused(null);
          if (queueCancelRef.current) break;
          const item = snapshotItems[qIdx];
          if (
            (isAutoExport && item.status === 'done') ||
            (!isAutoExport && (item.status === 'ready' || item.status === 'done'))
          ) {
            completedTitles += 1;
            continue;
          }

          const cleanStem = item.stem || item.name;
          const expectedFiles = formats.map((ext) =>
            formatBatchExportFilename(queueFilenamePattern, cleanStem, ext)
          );

          if (
            isAutoExport &&
            queueSkipExisting &&
            expectedFiles.every((fn) => existingOutNames.has(fn.toLowerCase()))
          ) {
            updateQueueRow(item.id, { status: 'skipped', progressText: 'Skipped (Exists)' });
            continue;
          }

          const itemPid =
            item.projectId || `qproj_${String(item.id).replace(/[^a-zA-Z0-9_-]/g, '')}`;
          const useSharedSeries = Boolean(queueShareContinuity && item.profileSlug);
          const convPid = useSharedSeries ? `series_${item.profileSlug}` : itemPid;
          projectCacheIdRef.current = convPid;
          activeQueueItemMetaRef.current = {
            id: item.id,
            path: item.path,
            kind: item.kind,
            projectId: itemPid,
          };

          if (item.profileSlug) {
            const matchedProf = profilesList.find((p) => p.slug === item.profileSlug);
            if (matchedProf) {
              setActiveProfileSlug(matchedProf.slug);
              await applySeriesProfileToStore(matchedProf, apiBaseUrl, { syncBackend: true });
            }
          }

          try {
            if (isUpscaleOnly) {
              const curCfg = useEditorStore.getState().pipelineConfig;
              updateQueueRow(item.id, {
                status: 'processing',
                progressText: 'Upscaling…',
                error: null,
              });
              const startResp = await fetch(`${apiBaseUrl}/api/upscale/archive-stream`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                  path: item.path,
                  kind: item.kind,
                  output_dir: targetDir,
                  filename_pattern: queueFilenamePattern,
                  export_format: queueExportFormat,
                  skip_existing: Boolean(queueSkipExisting),
                  preset: curCfg.upscalePreset || 'commercial',
                  target_height: Number(curCfg.upscaleTargetHeight || 2700),
                  routing: curCfg.upscaleRouting || 'auto',
                  bw_model: curCfg.upscaleBwModel || 'upscale-bw-2x',
                  color_model: curCfg.upscaleColorModel || 'upscale-color-realesrgan-anime',
                  tile_size: Number(curCfg.upscaleTileSize || 256),
                  smart_skip: Boolean(curCfg.upscaleSmartSkip ?? true),
                  output_format: curCfg.upscaleOutputFormat || 'webp',
                  quality: Number(curCfg.upscaleQuality ?? 88),
                  auto_grayscale_bw: Boolean(curCfg.upscaleAutoGrayscaleBw ?? true),
                  zero_chroma_guard: Boolean(curCfg.upscaleZeroChromaGuard ?? true),
                }),
              });
              if (!startResp.ok) {
                const errJ = await startResp.json().catch(() => ({}));
                throw new Error(errJ?.detail || `Upscale archive HTTP ${startResp.status}`);
              }
              const startData = await startResp.json();
              const jobId = startData?.job_id;
              if (jobId) {
                let jobDone = false;
                while (!jobDone) {
                  await waitWhilePaused(null);
                  if (queueCancelRef.current) {
                    await fetch(`${apiBaseUrl}/api/upscale/job/${encodeURIComponent(jobId)}/cancel`, {
                      method: 'POST',
                    }).catch(() => {});
                    updateQueueRow(item.id, { status: 'queued', progressText: 'Stopped' });
                    break;
                  }
                  await new Promise((r) => setTimeout(r, 600));
                  const pollResp = await fetch(
                    `${apiBaseUrl}/api/upscale/job/${encodeURIComponent(jobId)}`,
                    { headers: { Accept: 'application/json' } }
                  );
                  if (!pollResp.ok) continue;
                  const job = await pollResp.json();
                  const curP = job.current_page || job.completed_pages || 0;
                  const totP = job.total_pages || item.pageCount || 0;
                  if (job.status === 'done' || job.status === 'completed') {
                    jobDone = true;
                    completedTitles += 1;
                    updateQueueRow(item.id, {
                      status: 'done',
                      exportStatus: 'Upscaled',
                      progressText: `Upscaled (${totP || curP}p)`,
                    });
                  } else if (job.status === 'skipped') {
                    jobDone = true;
                    completedTitles += 1;
                    updateQueueRow(item.id, {
                      status: 'skipped',
                      progressText: 'Auto-Skip',
                    });
                  } else if (job.status === 'error' || job.status === 'failed') {
                    throw new Error(job.error || 'Upscale job failed');
                  } else {
                    const modelTag = job.model_used
                      ? job.provider
                        ? `${job.model_used} (${job.provider})`
                        : job.model_used
                      : '';
                    updateQueueRow(item.id, {
                      status: 'processing',
                      progressText: totP > 0
                        ? `Upscaling p.${curP}/${totP}${modelTag ? ` · ${modelTag}` : ''}`
                        : 'Upscaling…',
                    });
                  }
                }
                if (queueCancelRef.current) break;
              } else {
                completedTitles += 1;
                updateQueueRow(item.id, {
                  status: 'done',
                  exportStatus: 'Upscaled',
                  progressText: 'Upscaled',
                });
              }
              fetch(`${apiBaseUrl}/api/system/taskbar-progress`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                  state: 'normal',
                  value: completedTitles,
                  max: Math.max(1, snapshotItems.length),
                }),
              }).catch(() => {});
              continue;
            }

            updateQueueRow(item.id, {
              projectId: itemPid,
              status: 'importing',
              progressText: 'Importing…',
              error: null,
            });
            const impUrl =
              item.kind === 'folder'
                ? `${apiBaseUrl}/api/import/folder-path`
                : `${apiBaseUrl}/api/import/archive-path`;
            const impResp = await fetch(impUrl, {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify({ path: item.path }),
            });
            if (!impResp.ok) {
              const errJ = await impResp.json().catch(() => ({}));
              throw new Error(errJ?.detail || `Import HTTP ${impResp.status}`);
            }
            const impData = await impResp.json();
            const extracted = impData.pages || [];
            if (extracted.length === 0) {
              throw new Error('No pages found in source');
            }
            const resizedPages = Number(impData.resized_pages || 0);
            const skippedPages = Number(impData.skipped_pages || 0);
            if (resizedPages > 0 || skippedPages > 0) {
              const parts = [];
              if (resizedPages > 0) parts.push(`${resizedPages} oversized page(s) auto-scaled`);
              if (skippedPages > 0) parts.push(`${skippedPages} unreadable page(s) skipped`);
              setStatusBanner({
                type: skippedPages > 0 ? 'warning' : 'info',
                message: `${item.name}: ${parts.join(', ')}.`,
              });
            }

            const ts = Date.now();
            const curCfg = useEditorStore.getState().pipelineConfig;
            const rawImportedPages = extracted.map((p, idx) => ({
              id: `page_q_${ts}_${idx}_${Math.random().toString(36).slice(2, 6)}`,
              name: p.filename || `page_${String(idx + 1).padStart(3, '0')}.png`,
              file: null,
              originalUrl: resolveBackendUrl(p.image_url, apiBaseUrl),
              cleanedImage: null,
              inpaintedUrl: null,
              maskUrl: null,
              maskId: null,
              dimensions: p.dimensions || null,
              blocks: [],
              status: 'idle',
              error: null,
              sourceLang: curCfg.sourceLang || 'ja',
              targetLang: curCfg.targetLang || 'id',
              model: null,
              tilesInpainted: 0,
            }));

            // Pin newly imported source pages immediately BEFORE detection so cache purges can never cause HTTP 404
            const importedPages = await pinPagesToProjectCache(itemPid, rawImportedPages);

            replaceProjectState({
              pages: importedPages,
              activePageId: importedPages[0]?.id || null,
            });
            setImportBaseName(cleanStem);

            activeQueueItemIdRef.current = item.id;
            updateQueueRow(item.id, {
              pageCount: importedPages.length,
              resizedPages,
              skippedPages,
              status: 'processing',
              progressText: `Processing p.1/${importedPages.length}`,
            });

            const stages = ['detect', 'ocr', 'inpaint', 'translate'].filter((k) =>
              Boolean(curCfg.enabledStages?.[k])
            );
            const runRes = await runStagesForPages(
              importedPages.map((p) => p.id),
              stages.length > 0 ? stages : ['detect', 'ocr', 'inpaint', 'translate']
            );
            activeQueueItemIdRef.current = null;
            if (runRes?.aborted || queueCancelRef.current) {
              updateQueueRow(item.id, { status: 'queued', progressText: 'Stopped' });
              break;
            }

            if (isTlPlusUpscale) {
              // Unload detect/ocr/inpaint VRAM before upscaling cleanedUrl
              await fetch(`${apiBaseUrl}/api/models/unload`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ stages: ['detect', 'ocr', 'inpaint'] }),
              }).catch(() => {});

              const pagesToUpscale = useEditorStore.getState().pages || [];
              for (let uIdx = 0; uIdx < pagesToUpscale.length; uIdx += 1) {
                await waitWhilePaused(null);
                if (queueCancelRef.current) break;
                updateQueueRow(item.id, {
                  status: 'processing',
                  progressText: `Upscaling p.${uIdx + 1}/${pagesToUpscale.length}`,
                });
                await runSingleStageOnPage(pagesToUpscale[uIdx].id, 'upscale', null, {
                  isBatch: true,
                });
              }
              if (queueCancelRef.current) {
                updateQueueRow(item.id, { status: 'queued', progressText: 'Stopped' });
                break;
              }
              // Unload upscaler after finishing this title so next title's TL gets full VRAM headroom
              await fetch(`${apiBaseUrl}/api/system/unload-stage`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ stage: 'upscale' }),
              }).catch(() => {});
              window.__vellumUpscaleWarmed = false;
            }

            // Pin cleaned/mask outputs & save isolated per-project autosave so this title stays editable
            const latestPages = useEditorStore.getState().pages;
            const pinnedPages = await pinPagesToProjectCache(itemPid, latestPages);
            const snap = buildAutosaveSnapshot(itemPid, cleanStem, pinnedPages);
            await fetch(`${apiBaseUrl}/api/projects_cache/autosave`, {
              method: 'POST',
              headers: { 'Content-Type': 'application/json' },
              body: JSON.stringify(snap),
            });

            if (isAutoExport) {
              updateQueueRow(item.id, {
                status: 'exporting',
                progressText: `Exporting (${formats.join('+').toUpperCase()})…`,
              });
              if (!canvasRef.current?.exportArchive) {
                throw new Error('Canvas archive exporter is not ready');
              }
              for (const ext of formats) {
                const outFilename = formatBatchExportFilename(
                  queueFilenamePattern,
                  cleanStem,
                  ext
                );
                await canvasRef.current.exportArchive(pinnedPages, ext, {
                  filename: cleanStem,
                  imageFormat: 'png',
                  quality: 0.98,
                  outputDir: targetDir,
                  outputFilename: outFilename,
                  overwrite: false,
                  silent: true,
                });
                existingOutNames.add(outFilename.toLowerCase());
              }
              completedTitles += 1;
              updateQueueRow(item.id, {
                projectId: itemPid,
                pageCount: pinnedPages.length,
                status: 'done',
                exportStatus: 'Exported',
                progressText: `Exported (${pinnedPages.length}p)`,
              });
            } else {
              completedTitles += 1;
              updateQueueRow(item.id, {
                projectId: itemPid,
                pageCount: pinnedPages.length,
                status: 'ready',
                progressText: `Ready to Edit (${pinnedPages.length}p)`,
                selected: true,
              });
            }
          } catch (err) {
            if (queueCancelRef.current) {
              updateQueueRow(item.id, { status: 'queued', progressText: 'Stopped' });
              break;
            }
            updateQueueRow(item.id, {
              status: 'error',
              progressText: 'Error',
              error: err?.message || 'Queue item failed',
            });
          } finally {
            activeQueueItemIdRef.current = null;
            activeQueueItemMetaRef.current = null;
            if (!useSharedSeries) {
              await fetch(`${apiBaseUrl}/api/conversation/${encodeURIComponent(convPid)}`, {
                method: 'DELETE',
              }).catch(() => {});
            }
            // Await cache clear strictly AFTER export finishes (Auto-Export mode only) so it never races the next title's import
            if (isAutoExport && queuePurgeCache) {
              await fetch(`${apiBaseUrl}/api/cache/clear`, { method: 'POST' }).catch(() => {});
            }
            replaceProjectState({ pages: [], activePageId: null });
          }
        }
      } finally {
        activeQueueItemIdRef.current = null;
        activeQueueItemMetaRef.current = null;
        batchPausedRef.current = false;
        setIsPaused(false);
        flushResumeWaiters();
        setIsQueueRunning(false);
        fetch(`${apiBaseUrl}/api/system/keep-awake`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ enabled: false }),
        }).catch(() => {});
        fetch(`${apiBaseUrl}/api/system/taskbar-progress`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ state: 'none', value: 0, max: 100 }),
        }).catch(() => {});
        setStatusBanner({
          type: queueCancelRef.current ? 'warning' : 'success',
          message: queueCancelRef.current
            ? `Batch Series Queue stopped (${completedTitles}/${snapshotItems.length} completed).`
            : isAutoExport
              ? `Batch Series Queue finished (${completedTitles}/${snapshotItems.length} exported to ${targetDir}).`
              : `Batch Series Queue finished (${completedTitles}/${snapshotItems.length} ready to edit).`,
        });
      }
    },
    [
      queueRunMode,
      queueOutputDir,
      queueItems,
      isQueueRunning,
      queueExportFormat,
      queueSkipExisting,
      queueFilenamePattern,
      queueShareContinuity,
      queuePurgeCache,
      apiBaseUrl,
      flushCurrentProjectAutosave,
      pinPagesToProjectCache,
      buildAutosaveSnapshot,
      replaceProjectState,
      runStagesForPages,
    ]
  );


  return {
    isPaused,
    handleTogglePauseBatch,
    processSinglePage,
    runSingleStageOnPage,
    runStagesForPages,
    handleCancelBatch,
    handleStopBatchQueue,
    buildAutosaveSnapshot,
    pinPagesToProjectCache,
    flushCurrentProjectAutosave,
    handleOpenQueueItemInEditor,
    handleBatchExportQueueItems,
    handleClearQueueAndPurgeCaches,
    handleStartBatchQueue,
  };
}
