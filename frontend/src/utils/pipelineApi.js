// Vellum — Standalone Pipeline API, Retry & File/Queue Utilities

export function resolveBackendUrl(url, apiBaseUrl) {
  if (!url) return null;
  if (/^(data:|blob:|https?:\/\/)/i.test(url)) return url;
  if (url.startsWith('/')) {
    const base = String(apiBaseUrl || '').replace(/\/+$/, '');
    return base ? `${base}${url}` : url;
  }
  return url;
}

export const naturalSortCollator = new Intl.Collator(undefined, {
  numeric: true,
  sensitivity: 'base',
});

export async function resolvePageImageFile(pageItem) {
  if (pageItem?.file instanceof File || pageItem?.file instanceof Blob) {
    return pageItem.file;
  }
  const srcUrl = pageItem?.originalUrl || pageItem?.cleanedImage;
  if (!srcUrl) return null;
  const resp = await fetch(srcUrl);
  if (!resp.ok) {
    throw new Error(`Could not fetch source image for ${pageItem.name} (HTTP ${resp.status})`);
  }
  const blob = await resp.blob();
  return new File([blob], pageItem.name || 'page.png', {
    type: blob.type || 'image/png',
  });
}

export const BATCH_QUEUE_STORAGE_KEY = 'vellum.batch_queue.v1';
export const BATCH_QUEUE_PREFS_KEY = 'vellum.batch_queue_prefs.v1';

export function loadPersistedQueuePrefs() {
  try {
    const raw = localStorage.getItem(BATCH_QUEUE_PREFS_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch {
    return {};
  }
}

export function loadPersistedQueueItems() {
  try {
    const raw = localStorage.getItem(BATCH_QUEUE_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed
      .filter((it) => it && it.id && it.path)
      .map((it) => ({
        ...it,
        projectId: it.projectId || `qproj_${String(it.id).replace(/[^a-zA-Z0-9_-]/g, '')}`,
        selected: it.selected !== false,
        status:
          it.status === 'importing' || it.status === 'processing' || it.status === 'exporting'
            ? 'queued'
            : it.status || 'queued',
        progressText:
          it.status === 'importing' || it.status === 'processing' || it.status === 'exporting'
            ? 'Queued'
            : it.progressText || 'Queued',
      }));
  } catch {
    return [];
  }
}

const WINDOWS_RESERVED_NAME_RE = /^(con|prn|aux|nul|com[1-9]|lpt[1-9])$/i;

export function sanitizeWindowsFilename(name, fallback = 'export') {
  let clean = String(name ?? '')
    .replace(/[<>:"/\\|?*\x00-\x1f]/g, '_')
    .replace(/\.{2,}/g, '_')
    .replace(/[\s.]+$/g, '')
    .trim();
  if (!clean || WINDOWS_RESERVED_NAME_RE.test(clean)) {
    clean = clean ? `_${clean}` : fallback;
  }
  if (clean.length > 240) {
    clean = clean.slice(0, 240).replace(/[\s.]+$/g, '') || fallback;
  }
  return clean;
}

export function formatBatchExportFilename(pattern, stem, ext) {
  const cleanStem = sanitizeWindowsFilename(stem, 'vellum');
  const rawPattern = String(pattern || '{name}').trim() || '{name}';
  let out = rawPattern.replace(/\{name\}/gi, cleanStem);
  out = out.replace(/\.(cbz|pdf)$/i, '');
  const safeStem = sanitizeWindowsFilename(out, 'export');
  return `${safeStem}.${ext}`;
}

export async function pickNativeSavePath(apiBaseUrl, { defaultName, defaultExt, title } = {}) {
  try {
    const resp = await fetch(`${apiBaseUrl}/api/system/pick-paths`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        mode: 'save_file',
        default_name: defaultName || '',
        default_ext: defaultExt || '',
        title: title || 'Save Export File To...',
      }),
    });
    if (!resp.ok) {
      return { available: false };
    }
    const data = await resp.json();
    return {
      available: true,
      cancelled: Boolean(data?.cancelled),
      path: data?.path || null,
      dir: data?.dir || null,
      filename: data?.filename || null,
    };
  } catch {
    return { available: false };
  }
}

export async function saveBlobWithPicker(blob, filename, { description, accept } = {}) {
  if (typeof window !== 'undefined' && typeof window.showSaveFilePicker === 'function') {
    try {
      const opts = { suggestedName: filename };
      if (accept) {
        opts.types = [{ description: description || 'File', accept }];
      }
      const handle = await window.showSaveFilePicker(opts);
      const writable = await handle.createWritable();
      await writable.write(blob);
      await writable.close();
      return { saved: true, filename: handle.name || filename };
    } catch (err) {
      if (err?.name === 'AbortError') {
        return { saved: false, cancelled: true };
      }
      // Fall back to standard download if File System Access API is blocked
    }
  }
  triggerBlobDownload(blob, filename);
  return { saved: true, filename };
}

export function triggerBlobDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/**
 * Extract unique backend cache image_id stems referenced by a set of pages
 * (original, cleaned, inpainted, mask, upscaled, thumbnail URLs/IDs).
 */
export function collectPageCacheImageIds(pages) {
  const ids = new Set();
  if (!Array.isArray(pages)) return [];

  const extractFromRef = (raw) => {
    if (!raw || typeof raw !== 'string') return;
    const trimmed = raw.trim();
    if (!trimmed || trimmed.startsWith('data:') || trimmed.startsWith('blob:')) return;
    const noQuery = trimmed.split('?')[0];
    const cacheMatch = noQuery.match(/\/api\/cache\/(?:images|thumb)\/([^/\\]+)$/i);
    if (cacheMatch) {
      const leaf = cacheMatch[1];
      const stem = leaf.replace(/\.[^.]+$/, '');
      if (stem && /^[A-Za-z0-9_-]{1,128}$/.test(stem)) {
        ids.add(stem);
      }
      return;
    }
    const projMatch = noQuery.match(/\/api\/projects_cache\/[^/\\]+\/([^/\\]+)$/i);
    if (projMatch) {
      const leaf = projMatch[1];
      const stem = leaf.replace(/\.[^.]+$/, '');
      if (stem && /^[A-Za-z0-9_-]{1,128}$/.test(stem)) {
        ids.add(stem);
      }
      return;
    }
    if (/^[A-Za-z0-9_-]{1,128}(?:\.[A-Za-z0-9]+)?$/.test(noQuery)) {
      const stem = noQuery.replace(/\.[^.]+$/, '');
      if (stem && /^[A-Za-z0-9_-]{1,128}$/.test(stem)) {
        ids.add(stem);
      }
    }
  };

  for (const p of pages) {
    if (!p || typeof p !== 'object') continue;
    extractFromRef(p.originalUrl);
    extractFromRef(p.cleanedImage);
    extractFromRef(p.inpaintedUrl);
    extractFromRef(p.maskUrl);
    extractFromRef(p.maskId);
    extractFromRef(p.upscaledUrl);
    extractFromRef(p.thumbnailUrl);
    extractFromRef(p.imageId);
  }
  return Array.from(ids);
}

/**
 * Safely revoke any frontend blob: object URLs attached to a list of pages.
 */
export function revokePageBlobUrls(pages) {
  if (!Array.isArray(pages) || typeof URL === 'undefined' || typeof URL.revokeObjectURL !== 'function') {
    return;
  }
  const fields = ['originalUrl', 'cleanedImage', 'inpaintedUrl', 'maskUrl', 'upscaledUrl', 'thumbnailUrl'];
  for (const p of pages) {
    if (!p || typeof p !== 'object') continue;
    for (const f of fields) {
      const val = p[f];
      if (typeof val === 'string' && val.startsWith('blob:')) {
        try {
          URL.revokeObjectURL(val);
        } catch {
          // ignore
        }
      }
    }
  }
}

/**
 * Scoped per-title cache purge (`POST /api/cache/purge-project`).
 * Deletes ONLY the specified project_id and image_ids after verified export.
 */
export async function purgeProjectCache(
  {
    projectId = '',
    imageIds = [],
    clearAutosave = false,
    keepConversation = false,
    exportSessionId = '',
  } = {},
  { apiBaseUrl = '' } = {}
) {
  const base = String(apiBaseUrl || '').replace(/\/+$/, '');
  const resp = await fetch(`${base}/api/cache/purge-project`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      project_id: projectId || '',
      image_ids: Array.isArray(imageIds) ? imageIds : [],
      clear_autosave: Boolean(clearAutosave),
      keep_conversation: Boolean(keepConversation),
      export_session_id: exportSessionId || '',
    }),
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok || data?.ok === false) {
    throw new Error(data?.detail || `Scoped cache purge HTTP ${resp.status}`);
  }
  return {
    ok: true,
    deletedFiles: Number(data?.deleted_files ?? 0),
    freedBytes: Number(data?.freed_bytes ?? 0),
  };
}

export async function extractDataTransferFiles(dataTransfer) {
  const items = Array.from(dataTransfer?.items || []);
  const hasEntries = items.some(
    (it) => typeof it.webkitGetAsEntry === 'function'
  );
  if (!hasEntries) {
    return Array.from(dataTransfer?.files || []);
  }

  const droppedFiles = [];
  const walkEntry = (entry, prefix = '') =>
    new Promise((resolve) => {
      if (!entry) {
        resolve();
        return;
      }
      if (entry.isFile) {
        entry.file(
          (file) => {
            if (prefix && !file.webkitRelativePath) {
              try {
                Object.defineProperty(file, 'webkitRelativePath', {
                  value: `${prefix}${file.name}`,
                  configurable: true,
                });
              } catch {
                // ignore non-configurable property
              }
            }
            droppedFiles.push(file);
            resolve();
          },
          () => resolve()
        );
        return;
      }
      if (entry.isDirectory) {
        const reader = entry.createReader();
        const readBatch = () => {
          reader.readEntries(
            async (batch) => {
              if (!batch || batch.length === 0) {
                resolve();
                return;
              }
              for (const child of batch) {
                await walkEntry(child, `${prefix}${entry.name}/`);
              }
              readBatch();
            },
            () => resolve()
          );
        };
        readBatch();
        return;
      }
      resolve();
    });

  for (const item of items) {
    if (item.kind !== 'file') continue;
    const entry = item.webkitGetAsEntry?.();
    if (entry) {
      await walkEntry(entry);
    } else {
      const f = item.getAsFile?.();
      if (f) droppedFiles.push(f);
    }
  }

  return droppedFiles.length > 0
    ? droppedFiles
    : Array.from(dataTransfer?.files || []);
}

export const AUTOSAVE_STORAGE_KEY = 'vellum.autosave.v1';

export async function fetchWithRetry(url, init = {}, { retries = 1, signal, isCancelled } = {}) {
  const maxAttempts = Math.max(1, retries);
  let lastErrDetail = '';
  for (let attempt = 0; attempt < maxAttempts; attempt += 1) {
    if (signal?.aborted || isCancelled?.()) {
      throw new DOMException('Aborted', 'AbortError');
    }
    try {
      const response = await fetch(url, { ...init, signal });
      if (response.ok) return response;
      lastErrDetail = `HTTP ${response.status}`;
      try {
        const errJson = await response.json();
        if (errJson?.detail) lastErrDetail = errJson.detail;
      } catch {
        // ignore JSON parse failure
      }
      const isTransient =
        response.status === 502 ||
        response.status === 503 ||
        response.status === 504 ||
        response.status === 429;
      if (!isTransient || attempt === maxAttempts - 1) {
        throw new Error(lastErrDetail);
      }
    } catch (err) {
      if (err?.name === 'AbortError' || signal?.aborted || isCancelled?.()) {
        throw err;
      }
      if (attempt === maxAttempts - 1) {
        throw err;
      }
    }
    if (signal?.aborted || isCancelled?.()) {
      throw new DOMException('Aborted', 'AbortError');
    }
    await new Promise((resolve, reject) => {
      const timer = setTimeout(resolve, 1200 * (attempt + 1));
      if (signal) {
        signal.addEventListener(
          'abort',
          () => {
            clearTimeout(timer);
            reject(new DOMException('Aborted', 'AbortError'));
          },
          { once: true }
        );
      }
    });
  }
  throw new Error(lastErrDetail || 'Request failed');
}

// -----------------------------------------------------------------------------
// v3.2.0 Native ONNX Upscaler API Helpers
// -----------------------------------------------------------------------------

function normalizeApiBase(apiBaseUrl) {
  return String(apiBaseUrl || '').replace(/\/+$/, '');
}

export async function fetchUpscaleModels(apiBaseUrl = '') {
  const base = normalizeApiBase(apiBaseUrl);
  const resp = await fetch(`${base}/api/upscale/models`, {
    headers: { Accept: 'application/json' },
  });
  if (!resp.ok) {
    throw new Error(`Failed to fetch upscale models (HTTP ${resp.status})`);
  }
  return resp.json();
}

export async function runStageUpscale(payload, { apiBaseUrl = '', signal } = {}) {
  const base = normalizeApiBase(apiBaseUrl);
  const resp = await fetch(`${base}/api/stage/upscale`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload || {}),
    signal,
  });
  if (!resp.ok) {
    let detail = `Upscale failed (HTTP ${resp.status})`;
    try {
      const err = await resp.json();
      if (err?.detail) detail = err.detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return resp.json();
}

export async function inspectUpscaleSource(path, { apiBaseUrl = '', preset, smartSkip } = {}) {
  const base = normalizeApiBase(apiBaseUrl);
  const resp = await fetch(`${base}/api/upscale/inspect-source`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      path,
      ...(preset ? { preset } : {}),
      ...(smartSkip !== undefined ? { smart_skip: Boolean(smartSkip) } : {}),
    }),
  });
  if (!resp.ok) {
    throw new Error(`Source inspection failed (HTTP ${resp.status})`);
  }
  return resp.json();
}

export async function startUpscaleArchiveJob(payload, { apiBaseUrl = '' } = {}) {
  const base = normalizeApiBase(apiBaseUrl);
  const resp = await fetch(`${base}/api/upscale/archive-stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload || {}),
  });
  if (!resp.ok) {
    let detail = `Failed to start archive upscale job (HTTP ${resp.status})`;
    try {
      const err = await resp.json();
      if (err?.detail) detail = err.detail;
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return resp.json();
}

export async function getUpscaleJobStatus(jobId, { apiBaseUrl = '' } = {}) {
  const base = normalizeApiBase(apiBaseUrl);
  const resp = await fetch(`${base}/api/upscale/job/${encodeURIComponent(jobId)}`, {
    headers: { Accept: 'application/json' },
  });
  if (!resp.ok) {
    throw new Error(`Failed to fetch upscale job status (HTTP ${resp.status})`);
  }
  return resp.json();
}

export async function controlUpscaleJob(jobId, action, { apiBaseUrl = '' } = {}) {
  const base = normalizeApiBase(apiBaseUrl);
  const resp = await fetch(
    `${base}/api/upscale/job/${encodeURIComponent(jobId)}/${encodeURIComponent(action)}`,
    { method: 'POST' }
  );
  if (!resp.ok) {
    throw new Error(`Failed to ${action} upscale job (HTTP ${resp.status})`);
  }
  return resp.json();
}

export async function unloadPipelineStage(stage, { apiBaseUrl = '' } = {}) {
  const base = normalizeApiBase(apiBaseUrl);
  try {
    const resp = await fetch(`${base}/api/system/unload-stage`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ stage }),
    });
    return resp.ok ? await resp.json() : null;
  } catch {
    return null;
  }
}

