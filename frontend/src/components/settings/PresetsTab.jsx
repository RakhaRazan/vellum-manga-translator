import React from 'react';
import { CheckCircle2, ShieldCheck, Sparkles } from 'lucide-react';

export const STUDIO_PRESETS = [
  {
    id: 'manga-jp',
    label: 'Manga · JP',
    subtitle: 'Japanese black & white manga (RTL auto, furigana masking)',
    sourceLang: 'ja',
    readingOrder: 'auto',
    detectionModel: 'vellum-det-yolo11m-seg-1024-fp16',
    detectorPrecision: 'balanced',
    ocrModel: 'auto',
    inpaintingModel: 'lama-manga',
    extremeBalloonSensitivity: 50,
    autoMaskFuriganaOcr: true,
    honorificsPolicy: 'keep',
    translationTone: 'standard',
    enableHyphenation: true,
  },
  {
    id: 'manga-kr',
    label: 'Manga · KR',
    subtitle: 'Korean print-style manga (auto reading order, LaMa Manga)',
    sourceLang: 'ko',
    readingOrder: 'auto',
    detectionModel: 'vellum-det-yolo11m-seg-1024-fp16',
    detectorPrecision: 'balanced',
    ocrModel: 'auto',
    inpaintingModel: 'lama-manga',
    extremeBalloonSensitivity: 50,
    autoMaskFuriganaOcr: false,
    honorificsPolicy: 'keep',
    translationTone: 'standard',
    enableHyphenation: true,
  },
  {
    id: 'manga-cn',
    label: 'Manga · CN',
    subtitle: 'Chinese print-style manga (localized honorifics, LaMa Manga)',
    sourceLang: 'zh',
    readingOrder: 'auto',
    detectionModel: 'vellum-det-yolo11m-seg-1024-fp16',
    detectorPrecision: 'balanced',
    ocrModel: 'auto',
    inpaintingModel: 'lama-manga',
    extremeBalloonSensitivity: 50,
    autoMaskFuriganaOcr: false,
    honorificsPolicy: 'localize',
    translationTone: 'standard',
    enableHyphenation: true,
  },
  {
    id: 'manhwa-kr',
    label: 'Manhwa · KR',
    subtitle: 'Full-color Korean webtoon (LTR, casual tone, color inpaint)',
    sourceLang: 'ko',
    readingOrder: 'ltr',
    detectionModel: 'vellum-det-yolo11m-seg-1024-fp16',
    detectorPrecision: 'balanced',
    ocrModel: 'auto',
    inpaintingModel: 'aot-inpainting',
    extremeBalloonSensitivity: 25,
    autoMaskFuriganaOcr: false,
    honorificsPolicy: 'keep',
    translationTone: 'casual',
    enableHyphenation: false,
  },
  {
    id: 'manhwa-cn',
    label: 'Manhwa · CN',
    subtitle: 'Full-color Chinese webtoon (LTR, casual tone, localized honorifics)',
    sourceLang: 'zh',
    readingOrder: 'ltr',
    detectionModel: 'vellum-det-yolo11m-seg-1024-fp16',
    detectorPrecision: 'balanced',
    ocrModel: 'auto',
    inpaintingModel: 'aot-inpainting',
    extremeBalloonSensitivity: 25,
    autoMaskFuriganaOcr: false,
    honorificsPolicy: 'localize',
    translationTone: 'casual',
    enableHyphenation: false,
  },
  {
    id: 'manhua-cn',
    label: 'Manhua · CN',
    subtitle: 'Chinese cultivation / wuxia manhua (LTR, formal tone, color inpaint)',
    sourceLang: 'zh',
    readingOrder: 'ltr',
    detectionModel: 'vellum-det-yolo11m-seg-1024-fp16',
    detectorPrecision: 'balanced',
    ocrModel: 'auto',
    inpaintingModel: 'aot-inpainting',
    extremeBalloonSensitivity: 50,
    autoMaskFuriganaOcr: false,
    honorificsPolicy: 'keep',
    translationTone: 'formal',
    enableHyphenation: false,
  },
  {
    id: 'manhua-kr',
    label: 'Manhua · KR',
    subtitle: 'Korean murim / historical manhua (LTR, formal tone, color inpaint)',
    sourceLang: 'ko',
    readingOrder: 'ltr',
    detectionModel: 'vellum-det-yolo11m-seg-1024-fp16',
    detectorPrecision: 'balanced',
    ocrModel: 'auto',
    inpaintingModel: 'aot-inpainting',
    extremeBalloonSensitivity: 50,
    autoMaskFuriganaOcr: false,
    honorificsPolicy: 'keep',
    translationTone: 'formal',
    enableHyphenation: false,
  },
];

const INPAINT_LABELS = {
  'lama-manga': 'LaMa Manga',
  'aot-inpainting': 'AOT Inpaint',
  'lama-standard': 'LaMa Std',
};

const TONE_LABELS = {
  standard: 'Standard',
  casual: 'Casual',
  formal: 'Formal',
};

export default function PresetsTab({ ctx }) {
  const {
    draftPipeline,
    draftTypesetting,
    inpaintingModelOptions,
    applyStudioPreset,
  } = ctx;

  const isAotAvailable = Boolean(
    inpaintingModelOptions?.find(
      (m) =>
        m.id === 'aot-inpainting' &&
        m.installed !== false &&
        m.readyForInference !== false
    )
  );

  const isPresetActive = (preset) => {
    const expectedInpaint =
      preset.inpaintingModel === 'aot-inpainting' && !isAotAvailable
        ? 'lama-standard'
        : preset.inpaintingModel;

    return (
      draftPipeline.sourceLang === preset.sourceLang &&
      (draftPipeline.readingOrder || 'auto') === preset.readingOrder &&
      (draftPipeline.inpaintingModel || 'lama-manga') === expectedInpaint &&
      Number(draftPipeline.extremeBalloonSensitivity ?? 50) ===
        preset.extremeBalloonSensitivity &&
      Boolean(draftPipeline.autoMaskFuriganaOcr ?? true) ===
        preset.autoMaskFuriganaOcr &&
      (draftPipeline.honorificsPolicy || 'keep') === preset.honorificsPolicy &&
      (draftPipeline.translationTone || 'standard') === preset.translationTone &&
      Boolean(draftTypesetting.enableHyphenation ?? true) ===
        preset.enableHyphenation
    );
  };

  return (
    <div className="space-y-4">
      <div className="rounded-studio border border-studio-border bg-studio-surface p-3.5 space-y-2">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <Sparkles className="h-4 w-4 text-studio-accent shrink-0" />
            <h3 className="text-xs font-semibold uppercase tracking-wider text-studio-text">
              Quick Comic Profiles
            </h3>
          </div>
          <span className="inline-flex items-center gap-1 rounded-studio-sm border border-studio-border bg-studio-panel px-2 py-0.5 text-[10px] font-mono text-studio-text-secondary">
            <ShieldCheck className="h-3 w-3 text-studio-success shrink-0" />
            <span>Preserves LLM Provider, Keys, Target Lang & Glossary</span>
          </span>
        </div>
        <p className="text-[11px] text-studio-text-muted leading-relaxed">
          Click a profile to tune detection, OCR, inpainting, translation tone, and typesetting for that comic format. Your active LLM provider, API keys, selected model, target language, glossary, and custom instructions are never overwritten.
        </p>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
        {STUDIO_PRESETS.map((preset) => {
          const active = isPresetActive(preset);
          const resolvedInpaint =
            preset.inpaintingModel === 'aot-inpainting' && !isAotAvailable
              ? 'lama-standard'
              : preset.inpaintingModel;

          return (
            <button
              key={preset.id}
              type="button"
              data-testid={`preset-card-${preset.id}`}
              onClick={() => applyStudioPreset(preset)}
              className={`group text-left rounded-studio border p-3 transition-all cursor-pointer space-y-2 ${
                active
                  ? 'border-studio-accent bg-studio-accent/10 ring-1 ring-studio-accent/60 shadow-sm'
                  : 'border-studio-border bg-studio-surface hover:border-studio-accent/50 hover:bg-studio-hover/60'
              }`}
            >
              <div className="flex items-start justify-between gap-2">
                <div className="min-w-0">
                  <div className="flex items-center gap-1.5">
                    <span className="text-xs font-semibold text-studio-text">
                      {preset.label}
                    </span>
                    {active && (
                      <span className="inline-flex items-center gap-0.5 rounded-studio-sm bg-studio-accent text-studio-accent-fg px-1.5 py-0.2 text-[9px] font-mono font-semibold uppercase">
                        <CheckCircle2 className="h-2.5 w-2.5" />
                        Active
                      </span>
                    )}
                  </div>
                  <p className="text-[10px] text-studio-text-muted mt-0.5 leading-snug">
                    {preset.subtitle}
                  </p>
                </div>
              </div>

              <div className="flex flex-wrap items-center gap-1 pt-0.5">
                <span className="rounded-studio-sm border border-studio-border bg-studio-panel px-1.5 py-0.5 font-mono text-[9px] uppercase text-studio-text-secondary">
                  Lang: {preset.sourceLang}
                </span>
                <span className="rounded-studio-sm border border-studio-border bg-studio-panel px-1.5 py-0.5 font-mono text-[9px] uppercase text-studio-text-secondary">
                  Order: {preset.readingOrder}
                </span>
                <span className="rounded-studio-sm border border-studio-border bg-studio-panel px-1.5 py-0.5 font-mono text-[9px] uppercase text-studio-text-secondary">
                  OCR: {preset.ocrModel}
                </span>
                <span className="rounded-studio-sm border border-studio-border bg-studio-panel px-1.5 py-0.5 font-mono text-[9px] text-studio-text-secondary">
                  Inpaint: {INPAINT_LABELS[resolvedInpaint] || resolvedInpaint}
                </span>
                <span className="rounded-studio-sm border border-studio-border bg-studio-panel px-1.5 py-0.5 font-mono text-[9px] text-studio-text-secondary">
                  Tone: {TONE_LABELS[preset.translationTone] || preset.translationTone}
                </span>
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
}
