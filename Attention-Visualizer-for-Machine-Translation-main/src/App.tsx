import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { BookOpen, Layers, Loader2, Play, RotateCcw } from 'lucide-react';
import { AlignmentFlow } from './components/AlignmentFlow';
import { AttentionHeatmap } from './components/AttentionHeatmap';
import { CorpusExplorer } from './components/CorpusExplorer';
import { MultiHeadGrid } from './components/MultiHeadGrid';
import { TrainingMetricsPanel } from './components/TrainingMetricsPanel';
import type { ColorScaleId, ModelInfoResponse, TranslationResponse } from './types';
import { averageAttentionHeads } from './utils/colorMaps';

const DEFAULT_SENTENCE = 'my friend reads an interesting book .';

export default function App() {
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [inputText, setInputText] = useState<string>(DEFAULT_SENTENCE);
  const [translation, setTranslation] = useState<TranslationResponse | null>(null);
  const [isTranslating, setIsTranslating] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Attention exploration controls
  const [selectedLayer, setSelectedLayer] = useState<number>(1); // Default Layer 2 (index 1)
  const [selectedHead, setSelectedHead] = useState<number | 'mean'>(2); // Head 3 (index 2) is sharp lexical aligner
  const [viewMode, setViewMode] = useState<'heatmap' | 'flow' | 'grid'>('heatmap');
  const [colorScale, setColorScale] = useState<ColorScaleId>('cobalt');
  const [showValues, setShowValues] = useState<boolean>(true);
  const [showVocabDrawer, setShowVocabDrawer] = useState<boolean>(false);

  // Interactive matrix inspection state
  const [activeCell, setActiveCell] = useState<{ tgtIdx: number; srcIdx: number } | null>(null);
  const [lockedRow, setLockedRow] = useState<number | null>(null);

  const inputRef = useRef<HTMLInputElement>(null);

  const runTranslate = useCallback(async (textToTranslate: string) => {
    const trimmed = textToTranslate.trim();
    if (!trimmed) {
      setErrorMsg('Please enter an English source sentence to translate.');
      return;
    }

    setIsTranslating(true);
    setErrorMsg(null);
    setActiveCell(null);
    setLockedRow(null);

    try {
      const res = await fetch('/api/translate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text: trimmed }),
      });
      const data = await res.json();
      if (!res.ok) {
        throw new Error(data.error || 'Translation request failed.');
      }
      setTranslation(data as TranslationResponse);
    } catch (err) {
      setErrorMsg((err as Error).message || 'Unable to reach translation API.');
    } finally {
      setIsTranslating(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const res = await fetch('/api/model/info');
        if (res.ok && active) {
          const info = (await res.json()) as ModelInfoResponse;
          setModelInfo(info);
        }
      } catch (err) {
        console.error('Failed to fetch model metadata:', err);
      }
    })();
    runTranslate(DEFAULT_SENTENCE);
    return () => {
      active = false;
    };
  }, [runTranslate]);

  const activeLayerMatrices = useMemo(() => {
    if (!translation) return [];
    return translation.attentionMatrices[selectedLayer] ?? [];
  }, [translation, selectedLayer]);

  const activeMatrix = useMemo(() => {
    if (activeLayerMatrices.length === 0) return [];
    if (selectedHead === 'mean') {
      return averageAttentionHeads(activeLayerMatrices);
    }
    return activeLayerMatrices[selectedHead] ?? activeLayerMatrices[0];
  }, [activeLayerMatrices, selectedHead]);

  const handleFormSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    runTranslate(inputText);
  };

  const handleSelectSample = (sentence: string) => {
    setInputText(sentence);
    runTranslate(sentence);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  const handleToggleLockRow = (tgtIdx: number) => {
    setLockedRow((prev) => (prev === tgtIdx ? null : tgtIdx));
  };

  return (
    <div className="min-h-screen flex flex-col bg-slate-50 text-slate-900">
      {/* Top Bar Contract: [Brand title] — [4 nav links] — [1 primary action] */}
      <header className="sticky top-0 z-30 bg-white/95 backdrop-blur-sm border-b border-slate-200">
        <div className="max-w-[1320px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
          <a
            href="#top"
            className="text-lg font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0"
          >
            LexiScope NMT
          </a>

          <nav className="hidden md:flex items-center gap-7 text-sm font-medium text-slate-600">
            <a
              href="#visualizer"
              onClick={() => setViewMode('heatmap')}
              className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              Visualizer
            </a>
            <a
              href="#stage"
              onClick={() => setViewMode('grid')}
              className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              Multi-Head Grid
            </a>
            <a
              href="#metrics"
              className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              Training Metrics
            </a>
            <a
              href="#corpus"
              className="hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
            >
              Parallel Corpus
            </a>
          </nav>

          <div className="shrink-0">
            <button
              type="button"
              onClick={() => {
                inputRef.current?.focus();
                runTranslate(inputText);
              }}
              className="px-4 py-2 text-xs font-semibold text-white bg-blue-600 rounded-md hover:bg-blue-700 transition-colors whitespace-nowrap shrink-0"
            >
              Translate
            </button>
          </div>
        </div>
      </header>

      <main id="top" className="flex-1 max-w-[1320px] w-full mx-auto px-6 py-8 space-y-8">
        {/* Compact Scientific Header & Metadata Strip */}
        <section className="flex flex-col lg:flex-row lg:items-end justify-between gap-6">
          <div className="max-w-2xl">
            <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-900 [text-wrap:balance]">
              Neural Machine Translation Attention Visualizer
            </h1>
            <p className="mt-2 text-sm sm:text-base text-slate-600 leading-relaxed">
              Inspect how a 2-layer recurrent encoder–decoder with 4-head scaled attention aligns English source tokens to French target tokens at each decoding step.
            </p>
          </div>
          {modelInfo && (
            <div className="flex flex-wrap items-center gap-2 text-xs font-mono tabular-nums text-slate-500">
              <span>{modelInfo.metrics.corpusSize.toLocaleString()} sentence pairs</span>
              <span aria-hidden="true">·</span>
              <span>{((modelInfo.metrics.history.at(-1)?.tokenAccuracy ?? 0) * 100).toFixed(2)}% val acc</span>
              <span aria-hidden="true">·</span>
              <span>{modelInfo.architecture.nLayers} layers × {modelInfo.architecture.nHeads} heads</span>
              {translation && (
                <>
                  <span aria-hidden="true">·</span>
                  <span>{translation.inferenceMs.toFixed(2)} ms inference</span>
                </>
              )}
            </div>
          )}
        </section>

        {/* Source Input & Translation Output Workbench */}
        <section id="visualizer" className="bg-white border border-slate-200 rounded-lg p-5 space-y-5">
          <form onSubmit={handleFormSubmit} className="space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <label htmlFor="source-input" className="text-sm font-semibold text-slate-900">
                English Source Sentence
              </label>
              <button
                type="button"
                onClick={() => setShowVocabDrawer((v) => !v)}
                className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 hover:text-slate-900 whitespace-nowrap"
              >
                <BookOpen className="w-3.5 h-3.5" />
                {showVocabDrawer ? 'Hide Trained Lexicon' : `Browse Trained Lexicon (${modelInfo?.sourceVocabulary.length ?? 192} words)`}
              </button>
            </div>

            <div className="flex flex-col sm:flex-row gap-3">
              <input
                ref={inputRef}
                id="source-input"
                type="text"
                value={inputText}
                onChange={(e) => setInputText(e.target.value)}
                placeholder="Type an English sentence, e.g. the girl does not want the cold coffee ."
                className="flex-1 px-3.5 py-2.5 text-sm font-mono bg-slate-50 border border-slate-300 rounded-md text-slate-900 placeholder:text-slate-400 focus:outline-none focus:bg-white focus:border-blue-600"
              />
              <div className="flex items-center gap-2 shrink-0">
                <button
                  type="submit"
                  disabled={isTranslating}
                  className="inline-flex items-center justify-center gap-2 px-5 py-2.5 text-sm font-semibold text-white bg-blue-600 rounded-md hover:bg-blue-700 disabled:opacity-60 transition-colors whitespace-nowrap"
                >
                  {isTranslating ? (
                    <Loader2 className="w-4 h-4 animate-spin" />
                  ) : (
                    <Play className="w-4 h-4" />
                  )}
                  Run Translation
                </button>
                <button
                  type="button"
                  onClick={() => handleSelectSample(DEFAULT_SENTENCE)}
                  title="Reset to default example"
                  className="inline-flex items-center justify-center p-2.5 text-slate-600 bg-slate-100 hover:bg-slate-200 rounded-md transition-colors"
                >
                  <RotateCcw className="w-4 h-4" />
                </button>
              </div>
            </div>
          </form>

          {/* Benchmark Sentence Probes */}
          {modelInfo && (
            <div className="flex flex-wrap items-center gap-2 pt-1">
              <span className="text-xs font-medium text-slate-500 mr-1">
                Syntactic Probes:
              </span>
              {modelInfo.benchmarks.map((b) => {
                const isActive = inputText.trim().toLowerCase() === b.en;
                return (
                  <button
                    key={b.label}
                    type="button"
                    onClick={() => handleSelectSample(b.en)}
                    title={b.note}
                    className={`px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                      isActive
                        ? 'bg-slate-900 text-white'
                        : 'bg-slate-100 text-slate-700 hover:bg-slate-200'
                    }`}
                  >
                    {b.label}
                  </button>
                );
              })}
            </div>
          )}

          {/* Optional Trained Vocabulary Drawer */}
          {showVocabDrawer && modelInfo && (
            <div className="p-4 bg-slate-50 border border-slate-200 rounded-md">
              <div className="flex items-center justify-between mb-2">
                <span className="text-xs font-semibold text-slate-700">
                  Trained English Vocabulary (click any word to append)
                </span>
                <span className="text-xs text-slate-500">
                  Words outside this vocabulary map to &lt;unk&gt;
                </span>
              </div>
              <div className="flex flex-wrap gap-1.5 max-h-40 overflow-y-auto">
                {modelInfo.sourceVocabulary.map((word) => (
                  <button
                    key={word}
                    type="button"
                    onClick={() =>
                      setInputText((prev) => (prev.trim() ? `${prev.trim()} ${word}` : word))
                    }
                    className="px-2 py-0.5 text-xs font-mono bg-white border border-slate-200 rounded text-slate-700 hover:border-blue-500 hover:text-blue-700"
                  >
                    {word}
                  </button>
                ))}
              </div>
            </div>
          )}

          {errorMsg && (
            <div className="p-3 bg-rose-50 border border-rose-200 rounded-md text-xs text-rose-800 font-medium">
              {errorMsg}
            </div>
          )}

          {/* Translation Output & Tokenization Strip */}
          {translation && (
            <div className="pt-4 border-t border-slate-200 grid grid-cols-1 lg:grid-cols-12 gap-4 items-center">
              <div className="lg:col-span-6">
                <div className="text-xs font-medium text-slate-500">
                  Model Translation (French)
                </div>
                <div className="mt-1 text-xl font-semibold text-slate-900">
                  {translation.translation}
                </div>
                {translation.unknownTokens.length > 0 && (
                  <div className="mt-1.5 text-xs text-amber-700 font-medium">
                    Out-of-vocabulary tokens mapped to &lt;unk&gt;: {translation.unknownTokens.join(', ')}
                  </div>
                )}
              </div>
              <div className="lg:col-span-6 flex flex-col gap-1.5 text-xs font-mono">
                <div className="flex items-baseline gap-2">
                  <span className="text-slate-400 w-16 shrink-0">SRC [EN]</span>
                  <span className="text-slate-700 truncate" title={translation.sourceTokens.join(' ')}>
                    {translation.sourceTokens.join(' · ')}
                  </span>
                </div>
                <div className="flex items-baseline gap-2">
                  <span className="text-slate-400 w-16 shrink-0">TGT [FR]</span>
                  <span className="text-slate-900 font-medium truncate" title={translation.targetTokens.join(' ')}>
                    {translation.targetTokens.join(' · ')}
                  </span>
                </div>
              </div>
            </div>
          )}
        </section>

        {/* Layer, Head & Visualization Controls Toolbar */}
        <section id="stage" className="bg-white border border-slate-200 rounded-lg px-5 py-3.5 flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-6">
            {/* Decoder / Encoder Layer Selector */}
            <div className="flex items-center gap-2">
              <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-600">
                <Layers className="w-3.5 h-3.5" />
                Layer
              </span>
              <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
                {[0, 1].map((layerIdx) => (
                  <button
                    key={layerIdx}
                    type="button"
                    onClick={() => setSelectedLayer(layerIdx)}
                    className={`px-3 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                      selectedLayer === layerIdx
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    Layer {layerIdx + 1}
                  </button>
                ))}
              </div>
            </div>

            {/* Attention Head Selector */}
            <div className="flex items-center gap-2">
              <span className="text-xs font-semibold text-slate-600">Head</span>
              <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-md">
                <button
                  type="button"
                  onClick={() => {
                    setSelectedHead('mean');
                    if (viewMode === 'grid') setViewMode('heatmap');
                  }}
                  className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                    selectedHead === 'mean' && viewMode !== 'grid'
                      ? 'bg-white text-slate-900 shadow-xs'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Mean
                </button>
                {[0, 1, 2, 3].map((hIdx) => (
                  <button
                    key={hIdx}
                    type="button"
                    onClick={() => {
                      setSelectedHead(hIdx);
                      if (viewMode === 'grid') setViewMode('heatmap');
                    }}
                    className={`px-2.5 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                      selectedHead === hIdx && viewMode !== 'grid'
                        ? 'bg-white text-slate-900 shadow-xs'
                        : 'text-slate-600 hover:text-slate-900'
                    }`}
                  >
                    H{hIdx + 1}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* View Mode, Color Ramp, & Numeric Overlay */}
          <div className="flex flex-wrap items-center gap-4">
            <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
              <button
                type="button"
                onClick={() => setViewMode('heatmap')}
                className={`px-3 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  viewMode === 'heatmap'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Heatmap Matrix
              </button>
              <button
                type="button"
                onClick={() => setViewMode('flow')}
                className={`px-3 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  viewMode === 'flow'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                Token Flow
              </button>
              <button
                type="button"
                onClick={() => setViewMode('grid')}
                className={`px-3 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 ${
                  viewMode === 'grid'
                    ? 'bg-white text-slate-900 shadow-xs'
                    : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                4-Head Grid
              </button>
            </div>

            <div className="flex items-center gap-2">
              <label htmlFor="color-scale" className="text-xs font-medium text-slate-500">
                Palette
              </label>
              <select
                id="color-scale"
                value={colorScale}
                onChange={(e) => setColorScale(e.target.value as ColorScaleId)}
                className="text-xs font-medium bg-slate-50 border border-slate-200 rounded-md px-2.5 py-1.5 text-slate-800 focus:outline-none focus:border-blue-600"
              >
                <option value="cobalt">Cobalt</option>
                <option value="viridis">Viridis</option>
                <option value="thermal">Thermal</option>
              </select>
            </div>

            {viewMode === 'heatmap' && (
              <button
                type="button"
                onClick={() => setShowValues((v) => !v)}
                className={`px-3 py-1.5 text-xs font-medium rounded-md border transition-colors whitespace-nowrap shrink-0 ${
                  showValues
                    ? 'bg-slate-900 text-white border-slate-900'
                    : 'bg-white text-slate-700 border-slate-200 hover:bg-slate-50'
                }`}
              >
                {showValues ? 'Hide Weights' : 'Show Weights'}
              </button>
            )}
          </div>
        </section>

        {/* Main Interactive Attention Visualization Stage */}
        {translation && (
          <section>
            {viewMode === 'heatmap' && (
              <AttentionHeatmap
                sourceTokens={translation.sourceTokens}
                targetTokens={translation.targetTokens}
                matrix={activeMatrix}
                steps={translation.steps}
                colorScale={colorScale}
                showValues={showValues}
                activeCell={activeCell}
                lockedRow={lockedRow}
                onHoverCell={setActiveCell}
                onToggleLockRow={handleToggleLockRow}
              />
            )}
            {viewMode === 'flow' && (
              <AlignmentFlow
                sourceTokens={translation.sourceTokens}
                targetTokens={translation.targetTokens}
                matrix={activeMatrix}
              />
            )}
            {viewMode === 'grid' && (
              <MultiHeadGrid
                sourceTokens={translation.sourceTokens}
                targetTokens={translation.targetTokens}
                layerMatrices={activeLayerMatrices}
                layerIndex={selectedLayer}
                colorScale={colorScale}
                activeHead={selectedHead}
                onSelectHead={(headIdx) => {
                  setSelectedHead(headIdx);
                  setViewMode('heatmap');
                }}
              />
            )}
          </section>
        )}

        {/* Model Training Metrics & Architecture */}
        {modelInfo && (
          <section id="metrics" className="pt-2">
            <TrainingMetricsPanel modelInfo={modelInfo} />
          </section>
        )}

        {/* 12,500-Pair Parallel Corpus Explorer */}
        {modelInfo && (
          <section id="corpus">
            <CorpusExplorer
              categories={modelInfo.categories}
              onInspectSentence={handleSelectSample}
            />
          </section>
        )}
      </main>

      <footer className="border-t border-slate-200 bg-white py-6 px-6 mt-12">
        <div className="max-w-[1320px] mx-auto flex flex-wrap items-center justify-between gap-4 text-xs text-slate-500">
          <span>
            LexiScope NMT · Recurrent Encoder–Decoder Attention Visualizer
          </span>
          <span className="font-mono">
            2-Layer Bi-GRU + 4-Head Scaled Attention · Trained on 12,500 EN–FR pairs
          </span>
        </div>
      </footer>
    </div>
  );
}
