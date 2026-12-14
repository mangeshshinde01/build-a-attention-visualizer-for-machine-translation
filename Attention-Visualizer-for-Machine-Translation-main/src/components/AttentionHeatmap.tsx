import React from 'react';
import type { ColorScaleId, TranslationStepDetail } from '../types';
import { computeAttentionEntropy, interpolateAttentionColor } from '../utils/colorMaps';

interface AttentionHeatmapProps {
  sourceTokens: string[];
  targetTokens: string[];
  matrix: number[][]; // [tgtIdx][srcIdx]
  steps: TranslationStepDetail[];
  colorScale: ColorScaleId;
  showValues: boolean;
  activeCell: { tgtIdx: number; srcIdx: number } | null;
  lockedRow: number | null;
  onHoverCell: (cell: { tgtIdx: number; srcIdx: number } | null) => void;
  onToggleLockRow: (tgtIdx: number) => void;
}

export const AttentionHeatmap: React.FC<AttentionHeatmapProps> = ({
  sourceTokens,
  targetTokens,
  matrix,
  steps,
  colorScale,
  showValues,
  activeCell,
  lockedRow,
  onHoverCell,
  onToggleLockRow,
}) => {
  const inspectedRow = activeCell?.tgtIdx ?? lockedRow ?? (targetTokens.length > 0 ? 0 : null);
  const inspectedCol = activeCell?.srcIdx ?? null;

  const rowWeights = inspectedRow !== null && matrix[inspectedRow] ? matrix[inspectedRow] : null;
  const rowEntropy = rowWeights ? computeAttentionEntropy(rowWeights) : 0;
  const maxEntropy = sourceTokens.length > 1 ? Math.log2(sourceTokens.length) : 1;

  // Find peak source token for inspected row
  let peakSrcIdx = 0;
  let peakWeight = -1;
  if (rowWeights) {
    rowWeights.forEach((w, idx) => {
      if (w > peakWeight) {
        peakWeight = w;
        peakSrcIdx = idx;
      }
    });
  }

  const inspectedStep = inspectedRow !== null ? steps[inspectedRow] : undefined;

  return (
    <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
      {/* Main Heatmap Matrix */}
      <div className="xl:col-span-8 bg-white border border-slate-200 rounded-lg p-5">
        <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-200">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Attention Alignment Matrix
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Rows represent generated target tokens (French) · Columns represent encoded source tokens (English)
            </p>
          </div>
          {/* Calibrated Colorbar Legend */}
          <div className="flex items-center gap-2 text-xs font-mono tabular-nums text-slate-500">
            <span>0.00</span>
            <div className="flex h-3 w-28 rounded-sm overflow-hidden border border-slate-200">
              {[0, 0.2, 0.4, 0.6, 0.8, 1].map((v) => (
                <div
                  key={v}
                  className="flex-1 h-full"
                  style={{ backgroundColor: interpolateAttentionColor(v, colorScale).bg }}
                />
              ))}
            </div>
            <span>1.00</span>
          </div>
        </div>

        <div className="mt-5 overflow-x-auto pb-2">
          <table
            className="border-collapse select-none"
            onMouseLeave={() => onHoverCell(null)}
          >
            <thead>
              <tr>
                <th className="w-28 pr-3 pb-2 text-right text-xs font-medium text-slate-400">
                  Target / Source
                </th>
                {sourceTokens.map((tok, sIdx) => {
                  const isHighlighted = inspectedCol === sIdx || (rowWeights && sIdx === peakSrcIdx && activeCell === null);
                  return (
                    <th
                      key={`${tok}-${sIdx}`}
                      className="pb-2 px-0.5 align-bottom"
                      style={{ minWidth: '52px' }}
                    >
                      <div
                        className={`px-1.5 py-1 rounded text-xs font-mono text-center truncate max-w-[78px] transition-colors ${
                          isHighlighted
                            ? 'bg-blue-50 text-blue-700 font-semibold'
                            : 'text-slate-700 font-medium'
                        }`}
                        title={tok}
                      >
                        {tok}
                      </div>
                    </th>
                  );
                })}
              </tr>
            </thead>
            <tbody>
              {targetTokens.map((tgtTok, tIdx) => {
                const isRowActive = inspectedRow === tIdx;
                const isLocked = lockedRow === tIdx;
                const row = matrix[tIdx] ?? [];

                return (
                  <tr key={`${tgtTok}-${tIdx}`}>
                    <td className="pr-3 py-0.5 text-right">
                      <button
                        type="button"
                        onClick={() => onToggleLockRow(tIdx)}
                        className={`w-full text-right px-2.5 py-1.5 rounded text-xs font-mono transition-colors whitespace-nowrap ${
                          isLocked
                            ? 'bg-slate-900 text-white font-semibold'
                            : isRowActive
                            ? 'bg-blue-50 text-blue-700 font-semibold'
                            : 'text-slate-700 hover:bg-slate-100'
                        }`}
                        title="Click to pin/unpin this decoding step"
                      >
                        {tgtTok}
                      </button>
                    </td>
                    {sourceTokens.map((srcTok, sIdx) => {
                      const weight = row[sIdx] ?? 0;
                      const { bg, isDark } = interpolateAttentionColor(weight, colorScale);
                      const isCellHovered =
                        activeCell?.tgtIdx === tIdx && activeCell?.srcIdx === sIdx;
                      const isCrosshair =
                        activeCell?.tgtIdx === tIdx || activeCell?.srcIdx === sIdx;

                      return (
                        <td key={`${tIdx}-${sIdx}`} className="p-0.5">
                          <button
                            type="button"
                            onMouseEnter={() => onHoverCell({ tgtIdx: tIdx, srcIdx: sIdx })}
                            onFocus={() => onHoverCell({ tgtIdx: tIdx, srcIdx: sIdx })}
                            onClick={() => onToggleLockRow(tIdx)}
                            aria-label={`Target ${tgtTok} attending to source ${srcTok}: ${(weight * 100).toFixed(1)}%`}
                            className={`w-full h-11 min-w-[50px] rounded-[3px] flex items-center justify-center font-mono text-[11px] tabular-nums transition-transform duration-100 cursor-crosshair ${
                              isCellHovered
                                ? 'ring-2 ring-slate-900 scale-[1.04] z-10 relative'
                                : isCrosshair
                                ? 'ring-1 ring-slate-400/70'
                                : 'border border-slate-200/70'
                            }`}
                            style={{
                              backgroundColor: bg,
                              color: isDark ? '#F8FAFC' : '#0F172A',
                            }}
                          >
                            {showValues ? weight.toFixed(2) : weight >= 0.15 ? weight.toFixed(2) : ''}
                          </button>
                        </td>
                      );
                    })}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>

        <div className="mt-3 pt-3 border-t border-slate-100 flex flex-wrap items-center justify-between gap-3 text-xs text-slate-500">
          <span>
            Click any row token or cell to pin a decoding step for inspection.
          </span>
          {lockedRow !== null && (
            <button
              type="button"
              onClick={() => onToggleLockRow(lockedRow)}
              className="text-blue-600 hover:text-blue-700 font-medium whitespace-nowrap"
            >
              Unpin Step {lockedRow + 1}
            </button>
          )}
        </div>
      </div>

      {/* Step & Cell Inspector Panel */}
      <div className="xl:col-span-4 bg-white border border-slate-200 rounded-lg p-5 space-y-5">
        <div className="pb-4 border-b border-slate-200">
          <div className="flex items-center justify-between">
            <h3 className="text-base font-semibold text-slate-900">
              Step Inspector
            </h3>
            {inspectedRow !== null && (
              <span className="text-xs font-mono tabular-nums text-slate-500">
                Step {inspectedRow + 1} / {targetTokens.length}
              </span>
            )}
          </div>
          {inspectedRow !== null && rowWeights ? (
            <div className="mt-3 grid grid-cols-2 gap-3">
              <div className="bg-slate-50 border border-slate-200/80 rounded-md p-3">
                <div className="text-[11px] font-medium text-slate-500">
                  Generated Token
                </div>
                <div className="mt-1 text-lg font-mono font-semibold text-slate-900 truncate">
                  {targetTokens[inspectedRow]}
                </div>
                {inspectedStep && (
                  <div className="mt-0.5 text-xs font-mono tabular-nums text-blue-600">
                    p = {(inspectedStep.probability * 100).toFixed(1)}%
                  </div>
                )}
              </div>
              <div className="bg-slate-50 border border-slate-200/80 rounded-md p-3">
                <div className="text-[11px] font-medium text-slate-500">
                  {inspectedCol !== null ? 'Hovered Source Weight' : 'Peak Source Focus'}
                </div>
                <div className="mt-1 text-lg font-mono font-semibold text-slate-900 truncate">
                  {inspectedCol !== null ? sourceTokens[inspectedCol] : sourceTokens[peakSrcIdx]}
                </div>
                <div className="mt-0.5 text-xs font-mono tabular-nums text-slate-600">
                  α ={' '}
                  {inspectedCol !== null
                    ? (rowWeights[inspectedCol] ?? 0).toFixed(3)
                    : peakWeight.toFixed(3)}
                </div>
              </div>
            </div>
          ) : (
            <p className="mt-2 text-sm text-slate-500">
              Hover over the matrix to inspect token weights.
            </p>
          )}
        </div>

        {/* Attention Distribution Breakdown for Selected Target Token */}
        {rowWeights && (
          <div>
            <div className="flex items-center justify-between mb-2.5">
              <h4 className="text-xs font-semibold text-slate-700">
                Source Attention Distribution
              </h4>
              <span className="text-xs font-mono tabular-nums text-slate-500">
                H = {rowEntropy.toFixed(2)} / {maxEntropy.toFixed(2)} bits
              </span>
            </div>
            <div className="space-y-1.5">
              {sourceTokens.map((srcTok, sIdx) => {
                const w = rowWeights[sIdx] ?? 0;
                const isActiveCol = inspectedCol === sIdx;
                return (
                  <div key={`${srcTok}-${sIdx}`} className="flex items-center gap-2.5">
                    <span
                      className={`w-20 text-right text-xs font-mono truncate ${
                        isActiveCol ? 'text-blue-700 font-semibold' : 'text-slate-600'
                      }`}
                    >
                      {srcTok}
                    </span>
                    <div className="flex-1 h-2.5 bg-slate-100 rounded-sm overflow-hidden">
                      <div
                        className="h-full transition-all duration-150"
                        style={{
                          width: `${Math.max(w * 100, w > 0.01 ? 2 : 0)}%`,
                          backgroundColor: isActiveCol ? '#1D4ED8' : '#3B82F6',
                        }}
                      />
                    </div>
                    <span className="w-12 text-right text-xs font-mono tabular-nums text-slate-600">
                      {(w * 100).toFixed(1)}%
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        )}

        {/* Decoder Softmax Top-5 Candidates */}
        {inspectedStep && (
          <div className="pt-4 border-t border-slate-200">
            <h4 className="text-xs font-semibold text-slate-700 mb-2.5">
              Decoder Output Probabilities (Top 5)
            </h4>
            <div className="space-y-1.5">
              {inspectedStep.topCandidates.map((cand, idx) => (
                <div key={`${cand.token}-${idx}`} className="flex items-center gap-2.5">
                  <span
                    className={`w-20 text-right text-xs font-mono truncate ${
                      idx === 0 ? 'text-slate-900 font-semibold' : 'text-slate-500'
                    }`}
                  >
                    {cand.token}
                  </span>
                  <div className="flex-1 h-2 bg-slate-100 rounded-sm overflow-hidden">
                    <div
                      className={`h-full ${idx === 0 ? 'bg-slate-900' : 'bg-slate-400'}`}
                      style={{ width: `${Math.max(cand.probability * 100, 1)}%` }}
                    />
                  </div>
                  <span className="w-12 text-right text-xs font-mono tabular-nums text-slate-600">
                    {(cand.probability * 100).toFixed(1)}%
                  </span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
