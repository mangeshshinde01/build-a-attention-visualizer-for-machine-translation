import React from 'react';
import type { ColorScaleId } from '../types';
import { computeAttentionEntropy, interpolateAttentionColor } from '../utils/colorMaps';

interface MultiHeadGridProps {
  sourceTokens: string[];
  targetTokens: string[];
  layerMatrices: number[][][]; // [head][tgtIdx][srcIdx]
  layerIndex: number;
  colorScale: ColorScaleId;
  activeHead: number | 'mean' | 'all';
  onSelectHead: (headIdx: number) => void;
}

export const MultiHeadGrid: React.FC<MultiHeadGridProps> = ({
  sourceTokens,
  targetTokens,
  layerMatrices,
  layerIndex,
  colorScale,
  activeHead,
  onSelectHead,
}) => {
  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5">
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-200">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Multi-Head Comparison — Decoder Layer {layerIndex + 1}
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Compare specialization across all 4 attention heads simultaneously · Click any head panel to isolate it
          </p>
        </div>
        <span className="text-xs font-mono tabular-nums text-slate-500">
          4 heads × {layerMatrices[0]?.length ?? 0} × {sourceTokens.length} weights
        </span>
      </div>

      <div className="mt-5 grid grid-cols-1 md:grid-cols-2 gap-5">
        {layerMatrices.map((matrix, headIdx) => {
          const avgEntropy =
            matrix.length > 0
              ? matrix.reduce((acc, row) => acc + computeAttentionEntropy(row), 0) / matrix.length
              : 0;
          const isSelected = activeHead === headIdx;

          return (
            <button
              key={`head-card-${headIdx}`}
              type="button"
              onClick={() => onSelectHead(headIdx)}
              className={`text-left border rounded-lg p-4 transition-colors ${
                isSelected
                  ? 'border-blue-600 bg-blue-50/20'
                  : 'border-slate-200 bg-slate-50/40 hover:border-slate-300'
              }`}
            >
              <div className="flex items-center justify-between mb-3">
                <span className="text-sm font-semibold text-slate-900">
                  Head {headIdx + 1}
                </span>
                <span className="text-xs font-mono tabular-nums text-slate-500">
                  Mean entropy: {avgEntropy.toFixed(2)} bits
                </span>
              </div>

              <div className="overflow-x-auto">
                <table className="border-collapse w-full">
                  <thead>
                    <tr>
                      <th className="w-16" />
                      {sourceTokens.map((tok, sIdx) => (
                        <th
                          key={sIdx}
                          className="pb-1 px-0.5 text-[10px] font-mono font-normal text-slate-500 text-center truncate max-w-[44px]"
                        >
                          {tok}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {targetTokens.map((tgtTok, tIdx) => (
                      <tr key={tIdx}>
                        <td className="pr-1.5 py-0.5 text-right text-[10px] font-mono text-slate-600 truncate max-w-[64px]">
                          {tgtTok}
                        </td>
                        {sourceTokens.map((_, sIdx) => {
                          const w = matrix[tIdx]?.[sIdx] ?? 0;
                          const { bg } = interpolateAttentionColor(w, colorScale);
                          return (
                            <td key={sIdx} className="p-0.5">
                              <div
                                className="h-5 min-w-[22px] rounded-[2px] border border-slate-200/40"
                                style={{ backgroundColor: bg }}
                                title={`${tgtTok} → ${sourceTokens[sIdx]}: ${w.toFixed(3)}`}
                              />
                            </td>
                          );
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </button>
          );
        })}
      </div>
    </div>
  );
};
