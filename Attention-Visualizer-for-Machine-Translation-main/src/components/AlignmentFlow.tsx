import React, { useState } from 'react';

interface AlignmentFlowProps {
  sourceTokens: string[];
  targetTokens: string[];
  matrix: number[][]; // [tgtIdx][srcIdx]
}

export const AlignmentFlow: React.FC<AlignmentFlowProps> = ({
  sourceTokens,
  targetTokens,
  matrix,
}) => {
  const [hoveredSrc, setHoveredSrc] = useState<number | null>(null);
  const [hoveredTgt, setHoveredTgt] = useState<number | null>(null);

  const colCount = Math.max(sourceTokens.length, targetTokens.length, 1);
  const width = Math.max(760, colCount * 92);
  const height = 270;
  const padX = 56;
  const topY = 58;
  const botY = 212;

  const getX = (idx: number, total: number) => {
    if (total <= 1) return width / 2;
    return padX + (idx / (total - 1)) * (width - 2 * padX);
  };

  const hasFocus = hoveredSrc !== null || hoveredTgt !== null;

  return (
    <div className="bg-white border border-slate-200 rounded-lg p-5">
      <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-200">
        <div>
          <h2 className="text-base font-semibold text-slate-900">
            Bipartite Token Alignment Flow
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Hover any English source token or French target token to trace reordering and split attention rays
          </p>
        </div>
        <div className="text-xs font-mono text-slate-500">
          Line opacity & stroke width ∝ α(t, s)
        </div>
      </div>

      <div className="mt-4 overflow-x-auto">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full min-w-[680px] h-[270px] select-none"
          onMouseLeave={() => {
            setHoveredSrc(null);
            setHoveredTgt(null);
          }}
        >
          {/* Connection Curves */}
          {targetTokens.map((_, tIdx) => {
            const tx = getX(tIdx, targetTokens.length);
            const row = matrix[tIdx] ?? [];
            return sourceTokens.map((__, sIdx) => {
              const weight = row[sIdx] ?? 0;
              if (weight < 0.03) return null;

              const sx = getX(sIdx, sourceTokens.length);
              const isRelated =
                (hoveredSrc !== null && hoveredSrc === sIdx) ||
                (hoveredTgt !== null && hoveredTgt === tIdx);

              const opacity = hasFocus
                ? isRelated
                  ? Math.min(0.95, 0.2 + weight * 0.9)
                  : 0.04
                : Math.min(0.85, weight * 0.9);

              const strokeWidth = Math.max(0.8, weight * 6.5);
              const midY = (topY + botY) / 2;
              const d = `M ${sx} ${topY + 18} C ${sx} ${midY}, ${tx} ${midY}, ${tx} ${botY - 18}`;

              return (
                <path
                  key={`ray-${tIdx}-${sIdx}`}
                  d={d}
                  fill="none"
                  stroke={isRelated ? '#1D4ED8' : '#2563EB'}
                  strokeWidth={strokeWidth}
                  strokeOpacity={opacity}
                  strokeLinecap="round"
                />
              );
            });
          })}

          {/* Source Tokens (Top) */}
          <text x={14} y={topY - 26} className="fill-slate-400 text-[11px] font-medium">
            Source (EN)
          </text>
          {sourceTokens.map((tok, sIdx) => {
            const x = getX(sIdx, sourceTokens.length);
            const isHovered = hoveredSrc === sIdx;
            const isConnected =
              hoveredTgt !== null && (matrix[hoveredTgt]?.[sIdx] ?? 0) >= 0.12;
            const active = isHovered || isConnected;
            return (
              <g
                key={`src-node-${sIdx}`}
                className="cursor-pointer"
                onMouseEnter={() => {
                  setHoveredSrc(sIdx);
                  setHoveredTgt(null);
                }}
              >
                <rect
                  x={x - 38}
                  y={topY - 14}
                  width={76}
                  height={30}
                  rx={5}
                  className={
                    active
                      ? 'fill-blue-600 stroke-blue-700'
                      : 'fill-slate-50 stroke-slate-300'
                  }
                  strokeWidth={1}
                />
                <text
                  x={x}
                  y={topY + 5}
                  textAnchor="middle"
                  className={`text-[12px] font-mono ${
                    active ? 'fill-white font-semibold' : 'fill-slate-800'
                  }`}
                >
                  {tok.length > 10 ? `${tok.slice(0, 9)}…` : tok}
                </text>
              </g>
            );
          })}

          {/* Target Tokens (Bottom) */}
          <text x={14} y={botY + 38} className="fill-slate-400 text-[11px] font-medium">
            Target (FR)
          </text>
          {targetTokens.map((tok, tIdx) => {
            const x = getX(tIdx, targetTokens.length);
            const isHovered = hoveredTgt === tIdx;
            const isConnected =
              hoveredSrc !== null && (matrix[tIdx]?.[hoveredSrc] ?? 0) >= 0.12;
            const active = isHovered || isConnected;
            return (
              <g
                key={`tgt-node-${tIdx}`}
                className="cursor-pointer"
                onMouseEnter={() => {
                  setHoveredTgt(tIdx);
                  setHoveredSrc(null);
                }}
              >
                <rect
                  x={x - 38}
                  y={botY - 16}
                  width={76}
                  height={30}
                  rx={5}
                  className={
                    active
                      ? 'fill-slate-900 stroke-slate-950'
                      : 'fill-white stroke-slate-300'
                  }
                  strokeWidth={1}
                />
                <text
                  x={x}
                  y={botY + 3}
                  textAnchor="middle"
                  className={`text-[12px] font-mono ${
                    active ? 'fill-white font-semibold' : 'fill-slate-800'
                  }`}
                >
                  {tok.length > 10 ? `${tok.slice(0, 9)}…` : tok}
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
};
